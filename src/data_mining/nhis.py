"""NHIS Sample Adult (2019–2024) harmonization, overlap audit & external validation pipeline.

NHIS is an independent household interview survey with ~16,886 true Class-1 (Prediabetes)
cases (~9.2%, ~5x higher prevalence than BRFSS 1.8%). Per ``docs/extended_data_sources.md``:
- Kept strictly isolated from BRFSS training matrices and Track A/B1/B2 splits.
- True Class 1 MUST be ``(DIBEV_A == 2) & (PREDIB_A == 1)`` because ``PREDIB_A == 1`` alone
  captures "ever told prediabetes" and mixes ~43% current diabetics into Class 1.
- Tracks 2019–2020 ``HHX`` household re-interviews so cross-validation groups by ``HHX``
  and prevents longitudinal leakage.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
    silhouette_samples,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from data_mining.config import (
    CLASS_IDS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
)
from data_mining.nhanes import map_age_to_brfss
from data_mining.paths import to_repo_relative

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NHIS_DEFAULT_YEARS: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024)
V2_FIGURES_DIR: Path = REPORTS_DIR / "v2" / "figures"

NHIS_LEAK_DENYLIST: frozenset[str] = frozenset(
    {
        "DIBEV_A",
        "PREDIB_A",
        "GESDIB_A",
        "DIBTYPE_A",
        "DIBLAST_A",
        "DIBINST_A",
        "DIBPILL_A",
        "DIBGLP_A",
        "DIBSTRD_A",
        "DIBDFSE_A",
        "DIBEV_A_raw",
        "PREDIB_A_raw",
        "is_gestational_only",
        TARGET_COL,
    }
)

NHIS_FEATURE_COLS: list[str] = [
    "Age",
    "Age_BRFSS_1_13",
    "Sex",
    "BMI",
    "Height_cm",
    "Weight_kg",
    "HighBP",
    "HighChol",
    "GenHlth",
    "HeartDiseaseorAttack",
    "Stroke",
    "Smoker",
    "DiffWalk",
    "DiffWalk_level",
    "Education",
    "IncomePIR",
    "AnyHealthcare",
    "NoDocbcCost",
    "Arthritis",
    "Asthma",
    "COPD",
    "Depression",
    "Anxiety",
    "Cancer",
    "Marital",
    "RaceHisp",
]


def assert_no_nhis_leak(feature_cols: Sequence[str]) -> None:
    """Raise ValueError if a feature list includes target or forbidden NHIS diabetes items."""
    bad = sorted(
        c for c in feature_cols if c in NHIS_LEAK_DENYLIST or c.startswith(("DIB", "PREDIB"))
    )
    if bad:
        raise ValueError(f"Leakage columns detected in NHIS feature list: {bad}")


def _col_float(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)


def _binary_1_2(arr: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float32)
    out[arr == 1.0] = 1.0
    out[arr == 2.0] = 0.0
    return out


def _valid_range(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float32)
    mask = np.isfinite(arr) & (arr >= lo) & (arr <= hi)
    out[mask] = arr[mask].astype(np.float32)
    return out


def _valid_int(arr: np.ndarray, lo: int, hi: int) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float32)
    mask = np.isfinite(arr) & (arr >= float(lo)) & (arr <= float(hi))
    out[mask] = np.rint(arr[mask]).astype(np.float32)
    return out


def _harmonize_education(df: pd.DataFrame, year: int) -> np.ndarray:
    col = "EDUC_A" if year <= 2020 and "EDUC_A" in df.columns else "EDUCP_A"
    arr = _col_float(df, col)
    out = np.full(len(arr), np.nan, dtype=np.float32)
    if col == "EDUC_A":
        out[np.isin(arr, [0.0, 1.0])] = 2.0  # < High school (grades 1-11 / never)
        out[np.isin(arr, [2.0, 3.0])] = 3.0  # 12th grade no diploma / GED
        out[arr == 4.0] = 4.0  # HS graduate
        out[np.isin(arr, [5.0, 6.0, 7.0])] = 5.0  # Some college / Associate
        out[np.isin(arr, [8.0, 9.0, 10.0, 11.0])] = 6.0  # Bachelor's+
    else:
        out[arr == 1.0] = 2.0
        out[np.isin(arr, [2.0, 3.0])] = 3.0
        out[arr == 4.0] = 4.0
        out[np.isin(arr, [5.0, 6.0, 7.0])] = 5.0
        out[np.isin(arr, [8.0, 9.0, 10.0])] = 6.0
    return out


def _composite_cardio(df: pd.DataFrame) -> np.ndarray:
    chd = _binary_1_2(_col_float(df, "CHDEV_A"))
    mi = _binary_1_2(_col_float(df, "MIEV_A"))
    ang = _binary_1_2(_col_float(df, "ANGEV_A"))
    out = np.full(len(df), np.nan, dtype=np.float32)
    any_yes = (chd == 1.0) | (mi == 1.0) | (ang == 1.0)
    all_no = (chd == 0.0) & (mi == 0.0) & (ang == 0.0)
    out[all_no] = 0.0
    out[any_yes] = 1.0
    return out


def harmonize_nhis_year(df_raw: pd.DataFrame, year: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Decode one NHIS Sample Adult CSV table and build strict 3-class Diabetes_012 label."""
    dib = _col_float(df_raw, "DIBEV_A")
    pred = _col_float(df_raw, "PREDIB_A")
    ges = _col_float(df_raw, "GESDIB_A")

    target = np.full(len(df_raw), np.nan, dtype=np.float64)
    target[dib == 1.0] = 2.0
    target[(dib == 2.0) & (pred == 1.0)] = 1.0
    target[(dib == 2.0) & (pred == 2.0)] = 0.0

    valid_mask = np.isfinite(target)
    n_raw = len(df_raw)
    n_dropped = int((~valid_mask).sum())
    sub = df_raw.loc[valid_mask].reset_index(drop=True)
    y = target[valid_mask].astype(np.int8)

    age = _valid_range(_col_float(sub, "AGEP_A"), 18.0, 85.0)
    sex_raw = _col_float(sub, "SEX_A")
    sex = np.full(len(sub), np.nan, dtype=np.float32)
    sex[sex_raw == 1.0] = 1.0  # Male
    sex[sex_raw == 2.0] = 0.0  # Female

    height_in = _valid_range(_col_float(sub, "HEIGHTTC_A"), 59.0, 76.0)
    weight_lb = _valid_range(_col_float(sub, "WEIGHTLBTC_A"), 100.0, 299.0)
    height_cm = (height_in * 2.54).astype(np.float32)
    weight_kg = (weight_lb * 0.45359237).astype(np.float32)
    bmi = np.where(
        np.isfinite(height_in) & np.isfinite(weight_lb) & (height_in > 0),
        (weight_lb * 703.0) / (height_in * height_in),
        np.nan,
    ).astype(np.float32)

    diff_raw = _valid_int(_col_float(sub, "DIFF_A"), 1, 4)
    diff_bin = np.full(len(sub), np.nan, dtype=np.float32)
    diff_bin[np.isin(diff_raw, [1.0, 2.0])] = 0.0
    diff_bin[np.isin(diff_raw, [3.0, 4.0])] = 1.0

    notcov = _col_float(sub, "NOTCOV_A")
    any_hc = np.full(len(sub), np.nan, dtype=np.float32)
    any_hc[notcov == 2.0] = 1.0
    any_hc[notcov == 1.0] = 0.0

    # Clip POVRATTC_A at 10.0 so 2019-2020 (top-coded 10) and 2021-2024 (11) align
    pov = _valid_range(_col_float(sub, "POVRATTC_A"), 0.0, 11.0)
    pov = np.where(np.isfinite(pov), np.minimum(pov, 10.0), np.nan).astype(np.float32)

    hhx_vals = sub["HHX"].astype(str) if "HHX" in sub.columns else pd.Series([""] * len(sub))
    wt = _valid_range(_col_float(sub, "WTFA_A"), 0.0, 1e9)
    ges_flag = (ges[valid_mask] == 1.0).astype(np.int8)

    df_out = pd.DataFrame(
        {
            "survey_year": np.int16(year),
            "HHX": hhx_vals.to_numpy(),
            TARGET_COL: y,
            "is_gestational_only": ges_flag,
            "survey_weight": wt,
            "Age": age,
            "Age_BRFSS_1_13": map_age_to_brfss(age),
            "Sex": sex,
            "BMI": bmi,
            "Height_cm": height_cm,
            "Weight_kg": weight_kg,
            "HighBP": _binary_1_2(_col_float(sub, "HYPEV_A")),
            "HighChol": _binary_1_2(_col_float(sub, "CHLEV_A")),
            "GenHlth": _valid_int(_col_float(sub, "PHSTAT_A"), 1, 5),
            "HeartDiseaseorAttack": _composite_cardio(sub),
            "Stroke": _binary_1_2(_col_float(sub, "STREV_A")),
            "Smoker": _binary_1_2(_col_float(sub, "SMKEV_A")),
            "DiffWalk": diff_bin,
            "DiffWalk_level": diff_raw,
            "Education": _harmonize_education(sub, year),
            "IncomePIR": pov,
            "AnyHealthcare": any_hc,
            "NoDocbcCost": _binary_1_2(_col_float(sub, "MEDNG12M_A")),
            "Arthritis": _binary_1_2(_col_float(sub, "ARTHEV_A")),
            "Asthma": _binary_1_2(_col_float(sub, "ASEV_A")),
            "COPD": _binary_1_2(_col_float(sub, "COPDEV_A")),
            "Depression": _binary_1_2(_col_float(sub, "DEPEV_A")),
            "Anxiety": _binary_1_2(_col_float(sub, "ANXEV_A")),
            "Cancer": _binary_1_2(_col_float(sub, "CANEV_A")),
            "Marital": _valid_int(_col_float(sub, "MARITAL_A"), 1, 3),
            "RaceHisp": _valid_int(_col_float(sub, "HISPALLP_A"), 1, 7),
        }
    )

    stats = {
        "year": year,
        "rows_raw": n_raw,
        "rows_valid_target": len(df_out),
        "rows_dropped_invalid_target": n_dropped,
        "predib_a_eq_1_raw": int((pred == 1.0).sum()),
        "true_class_0": int((y == 0).sum()),
        "true_class_1": int((y == 1).sum()),
        "true_class_2": int((y == 2).sum()),
        "pct_class_1": round(100.0 * float((y == 1).mean()), 3),
    }
    return df_out, stats


def build_nhis_clean_dataset(
    raw_dir: Path = DATA_RAW_DIR / "nhis",
    out_path: Path = DATA_PROCESSED_DIR / "nhis" / "nhis_adults_clean.parquet",
    years: Sequence[int] = NHIS_DEFAULT_YEARS,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, harmonize, flag 2019–2020 HHX re-interviews, and write Zstd Parquet atomically."""
    frames: list[pd.DataFrame] = []
    year_stats: list[dict[str, Any]] = []
    for year in years:
        yy = year % 100
        csv_path = raw_dir / str(year) / f"adult{yy:02d}.csv"
        df_raw = pd.read_csv(csv_path, low_memory=False)
        df_y, st = harmonize_nhis_year(df_raw, year)
        frames.append(df_y)
        year_stats.append(st)

    df = pd.concat(frames, ignore_index=True)

    # Flag 2020 households that also appeared in 2019 (COVID longitudinal follow-back)
    hhx_2019 = set(df.loc[df["survey_year"] == 2019, "HHX"].astype(str))
    df["is_2020_reinterview_hhx"] = (
        (df["survey_year"] == 2020) & (df["HHX"].astype(str).isin(hhx_2019))
    ).astype(np.int8)
    n_reinterview = int(df["is_2020_reinterview_hhx"].sum())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        df.to_parquet(tmp, index=False, compression="zstd")
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)

    meta = {
        "years": list(years),
        "output_file": to_repo_relative(out_path),
        "rows_total_raw": int(sum(s["rows_raw"] for s in year_stats)),
        "rows_total_valid": len(df),
        "rows_2020_hhx_reinterview_overlap": n_reinterview,
        "year_stats": year_stats,
    }
    return df, meta


def _smd(a: np.ndarray, b: np.ndarray) -> float:
    a_v = a[np.isfinite(a)]
    b_v = b[np.isfinite(b)]
    if a_v.size < 2 or b_v.size < 2:
        return 0.0
    pooled = float(np.sqrt(0.5 * (np.var(a_v) + np.var(b_v))))
    return float((np.mean(a_v) - np.mean(b_v)) / pooled) if pooled > 0 else 0.0


def _compute_mahalanobis_dict(X: pd.DataFrame, y: np.ndarray) -> dict[str, float]:
    Z = StandardScaler().fit_transform(X.to_numpy(dtype=float))
    centroids = {c: Z[y == c].mean(axis=0) for c in CLASS_IDS}
    sw = np.zeros((Z.shape[1], Z.shape[1]), dtype=float)
    for c in CLASS_IDS:
        diff = Z[y == c] - centroids[c]
        sw += diff.T @ diff
    sw /= max(len(Z) - 3, 1)
    sw_inv = np.linalg.pinv(sw)

    def _dm(u: np.ndarray, v: np.ndarray) -> float:
        d = u - v
        return float(np.sqrt(max(float(d @ sw_inv @ d), 0.0)))

    mu_pos = Z[y > 0].mean(axis=0)
    return {
        "dm_0_1": round(_dm(centroids[0], centroids[1]), 4),
        "dm_1_2": round(_dm(centroids[1], centroids[2]), 4),
        "dm_0_2": round(_dm(centroids[0], centroids[2]), 4),
        "dm_0_atrisk": round(_dm(centroids[0], mu_pos), 4),
    }


def _eval_probs_nhis(
    name: str, y_true: np.ndarray, P: np.ndarray, fit_sec: float
) -> dict[str, Any]:
    P_c = np.clip(P, 1e-7, 1.0)
    P_c /= P_c.sum(axis=1, keepdims=True)
    auc_ovr = float(roc_auc_score(y_true, P_c, multi_class="ovr", average="macro"))
    pr1 = float(average_precision_score((y_true == 1).astype(int), P_c[:, 1]))
    pr2 = float(average_precision_score((y_true == 2).astype(int), P_c[:, 2]))
    ll = float(log_loss(y_true, P_c, labels=[0, 1, 2]))

    p_risk = P_c[:, 1] + P_c[:, 2]
    y_bin = (y_true > 0).astype(int)
    auc_bin = float(roc_auc_score(y_bin, p_risk))
    brier_bin = float(brier_score_loss(y_bin, p_risk))
    best_f1m = max(
        float(f1_score(y_bin, (p_risk >= t).astype(int), average="macro", zero_division=0))
        for t in np.linspace(0.15, 0.55, 41)
    )
    best_f1p = max(
        float(f1_score(y_bin, (p_risk >= t).astype(int), pos_label=1, zero_division=0))
        for t in np.linspace(0.15, 0.55, 41)
    )
    return {
        "model": name,
        "roc_auc_ovr": round(auc_ovr, 4),
        "pr_auc_class1": round(pr1, 4),
        "pr_auc_class2": round(pr2, 4),
        "log_loss": round(ll, 4),
        "bin_roc_auc": round(auc_bin, 4),
        "bin_macro_f1": round(best_f1m, 4),
        "bin_pos_f1": round(best_f1p, 4),
        "brier_bin": round(brier_bin, 4),
        "fit_time_sec": round(fit_sec, 2),
    }


def run_nhis_validation(
    df: pd.DataFrame,
    build_meta: dict[str, Any] | None = None,
    report_dir: Path = REPORTS_DIR / "v2" / "nhis",
    figures_dir: Path = V2_FIGURES_DIR,
    seed: int = RANDOM_STATE,
) -> dict[str, Any]:
    """Run yearly distribution, SMD separability, geometry, and 5-fold GroupCV probe on NHIS."""
    assert_no_nhis_leak(NHIS_FEATURE_COLS)
    report_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Yearly distribution (unweighted & survey-weighted)
    yr_rows: list[dict[str, Any]] = []
    for yr, sub in df.groupby("survey_year", sort=True):
        y_s = sub[TARGET_COL].to_numpy(dtype=int)
        w_s = sub["survey_weight"].fillna(0.0).to_numpy(dtype=np.float64)
        w_tot = float(w_s.sum()) if w_s.sum() > 0 else 1.0
        n = len(sub)
        n0, n1, n2 = int((y_s == 0).sum()), int((y_s == 1).sum()), int((y_s == 2).sum())
        yr_rows.append(
            {
                "survey_year": int(yr),
                "n_rows": n,
                "n_c0": n0,
                "n_c1": n1,
                "n_c2": n2,
                "pct_c0_unwt": round(100.0 * n0 / n, 2),
                "pct_c1_unwt": round(100.0 * n1 / n, 2),
                "pct_c2_unwt": round(100.0 * n2 / n, 2),
                "pct_c0_wt": round(100.0 * float(w_s[y_s == 0].sum()) / w_tot, 2),
                "pct_c1_wt": round(100.0 * float(w_s[y_s == 1].sum()) / w_tot, 2),
                "pct_c2_wt": round(100.0 * float(w_s[y_s == 2].sum()) / w_tot, 2),
                "n_2020_reinterview": int(sub["is_2020_reinterview_hhx"].sum()),
            }
        )
    yr_df = pd.DataFrame(yr_rows)
    yr_df.to_csv(report_dir / "nhis_yearly_distribution.csv", index=False)

    # 2. Feature missingness & SMD separability
    y_all = df[TARGET_COL].to_numpy(dtype=int)
    sep_rows: list[dict[str, Any]] = []
    for col in NHIS_FEATURE_COLS:
        vals = df[col].to_numpy(dtype=float)
        sep_rows.append(
            {
                "feature": col,
                "missing_pct": round(100.0 * float(np.isnan(vals).mean()), 2),
                "mean_c0": round(float(np.nanmean(vals[y_all == 0])), 4),
                "mean_c1": round(float(np.nanmean(vals[y_all == 1])), 4),
                "mean_c2": round(float(np.nanmean(vals[y_all == 2])), 4),
                "smd_1_vs_0": round(_smd(vals[y_all == 1], vals[y_all == 0]), 4),
                "smd_2_vs_1": round(_smd(vals[y_all == 2], vals[y_all == 1]), 4),
                "smd_2_vs_0": round(_smd(vals[y_all == 2], vals[y_all == 0]), 4),
            }
        )
    sep_df = (
        pd.DataFrame(sep_rows)
        .sort_values("smd_2_vs_0", key=lambda s: s.abs(), ascending=False)
        .reset_index(drop=True)
    )
    sep_df.to_csv(report_dir / "nhis_feature_separability.csv", index=False)

    # 3. Geometric separability (Mahalanobis, Proportional Odds, balanced 1:1:1 k-NN & Silhouette)
    X_imp = df[NHIS_FEATURE_COLS].apply(lambda s: s.fillna(s.median())).astype(float)
    dm_map = _compute_mahalanobis_dict(X_imp, y_all)
    sc = StandardScaler().fit(X_imp)
    Z = sc.transform(X_imp)

    lr_ge1 = LogisticRegression(max_iter=500).fit(Z, (y_all >= 1).astype(int))
    lr_ge2 = LogisticRegression(max_iter=500).fit(Z, (y_all >= 2).astype(int))
    b1, b2 = lr_ge1.coef_[0], lr_ge2.coef_[0]
    po_cos = float((b1 @ b2) / (np.linalg.norm(b1) * np.linalg.norm(b2)))

    rng = np.random.RandomState(seed)
    n_bal = min(5000, int((y_all == 1).sum()))
    idx_bal = np.concatenate(
        [rng.choice(np.where(y_all == c)[0], size=n_bal, replace=False) for c in CLASS_IDS]
    )
    Z_bal, y_bal = Z[idx_bal], y_all[idx_bal]
    nn = NearestNeighbors(n_neighbors=16, metric="euclidean", n_jobs=4).fit(Z_bal)
    nbr_y = y_bal[nn.kneighbors(Z_bal)[1][:, 1:]]
    knn_bal = {
        str(c): {
            f"nbr_c{k}_pct": round(float((nbr_y[y_bal == c] == k).mean() * 100.0), 2)
            for k in CLASS_IDS
        }
        for c in CLASS_IDS
    }
    sil = silhouette_samples(Z_bal, y_bal, metric="euclidean")
    sil_meta = {
        "overall_mean": round(float(sil.mean()), 4),
        "per_class": {
            str(c): {
                "mean": round(float(sil[y_bal == c].mean()), 4),
                "pct_negative": round(float((sil[y_bal == c] < 0).mean() * 100.0), 2),
            }
            for c in CLASS_IDS
        },
    }

    # 4. 5-fold StratifiedGroupKFold (grouped by HHX to prevent 2019-2020 re-interview leakage)
    groups = df["HHX"].astype(str).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_lr = np.zeros((len(df), 3), dtype=np.float64)
    oof_spl = np.zeros((len(df), 3), dtype=np.float64)
    oof_l4 = np.zeros((len(df), 3), dtype=np.float64)
    oof_l6 = np.zeros((len(df), 3), dtype=np.float64)
    t_lr = t_spl = t_l4 = t_l6 = 0.0

    X_raw = df[NHIS_FEATURE_COLS].astype(float)
    for fold_idx, (tr_i, va_i) in enumerate(sgkf.split(X_imp, y_all, groups)):
        sc_f = StandardScaler().fit(X_imp.iloc[tr_i])
        Z_tr, Z_va = sc_f.transform(X_imp.iloc[tr_i]), sc_f.transform(X_imp.iloc[va_i])

        t0 = time.perf_counter()
        m_lr = LogisticRegression(max_iter=400).fit(Z_tr, y_all[tr_i])
        oof_lr[va_i] = m_lr.predict_proba(Z_va)
        t_lr += time.perf_counter() - t0

        t0 = time.perf_counter()
        m_spl = make_pipeline(
            SplineTransformer(n_knots=4, degree=3),
            StandardScaler(),
            LogisticRegression(max_iter=400),
        ).fit(X_imp.iloc[tr_i], y_all[tr_i])
        oof_spl[va_i] = m_spl.predict_proba(X_imp.iloc[va_i])
        t_spl += time.perf_counter() - t0

        t0 = time.perf_counter()
        m_l4 = LGBMClassifier(
            max_depth=4,
            num_leaves=15,
            n_estimators=300,
            learning_rate=0.05,
            min_child_samples=100,
            random_state=seed + fold_idx,
            verbose=-1,
            n_jobs=4,
        ).fit(X_raw.iloc[tr_i], y_all[tr_i])
        oof_l4[va_i] = m_l4.predict_proba(X_raw.iloc[va_i])
        t_l4 += time.perf_counter() - t0

        t0 = time.perf_counter()
        m_l6 = LGBMClassifier(
            max_depth=6,
            num_leaves=31,
            n_estimators=300,
            learning_rate=0.05,
            min_child_samples=50,
            random_state=seed + fold_idx,
            verbose=-1,
            n_jobs=4,
        ).fit(X_raw.iloc[tr_i], y_all[tr_i])
        oof_l6[va_i] = m_l6.predict_proba(X_raw.iloc[va_i])
        t_l6 += time.perf_counter() - t0

    oof_blend = 0.55 * oof_l4 + 0.45 * oof_spl
    probe_df = pd.DataFrame(
        [
            _eval_probs_nhis("1. Linear (Multinomial LR)", y_all, oof_lr, t_lr),
            _eval_probs_nhis("2. Additive Spline LR", y_all, oof_spl, t_spl),
            _eval_probs_nhis("3. LGBM Shallow (depth=4)", y_all, oof_l4, t_l4),
            _eval_probs_nhis("4. LGBM Deep (depth=6)", y_all, oof_l6, t_l6),
            _eval_probs_nhis("5. Blend (LGBM4 + Spline)", y_all, oof_blend, 0.0),
        ]
    )
    probe_df.to_csv(report_dir / "nhis_model_probe.csv", index=False)

    # 5. Visualization (3 panels)
    fig_path = figures_dir / "nhis_overview_and_separability.png"
    _plot_nhis_overview(yr_df, knn_bal, probe_df, dm_map, po_cos, fig_path)

    n0_t, n1_t, n2_t = int((y_all == 0).sum()), int((y_all == 1).sum()), int((y_all == 2).sum())
    summary = {
        "build": build_meta or {},
        "pooled_counts": {"0": n0_t, "1": n1_t, "2": n2_t, "total": len(df)},
        "pooled_proportions_pct": {
            "0": round(100.0 * n0_t / len(df), 3),
            "1": round(100.0 * n1_t / len(df), 3),
            "2": round(100.0 * n2_t / len(df), 3),
        },
        "mahalanobis": dm_map,
        "bayes_auc_0_vs_atrisk": round(float(norm.cdf(dm_map["dm_0_atrisk"] / np.sqrt(2.0))), 4),
        "proportional_odds_cosine": round(po_cos, 4),
        "knn_k15_balanced_3c": knn_bal,
        "silhouette_balanced_3c": sil_meta,
        "model_probe_groupcv": probe_df.to_dict(orient="records"),
        "figure": to_repo_relative(fig_path),
    }
    summary_path = report_dir / "nhis_validation_summary.json"
    tmp = summary_path.with_name(summary_path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, summary_path)
    finally:
        tmp.unlink(missing_ok=True)
    return summary


def _plot_nhis_overview(
    yr_df: pd.DataFrame,
    knn_bal: dict[str, dict[str, float]],
    probe_df: pd.DataFrame,
    dm_map: dict[str, float],
    po_cos: float,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.4), constrained_layout=True)

    # Panel A: Yearly Class 1 & Class 2 prevalence (%)
    ax = axes[0]
    yrs = yr_df["survey_year"].to_numpy()
    ax.plot(
        yrs,
        yr_df["pct_c1_unwt"],
        marker="o",
        linewidth=2.2,
        color="#E69F00",
        label="Class 1 (Pre, unwt)",
    )
    ax.plot(
        yrs,
        yr_df["pct_c2_unwt"],
        marker="s",
        linewidth=2.2,
        color="#D55E00",
        label="Class 2 (Diab, unwt)",
    )
    ax.plot(
        yrs,
        yr_df["pct_c1_wt"],
        marker="o",
        linestyle="--",
        color="#E69F00",
        alpha=0.65,
        label="Class 1 (wt)",
    )
    ax.axhline(1.83, color="#0072B2", linestyle=":", linewidth=1.2, label="BRFSS Track A C1 (1.8%)")
    for x_v, y1_v, y2_v in zip(yrs, yr_df["pct_c1_unwt"], yr_df["pct_c2_unwt"]):
        if (y2_v - y1_v) < 1.2:
            ax.text(x_v, y1_v - 0.5, f"{y1_v:.1f}%", ha="center", va="top", fontsize=7.6)
        else:
            ax.text(x_v, y1_v + 0.35, f"{y1_v:.1f}%", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(yrs)
    ax.set_ylim(0, max(float(yr_df["pct_c2_unwt"].max()), float(yr_df["pct_c1_unwt"].max())) + 3.0)
    ax.set_ylabel("Prevalence (%)")
    ax.set_title(
        "A. NHIS 2019–2024 Yearly Prevalence\nTrue C1 = (DIBEV_A=2 & PREDIB_A=1)", fontweight="bold"
    )
    ax.legend(frameon=False, fontsize=7.6, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel B: Balanced 1:1:1 k-NN neighbor overlap
    ax = axes[1]
    cats = ["True C0", "True C1", "True C2"]
    p0 = [knn_bal["0"]["nbr_c0_pct"], knn_bal["1"]["nbr_c0_pct"], knn_bal["2"]["nbr_c0_pct"]]
    p1 = [knn_bal["0"]["nbr_c1_pct"], knn_bal["1"]["nbr_c1_pct"], knn_bal["2"]["nbr_c1_pct"]]
    p2 = [knn_bal["0"]["nbr_c2_pct"], knn_bal["1"]["nbr_c2_pct"], knn_bal["2"]["nbr_c2_pct"]]
    yp = np.arange(3)
    ax.barh(yp, p0, color="#0072B2", label="Nbr: C0")
    ax.barh(yp, p1, left=p0, color="#E69F00", label="Nbr: C1")
    ax.barh(yp, p2, left=np.array(p0) + np.array(p1), color="#D55E00", label="Nbr: C2")
    for idx in range(3):
        ax.text(
            p0[idx] / 2,
            idx,
            f"{p0[idx]:.0f}%",
            va="center",
            ha="center",
            color="white",
            fontweight="bold",
            fontsize=8.5,
        )
        ax.text(
            p0[idx] + p1[idx] / 2,
            idx,
            f"{p1[idx]:.0f}%",
            va="center",
            ha="center",
            color="black",
            fontweight="bold",
            fontsize=8.5,
        )
        ax.text(
            p0[idx] + p1[idx] + p2[idx] / 2,
            idx,
            f"{p2[idx]:.0f}%",
            va="center",
            ha="center",
            color="white",
            fontweight="bold",
            fontsize=8.5,
        )
    ax.set_yticks(yp)
    ax.set_yticklabels(cats)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of k=15 nearest neighbors (%)")
    ax.set_title(
        f"B. Balanced 1:1:1 k-NN Overlap\n$D_M(1,2)$={dm_map['dm_1_2']:.2f}, Prop-Odds cos={po_cos:.3f}",
        fontweight="bold",
    )
    ax.legend(frameon=False, fontsize=8.0, loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=3)

    # Panel C: 5-fold GroupCV model probe (Bin-AUC & PR1)
    ax = axes[2]
    names = [m.split(". ", 1)[1] for m in probe_df["model"]]
    y_pos = np.arange(len(names))
    bars = ax.barh(
        y_pos,
        probe_df["bin_roc_auc"],
        color=["#6C757D", "#009E73", "#0072B2", "#E69F00", "#D55E00"],
    )
    for bar, (_, r) in zip(bars, probe_df.iterrows()):
        w = bar.get_width()
        ax.text(
            w + 0.001,
            bar.get_y() + bar.get_height() / 2,
            f"AUC {w:.4f} | PR1 {r['pr_auc_class1']:.3f}",
            va="center",
            fontsize=7.6,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(0.75, 0.86)
    ax.set_xlabel("Binary At-Risk ROC-AUC (5-Fold HHX GroupCV)")
    ax.set_title(
        "C. NHIS Model-Family Probe\nPR1 rises with 9.2% prior, AUC unchanged", fontweight="bold"
    )
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle(
        "NHIS Sample Adult (2019–2024): External Validation with 5x Higher Class-1 Prevalence",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
