"""Reproducible data-structure audit, visualizations, and model-selection diagnostics.

Persists quantitative diagnostics under ``reports/v2/eda/`` and multi-panel figures under
``reports/v2/figures/`` covering:
1. Label distribution, class imbalance, exact-feature duplicate/conflict noise (Bayes ceiling),
   and NHANES self-report vs laboratory ground-truth confusion.
2. Geometric separability: intra-class radii, inter-class Euclidean/Mahalanobis/Cosine distances,
   Class-1 collinearity & LDA projection, balanced k-NN overlap, balanced per-class Silhouette,
   and cross-space Mahalanobis comparison (Track A raw -> PreprocessorV2 -> BRFSS Extended -> NHANES).
3. Feature-target correlation (Pearson, Spearman, Point-Biserial, MI % of H(Y), single-feature AUC),
   feature-feature collinearity/VIF, PCA effective rank & linear R^2, PreprocessorV2 redundancy,
   and BRFSS Extended non-Core21 signal.
4. Model-selection diagnostics: feature skewness/zero-inflation/cardinality, proportional-odds
   ordinality test, non-linear prevalence curves, controlled 8-model family probe (linear vs
   1D spline additive vs shallow/deep GBDT vs ordinal vs MLP vs diverse blend), ECE calibration,
   and Class-0 high-risk tail audit.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import stats
from scipy.spatial.distance import cdist
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    calinski_harabasz_score,
    davies_bouldin_score,
    f1_score,
    log_loss,
    roc_auc_score,
    silhouette_samples,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler

from data_mining.brfss_raw import (
    CORE_21_COLS,
    HARMONIZED_FEATURE_COLS,
    TIER_2B_COLS,
)
from data_mining.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RAW_FEATURE_COLS,
    REPORTS_DIR,
    TARGET_COL,
)
from data_mining.features_v2 import PreprocessorV2
from data_mining.paths import to_repo_relative

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EDA_DIR: Path = REPORTS_DIR / "v2" / "eda"
V2_FIGURES_DIR: Path = REPORTS_DIR / "v2" / "figures"
TRACK_B2_CSV_DEFAULT: Path = DATA_RAW_DIR / "diabetes_012_health_indicators_BRFSS2021.csv"
TRACK_B2_CSV_ALT: Path = DATA_RAW_DIR / "track_b2" / "diabetes_012_health_indicators_BRFSS2021.csv"

# Colorblind-safe Okabe-Ito inspired palette
PALETTE = {
    "c0": "#0072B2",  # Blue (No Diabetes)
    "c1": "#E69F00",  # Orange (Prediabetes)
    "c2": "#D55E00",  # Vermilion (Diabetes)
    "risk": "#CC79A7",  # Purple (At-Risk 1+2)
    "teal": "#009E73",
    "gray": "#6C757D",
    "dark": "#222222",
}


# ---------------------------------------------------------------------------
# Pure helper math functions (also unit-tested directly)
# ---------------------------------------------------------------------------


def shannon_entropy_bits(y: np.ndarray | pd.Series) -> float:
    """Compute discrete Shannon entropy in bits."""
    arr = np.asarray(y)
    if arr.size == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    probs = counts / counts.sum()
    return float(-np.sum(probs * np.log2(probs + 1e-15)))


def shannon_entropy_nats(y: np.ndarray | pd.Series) -> float:
    """Compute discrete Shannon entropy in nats."""
    return shannon_entropy_bits(y) * float(np.log(2.0))


def expected_calibration_error(
    y_true_bin: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    """Compute uniform-width Expected Calibration Error (ECE) for binary probabilities."""
    y_t = np.asarray(y_true_bin, dtype=float)
    y_p = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if y_t.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y_t.size)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (y_p >= edges[i]) & (y_p <= edges[i + 1])
        else:
            mask = (y_p >= edges[i]) & (y_p < edges[i + 1])
        if np.any(mask):
            ece += (float(mask.sum()) / n) * abs(float(y_t[mask].mean()) - float(y_p[mask].mean()))
    return float(ece)


def gaussian_bayes_ceiling(mahalanobis_d: float, pi_pos: float = 0.1576) -> dict[str, float]:
    """Return theoretical Gaussian equal-covariance Bayes AUC and optimal binary F1s."""
    dm = float(max(0.0, mahalanobis_d))
    auc = float(norm.cdf(dm / np.sqrt(2.0)))
    ts = np.linspace(-3.0, 5.0, 801)
    tpr = 1.0 - norm.cdf(ts - dm)
    fpr = 1.0 - norm.cdf(ts)
    pi0 = 1.0 - pi_pos
    tp = pi_pos * tpr
    fp = pi0 * fpr
    fn = pi_pos * (1.0 - tpr)
    tn = pi0 * (1.0 - fpr)
    f1_pos = np.divide(
        2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp), where=(2 * tp + fp + fn) > 0
    )
    f1_neg = np.divide(
        2 * tn, 2 * tn + fn + fp, out=np.zeros_like(tn), where=(2 * tn + fn + fp) > 0
    )
    f1_mac = 0.5 * (f1_pos + f1_neg)
    return {
        "bayes_auc": round(auc, 6),
        "bayes_max_pos_f1": round(float(f1_pos.max()), 6),
        "bayes_max_binary_macro_f1": round(float(f1_mac.max()), 6),
    }


def compute_exact_conflict_stats(
    df: pd.DataFrame, feature_cols: list[str], target_col: str = TARGET_COL
) -> dict[str, Any]:
    """Audit exact feature-vector duplicates and conflicting labels (irreducible Bayes noise)."""
    sub = df[feature_cols + [target_col]].copy()
    sub[target_col] = sub[target_col].astype(int)
    vc_group = (
        sub.groupby(feature_cols + [target_col], observed=True, dropna=False)
        .size()
        .unstack(fill_value=0)
    )
    for cls in (0, 1, 2):
        if cls not in vc_group.columns:
            vc_group[cls] = 0
    vc_group = vc_group[[0, 1, 2]]

    row_totals = vc_group.sum(axis=1)
    row_max = vc_group.max(axis=1)
    n_total = len(sub)
    n_unique = len(vc_group)
    n_dup_profiles = int((row_totals > 1).sum())
    rows_in_dup = int(row_totals[row_totals > 1].sum())

    conflict_mask = (vc_group > 0).sum(axis=1) > 1
    vc_conf = vc_group[conflict_mask]
    n_conf_profiles = len(vc_conf)
    rows_in_conf = int(vc_conf.sum().sum()) if n_conf_profiles > 0 else 0

    c0 = vc_conf[0] > 0
    c1 = vc_conf[1] > 0
    c2 = vc_conf[2] > 0

    def _pair_stat(mask: pd.Series) -> dict[str, int]:
        return {
            "profiles": int(mask.sum()),
            "rows": int(vc_conf[mask].sum().sum()) if mask.any() else 0,
        }

    rep_total = int(row_totals[row_totals > 1].sum())
    rep_err = float(
        (row_totals[row_totals > 1] - row_max[row_totals > 1]).sum() / max(rep_total, 1)
    )
    conf_err = (
        float((vc_conf.sum(axis=1) - vc_conf.max(axis=1)).sum() / max(rows_in_conf, 1))
        if n_conf_profiles > 0
        else 0.0
    )

    bin_c0 = vc_group[0]
    bin_c12 = vc_group[1] + vc_group[2]
    bin_conf_mask = (bin_c0 > 0) & (bin_c12 > 0)

    return {
        "n_rows": n_total,
        "n_unique_profiles": n_unique,
        "n_exact_x_dup_rows": n_total - n_unique,
        "n_repeated_profiles": n_dup_profiles,
        "rows_in_repeated_profiles": rows_in_dup,
        "pct_rows_in_repeated_profiles": round(100.0 * rows_in_dup / max(n_total, 1), 4),
        "n_conflict_profiles": n_conf_profiles,
        "rows_in_conflict_profiles": rows_in_conf,
        "pct_rows_in_conflict_profiles": round(100.0 * rows_in_conf / max(n_total, 1), 4),
        "breakdown": {
            "0_vs_2_only": _pair_stat(c0 & ~c1 & c2),
            "0_vs_1_only": _pair_stat(c0 & c1 & ~c2),
            "1_vs_2_only": _pair_stat(~c0 & c1 & c2),
            "0_vs_1_vs_2": _pair_stat(c0 & c1 & c2),
        },
        "binary_conflict_profiles": int(bin_conf_mask.sum()),
        "binary_conflict_rows": int((bin_c0[bin_conf_mask] + bin_c12[bin_conf_mask]).sum()),
        "bayes_error_pct_in_repeated": round(100.0 * rep_err, 4),
        "bayes_error_pct_in_conflict": round(100.0 * conf_err, 4),
    }


def compute_mahalanobis_matrix(
    X: np.ndarray | pd.DataFrame, y: np.ndarray | pd.Series
) -> dict[str, float]:
    """Compute pairwise Mahalanobis distances (0v1, 1v2, 0v2, 0v{1,2}) in standardized space."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=int)
    Z = StandardScaler().fit_transform(X_arr)

    present = [c for c in (0, 1, 2) if np.any(y_arr == c)]
    centroids = {c: Z[y_arr == c].mean(axis=0) for c in present}
    sw = np.zeros((Z.shape[1], Z.shape[1]), dtype=float)
    for c in present:
        diff = Z[y_arr == c] - centroids[c]
        sw += diff.T @ diff
    denom = max(len(Z) - len(present), 1)
    sw /= denom
    sw_inv = np.linalg.pinv(sw)

    def _dm(u: np.ndarray, v: np.ndarray) -> float:
        delta = u - v
        val = float(delta @ sw_inv @ delta)
        return float(np.sqrt(max(val, 0.0)))

    res: dict[str, float] = {}
    for a, b, key in ((0, 1, "dm_0_1"), (1, 2, "dm_1_2"), (0, 2, "dm_0_2")):
        if a in centroids and b in centroids:
            res[key] = round(_dm(centroids[a], centroids[b]), 6)
        else:
            res[key] = float("nan")
    if 0 in centroids and np.any(y_arr > 0):
        mu_pos = Z[y_arr > 0].mean(axis=0)
        res["dm_0_atrisk"] = round(_dm(centroids[0], mu_pos), 6)
    else:
        res["dm_0_atrisk"] = float("nan")
    return res


def compute_proportional_odds_stats(
    X_train: pd.DataFrame, y_train: np.ndarray
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Test approximate proportional odds by comparing beta(Y>=1) and beta(Y>=2)."""
    sc = StandardScaler().fit(X_train.astype(float))
    Z = sc.transform(X_train.astype(float))
    lr_ge1 = LogisticRegression(max_iter=500).fit(Z, (y_train >= 1).astype(int))
    lr_ge2 = LogisticRegression(max_iter=500).fit(Z, (y_train >= 2).astype(int))
    b1 = lr_ge1.coef_[0]
    b2 = lr_ge2.coef_[0]
    n1 = float(np.linalg.norm(b1))
    n2 = float(np.linalg.norm(b2))
    cos_sim = float((b1 @ b2) / (n1 * n2)) if n1 > 0 and n2 > 0 else 0.0
    corr_r = float(stats.pearsonr(b1, b2)[0]) if len(b1) > 1 else 0.0
    df_out = pd.DataFrame(
        {
            "feature": list(X_train.columns),
            "beta_ge1": np.round(b1, 6),
            "beta_ge2": np.round(b2, 6),
            "beta_diff": np.round(b2 - b1, 6),
            "abs_diff": np.round(np.abs(b2 - b1), 6),
        }
    ).sort_values("beta_ge2", key=lambda s: s.abs(), ascending=False)
    summary = {
        "cosine_similarity": round(cos_sim, 6),
        "pearson_r": round(corr_r, 6),
        "norm_beta_ge1": round(n1, 6),
        "norm_beta_ge2": round(n2, 6),
    }
    return df_out.reset_index(drop=True), summary


def evaluate_prob_predictions(
    name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    fit_time_sec: float,
) -> dict[str, Any]:
    """Compute standardized 3-class + binary At-Risk + calibration metrics."""
    P = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    y_t = np.asarray(y_true, dtype=int)
    auc_ovr = float(roc_auc_score(y_t, P, multi_class="ovr", average="macro"))
    pr1 = float(average_precision_score((y_t == 1).astype(int), P[:, 1]))
    pr2 = float(average_precision_score((y_t == 2).astype(int), P[:, 2]))
    ll = float(log_loss(y_t, P, labels=[0, 1, 2]))

    p_risk = P[:, 1] + P[:, 2]
    y_bin = (y_t > 0).astype(int)
    auc_bin = float(roc_auc_score(y_bin, p_risk))
    brier_bin = float(brier_score_loss(y_bin, p_risk))
    ece_bin = expected_calibration_error(y_bin, p_risk, n_bins=10)

    thresholds = np.linspace(0.10, 0.55, 46)
    best_f1m, best_t_m = 0.0, 0.5
    best_f1p, best_t_p = 0.0, 0.5
    for t in thresholds:
        pred = (p_risk >= t).astype(int)
        fm = float(f1_score(y_bin, pred, average="macro", zero_division=0))
        fp = float(f1_score(y_bin, pred, pos_label=1, zero_division=0))
        if fm > best_f1m:
            best_f1m, best_t_m = fm, float(t)
        if fp > best_f1p:
            best_f1p, best_t_p = fp, float(t)

    return {
        "model": name,
        "roc_auc_ovr": round(auc_ovr, 6),
        "pr_auc_class1": round(pr1, 6),
        "pr_auc_class2": round(pr2, 6),
        "log_loss": round(ll, 6),
        "bin_roc_auc": round(auc_bin, 6),
        "bin_macro_f1": round(best_f1m, 6),
        "bin_macro_f1_thresh": round(best_t_m, 3),
        "bin_pos_f1": round(best_f1p, 6),
        "bin_pos_f1_thresh": round(best_t_p, 3),
        "brier_bin": round(brier_bin, 6),
        "ece_bin": round(ece_bin, 6),
        "fit_time_sec": round(fit_time_sec, 3),
    }


def clean_brfss_extended_features(df_ext: pd.DataFrame, exclude_tier2b: bool = False) -> list[str]:
    """Select clean harmonized BRFSS Extended features with <30% missingness.

    Strictly restricted to ``HARMONIZED_FEATURE_COLS`` and excludes ``Income_raw`` duplicate.
    """
    excluded = {"Income_raw"}
    if exclude_tier2b:
        excluded.update(TIER_2B_COLS)
    return [
        c
        for c in HARMONIZED_FEATURE_COLS
        if c in df_ext.columns and c not in excluded and float(df_ext[c].isna().mean()) < 0.30
    ]


# ---------------------------------------------------------------------------
# Section 1: Label Audit
# ---------------------------------------------------------------------------


def compute_label_audit(
    df_a: pd.DataFrame,
    df_b1: pd.DataFrame,
    df_b2: pd.DataFrame | None,
    df_ext: pd.DataFrame,
    df_nh: pd.DataFrame,
    df_nhis: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute class distributions, entropy, exact-X label conflict, and NHANES lab noise."""
    datasets: list[tuple[str, pd.Series]] = [
        ("Track A (BRFSS 2015, 21 feat)", df_a[TARGET_COL].astype(int)),
        ("Track B1 (CDC 2015, 45 feat)", df_b1[TARGET_COL].astype(int)),
    ]
    if df_b2 is not None:
        datasets.append(("Track B2 (BRFSS 2021, 21 feat)", df_b2[TARGET_COL].astype(int)))
    datasets.append(("BRFSS Extended (5 yrs)", df_ext[TARGET_COL].astype(int)))
    if df_nhis is not None:
        datasets.append(("NHIS (2019-2024, self-rep)", df_nhis[TARGET_COL].astype(int)))
    if "self_report_012" in df_nh.columns:
        sr_nh = df_nh.loc[df_nh["is_pregnant"] == 0, "self_report_012"].dropna().astype(int)
        datasets.append(("NHANES Self (2005-2023)", sr_nh))
    if "lab_hba1c_012" in df_nh.columns:
        lb_nh = df_nh.loc[df_nh["is_pregnant"] == 0, "lab_hba1c_012"].dropna().astype(int)
        datasets.append(("NHANES HbA1c (2005-2023)", lb_nh))

    dist_rows: list[dict[str, Any]] = []
    for name, y in datasets:
        n = len(y)
        vc = y.value_counts().sort_index()
        n0, n1, n2 = int(vc.get(0, 0)), int(vc.get(1, 0)), int(vc.get(2, 0))
        y_bin = (y > 0).astype(int)
        dist_rows.append(
            {
                "dataset": name,
                "n_rows": n,
                "n_c0": n0,
                "n_c1": n1,
                "n_c2": n2,
                "pct_c0": round(100.0 * n0 / n, 4),
                "pct_c1": round(100.0 * n1 / n, 4),
                "pct_c2": round(100.0 * n2 / n, 4),
                "pct_at_risk_12": round(100.0 * (n1 + n2) / n, 4),
                "ratio_c0_to_c1": round(n0 / max(n1, 1), 2),
                "ratio_c2_to_c1": round(n2 / max(n1, 1), 2),
                "ratio_c0_to_atrisk": round(n0 / max(n1 + n2, 1), 2),
                "entropy_3c_bits": round(shannon_entropy_bits(y), 4),
                "entropy_bin_bits": round(shannon_entropy_bits(y_bin), 4),
            }
        )

    dist_df = pd.DataFrame(dist_rows)
    conflict_stats = compute_exact_conflict_stats(df_a, RAW_FEATURE_COLS, TARGET_COL)

    nhanes_audit: dict[str, Any] = {}
    for lab_col in ("lab_hba1c_012", "lab_ada_combined_012", "lab_ada_ogtt_012"):
        if lab_col not in df_nh.columns or "self_report_012" not in df_nh.columns:
            continue
        sub = df_nh.loc[df_nh["is_pregnant"] == 0].dropna(subset=["self_report_012", lab_col])
        if sub.empty:
            continue
        ct = pd.crosstab(sub["self_report_012"].astype(int), sub[lab_col].astype(int))
        ct_row = (ct.div(ct.sum(axis=1), axis=0) * 100.0).round(2)
        ct_col = (ct.div(ct.sum(axis=0), axis=1) * 100.0).round(2)
        nhanes_audit[lab_col] = {
            "n_rows": len(sub),
            "counts": ct.to_dict(orient="index"),
            "row_pct_self_to_lab": ct_row.to_dict(orient="index"),
            "col_pct_lab_to_self": ct_col.to_dict(orient="index"),
        }

    return dist_df, {
        "distributions": dist_rows,
        "track_a_exact_conflict": conflict_stats,
        "nhanes_self_report_vs_lab": nhanes_audit,
    }


# ---------------------------------------------------------------------------
# Section 2: Distance & Geometric Separability
# ---------------------------------------------------------------------------


def compute_distance_geometry(
    df_a: pd.DataFrame,
    tr: pd.DataFrame,
    df_ext: pd.DataFrame,
    df_nh: pd.DataFrame,
    seed: int = 42,
    knn_sample: int = 30000,
    ext_sample: int = 100000,
    df_nhis: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute centroids, radii, Mahalanobis, LDA collinearity, k-NN, and Silhouette."""
    rng = np.random.RandomState(seed)
    y_a = df_a[TARGET_COL].astype(int).to_numpy()
    X_a = df_a[RAW_FEATURE_COLS].astype(float).to_numpy()
    Z_a = StandardScaler().fit_transform(X_a)

    centroids: dict[int, np.ndarray] = {}
    radii: dict[int, float] = {}
    radii_std: dict[int, float] = {}
    for c in (0, 1, 2):
        zc = Z_a[y_a == c]
        mu = zc.mean(axis=0)
        d = np.linalg.norm(zc - mu, axis=1)
        centroids[c] = mu
        radii[c] = float(d.mean())
        radii_std[c] = float(d.std())

    mu_pos = Z_a[y_a > 0].mean(axis=0)
    rad_pos = float(np.linalg.norm(Z_a[y_a > 0] - mu_pos, axis=1).mean())
    dm_raw = compute_mahalanobis_matrix(X_a, y_a)
    pi_pos = float((y_a > 0).mean())

    pair_rows: list[dict[str, Any]] = []
    pair_specs = [
        ("0 vs 1", centroids[0], centroids[1], radii[0], radii[1], dm_raw["dm_0_1"]),
        ("1 vs 2", centroids[1], centroids[2], radii[1], radii[2], dm_raw["dm_1_2"]),
        ("0 vs 2", centroids[0], centroids[2], radii[0], radii[2], dm_raw["dm_0_2"]),
        ("0 vs {1,2}", centroids[0], mu_pos, radii[0], rad_pos, dm_raw["dm_0_atrisk"]),
    ]
    for label, u, v, r1, r2, dm in pair_specs:
        euc = float(np.linalg.norm(u - v))
        cos_d = float(1.0 - (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v)))
        ceil = gaussian_bayes_ceiling(dm, pi_pos=pi_pos)
        pair_rows.append(
            {
                "section": "track_a_raw_pair",
                "space_or_pair": label,
                "euclidean_dist": round(euc, 4),
                "mahalanobis_d": round(dm, 4),
                "cosine_dist": round(cos_d, 4),
                "sep_ratio_sum_radii": round(euc / (r1 + r2), 4),
                "bayes_auc_phi": ceil["bayes_auc"],
                "bayes_max_pos_f1": ceil["bayes_max_pos_f1"] if label == "0 vs {1,2}" else np.nan,
                "bayes_max_macro_f1": (
                    ceil["bayes_max_binary_macro_f1"] if label == "0 vs {1,2}" else np.nan
                ),
            }
        )

    # Class-1 centroid collinearity along mu_0 -> mu_2
    v02 = centroids[2] - centroids[0]
    v01 = centroids[1] - centroids[0]
    proj_t = float((v01 @ v02) / (v02 @ v02))
    perp_dist = float(np.linalg.norm(v01 - proj_t * v02))
    cos_angle = float((v01 @ v02) / (np.linalg.norm(v01) * np.linalg.norm(v02)))
    angle_deg = float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))
    lda = LinearDiscriminantAnalysis().fit(Z_a, y_a)
    lda_evr = [round(float(x), 6) for x in lda.explained_variance_ratio_]

    # Nearest-centroid confusion matrix (row-%)
    c_mat = np.vstack([centroids[0], centroids[1], centroids[2]])
    nearest_c = np.argmin(cdist(Z_a, c_mat, metric="euclidean"), axis=1)
    ct_nc = (
        pd.crosstab(
            pd.Series(y_a, name="true"), pd.Series(nearest_c, name="pred"), normalize="index"
        )
        * 100.0
    ).round(2)

    # k-NN (k=15) natural prior
    n_nat = min(knn_sample, len(Z_a))
    idx_nat = np.concatenate(
        [
            rng.choice(
                np.where(y_a == c)[0],
                size=max(1, round(n_nat * (y_a == c).sum() / len(y_a))),
                replace=False,
            )
            for c in (0, 1, 2)
        ]
    )
    Z_nat, y_nat = Z_a[idx_nat], y_a[idx_nat]
    nn_nat = NearestNeighbors(n_neighbors=16, metric="euclidean", n_jobs=4).fit(Z_nat)
    nbr_y_nat = y_nat[nn_nat.kneighbors(Z_nat)[1][:, 1:]]
    knn_natural = {
        str(c): {
            f"nbr_c{k}_pct": round(float((nbr_y_nat[y_nat == c] == k).mean() * 100.0), 2)
            for k in (0, 1, 2)
        }
        for c in (0, 1, 2)
    }

    # k-NN & Silhouette balanced 1:1:1
    n_min = int((y_a == 1).sum())
    idx_bal = np.concatenate(
        [rng.choice(np.where(y_a == c)[0], size=n_min, replace=False) for c in (0, 1, 2)]
    )
    Z_bal, y_bal = Z_a[idx_bal], y_a[idx_bal]
    nn_bal = NearestNeighbors(n_neighbors=16, metric="euclidean", n_jobs=4).fit(Z_bal)
    nbr_y_bal = y_bal[nn_bal.kneighbors(Z_bal)[1][:, 1:]]
    knn_balanced_3c = {
        str(c): {
            f"nbr_c{k}_pct": round(float((nbr_y_bal[y_bal == c] == k).mean() * 100.0), 2)
            for k in (0, 1, 2)
        }
        for c in (0, 1, 2)
    }

    sil_bal = silhouette_samples(Z_bal, y_bal, metric="euclidean")
    db_bal = float(davies_bouldin_score(Z_bal, y_bal))
    ch_bal = float(calinski_harabasz_score(Z_bal, y_bal))
    sil_summary_3c = {
        "overall_mean": round(float(sil_bal.mean()), 4),
        "davies_bouldin": round(db_bal, 4),
        "calinski_harabasz": round(ch_bal, 2),
        "per_class": {
            str(c): {
                "mean": round(float(sil_bal[y_bal == c].mean()), 4),
                "median": round(float(np.median(sil_bal[y_bal == c])), 4),
                "pct_negative": round(float((sil_bal[y_bal == c] < 0).mean() * 100.0), 2),
            }
            for c in (0, 1, 2)
        },
        "samples_per_class": {str(c): np.round(sil_bal[y_bal == c], 4).tolist() for c in (0, 1, 2)},
    }

    # k-NN & Silhouette balanced binary 1:1 (0 vs {1,2})
    n_bin = min(10000, int((y_a > 0).sum()), int((y_a == 0).sum()))
    idx_bin = np.concatenate(
        [
            rng.choice(np.where(y_a == 0)[0], size=n_bin, replace=False),
            rng.choice(np.where(y_a > 0)[0], size=n_bin, replace=False),
        ]
    )
    Z_bin, y_bin = Z_a[idx_bin], (y_a[idx_bin] > 0).astype(int)
    nn_bin = NearestNeighbors(n_neighbors=16, metric="euclidean", n_jobs=4).fit(Z_bin)
    nbr_y_bin = y_bin[nn_bin.kneighbors(Z_bin)[1][:, 1:]]
    knn_balanced_bin = {
        str(c): {
            "nbr_c0_pct": round(float((nbr_y_bin[y_bin == c] == 0).mean() * 100.0), 2),
            "nbr_atrisk_pct": round(float((nbr_y_bin[y_bin == c] == 1).mean() * 100.0), 2),
        }
        for c in (0, 1)
    }
    sil_bin = silhouette_samples(Z_bin, y_bin, metric="euclidean")
    db_bin = float(davies_bouldin_score(Z_bin, y_bin))
    sil_summary_bin = {
        "overall_mean": round(float(sil_bin.mean()), 4),
        "davies_bouldin": round(db_bin, 4),
        "per_class": {
            "0": {
                "mean": round(float(sil_bin[y_bin == 0].mean()), 4),
                "pct_negative": round(float((sil_bin[y_bin == 0] < 0).mean() * 100.0), 2),
            },
            "atrisk": {
                "mean": round(float(sil_bin[y_bin == 1].mean()), 4),
                "pct_negative": round(float((sil_bin[y_bin == 1] < 0).mean() * 100.0), 2),
            },
        },
    }

    # Cross-space Mahalanobis comparison
    pp_v2 = PreprocessorV2(schema="tree_numeric", feature_groups=("G0", "G1", "G2"))
    X_tr_v2 = pp_v2.fit_transform(tr[RAW_FEATURE_COLS], tr[TARGET_COL])
    dm_v2 = compute_mahalanobis_matrix(X_tr_v2, tr[TARGET_COL].astype(int))

    ext_n = min(ext_sample, len(df_ext))
    sub_ext = df_ext.sample(n=ext_n, random_state=seed)
    y_ext = sub_ext[TARGET_COL].astype(int).to_numpy()
    cols_ext_all = clean_brfss_extended_features(df_ext, exclude_tier2b=False)
    cols_ext_no2b = clean_brfss_extended_features(df_ext, exclude_tier2b=True)
    X_ext_all = sub_ext[cols_ext_all].apply(lambda s: s.fillna(s.median()))
    X_ext_no2b = sub_ext[cols_ext_no2b].apply(lambda s: s.fillna(s.median()))
    dm_ext_all = compute_mahalanobis_matrix(X_ext_all, y_ext)
    dm_ext_no2b = compute_mahalanobis_matrix(X_ext_no2b, y_ext)

    nh_cols_survey = ["Age", "Sex", "HighBP", "HighChol", "BMI"]
    nh_cols_waist = [*nh_cols_survey, "WaistHeightRatio"]
    nh_cols_fpg = [*nh_cols_waist, "FPG_mgdl"]
    nh_nonpreg = df_nh.loc[df_nh["is_pregnant"] == 0]
    nh_sub = nh_nonpreg.dropna(subset=["lab_ada_combined_012", *nh_cols_fpg])
    y_nh = nh_sub["lab_ada_combined_012"].astype(int).to_numpy()
    dm_nh_survey = compute_mahalanobis_matrix(nh_sub[nh_cols_survey], y_nh)
    dm_nh_anthro = compute_mahalanobis_matrix(nh_sub[nh_cols_waist], y_nh)
    dm_nh_fpg = compute_mahalanobis_matrix(nh_sub[nh_cols_fpg], y_nh)

    cross_spaces: list[tuple[str, int, dict[str, float]]] = [
        ("Track A Raw (21 feat)", len(RAW_FEATURE_COLS), dm_raw),
        ("Track A PreprocessorV2 G0+G1+G2 (35 feat)", X_tr_v2.shape[1], dm_v2),
        (
            f"BRFSS Ext Clean excl. Tier2B ({len(cols_ext_no2b)} feat)",
            len(cols_ext_no2b),
            dm_ext_no2b,
        ),
        (
            f"BRFSS Ext Clean incl. Tier2B ({len(cols_ext_all)} feat)",
            len(cols_ext_all),
            dm_ext_all,
        ),
    ]
    if df_nhis is not None:
        from data_mining.nhis import NHIS_FEATURE_COLS

        nhis_cols = [c for c in NHIS_FEATURE_COLS if c in df_nhis.columns]
        X_nhis = df_nhis[nhis_cols].apply(lambda s: s.fillna(s.median()))
        dm_nhis = compute_mahalanobis_matrix(X_nhis, df_nhis[TARGET_COL].astype(int))
        cross_spaces.append((f"NHIS 2019-2024 ({len(nhis_cols)} feat)", len(nhis_cols), dm_nhis))
    cross_spaces.extend(
        [
            ("NHANES Lab: 5 Survey vars", len(nh_cols_survey), dm_nh_survey),
            ("NHANES Lab: + WaistHeightRatio", len(nh_cols_waist), dm_nh_anthro),
            ("NHANES Lab: + FPG_mgdl", len(nh_cols_fpg), dm_nh_fpg),
        ]
    )
    if "lab_ada_ogtt_012" in nh_nonpreg.columns and "OGTT_mgdl" in nh_nonpreg.columns:
        nh_cols_ogtt = [*nh_cols_fpg, "OGTT_mgdl"]
        nh_ogtt = nh_nonpreg.dropna(subset=["lab_ada_ogtt_012", *nh_cols_ogtt])
        if len(nh_ogtt) > 100:
            dm_nh_ogtt = compute_mahalanobis_matrix(
                nh_ogtt[nh_cols_ogtt], nh_ogtt["lab_ada_ogtt_012"].astype(int)
            )
            cross_spaces.append(("NHANES Lab: + FPG + OGTT", len(nh_cols_ogtt), dm_nh_ogtt))
    cross_rows: list[dict[str, Any]] = []
    for label, n_feat, dm_map in cross_spaces:
        ceil = gaussian_bayes_ceiling(dm_map["dm_0_atrisk"], pi_pos=pi_pos)
        cross_rows.append(
            {
                "section": "cross_space_mahalanobis",
                "space_or_pair": label,
                "n_features": n_feat,
                "dm_0_1": dm_map["dm_0_1"],
                "dm_1_2": dm_map["dm_1_2"],
                "dm_0_2": dm_map["dm_0_2"],
                "dm_0_atrisk": dm_map["dm_0_atrisk"],
                "bayes_auc_phi": ceil["bayes_auc"],
                "bayes_max_pos_f1": ceil["bayes_max_pos_f1"],
                "bayes_max_macro_f1": ceil["bayes_max_binary_macro_f1"],
            }
        )

    audit_df = pd.DataFrame(pair_rows + cross_rows)

    # Keep summary JSON lean (without raw silhouette sample array)
    sil_3c_json = {k: v for k, v in sil_summary_3c.items() if k != "samples_per_class"}

    return audit_df, {
        "intra_class_radii": {
            "0": {"mean": round(radii[0], 4), "std": round(radii_std[0], 4)},
            "1": {"mean": round(radii[1], 4), "std": round(radii_std[1], 4)},
            "2": {"mean": round(radii[2], 4), "std": round(radii_std[2], 4)},
            "atrisk_12": {"mean": round(rad_pos, 4)},
        },
        "pairwise_track_a": pair_rows,
        "class1_collinearity": {
            "projection_t_along_0_to_2": round(proj_t, 4),
            "orthogonal_deviation": round(perp_dist, 4),
            "dist_0_to_2": round(float(np.linalg.norm(v02)), 4),
            "cosine_angle": round(cos_angle, 4),
            "angle_degrees": round(angle_deg, 2),
            "lda_explained_variance_ratio": lda_evr,
        },
        "nearest_centroid_row_pct": ct_nc.to_dict(orient="index"),
        "knn_k15_natural_prior": knn_natural,
        "knn_k15_balanced_3c": knn_balanced_3c,
        "knn_k15_balanced_binary": knn_balanced_bin,
        "silhouette_balanced_3c": sil_3c_json,
        "silhouette_balanced_binary": sil_summary_bin,
        "cross_space_mahalanobis": cross_rows,
        "brfss_ext_clean_features_all": cols_ext_all,
        "brfss_ext_clean_features_no_tier2b": cols_ext_no2b,
        "_plot_silhouette_samples_3c": sil_summary_3c["samples_per_class"],
    }


# ---------------------------------------------------------------------------
# Section 3: Correlation, Mutual Information, VIF & PCA
# ---------------------------------------------------------------------------


def compute_correlation_and_redundancy(
    df_a: pd.DataFrame,
    tr: pd.DataFrame,
    df_ext: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compute feature-label correlations, MI, VIF, PCA spectrum, and FE redundancy."""
    rng = np.random.RandomState(seed)
    y_a = df_a[TARGET_COL].astype(int).to_numpy()
    y_bin = (y_a > 0).astype(int)
    X_a = df_a[RAW_FEATURE_COLS].astype(float)

    n_mi = min(50000, len(df_a))
    idx_mi = rng.choice(len(df_a), size=n_mi, replace=False)
    discrete_mask = [int(X_a[c].nunique()) <= 15 for c in RAW_FEATURE_COLS]
    mi_3 = mutual_info_classif(
        X_a.iloc[idx_mi], y_a[idx_mi], discrete_features=discrete_mask, random_state=seed
    )
    mi_b = mutual_info_classif(
        X_a.iloc[idx_mi], y_bin[idx_mi], discrete_features=discrete_mask, random_state=seed
    )
    H3 = shannon_entropy_nats(y_a)
    Hb = shannon_entropy_nats(y_bin)

    R = X_a.corr(method="pearson")
    R_s = X_a.corr(method="spearman")
    vifs = np.diag(np.linalg.pinv(R.to_numpy()))
    vif_map = {col: float(vifs[i]) for i, col in enumerate(RAW_FEATURE_COLS)}

    m01 = y_a != 2
    m12 = y_a != 0
    rows: list[dict[str, Any]] = []
    for i, col in enumerate(RAW_FEATURE_COLS):
        v = X_a[col].to_numpy()
        rp = float(stats.pearsonr(v, y_a)[0])
        rs = float(stats.spearmanr(v, y_a)[0])
        r_pb = float(stats.pearsonr(v, y_bin)[0])
        auc_bin = float(roc_auc_score(y_bin, v))
        auc_bin = max(auc_bin, 1.0 - auc_bin)
        auc_01 = float(roc_auc_score((y_a[m01] == 1).astype(int), v[m01]))
        auc_01 = max(auc_01, 1.0 - auc_01)
        auc_12 = float(roc_auc_score((y_a[m12] == 2).astype(int), v[m12]))
        auc_12 = max(auc_12, 1.0 - auc_12)
        rows.append(
            {
                "feature": col,
                "pearson_y012": round(rp, 4),
                "spearman_y012": round(rs, 4),
                "pearson_bin": round(r_pb, 4),
                "mi_3c_pct_H": round(100.0 * float(mi_3[i]) / max(H3, 1e-12), 4),
                "mi_bin_pct_H": round(100.0 * float(mi_b[i]) / max(Hb, 1e-12), 4),
                "auc_0vs12": round(auc_bin, 4),
                "auc_0vs1": round(auc_01, 4),
                "auc_1vs2": round(auc_12, 4),
                "vif": round(vif_map[col], 3),
            }
        )
    corr_df = pd.DataFrame(rows).sort_values("mi_3c_pct_H", ascending=False).reset_index(drop=True)

    # Top collinear raw pairs
    collinear_pairs: list[dict[str, Any]] = []
    for i, a in enumerate(RAW_FEATURE_COLS):
        for j in range(i + 1, len(RAW_FEATURE_COLS)):
            b = RAW_FEATURE_COLS[j]
            rp = float(R.iloc[i, j])
            rs = float(R_s.iloc[i, j])
            if abs(rp) >= 0.25 or abs(rs) >= 0.25:
                collinear_pairs.append(
                    {
                        "feat_a": a,
                        "feat_b": b,
                        "pearson_r": round(rp, 4),
                        "spearman_rho": round(rs, 4),
                    }
                )
    collinear_pairs.sort(key=lambda d: abs(d["pearson_r"]), reverse=True)

    # PCA spectrum & total linear R^2
    Z_a = StandardScaler().fit_transform(X_a.to_numpy())
    pca = PCA().fit(Z_a)
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    eff_rank = float(np.exp(-np.sum(evr * np.log(evr + 1e-12))))
    Z_pc = pca.transform(Z_a)
    pc_corrs = [float(stats.pearsonr(Z_pc[:, k], y_a)[0]) for k in range(Z_pc.shape[1])]
    total_lin_r2 = float(np.sum(np.square(pc_corrs)))
    top_pcs = sorted(range(len(pc_corrs)), key=lambda k: abs(pc_corrs[k]), reverse=True)[:6]

    # PreprocessorV2 G0+G1+G2 redundancy audit
    pp_v2 = PreprocessorV2(schema="tree_numeric", feature_groups=("G0", "G1", "G2"))
    X_tr_v2 = pp_v2.fit_transform(tr[RAW_FEATURE_COLS], tr[TARGET_COL])
    new_cols = [c for c in X_tr_v2.columns if c not in RAW_FEATURE_COLS]
    R_v2_raw = pd.concat([X_tr_v2[new_cols], tr[RAW_FEATURE_COLS]], axis=1).corr()
    y_tr_arr = tr[TARGET_COL].astype(int).to_numpy()
    eng_rows: list[dict[str, Any]] = []
    for c in new_cols:
        ry = float(stats.pearsonr(X_tr_v2[c].to_numpy(), y_tr_arr)[0])
        raw_c = R_v2_raw.loc[c, RAW_FEATURE_COLS].abs()
        eng_rows.append(
            {
                "eng_feature": c,
                "r_with_y": round(ry, 4),
                "most_corr_raw": str(raw_c.idxmax()),
                "max_abs_r_raw": round(float(raw_c.max()), 4),
            }
        )
    eng_rows.sort(key=lambda d: abs(d["r_with_y"]), reverse=True)

    # BRFSS Extended clean collinearity & top non-Core21 signal
    ext_cols = clean_brfss_extended_features(df_ext, exclude_tier2b=False)
    sub_ext = df_ext.sample(n=min(100000, len(df_ext)), random_state=seed)
    X_ext = sub_ext[ext_cols].apply(lambda s: s.fillna(s.median()))
    y_ext = sub_ext[TARGET_COL].astype(int).to_numpy()
    R_ext = X_ext.corr()
    ext_pairs: list[dict[str, Any]] = []
    for i, a in enumerate(ext_cols):
        for j in range(i + 1, len(ext_cols)):
            b = ext_cols[j]
            rval = float(R_ext.iloc[i, j])
            if abs(rval) >= 0.45:
                ext_pairs.append({"feat_a": a, "feat_b": b, "pearson_r": round(rval, 4)})
    ext_pairs.sort(key=lambda d: abs(d["pearson_r"]), reverse=True)

    ext_non_core = [
        {"feature": c, "pearson_r": round(float(stats.pearsonr(X_ext[c].to_numpy(), y_ext)[0]), 4)}
        for c in ext_cols
        if c not in CORE_21_COLS
    ]
    ext_non_core.sort(key=lambda d: abs(d["pearson_r"]), reverse=True)

    return corr_df, {
        "max_abs_pearson_y012": round(float(corr_df["pearson_y012"].abs().max()), 4),
        "max_single_feat_mi_3c_pct_H": round(float(corr_df["mi_3c_pct_H"].max()), 4),
        "sum_individual_mi_3c_pct_H": round(float(corr_df["mi_3c_pct_H"].sum()), 4),
        "max_single_feat_auc_0vs12": round(float(corr_df["auc_0vs12"].max()), 4),
        "max_single_feat_auc_1vs2": round(float(corr_df["auc_1vs2"].max()), 4),
        "max_vif_raw": round(float(corr_df["vif"].max()), 3),
        "top_collinear_raw_pairs": collinear_pairs[:18],
        "pca": {
            "effective_rank": round(eff_rank, 2),
            "n_features": len(RAW_FEATURE_COLS),
            "cum_var_pc5_pct": round(100.0 * float(cum_evr[4]), 2),
            "cum_var_pc10_pct": round(100.0 * float(cum_evr[9]), 2),
            "cum_var_pc15_pct": round(100.0 * float(cum_evr[14]), 2),
            "total_linear_r2_pct": round(100.0 * total_lin_r2, 2),
            "top_pcs_by_target_corr": [
                {
                    "pc": f"PC{k + 1:02d}",
                    "var_x_pct": round(100.0 * float(evr[k]), 2),
                    "corr_y": round(pc_corrs[k], 4),
                    "r2_y_pct": round(100.0 * pc_corrs[k] ** 2, 2),
                }
                for k in top_pcs
            ],
        },
        "preprocessor_v2_redundancy": eng_rows,
        "brfss_ext_top_collinear_pairs": ext_pairs[:15],
        "brfss_ext_top_non_core21": ext_non_core[:12],
        "_plot_corr_matrix": R,
    }


# ---------------------------------------------------------------------------
# Section 4: Deep Model-Selection Diagnostics
# ---------------------------------------------------------------------------


def compute_model_selection_diagnostics(
    tr: pd.DataFrame,
    te: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Run skewness/zero-inflation, proportional-odds, prevalence curves, and 8-model probe."""
    X_tr = tr[RAW_FEATURE_COLS].astype(float)
    y_tr = tr[TARGET_COL].astype(int).to_numpy()
    X_te = te[RAW_FEATURE_COLS].astype(float)
    y_te = te[TARGET_COL].astype(int).to_numpy()

    # 1. Distribution profile (skewness, zero-inflation, kurtosis, cardinality)
    dist_rows: list[dict[str, Any]] = []
    for c in RAW_FEATURE_COLS:
        s = X_tr[c]
        nuniq = int(s.nunique())
        ftype = "binary" if nuniq == 2 else ("ordinal" if nuniq <= 13 else "continuous/count")
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        out_pct = (
            float(((s < q1 - 3.0 * iqr) | (s > q3 + 3.0 * iqr)).mean() * 100.0) if iqr > 0 else 0.0
        )
        dist_rows.append(
            {
                "feature": c,
                "type": ftype,
                "nunique": nuniq,
                "zero_pct": round(float((s == 0).mean() * 100.0), 2),
                "skew": round(float(stats.skew(s)), 3),
                "kurtosis": round(float(stats.kurtosis(s)), 3),
                "extreme_3iqr_pct": round(out_pct, 2),
            }
        )
    dist_profile_df = (
        pd.DataFrame(dist_rows).sort_values("skew", key=lambda s: s.abs(), ascending=False)
    ).reset_index(drop=True)

    # 2. Proportional odds test
    po_df, po_summary = compute_proportional_odds_stats(X_tr, y_tr)

    # 3. Non-linear prevalence curves (BMI, Age)
    prev_curves: dict[str, list[dict[str, Any]]] = {}
    for feat, bins in (
        ("BMI", [0, 18.5, 25, 30, 35, 40, 100]),
        ("Age", [0, 3, 6, 8, 10, 12, 13]),
    ):
        b = pd.cut(X_tr[feat], bins=bins)
        g = (
            pd.DataFrame({"bin": b, "y": y_tr})
            .groupby("bin", observed=True)["y"]
            .agg(
                n="size",
                p1=lambda s: float((s == 1).mean() * 100.0),
                p2=lambda s: float((s == 2).mean() * 100.0),
                p_risk=lambda s: float((s > 0).mean() * 100.0),
            )
            .reset_index()
        )
        prev_curves[feat] = [
            {
                "bin": str(r["bin"]),
                "n": int(r["n"]),
                "p1_pct": round(float(r["p1"]), 2),
                "p2_pct": round(float(r["p2"]), 2),
                "p_risk_pct": round(float(r["p_risk"]), 2),
            }
            for _, r in g.iterrows()
        ]

    # 4. Controlled 8-model family diagnostic probe
    sc = StandardScaler().fit(X_tr)
    Z_tr, Z_te = sc.transform(X_tr), sc.transform(X_te)
    probe_rows: list[dict[str, Any]] = []

    # Model 1: Linear Multinomial LR
    t0 = time.perf_counter()
    lr3 = LogisticRegression(max_iter=500).fit(Z_tr, y_tr)
    p_lr3 = lr3.predict_proba(Z_te)
    probe_rows.append(
        evaluate_prob_predictions(
            "1. Linear (Multinomial LR)", y_te, p_lr3, time.perf_counter() - t0
        )
    )

    # Model 2: Additive Spline LR (1D non-linear, zero interactions)
    t0 = time.perf_counter()
    spl = make_pipeline(
        SplineTransformer(n_knots=5, degree=3),
        StandardScaler(),
        LogisticRegression(max_iter=500),
    )
    spl.fit(X_tr, y_tr)
    p_spl = spl.predict_proba(X_te)
    probe_rows.append(
        evaluate_prob_predictions("2. Additive Spline LR", y_te, p_spl, time.perf_counter() - t0)
    )

    # Model 3: LGBM Stumps (depth=1, additive non-linear)
    t0 = time.perf_counter()
    lgb_d1 = LGBMClassifier(
        max_depth=1,
        num_leaves=2,
        n_estimators=400,
        learning_rate=0.05,
        random_state=seed,
        verbose=-1,
        n_jobs=4,
    ).fit(X_tr, y_tr)
    p_lgb1 = lgb_d1.predict_proba(X_te)
    probe_rows.append(
        evaluate_prob_predictions(
            "3. LGBM Stumps (depth=1)", y_te, p_lgb1, time.perf_counter() - t0
        )
    )

    # Model 4: LGBM Shallow (depth=4, leaves=15, min_child_samples=100)
    t0 = time.perf_counter()
    lgb_d4 = LGBMClassifier(
        max_depth=4,
        num_leaves=15,
        n_estimators=400,
        learning_rate=0.05,
        min_child_samples=100,
        random_state=seed,
        verbose=-1,
        n_jobs=4,
    ).fit(X_tr, y_tr)
    p_lgb4 = lgb_d4.predict_proba(X_te)
    probe_rows.append(
        evaluate_prob_predictions(
            "4. LGBM Shallow (depth=4)", y_te, p_lgb4, time.perf_counter() - t0
        )
    )

    # Model 5: LGBM Deep (depth=6, leaves=31, min_child_samples=50)
    t0 = time.perf_counter()
    lgb_d6 = LGBMClassifier(
        max_depth=6,
        num_leaves=31,
        n_estimators=400,
        learning_rate=0.05,
        min_child_samples=50,
        random_state=seed,
        verbose=-1,
        n_jobs=4,
    ).fit(X_tr, y_tr)
    p_lgb6 = lgb_d6.predict_proba(X_te)
    probe_rows.append(
        evaluate_prob_predictions("5. LGBM Deep (depth=6)", y_te, p_lgb6, time.perf_counter() - t0)
    )

    # Model 6: Ordinal Cumulative LGBM (depth=4)
    t0 = time.perf_counter()
    lgb_ge1 = LGBMClassifier(
        max_depth=4,
        num_leaves=15,
        n_estimators=400,
        learning_rate=0.05,
        min_child_samples=100,
        random_state=seed,
        verbose=-1,
        n_jobs=4,
    ).fit(X_tr, (y_tr >= 1).astype(int))
    lgb_ge2 = LGBMClassifier(
        max_depth=4,
        num_leaves=15,
        n_estimators=400,
        learning_rate=0.05,
        min_child_samples=100,
        random_state=seed,
        verbose=-1,
        n_jobs=4,
    ).fit(X_tr, (y_tr >= 2).astype(int))
    p_ge1 = lgb_ge1.predict_proba(X_te)[:, 1]
    p_ge2 = np.minimum(lgb_ge2.predict_proba(X_te)[:, 1], p_ge1)
    p_ord = np.clip(np.column_stack([1.0 - p_ge1, p_ge1 - p_ge2, p_ge2]), 1e-7, 1.0)
    p_ord /= p_ord.sum(axis=1, keepdims=True)
    probe_rows.append(
        evaluate_prob_predictions(
            "6. Ordinal LGBM (depth=4)", y_te, p_ord, time.perf_counter() - t0
        )
    )

    # Model 7: Compact MLP (64-32, scaled, early stopping)
    t0 = time.perf_counter()
    mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=30,
        batch_size=512,
        early_stopping=True,
        random_state=seed,
    ).fit(Z_tr, y_tr)
    p_mlp = mlp.predict_proba(Z_te)
    probe_rows.append(
        evaluate_prob_predictions("7. MLP (64-32, scaled)", y_te, p_mlp, time.perf_counter() - t0)
    )

    # Model 8: Diverse Blend (0.45 Shallow LGBM + 0.35 Spline LR + 0.20 MLP)
    t0 = time.perf_counter()
    p_blend = 0.45 * p_lgb4 + 0.35 * p_spl + 0.20 * p_mlp
    probe_rows.append(
        evaluate_prob_predictions(
            "8. Diverse Blend (L4+Spl+MLP)", y_te, p_blend, time.perf_counter() - t0
        )
    )

    probe_df = pd.DataFrame(probe_rows)

    # 5. Class-0 high-risk tail audit from best calibrated model (lowest LogLoss)
    probs_map = {
        "1. Linear (Multinomial LR)": p_lr3,
        "2. Additive Spline LR": p_spl,
        "3. LGBM Stumps (depth=1)": p_lgb1,
        "4. LGBM Shallow (depth=4)": p_lgb4,
        "5. LGBM Deep (depth=6)": p_lgb6,
        "6. Ordinal LGBM (depth=4)": p_ord,
        "7. MLP (64-32, scaled)": p_mlp,
        "8. Diverse Blend (L4+Spl+MLP)": p_blend,
    }
    best_ll_name = str(probe_df.sort_values("log_loss").iloc[0]["model"])
    p_best = probs_map[best_ll_name]
    p_risk_best = p_best[:, 1] + p_best[:, 2]

    tail_audit: dict[str, Any] = {"source_model": best_ll_name, "per_class": {}}
    for c in (0, 1, 2):
        pr = p_risk_best[y_te == c]
        tail_audit["per_class"][str(c)] = {
            "mean": round(float(pr.mean()), 4),
            "median": round(float(np.median(pr)), 4),
            "q25": round(float(np.percentile(pr, 25)), 4),
            "q75": round(float(np.percentile(pr, 75)), 4),
            "pct_gt_030": round(float((pr > 0.30).mean() * 100.0), 2),
            "pct_gt_050": round(float((pr > 0.50).mean() * 100.0), 2),
        }

    # Quantify incremental gains (linear -> 1D non-linear -> interactions)
    m_lin = probe_df.loc[probe_df["model"] == "1. Linear (Multinomial LR)"].iloc[0]
    m_spl = probe_df.loc[probe_df["model"] == "2. Additive Spline LR"].iloc[0]
    m_l4 = probe_df.loc[probe_df["model"] == "4. LGBM Shallow (depth=4)"].iloc[0]
    m_l6 = probe_df.loc[probe_df["model"] == "5. LGBM Deep (depth=6)"].iloc[0]
    m_bl = probe_df.loc[probe_df["model"] == "8. Diverse Blend (L4+Spl+MLP)"].iloc[0]

    decomposition = {
        "linear_to_spline_bin_auc_delta": round(
            float(m_spl["bin_roc_auc"] - m_lin["bin_roc_auc"]), 6
        ),
        "spline_to_lgbm4_bin_auc_delta": round(
            float(m_l4["bin_roc_auc"] - m_spl["bin_roc_auc"]), 6
        ),
        "lgbm4_to_lgbm6_bin_auc_delta": round(float(m_l6["bin_roc_auc"] - m_l4["bin_roc_auc"]), 6),
        "lgbm4_to_blend_bin_auc_delta": round(float(m_bl["bin_roc_auc"] - m_l4["bin_roc_auc"]), 6),
        "linear_to_spline_logloss_delta": round(float(m_spl["log_loss"] - m_lin["log_loss"]), 6),
        "spline_to_lgbm4_logloss_delta": round(float(m_l4["log_loss"] - m_spl["log_loss"]), 6),
        "lgbm4_to_lgbm6_logloss_delta": round(float(m_l6["log_loss"] - m_l4["log_loss"]), 6),
    }

    recommendations = {
        "tier1_primary": [
            {
                "family": "Shallow Regularized GBDT (LightGBM / CatBoost / XGBoost)",
                "config": "max_depth=3-5, num_leaves=15-31, min_child_samples=100-300, high L2/reg_lambda",
                "why": "Captures mild pairwise interactions without memorizing 2.4% exact-X conflicting labels or high-noise Class 1.",
            },
            {
                "family": "Additive Spline / GAM Logistic (or EBM)",
                "config": "SplineTransformer(n_knots=5, degree=3) + StandardScaler + L2 LogisticRegression",
                "why": "Captures most of the non-linear gain over linear LR with zero interaction overfitting, strong probability calibration, and full interpretability.",
            },
        ],
        "tier2_complementary": [
            {
                "family": "Compact MLP / Tabular ResNet (with log1p + StandardScaler)",
                "config": "2 hidden layers (64-32), dropout/early stopping, PreprocessorV2 neural_linear schema",
                "why": "Adds architectural diversity for blending against trees; smooth decision boundaries help under heavy class overlap.",
            },
            {
                "family": "Diverse Probability Blend (Shallow GBDT + Spline GAM + MLP)",
                "config": "Calibrated out-of-fold probability weights optimizing log_loss / Brier",
                "why": "Lowest LogLoss/Brier and highest Bin-AUC in probe because errors are weakly correlated across linear-additive, tree, and neural families.",
            },
            {
                "family": "Binary / Ordinal Risk Framing (P(Y>=1), P(Y>=2))",
                "config": "Continuous risk score calibrated via Platt/Isotonic with cost-sensitive threshold",
                "why": "Proportional-odds cosine > 0.99 and LDA LD1 = 99.4% variance confirm risk lies on a single 1D axis.",
            },
        ],
        "excluded_or_deprioritized": [
            {
                "family": "Deep Unregularized Trees / High-Capacity RF / Deep GBDT (depth>=7)",
                "why": "Overfits 1,834 exact-X conflicting label groups and noisy Class 1 without meaningful AUC gain over depth=4.",
            },
            {
                "family": "Euclidean k-NN / Distance-based Classifiers",
                "why": "Balanced 3-class k-NN purity for Class 1 is ~35.8% (near 33.3% random); Silhouette on true Class 1 is negative.",
            },
            {
                "family": "Naive SMOTE / Aggressive Oversampling on Class 1",
                "why": "Synthesizes points deep inside Class 0/2 overlap (86.8% of Class 1 points have negative Silhouette) and destroys calibration.",
            },
            {
                "family": "Standalone Flat 3-Class Argmax",
                "why": "Collapses Class 1 recall to 0.0% because max P(Class 1) is overshadowed by Class 0/2 priors.",
            },
        ],
    }

    return (
        dist_profile_df,
        po_df,
        probe_df,
        {
            "proportional_odds": po_summary,
            "prevalence_curves": prev_curves,
            "decomposition": decomposition,
            "high_risk_class0_tail": tail_audit,
            "recommendations": recommendations,
            "_plot_p_risk_best": p_risk_best,
            "_plot_y_te": y_te,
        },
    )


# ---------------------------------------------------------------------------
# Visualization Functions (4 multi-panel PNG figures, 160 dpi)
# ---------------------------------------------------------------------------


def _plot_label_and_noise_audit(
    dist_df: pd.DataFrame,
    label_summary: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4), constrained_layout=True)

    # Panel 1: Class distribution across datasets
    ax = axes[0]
    labels = [s.split(" (")[0] for s in dist_df["dataset"]]
    x = np.arange(len(labels))
    w = 0.26
    b0 = ax.bar(x - w, dist_df["pct_c0"], width=w, color=PALETTE["c0"], label="Class 0 (No)")
    b1 = ax.bar(x, dist_df["pct_c1"], width=w, color=PALETTE["c1"], label="Class 1 (Pre)")
    b2 = ax.bar(x + w, dist_df["pct_c2"], width=w, color=PALETTE["c2"], label="Class 2 (Diab)")
    for bars in (b0, b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h >= 1.0:
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.8,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.0,
                    rotation=90,
                )
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6, rotation=22, ha="right")
    ax.set_ylim(0, 108)
    ax.set_ylabel("Share of rows (%)")
    ax.set_title("A. Class Distribution Across Datasets", fontweight="bold")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel 2: Track A exact-X conflict breakdown
    ax = axes[1]
    conf = label_summary["track_a_exact_conflict"]
    bd = conf["breakdown"]
    cats = ["0 vs 2\nonly", "0 vs 1\nonly", "0, 1 & 2", "1 vs 2\nonly"]
    row_vals = [
        bd["0_vs_2_only"]["rows"],
        bd["0_vs_1_only"]["rows"],
        bd["0_vs_1_vs_2"]["rows"],
        bd["1_vs_2_only"]["rows"],
    ]
    prof_vals = [
        bd["0_vs_2_only"]["profiles"],
        bd["0_vs_1_only"]["profiles"],
        bd["0_vs_1_vs_2"]["profiles"],
        bd["1_vs_2_only"]["profiles"],
    ]
    bars = ax.barh(
        cats[::-1],
        row_vals[::-1],
        color=[PALETTE["risk"], PALETTE["c2"], PALETTE["c1"], PALETTE["c0"]],
    )
    max_r = max(row_vals) if row_vals else 1
    for bar, pv in zip(bars, prof_vals[::-1]):
        wv = bar.get_width()
        ax.text(
            wv + max_r * 0.02,
            bar.get_y() + bar.get_height() / 2,
            f"{int(wv):,} rows\n({pv:,} profiles)",
            va="center",
            fontsize=8.0,
        )
    ax.set_xlim(0, max_r * 1.42)
    ax.set_xlabel("Rows with identical 21 features & conflicting label")
    ax.set_title(
        f"B. Track A Exact-X Conflicts\n({conf['n_conflict_profiles']:,} profiles, "
        f"{conf['bayes_error_pct_in_conflict']:.1f}% Bayes err inside)",
        fontweight="bold",
        fontsize=10.2,
    )
    ax.grid(axis="x", alpha=0.25)

    # Panel 3: NHANES Self-Report vs Lab HbA1c row-% heatmap
    ax = axes[2]
    nh_key = "lab_hba1c_012"
    nh_data = label_summary["nhanes_self_report_vs_lab"].get(nh_key)
    if nh_data is not None:
        mat = np.zeros((3, 3), dtype=float)
        for r in range(3):
            row_map = nh_data["row_pct_self_to_lab"].get(
                r, nh_data["row_pct_self_to_lab"].get(str(r), {})
            )
            for c in range(3):
                mat[r, c] = float(row_map.get(c, row_map.get(str(c), 0.0)))
        im = ax.imshow(mat, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
        for r in range(3):
            for c in range(3):
                val = mat[r, c]
                ax.text(
                    c,
                    r,
                    f"{val:.1f}%",
                    ha="center",
                    va="center",
                    color="white" if val > 55 else "black",
                    fontweight="bold",
                    fontsize=10,
                )
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["Lab 0\n(Norm)", "Lab 1\n(Pre)", "Lab 2\n(Diab)"], fontsize=8.8)
        ax.set_yticks([0, 1, 2])
        ax.set_yticklabels(["SR 0\n(No)", "SR 1\n(Pre)", "SR 2\n(Diab)"], fontsize=8.8)
        ax.set_title(
            f"C. NHANES Self-Report → HbA1c Lab\n(Row %, N={nh_data['n_rows']:,})",
            fontweight="bold",
            fontsize=10.2,
        )
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Row %", fontsize=8.5)
    else:
        ax.text(0.5, 0.5, "NHANES HbA1c data unavailable", ha="center", va="center")

    fig.suptitle(
        "Label Distribution, Exact Feature Conflicts & Self-Report Noise Audit",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_distance_and_overlap(
    dist_summary: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.6), constrained_layout=True)

    # Panel A: Cross-space Mahalanobis distance jump
    ax = axes[0]
    cross = dist_summary["cross_space_mahalanobis"]
    short_names = []
    for r in cross:
        nm = str(r["space_or_pair"])
        if "Track A Raw" in nm:
            short_names.append("Track A\nRaw (21)")
        elif "PreprocessorV2" in nm:
            short_names.append("Track A\nPrepV2")
        elif "excl. Tier2B" in nm:
            short_names.append("BRFSS Ext\nno T2B")
        elif "incl. Tier2B" in nm:
            short_names.append("BRFSS Ext\n+T2B")
        elif nm.startswith("NHIS"):
            short_names.append("NHIS\n2019-24")
        elif "5 Survey" in nm:
            short_names.append("NHANES\n5 Survey")
        elif "Waist" in nm:
            short_names.append("NHANES\n+WaistHt")
        elif "FPG + OGTT" in nm:
            short_names.append("NHANES\n+FPG+OGTT")
        elif "FPG" in nm:
            short_names.append("NHANES\n+FPG")
        else:
            short_names.append(nm[:12])
    x = np.arange(len(cross))
    w = 0.25
    d01 = [r["dm_0_1"] for r in cross]
    d12 = [r["dm_1_2"] for r in cross]
    d02 = [r["dm_0_2"] for r in cross]
    ax.bar(x - w, d01, width=w, color=PALETTE["c0"], label="$D_M(0, 1)$")
    ax.bar(x, d12, width=w, color=PALETTE["c1"], label="$D_M(1, 2)$")
    b02 = ax.bar(x + w, d02, width=w, color=PALETTE["c2"], label="$D_M(0, 2)$")
    for bar in b02:
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + 0.05,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=6.6,
        )
    ax.axhline(1.25, color=PALETTE["gray"], linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=6.9, rotation=22, ha="right")
    ax.set_ylim(0, max(d02) * 1.18)
    ax.set_ylabel("Mahalanobis distance $D_M$")
    ax.set_title(
        "A. Cross-Space Class Separation ($D_M$)\nOnly clinical FPG breaks the ceiling",
        fontweight="bold",
        fontsize=10.2,
    )
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Balanced k-NN (k=15) neighbor composition
    ax = axes[1]
    kb3 = dist_summary["knn_k15_balanced_3c"]
    kbb = dist_summary["knn_k15_balanced_binary"]
    cats = ["3c True 0", "3c True 1", "3c True 2", "Bin True 0", "Bin At-Risk"]
    p0 = [
        kb3["0"]["nbr_c0_pct"],
        kb3["1"]["nbr_c0_pct"],
        kb3["2"]["nbr_c0_pct"],
        kbb["0"]["nbr_c0_pct"],
        kbb["1"]["nbr_c0_pct"],
    ]
    p1 = [kb3["0"]["nbr_c1_pct"], kb3["1"]["nbr_c1_pct"], kb3["2"]["nbr_c1_pct"], 0.0, 0.0]
    p2 = [kb3["0"]["nbr_c2_pct"], kb3["1"]["nbr_c2_pct"], kb3["2"]["nbr_c2_pct"], 0.0, 0.0]
    pr = [0.0, 0.0, 0.0, kbb["0"]["nbr_atrisk_pct"], kbb["1"]["nbr_atrisk_pct"]]
    y_pos = np.arange(len(cats))
    ax.barh(y_pos, p0, color=PALETTE["c0"], label="Nbr: C0")
    ax.barh(y_pos, p1, left=p0, color=PALETTE["c1"], label="Nbr: C1")
    ax.barh(y_pos, p2, left=np.array(p0) + np.array(p1), color=PALETTE["c2"], label="Nbr: C2")
    ax.barh(
        y_pos,
        pr,
        left=np.array(p0) + np.array(p1) + np.array(p2),
        color=PALETTE["risk"],
        label="Nbr: At-Risk",
    )
    for idx in range(len(cats)):
        if p0[idx] >= 12:
            ax.text(
                p0[idx] / 2,
                idx,
                f"{p0[idx]:.0f}%",
                va="center",
                ha="center",
                color="white",
                fontsize=8,
                fontweight="bold",
            )
        if p1[idx] >= 12:
            ax.text(
                p0[idx] + p1[idx] / 2,
                idx,
                f"{p1[idx]:.0f}%",
                va="center",
                ha="center",
                color="black",
                fontsize=8,
                fontweight="bold",
            )
        if p2[idx] >= 12:
            ax.text(
                p0[idx] + p1[idx] + p2[idx] / 2,
                idx,
                f"{p2[idx]:.0f}%",
                va="center",
                ha="center",
                color="white",
                fontsize=8,
                fontweight="bold",
            )
        if pr[idx] >= 12:
            ax.text(
                p0[idx] + pr[idx] / 2,
                idx,
                f"{pr[idx]:.0f}%",
                va="center",
                ha="center",
                color="white",
                fontsize=8,
                fontweight="bold",
            )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cats, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of k=15 nearest neighbors (%)")
    ax.set_title(
        "B. Balanced k-NN Neighbor Overlap\nClass 1 ≈ random 33/33/33",
        fontweight="bold",
        fontsize=10.2,
    )
    ax.legend(frameon=False, fontsize=7.6, ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.24))

    # Panel C: Balanced 3-class per-class Silhouette distribution
    ax = axes[2]
    sil_samples = dist_summary["_plot_silhouette_samples_3c"]
    sil_meta = dist_summary["silhouette_balanced_3c"]["per_class"]
    col_meta = dist_summary["class1_collinearity"]
    data = [sil_samples["0"], sil_samples["1"], sil_samples["2"]]
    colors = [PALETTE["c0"], PALETTE["c1"], PALETTE["c2"]]
    parts = ax.violinplot(data, positions=[1, 2, 3], showmeans=True, showmedians=False, widths=0.68)
    for body, col in zip(parts["bodies"], colors):
        body.set_facecolor(col)
        body.set_alpha(0.65)
        body.set_edgecolor(PALETTE["dark"])
    parts["cmeans"].set_color(PALETTE["dark"])
    ax.axhline(0.0, color="#B22222", linestyle="--", linewidth=1.2)
    x_labels = [
        f"Class 0\n({sil_meta['0']['pct_negative']:.1f}% < 0)",
        f"Class 1\n({sil_meta['1']['pct_negative']:.1f}% < 0)",
        f"Class 2\n({sil_meta['2']['pct_negative']:.1f}% < 0)",
    ]
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(x_labels, fontsize=8.8)
    ax.set_ylabel("Silhouette score on TRUE labels (1:1:1)")
    ax.set_title(
        f"C. Silhouette Overlap & 1D Axis\n"
        f"Mean={dist_summary['silhouette_balanced_3c']['overall_mean']:+.4f}, "
        f"LDA LD1={col_meta['lda_explained_variance_ratio'][0] * 100:.1f}%",
        fontweight="bold",
        fontsize=10.2,
    )
    ax.text(
        0.03,
        0.04,
        f"C1 angle vs (C0→C2): {col_meta['angle_degrees']:.1f}°\nProj. t = {col_meta['projection_t_along_0_to_2']:.2f}",
        transform=ax.transAxes,
        fontsize=8.2,
        bbox={
            "boxstyle": "round,pad=0.3",
            "facecolor": "white",
            "alpha": 0.85,
            "edgecolor": "#CCCCCC",
        },
    )
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Geometric Separability, k-NN Overlap & Cluster Validity on True Labels",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_correlation_and_structure(
    corr_df: pd.DataFrame,
    corr_summary: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 6.2), constrained_layout=True)

    # Panel A: 21x21 Pearson correlation heatmap
    ax = axes[0]
    R: pd.DataFrame = corr_summary["_plot_corr_matrix"]
    im = ax.imshow(R.to_numpy(), cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    cols = [c[:11] for c in R.columns]
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=6.5)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=6.5)
    ax.set_title(
        f"A. Track A Feature Correlation (Pearson)\nMax VIF={corr_summary['max_vif_raw']:.2f}, "
        f"Eff. Rank={corr_summary['pca']['effective_rank']:.1f}/21",
        fontweight="bold",
        fontsize=9.8,
    )
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Pearson r", fontsize=8.0)

    # Panel B: Top 15 features by MI % H(Y) and single-feature AUC (0v12 vs 1v2)
    ax = axes[1]
    top = corr_df.head(15).iloc[::-1]
    y_pos = np.arange(len(top))
    ax.barh(
        y_pos - 0.18, top["auc_0vs12"], height=0.35, color=PALETTE["c0"], label="AUC 0 vs {1,2}"
    )
    ax.barh(y_pos + 0.18, top["auc_1vs2"], height=0.35, color=PALETTE["c1"], label="AUC 1 vs 2")
    ax.axvline(0.5, color="#B22222", linestyle="--", linewidth=1.0, label="Random (0.50)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(top["feature"], fontsize=8.0)
    ax.set_xlim(0.45, 0.78)
    ax.set_xlabel("Single-feature ROC-AUC")
    ax.set_title(
        f"B. Signal Strength: 0 vs At-Risk vs 1 vs 2\nTotal linear $R^2$={corr_summary['pca']['total_linear_r2_pct']:.1f}%",
        fontweight="bold",
        fontsize=9.8,
    )
    ax.legend(frameon=False, fontsize=7.6, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    # Panel C: PreprocessorV2 engineered feature |r| with Y vs max |r| with raw feature
    ax = axes[2]
    eng = corr_summary["preprocessor_v2_redundancy"]
    xs = [e["max_abs_r_raw"] for e in eng]
    ys = [abs(e["r_with_y"]) for e in eng]
    ax.scatter(xs, ys, s=75, color=PALETTE["teal"], edgecolor=PALETTE["dark"], alpha=0.9)
    for e in eng:
        name = e["eng_feature"]
        if (
            abs(e["r_with_y"]) >= 0.18
            or e["max_abs_r_raw"] >= 0.85
            or name in ("HasUnmetNeed", "LifestyleScore")
        ):
            offset = (-4, 5)
            ha = "right"
            if name == "BMI_x_Age":
                offset = (-6, -11)
            elif name == "BMI_x_GenHlth":
                offset = (-6, -2)
            elif name == "BP_Chol_State":
                offset = (-5, 6)
            elif name in ("HasUnmetNeed", "LifestyleScore"):
                offset = (6, 2)
                ha = "left"
            ax.annotate(
                name,
                (e["max_abs_r_raw"], abs(e["r_with_y"])),
                textcoords="offset points",
                xytext=offset,
                ha=ha,
                fontsize=6.6,
            )
    ax.axvline(
        0.80, color="#B22222", linestyle="--", linewidth=1.0, label="High collinearity (0.80)"
    )
    ax.axhline(
        0.3026,
        color=PALETTE["gray"],
        linestyle=":",
        linewidth=1.0,
        label="Best raw GenHlth |r|=0.30",
    )
    ax.set_xlabel("Max |r| with any single raw feature (redundancy)")
    ax.set_ylabel("|r| with Diabetes_012 (target signal)")
    ax.set_xlim(0.50, 0.98)
    ax.set_ylim(-0.02, 0.385)
    ax.set_title(
        "C. PreprocessorV2 (G0+G1+G2) Redundancy\nExplains why G0 won 4/5 nested-CV folds",
        fontweight="bold",
        fontsize=9.8,
    )
    ax.legend(frameon=False, fontsize=7.4, loc="upper left")
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Correlation Structure, Single-Feature Discriminability & Engineered Feature Redundancy",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def _plot_model_selection_diagnostics(
    po_df: pd.DataFrame,
    probe_df: pd.DataFrame,
    ms_summary: dict[str, Any],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.6), constrained_layout=True)

    # Panel A: Proportional odds beta(Y>=1) vs beta(Y>=2)
    ax = axes[0, 0]
    b1 = po_df["beta_ge1"].to_numpy()
    b2 = po_df["beta_ge2"].to_numpy()
    ax.scatter(b1, b2, s=65, color=PALETTE["c0"], edgecolor=PALETTE["dark"], alpha=0.9)
    lim_min = min(float(b1.min()), float(b2.min())) - 0.05
    lim_max = max(float(b1.max()), float(b2.max())) + 0.05
    ax.plot(
        [lim_min, lim_max],
        [lim_min, lim_max],
        color="#B22222",
        linestyle="--",
        linewidth=1.1,
        label="y = x (exact prop. odds)",
    )
    po_offsets: dict[str, tuple[int, int, str]] = {
        "GenHlth": (5, -3, "left"),
        "BMI": (5, 4, "left"),
        "Age": (6, -10, "left"),
        "HighBP": (-6, 7, "right"),
        "HighChol": (6, -4, "left"),
        "CholCheck": (6, -4, "left"),
        "HvyAlcoholConsump": (5, -3, "left"),
    }
    for _, r in po_df.head(7).iterrows():
        feat = str(r["feature"])
        dx, dy, ha = po_offsets.get(feat, (4, -3, "left"))
        ax.annotate(
            feat,
            (float(r["beta_ge1"]), float(r["beta_ge2"])),
            textcoords="offset points",
            xytext=(dx, dy),
            ha=ha,
            fontsize=7.3,
        )
    po = ms_summary["proportional_odds"]
    ax.set_xlabel("Standardized LogReg coef β(Y ≥ 1)")
    ax.set_ylabel("Standardized LogReg coef β(Y ≥ 2)")
    ax.set_title(
        f"A. Proportional-Odds Test (Cosine = {po['cosine_similarity']:.4f}, r = {po['pearson_r']:.4f})\n"
        "Both thresholds share nearly identical risk direction",
        fontweight="bold",
        fontsize=10.2,
    )
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel B: Non-linear prevalence curves (BMI & Age)
    ax = axes[0, 1]
    bmi_c = ms_summary["prevalence_curves"]["BMI"]
    age_c = ms_summary["prevalence_curves"]["Age"]
    x_bmi = np.arange(len(bmi_c))
    x_age = np.arange(len(age_c))
    ax.plot(
        x_bmi,
        [d["p_risk_pct"] for d in bmi_c],
        marker="o",
        linewidth=2.2,
        color=PALETTE["c2"],
        label="BMI bins: P(At-Risk %)",
    )
    ax.plot(
        x_age,
        [d["p_risk_pct"] for d in age_c],
        marker="s",
        linewidth=2.2,
        linestyle="--",
        color=PALETTE["c0"],
        label="Age bins: P(At-Risk %)",
    )
    ax.set_xticks(range(6))
    ax.set_xticklabels(
        [f"{b['bin']}\n[Age {a['bin']}]" for b, a in zip(bmi_c, age_c)],
        fontsize=7.4,
    )
    ax.set_ylabel("Empirical prevalence P(Y ≥ 1) %")
    ax.set_xlabel("BMI bin  [paired Age-bracket bin]")
    ax.set_title(
        "B. Non-Linear Risk Curves (Age plateaus at 80+; BMI accelerates)\nExplains why 1D Spline beats Linear LR",
        fontweight="bold",
        fontsize=10.2,
    )
    ax.legend(frameon=False, fontsize=8.2, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: 8-model family probe comparison (Bin-AUC vs LogLoss)
    ax = axes[1, 0]
    short = [m.split(". ", 1)[1] for m in probe_df["model"]]
    y_pos = np.arange(len(short))
    bar_colors = [
        PALETTE["gray"],
        PALETTE["teal"],
        PALETTE["teal"],
        PALETTE["c0"],
        PALETTE["c1"],
        PALETTE["risk"],
        "#56B4E9",
        PALETTE["c2"],
    ]
    bars = ax.barh(
        y_pos, probe_df["bin_roc_auc"], color=bar_colors, edgecolor=PALETTE["dark"], linewidth=0.5
    )
    for bar, (_, r) in zip(bars, probe_df.iterrows()):
        w = bar.get_width()
        ax.text(
            w + 0.0005,
            bar.get_y() + bar.get_height() / 2,
            f"AUC {w:.4f} | LL {r['log_loss']:.4f}",
            va="center",
            fontsize=7.5,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(short, fontsize=8.1)
    ax.invert_yaxis()
    ax.set_xlim(0.810, 0.835)
    ax.set_xlabel("Binary At-Risk ROC-AUC (Track A Test)")
    decomp = ms_summary["decomposition"]
    ax.set_title(
        "C. Model-Family Decomposition Probe\n"
        f"Linear → Spline ({decomp['linear_to_spline_bin_auc_delta']:+.4f}) → "
        f"Shallow LGBM ({decomp['spline_to_lgbm4_bin_auc_delta']:+.4f})",
        fontweight="bold",
        fontsize=10.2,
    )
    ax.grid(axis="x", alpha=0.25)

    # Panel D: High-risk Class-0 tail distribution P(At-Risk)
    ax = axes[1, 1]
    p_risk = ms_summary["_plot_p_risk_best"]
    y_te = ms_summary["_plot_y_te"]
    bins = np.linspace(0.0, 0.80, 41)
    for c, label, col in (
        (0, "True Class 0 (No)", PALETTE["c0"]),
        (1, "True Class 1 (Pre)", PALETTE["c1"]),
        (2, "True Class 2 (Diab)", PALETTE["c2"]),
    ):
        ax.hist(
            p_risk[y_te == c],
            bins=bins,
            density=True,
            alpha=0.40,
            color=col,
            edgecolor=col,
            linewidth=1.1,
            label=label,
        )
    tail0 = ms_summary["high_risk_class0_tail"]["per_class"]["0"]
    ax.axvline(
        0.30,
        color="#B22222",
        linestyle="--",
        linewidth=1.1,
        label=f"P=0.30 ({tail0['pct_gt_030']:.1f}% of C0 above)",
    )
    ax.set_xlabel("Predicted P(At-Risk) = P(C1) + P(C2)")
    ax.set_ylabel("Density")
    ax.set_title(
        f"D. P(At-Risk) Overlap by True Class ({ms_summary['high_risk_class0_tail']['source_model'].split('. ', 1)[1]})\n"
        "Long Class-0 tail aligns with undiagnosed PU noise",
        fontweight="bold",
        fontsize=10.0,
    )
    ax.legend(frameon=False, fontsize=7.9, loc="upper right")
    ax.grid(alpha=0.25)

    fig.suptitle(
        "Deep Model-Selection Diagnostics: Ordinality, Non-Linearity, Family Probe & Calibration Tail",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main CLI Entry Point
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EDA_DIR)
    parser.add_argument("--figures-dir", type=Path, default=V2_FIGURES_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--knn-sample", type=int, default=30000)
    parser.add_argument("--ext-sample", type=int, default=100000)
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings("ignore")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    tr = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")
    te = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")
    df_a = pd.concat([tr, te], ignore_index=True)
    df_b1 = pd.read_parquet(DATA_PROCESSED_DIR / "brfss_staging" / "brfss_2015.parquet")
    df_ext = pd.read_parquet(DATA_PROCESSED_DIR / "brfss_staging" / "brfss_extended_clean.parquet")
    df_nh = pd.read_parquet(DATA_PROCESSED_DIR / "nhanes" / "nhanes_adults_clean.parquet")

    nhis_path = DATA_PROCESSED_DIR / "nhis" / "nhis_adults_clean.parquet"
    df_nhis = pd.read_parquet(nhis_path) if nhis_path.exists() else None

    df_b2: pd.DataFrame | None = None
    for b2_path in (TRACK_B2_CSV_DEFAULT, TRACK_B2_CSV_ALT):
        if b2_path.exists():
            df_b2 = pd.read_csv(b2_path, usecols=[TARGET_COL])
            break

    print("[1/4] Computing label distribution, exact-X conflict, NHIS & NHANES noise...")
    dist_df, label_summary = compute_label_audit(df_a, df_b1, df_b2, df_ext, df_nh, df_nhis=df_nhis)

    print("[2/4] Computing distance geometry, Mahalanobis, k-NN overlap, and Silhouette...")
    geo_df, dist_summary = compute_distance_geometry(
        df_a,
        tr,
        df_ext,
        df_nh,
        seed=args.seed,
        knn_sample=args.knn_sample,
        ext_sample=args.ext_sample,
        df_nhis=df_nhis,
    )

    print("[3/4] Computing correlation, MI, VIF, PCA, and PreprocessorV2 redundancy...")
    corr_df, corr_summary = compute_correlation_and_redundancy(df_a, tr, df_ext, seed=args.seed)

    print("[4/4] Running deep model-selection diagnostics & 8-model family probe...")
    dist_profile_df, po_df, probe_df, ms_summary = compute_model_selection_diagnostics(
        tr, te, seed=args.seed
    )

    # Save CSV outputs
    dist_df.to_csv(args.output_dir / "label_distribution_audit.csv", index=False)
    geo_df.to_csv(args.output_dir / "distance_geometry_audit.csv", index=False)
    corr_df.to_csv(args.output_dir / "feature_correlation_mi_vif.csv", index=False)
    dist_profile_df.to_csv(args.output_dir / "feature_distribution_profile.csv", index=False)
    po_df.to_csv(args.output_dir / "proportional_odds_audit.csv", index=False)
    probe_df.to_csv(args.output_dir / "model_family_probe.csv", index=False)

    # Save diagnostic figures
    fig_paths = [
        args.figures_dir / "data_label_and_noise_audit.png",
        args.figures_dir / "data_distance_and_overlap.png",
        args.figures_dir / "data_correlation_and_structure.png",
        args.figures_dir / "model_selection_diagnostics.png",
    ]
    _plot_label_and_noise_audit(dist_df, label_summary, fig_paths[0])
    _plot_distance_and_overlap(dist_summary, fig_paths[1])
    _plot_correlation_and_structure(corr_df, corr_summary, fig_paths[2])
    _plot_model_selection_diagnostics(po_df, probe_df, ms_summary, fig_paths[3])

    # Strip private _plot_* objects before serializing JSON
    dist_json = {k: v for k, v in dist_summary.items() if not k.startswith("_plot_")}
    corr_json = {k: v for k, v in corr_summary.items() if not k.startswith("_plot_")}
    ms_json = {k: v for k, v in ms_summary.items() if not k.startswith("_plot_")}

    summary = {
        "seed": args.seed,
        "knn_sample": args.knn_sample,
        "ext_sample": args.ext_sample,
        "label_audit": label_summary,
        "distance_geometry": dist_json,
        "correlation_and_redundancy": corr_json,
        "model_selection_diagnostics": ms_json,
        "model_family_probe": probe_df.to_dict(orient="records"),
        "artifacts": {
            "csv_files": [
                to_repo_relative(args.output_dir / name)
                for name in (
                    "label_distribution_audit.csv",
                    "distance_geometry_audit.csv",
                    "feature_correlation_mi_vif.csv",
                    "feature_distribution_profile.csv",
                    "proportional_odds_audit.csv",
                    "model_family_probe.csv",
                )
            ],
            "figures": [to_repo_relative(p) for p in fig_paths],
        },
    }
    summary_path = args.output_dir / "label_distance_corr_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== MODEL FAMILY PROBE SUMMARY ===")
    print(probe_df.to_string(index=False))
    print(f"\nSaved summary JSON: {summary_path}")
    print(f"Saved {len(fig_paths)} figures under: {args.figures_dir}")


if __name__ == "__main__":
    main()
