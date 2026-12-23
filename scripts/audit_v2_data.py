"""Run V2 data preprocessing & quality audits for Track A, Track B1, and Track B2.

Generates the remaining preprocessing/analysis artifacts specified in docs/PLAN_v2.md
without touching held-out Track A test data or running Kaggle GPU modeling:
- Track A: track_a_manifest_check.json, nested_fe_selection.json (G0..G3 + GroupKFold audit)
- Track B1: track_b1_split_manifest.json, track_b1_reconciliation.json, track_b1_skip_audit.csv
- Track B2: track_b2_provenance.json, track_b2_drift_audit.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.utils.class_weight import compute_sample_weight

from data_mining.brfss_raw import (
    ALL_CANDIDATE_RAW_COLS,
    CORE_21_COLS,
    HARMONIZED_FEATURE_COLS,
    SOURCE_CANDIDATES,
    TIER_1A_COLS,
    TIER_1B_COLS,
    TIER_2A_COLS,
    TIER_2B_COLS,
    _compute_anthropometry_audit,
    _compute_polarity_audit,
    assert_no_denylist_columns,
    harmonize_brfss_chunk,
)
from data_mining.config import (
    BINARY_COLS,
    CLASS_IDS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RAW_FEATURE_COLS,
    REPORTS_DIR,
    TARGET_COL,
)
from data_mining.data import load_train_data
from data_mining.features_v2 import (
    FeatureGroupName,
    PreprocessorV2,
    compute_feature_group_hashes,
)

V2_REPORTS_DIR: Path = REPORTS_DIR / "v2"
TRACK_B1_CSV: Path = DATA_RAW_DIR / "2015.csv"
TRACK_B1_FORMATS: Path = DATA_RAW_DIR / "2015_formats.json"
TRACK_B2_CSV: Path = DATA_RAW_DIR / "diabetes_012_health_indicators_BRFSS2021.csv"

TRACK_A_REF_COUNTS: dict[str, int] = {"0": 213_703, "1": 4_631, "2": 35_346}

# Map harmonized column -> SOURCE_CANDIDATES key for raw sentinel/skip auditing.
HARMONIZED_TO_SRC_KEY: dict[str, str] = {
    "HighBP": "high_bp",
    "HighChol": "high_chol",
    "CholCheck": "chol_check",
    "BMI": "bmi5",
    "Smoker": "smoker",
    "Stroke": "stroke",
    "PhysActivity": "phys_act",
    "Fruits": "fruits_bin",
    "Veggies": "veggies_bin",
    "HvyAlcoholConsump": "hvy_alc",
    "AnyHealthcare": "healthcare",
    "NoDocbcCost": "medcost",
    "GenHlth": "gen_hlth",
    "MentHlth": "ment_hlth",
    "PhysHlth": "phys_hlth",
    "DiffWalk": "diff_walk",
    "Sex": "sex",
    "Age": "age",
    "Education": "education",
    "Income": "income",
    "Height_cm": "height_cm",
    "Weight_kg": "weight_kg3",
    "SleepHours": "sleep",
    "Race": "race",
    "Marital": "marital",
    "Employment": "employ",
    "RentHome": "rent_home",
    "Veteran": "veteran",
    "Children": "children",
    "UseSmokelessTobacco": "usenow",
    "PhysActivityIndex": "pa_index",
    "DrinkAny30d": "drink_any",
    "Income_raw": "income",
    "PoorHlth": "poor_hlth",
    "DiffConcentrate": "decide",
    "DiffDress": "diff_dres",
    "DiffAlone": "diff_alon",
    "Arthritis": "arthritis",
    "Asthma": "asthma",
    "Depression": "depression",
    "COPD": "copd",
    "SkinCancer": "skin_cancer",
    "OtherCancer": "other_cancer",
    "KidneyDisease": "kidney",
}

FEATURE_TIER_MAP: dict[str, str] = {
    **{c: "core_21" for c in CORE_21_COLS},
    **{c: "tier_1a" for c in TIER_1A_COLS},
    **{c: "tier_1b" for c in TIER_1B_COLS},
    **{c: "tier_2a" for c in TIER_2A_COLS},
    **{c: "tier_2b" for c in TIER_2B_COLS},
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _write_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _compute_psi(base_vals: np.ndarray, curr_vals: np.ndarray, bins: int = 10) -> float:
    base_clean = base_vals[np.isfinite(base_vals)]
    curr_clean = curr_vals[np.isfinite(curr_vals)]
    if len(base_clean) == 0 or len(curr_clean) == 0:
        return float("nan")

    unique_base = np.unique(base_clean)
    if len(unique_base) <= 15:
        categories = np.unique(np.concatenate([unique_base, np.unique(curr_clean)]))
        p = np.array([(base_clean == c).mean() for c in categories], dtype=np.float64)
        q = np.array([(curr_clean == c).mean() for c in categories], dtype=np.float64)
    else:
        edges = np.unique(np.quantile(base_clean, np.linspace(0.0, 1.0, bins + 1)))
        if len(edges) < 2:
            return 0.0
        edges[0] = -np.inf
        edges[-1] = np.inf
        p = np.histogram(base_clean, bins=edges)[0] / len(base_clean)
        q = np.histogram(curr_clean, bins=edges)[0] / len(curr_clean)

    eps = 1e-6
    p = np.clip(p, eps, 1.0)
    q = np.clip(q, eps, 1.0)
    p /= p.sum()
    q /= q.sum()
    return float(np.sum((q - p) * np.log(q / p)))


def _compute_smd(base_vals: np.ndarray, curr_vals: np.ndarray) -> float:
    b = base_vals[np.isfinite(base_vals)]
    c = curr_vals[np.isfinite(curr_vals)]
    if len(b) == 0 or len(c) == 0:
        return float("nan")
    pooled_std = math.sqrt(0.5 * (float(np.var(b)) + float(np.var(c))))
    if pooled_std == 0.0:
        return 0.0
    return float((float(np.mean(c)) - float(np.mean(b))) / pooled_std)


def _score_probe(y_true: np.ndarray, proba: np.ndarray) -> dict[str, float]:
    proba_safe = np.clip(proba, 1e-6, 1.0)
    proba_safe /= proba_safe.sum(axis=1, keepdims=True)
    bal_w = compute_sample_weight("balanced", y_true)
    return {
        "roc_auc_ovr": float(roc_auc_score(y_true, proba_safe, multi_class="ovr", average="macro")),
        "pr_auc_class1": float(
            average_precision_score((y_true == 1).astype(int), proba_safe[:, 1])
        ),
        "balanced_log_loss": float(
            log_loss(y_true, proba_safe, labels=list(CLASS_IDS), sample_weight=bal_w)
        ),
    }


def _fit_probe_lgbm(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    groups: tuple[FeatureGroupName, ...],
    random_state: int,
) -> dict[str, float]:
    prep = PreprocessorV2(
        schema="tree_numeric",
        feature_groups=groups,
        te_smoothing=100.0,
        te_n_splits=4,
        random_state=random_state,
    )
    X_tr_t = prep.fit_transform(X_tr, y_tr)
    X_va_t = prep.transform(X_va)

    model = LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=150,
        learning_rate=0.06,
        num_leaves=31,
        max_depth=6,
        min_child_samples=80,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_tr_t, y_tr)
    proba = model.predict_proba(X_va_t)
    return _score_probe(y_va, proba)


def run_track_a_audit(max_samples: int = 0) -> None:
    """Run Track A manifest verification and nested FE / GroupKFold duplicate audit."""
    print("[track_a] Verifying manifest & split hashes...")
    manifest_path = PROJECT_ROOT / "data" / "manifests" / "track_a.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta = manifest["files"][RAW_DATA_PATH.name]
    raw_sha = _sha256_file(RAW_DATA_PATH)
    raw_size = RAW_DATA_PATH.stat().st_size
    assert raw_size == meta["size"] and raw_sha == meta["sha256"], "Track A raw mismatch!"

    train_idx = np.load(DATA_PROCESSED_DIR / "train_indices.npy")
    raw_df = pd.read_csv(RAW_DATA_PATH)
    class_counts = {
        str(int(k)): int(v) for k, v in raw_df[TARGET_COL].value_counts().sort_index().items()
    }
    assert class_counts == TRACK_A_REF_COUNTS

    X_train, y_train_s = load_train_data(deduplicated=False)
    y_train = y_train_s.to_numpy(dtype=np.int64)
    profile_hashes = compute_feature_group_hashes(X_train)
    n_unique_profiles = len(np.unique(profile_hashes))
    n_exact_dups = int(X_train.assign(_y=y_train).duplicated(keep="first").sum())

    # Label conflicts inside train.parquet.
    tmp_cf = pd.DataFrame({"h": profile_hashes, "y": y_train})
    n_uni = tmp_cf.groupby("h", sort=False)["y"].nunique()
    conf_hashes = set(n_uni[n_uni > 1].index.tolist())
    conflict_mask = (
        np.isin(profile_hashes, list(conf_hashes))
        if conf_hashes
        else np.zeros(len(X_train), dtype=bool)
    )
    class1_conflict_cnt = int((conflict_mask & (y_train == 1)).sum())

    manifest_check = {
        "raw_csv_name": RAW_DATA_PATH.name,
        "raw_csv_size": int(raw_size),
        "raw_csv_sha256": raw_sha,
        "raw_csv_sha256_prefix16": raw_sha[:16],
        "n_rows": len(raw_df),
        "n_cols": int(raw_df.shape[1]),
        "class_counts": class_counts,
        "train_indices_sha256_prefix16": _sha256_array(train_idx)[:16],
        "duplicates_retained": True,
        "head_first_row_bmi": float(raw_df["BMI"].iloc[0]),
        "tail_last_row_bmi": float(raw_df["BMI"].iloc[-1]),
        "train_rows": len(X_train),
        "train_unique_feature_profiles": n_unique_profiles,
        "train_exact_duplicates": n_exact_dups,
        "train_conflicting_groups": len(conf_hashes),
        "train_conflicting_rows": int(conflict_mask.sum()),
        "train_class1_conflicting_rows": class1_conflict_cnt,
        "train_class1_conflict_pct": round(
            100.0 * class1_conflict_cnt / max(int((y_train == 1).sum()), 1), 4
        ),
    }
    _write_json(manifest_check, V2_REPORTS_DIR / "track_a_manifest_check.json")
    print(
        f"[track_a] OK | train={len(X_train):,}, unique_profiles={n_unique_profiles:,}, "
        f"conflicts={len(conf_hashes):,} groups / {int(conflict_mask.sum()):,} rows "
        f"(Class1={class1_conflict_cnt}, {manifest_check['train_class1_conflict_pct']:.2f}%)"
    )

    # Optional stratified subsample for quick smoke runs; 0 = full train.parquet.
    if max_samples > 0 and max_samples < len(X_train):
        rng = np.random.default_rng(RANDOM_STATE)
        sel_idx = np.sort(rng.choice(len(X_train), size=max_samples, replace=False))
        X_work = X_train.iloc[sel_idx].reset_index(drop=True)
        y_work = y_train[sel_idx]
        g_work = profile_hashes[sel_idx]
        print(f"[track_a] Running nested FE probe on subsample n={len(X_work):,}...")
    else:
        X_work, y_work, g_work = X_train.reset_index(drop=True), y_train, profile_hashes
        print(f"[track_a] Running nested FE probe on full train n={len(X_work):,}...")

    group_specs: dict[str, tuple[FeatureGroupName, ...]] = {
        "G0": ("G0",),
        "G0+G1": ("G0", "G1"),
        "G0+G1+G2": ("G0", "G1", "G2"),
        "G0+G1+G2+G3": ("G0", "G1", "G2", "G3"),
    }

    outer_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fold_results: list[dict[str, Any]] = []
    selection_counts = {name: 0 for name in group_specs}

    for fold_idx, (tr_pos, va_pos) in enumerate(outer_skf.split(X_work, y_work)):
        X_dk = X_work.iloc[tr_pos].reset_index(drop=True)
        y_dk = y_work[tr_pos]

        # Strictly select best group INSIDE D_{-k} using inner 3-fold CV (no peek at D_k).
        inner_skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE + fold_idx)
        inner_scores: dict[str, dict[str, float]] = {}
        for g_name, g_tuple in group_specs.items():
            metrics_list = [
                _fit_probe_lgbm(
                    X_dk.iloc[itr],
                    y_dk[itr],
                    X_dk.iloc[iva],
                    y_dk[iva],
                    groups=g_tuple,
                    random_state=RANDOM_STATE + fold_idx,
                )
                for itr, iva in inner_skf.split(X_dk, y_dk)
            ]
            inner_scores[g_name] = {
                m: round(float(np.mean([d[m] for d in metrics_list])), 6)
                for m in ("roc_auc_ovr", "pr_auc_class1", "balanced_log_loss")
            }

        best_group = min(inner_scores, key=lambda k: inner_scores[k]["balanced_log_loss"])
        selection_counts[best_group] += 1

        # Measure frozen selected group on untouched outer D_k (diagnostic only).
        outer_probe = _fit_probe_lgbm(
            X_dk,
            y_dk,
            X_work.iloc[va_pos],
            y_work[va_pos],
            groups=group_specs[best_group],
            random_state=RANDOM_STATE + fold_idx,
        )
        fold_results.append(
            {
                "outer_fold": fold_idx,
                "selected_group_inner": best_group,
                "inner_scores": inner_scores,
                "outer_diagnostic": {k: round(v, 6) for k, v in outer_probe.items()},
            }
        )
        print(
            f"  [fold {fold_idx}] selected={best_group} | "
            f"inner_bal_ll={inner_scores[best_group]['balanced_log_loss']:.5f} | "
            f"inner_pr1={inner_scores[best_group]['pr_auc_class1']:.5f}"
        )

    # Compare StratifiedKFold(5) vs StratifiedGroupKFold(5) to audit duplicate memorization.
    print("[track_a] Running StratifiedKFold vs StratifiedGroupKFold(5) duplicate audit...")
    audit_groups = ("G0", "G1", "G2", "G3")
    skf_scores = [
        _fit_probe_lgbm(
            X_work.iloc[tr],
            y_work[tr],
            X_work.iloc[va],
            y_work[va],
            groups=audit_groups,
            random_state=RANDOM_STATE,
        )
        for tr, va in StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(
            X_work, y_work
        )
    ]
    sgkf_scores = [
        _fit_probe_lgbm(
            X_work.iloc[tr],
            y_work[tr],
            X_work.iloc[va],
            y_work[va],
            groups=audit_groups,
            random_state=RANDOM_STATE,
        )
        for tr, va in StratifiedGroupKFold(n_splits=5).split(X_work, y_work, groups=g_work)
    ]
    skf_mean = {m: round(float(np.mean([d[m] for d in skf_scores])), 6) for m in skf_scores[0]}
    sgkf_mean = {m: round(float(np.mean([d[m] for d in sgkf_scores])), 6) for m in sgkf_scores[0]}
    diff = {m: round(skf_mean[m] - sgkf_mean[m], 6) for m in skf_mean}

    payload = {
        "n_samples_used": len(X_work),
        "selection_counts": selection_counts,
        "folds": fold_results,
        "duplicate_audit_G0_to_G3": {
            "stratified_kfold_5_mean": skf_mean,
            "stratified_group_kfold_5_mean": sgkf_mean,
            "delta_skf_minus_sgkf": diff,
        },
    }
    out_path = V2_REPORTS_DIR / "nested_fe_selection.json"
    _write_json(payload, out_path)
    print(f"[track_a] Saved {out_path} | selection_counts={selection_counts} | skf-sgkf={diff}")


def _classify_missing_note(col: str) -> tuple[str, str]:
    if col == "PoorHlth":
        return (
            "skip_pattern_routed",
            "CDC skips POORHLTH when PHYSHLTH=88 and MENTHLTH=88 -> recoded 0.",
        )
    if col in {"HighChol", "CholCheck"}:
        return (
            "skip_pattern_routed",
            "Cholesterol question conditionally follows BLOODCHO/check history.",
        )
    if col in {"KidneyDisease", "COPD", "Arthritis", "SkinCancer", "OtherCancer"}:
        return (
            "ordinary_nan",
            "Self-reported comorbidity item; includes DK(7)/Refused(9)/module skip.",
        )
    return "ordinary_nan", "Standard survey missingness (DK=7/77, Refused=9/99, or blank)."


def run_track_b1_audit(chunksize: int = 50_000) -> None:
    """Run Track B1 (CDC BRFSS 2015 2015.csv) reconciliation, skip, anthro, and _LLCPWT audit."""
    if not TRACK_B1_CSV.is_file():
        raise FileNotFoundError(f"Missing Track B1 CSV: {TRACK_B1_CSV}")
    print("[track_b1] Streaming CDC 2015.csv for manifest, skip, anthro & _LLCPWT audit...")

    b1_sha = _sha256_file(TRACK_B1_CSV)
    available_cols = pd.read_csv(TRACK_B1_CSV, nrows=0).columns.tolist()
    usecols = [c for c in available_cols if c in ALL_CANDIDATE_RAW_COLS]

    chunks: list[pd.DataFrame] = []
    diab_raw_counts: dict[str, int] = {}
    rows_in = 0
    rows_dropped_target = 0
    rows_gest = 0
    poor_routed_skip_count = 0
    raw_sentinel_counts: dict[str, dict[str, int]] = {
        col: {"blank_nan": 0, "dk_7_77": 0, "refused_9_99": 0}
        for col in HARMONIZED_FEATURE_COLS
        if col in HARMONIZED_TO_SRC_KEY
    }

    reader = pd.read_csv(TRACK_B1_CSV, usecols=usecols, chunksize=chunksize, low_memory=False)
    for raw_chunk in reader:
        # Count raw DIABETE3 codes before target filtering.
        d_raw = (
            pd.to_numeric(raw_chunk["DIABETE3"], errors="coerce")
            if "DIABETE3" in raw_chunk
            else pd.Series(np.nan, index=raw_chunk.index)
        )
        vc = d_raw.fillna(-1).astype(int).value_counts().to_dict()
        for code, cnt in vc.items():
            key = "BLANK_NAN" if code == -1 else str(code)
            diab_raw_counts[key] = diab_raw_counts.get(key, 0) + int(cnt)

        # Track POORHLTH structural skip routing.
        if {"POORHLTH", "PHYSHLTH", "MENTHLTH"}.issubset(raw_chunk.columns):
            pr = pd.to_numeric(raw_chunk["POORHLTH"], errors="coerce")
            ph = pd.to_numeric(raw_chunk["PHYSHLTH"], errors="coerce")
            mh = pd.to_numeric(raw_chunk["MENTHLTH"], errors="coerce")
            poor_routed_skip_count += int((pr.isna() & (ph == 88) & (mh == 88)).sum())

        # Count raw sentinel categories (DK/Refused/Blank) per harmonized feature.
        for harm_col, src_key in HARMONIZED_TO_SRC_KEY.items():
            src_col = next((c for c in SOURCE_CANDIDATES[src_key] if c in raw_chunk.columns), None)
            if src_col is None:
                raw_sentinel_counts[harm_col]["blank_nan"] += len(raw_chunk)
                continue
            vals = pd.to_numeric(raw_chunk[src_col], errors="coerce").to_numpy(dtype=np.float64)
            is_nan = ~np.isfinite(vals)
            raw_sentinel_counts[harm_col]["blank_nan"] += int(is_nan.sum())
            if src_col == "_AGEG5YR":
                raw_sentinel_counts[harm_col]["dk_7_77"] += int((vals == 14.0).sum())
            elif src_col in {"PHYSHLTH", "MENTHLTH", "POORHLTH", "SLEPTIM1", "CHILDREN", "INCOME2"}:
                raw_sentinel_counts[harm_col]["dk_7_77"] += int((vals == 77.0).sum())
                raw_sentinel_counts[harm_col]["refused_9_99"] += int((vals == 99.0).sum())
            elif src_col in {
                "EMPLOY1",
                "_RACE",
                "MARITAL",
                "RENTHOM1",
                "USENOW3",
                "EDUCA",
                "_CHOLCHK",
                "_FRTLT1",
                "_VEGLT1",
                "_RFDRHV5",
                "_PAINDX1",
            }:
                raw_sentinel_counts[harm_col]["refused_9_99"] += int((vals == 9.0).sum())
            elif src_col in {"_BMI5", "HTM4", "WTKG3"}:
                pass  # Calculated anthropometry; missingness is blank/NaN only.
            else:
                raw_sentinel_counts[harm_col]["dk_7_77"] += int((vals == 7.0).sum())
                raw_sentinel_counts[harm_col]["refused_9_99"] += int((vals == 9.0).sum())

        clean, stats = harmonize_brfss_chunk(raw_chunk, year=2015, row_id_offset=rows_in)
        rows_in += stats["rows_in"]
        rows_dropped_target += stats["rows_dropped_invalid_target"]
        rows_gest += stats["rows_gestational_only"]
        if not clean.empty:
            chunks.append(clean)

    df = pd.concat(chunks, ignore_index=True)
    del chunks
    assert_no_denylist_columns(list(df.columns))

    # Build independent Track B1 StratifiedKFold(5) manifest (NOT Track A train_indices).
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    outer_fold = np.full(len(df), -1, dtype=np.int8)
    for k, (_, va_pos) in enumerate(skf.split(df, df[TARGET_COL])):
        outer_fold[va_pos] = k

    split_manifest = {
        "source_csv": TRACK_B1_CSV.name,
        "source_sha256": b1_sha,
        "source_formats_json_exists": TRACK_B1_FORMATS.is_file(),
        "track_a_row_equivalent": False,
        "rows_raw_total": int(rows_in),
        "rows_dropped_invalid_diabete3": int(rows_dropped_target),
        "rows_valid_after_target_filter": len(df),
        "diabete3_raw_code_counts": dict(sorted(diab_raw_counts.items())),
        "raw_row_id_sha256_prefix16": _sha256_array(df["raw_row_id"].to_numpy())[:16],
        "outer_fold_assignment_sha256_prefix16": _sha256_array(outer_fold)[:16],
        "outer_fold_sizes": {str(k): int((outer_fold == k).sum()) for k in range(5)},
    }
    _write_json(split_manifest, V2_REPORTS_DIR / "track_b1_split_manifest.json")

    # Complete-case vs excluded selection-bias audit.
    complete_mask = df[CORE_21_COLS].notna().all(axis=1).to_numpy()
    cc_df = df.loc[complete_mask]
    ex_df = df.loc[~complete_mask]

    def _class_dist(sub: pd.DataFrame, weighted: bool = False) -> dict[str, Any]:
        y = sub[TARGET_COL].to_numpy()
        w = (
            sub["survey_weight"].fillna(0.0).to_numpy(dtype=np.float64)
            if weighted
            else np.ones(len(sub))
        )
        denom = float(w.sum())
        return {
            "n_rows": len(sub),
            "counts": {str(c): int((y == c).sum()) for c in CLASS_IDS},
            "proportions": {
                str(c): round(float(w[y == c].sum() / denom), 6) if denom > 0 else 0.0
                for c in CLASS_IDS
            },
        }

    # Sensitivity dropping gestational-only DIABETE3 == 2.
    no_gest_cc = cc_df.loc[cc_df["is_gestational_only"] == 0]
    selection_shift = {}
    for col in ("Age", "BMI", "GenHlth", "HighBP", "Income"):
        selection_shift[col] = {
            "complete_case_mean": round(float(cc_df[col].mean()), 4),
            "excluded_mean": round(float(ex_df[col].mean()), 4)
            if ex_df[col].notna().any()
            else None,
            "smd_excluded_vs_cc": round(
                _compute_smd(cc_df[col].to_numpy(), ex_df[col].to_numpy()), 4
            ),
        }

    reconciliation = {
        "teboul_track_a_reference": {
            "n_rows": 253_680,
            "counts": TRACK_A_REF_COUNTS,
        },
        "cdc_2015_all_valid_target": {
            "unweighted": _class_dist(df, weighted=False),
            "llcpwt_weighted": _class_dist(df, weighted=True),
        },
        "cdc_2015_complete_case_core21": {
            "unweighted": _class_dist(cc_df, weighted=False),
            "llcpwt_weighted": _class_dist(cc_df, weighted=True),
            "diff_vs_teboul_counts": {
                str(c): int((cc_df[TARGET_COL] == c).sum()) - TRACK_A_REF_COUNTS[str(c)]
                for c in CLASS_IDS
            },
        },
        "cdc_2015_complete_case_no_gestational": _class_dist(no_gest_cc, weighted=False),
        "rows_gestational_only_all_valid": int(rows_gest),
        "rows_excluded_incomplete_core21": len(ex_df),
        "selection_bias_excluded_vs_cc": {
            "excluded_class_dist": _class_dist(ex_df, weighted=False),
            "feature_shift": selection_shift,
        },
        "anthropometry_audit": _compute_anthropometry_audit(df),
        "polarity_audit": _compute_polarity_audit(df),
        "poorhlth_structural_skip_routed_to_zero": int(poor_routed_skip_count),
    }
    _write_json(reconciliation, V2_REPORTS_DIR / "track_b1_reconciliation.json")

    # Skip-pattern & 6-category missingness audit CSV.
    skip_rows: list[dict[str, Any]] = []
    y_all = df[TARGET_COL].to_numpy()
    for col in HARMONIZED_FEATURE_COLS:
        miss = df[col].isna().to_numpy()
        p_all = float(miss.mean() * 100.0)
        p_c = {c: float(miss[y_all == c].mean() * 100.0) for c in CLASS_IDS}
        gap_pp = max(p_c.values()) - min(p_c.values())
        miss_type, note = _classify_missing_note(col)
        sent = raw_sentinel_counts.get(col, {"blank_nan": 0, "dk_7_77": 0, "refused_9_99": 0})
        skip_rows.append(
            {
                "feature": col,
                "tier": FEATURE_TIER_MAP.get(col, "other"),
                "missing_pct_overall": round(p_all, 3),
                "missing_pct_class0": round(p_c[0], 3),
                "missing_pct_class1": round(p_c[1], 3),
                "missing_pct_class2": round(p_c[2], 3),
                "max_class_gap_pp": round(gap_pp, 3),
                "flag_gap_gt_10pp": bool(gap_pp > 10.0),
                "raw_blank_nan_count": sent["blank_nan"],
                "raw_dk_7_77_count": sent["dk_7_77"],
                "raw_refused_9_99_count": sent["refused_9_99"],
                "primary_missing_type": miss_type,
                "routing_note": note,
            }
        )
    skip_df = pd.DataFrame(skip_rows).sort_values("max_class_gap_pp", ascending=False)
    skip_df.to_csv(V2_REPORTS_DIR / "track_b1_skip_audit.csv", index=False)

    print(
        f"[track_b1] OK | valid={len(df):,}, complete_case_core21={len(cc_df):,} "
        f"(vs Teboul 253,680), anthro_ok={reconciliation['anthropometry_audit']['pct_within_0_5']}%, "
        f"polarity={reconciliation['polarity_audit']['passed']}, "
        f"flagged_gt_10pp={int(skip_df['flag_gap_gt_10pp'].sum())}"
    )


def run_track_b2_audit() -> None:
    """Run Track B2 (BRFSS 2021) 4-layer schema audit and 2015->2021 PSI/KS/SMD drift analysis."""
    if not TRACK_B2_CSV.is_file():
        raise FileNotFoundError(f"Missing Track B2 CSV: {TRACK_B2_CSV}")
    print("[track_b2] Auditing BRFSS 2021 schema, polarity, and drift vs BRFSS 2015...")

    b2_sha = _sha256_file(TRACK_B2_CSV)
    b2_size = TRACK_B2_CSV.stat().st_size
    df_2021 = pd.read_csv(TRACK_B2_CSV)
    df_2015 = pd.read_csv(RAW_DATA_PATH)

    expected_cols = {TARGET_COL, *RAW_FEATURE_COLS}
    assert set(df_2021.columns) == expected_cols, "Track B2 column mismatch!"
    assert not df_2021.isna().any().any(), "Unexpected NaN in Track B2!"

    # Layer 1: Exact value-domain assertions BEFORE aligning Income {9,10,11} -> 8.
    for col in BINARY_COLS:
        vals = set(np.unique(df_2021[col].to_numpy()).tolist())
        assert vals.issubset({0.0, 1.0}), f"Binary domain violated for {col}: {vals}"
    assert set(np.unique(df_2021["GenHlth"]).tolist()).issubset({1.0, 2.0, 3.0, 4.0, 5.0})
    assert set(np.unique(df_2021["Age"]).tolist()).issubset({float(i) for i in range(1, 14)})
    assert set(np.unique(df_2021["Education"]).tolist()).issubset({float(i) for i in range(1, 7)})
    income_raw_vals = sorted(float(v) for v in np.unique(df_2021["Income"]))
    assert set(income_raw_vals).issubset({float(i) for i in range(1, 12)})
    assert float(df_2021["MentHlth"].min()) >= 0.0 and float(df_2021["MentHlth"].max()) <= 30.0
    assert float(df_2021["PhysHlth"].min()) >= 0.0 and float(df_2021["PhysHlth"].max()) <= 30.0
    assert float(df_2021["BMI"].min()) >= 10.0 and float(df_2021["BMI"].max()) <= 100.0
    assert set(np.unique(df_2021[TARGET_COL]).tolist()).issubset({0.0, 1.0, 2.0})

    # Layer 2: Polarity / monotonicity audit against Diabetes_012 == 2.
    polarity = _compute_polarity_audit(df_2021)
    assert polarity["passed"], f"Track B2 polarity check failed: {polarity}"

    # Layer 3: Nominal bracket schema alignment for Income ({9,10,11} -> 8).
    inc_raw = df_2021["Income"].to_numpy(dtype=np.float64)
    inc_9_11_mask = np.isin(inc_raw, [9.0, 10.0, 11.0])
    inc_aligned = inc_raw.copy()
    inc_aligned[inc_9_11_mask] = 8.0
    df_2021_aligned = df_2021.copy()
    df_2021_aligned["Income"] = inc_aligned

    bmi_float_frac = float(
        (~np.isclose(df_2021["BMI"].to_numpy(), np.rint(df_2021["BMI"].to_numpy()))).mean()
    )

    # Layer 4: Prevalence + PSI / KS / SMD drift 2015 -> 2021.
    drift_rows: list[dict[str, Any]] = []
    for col in RAW_FEATURE_COLS:
        v15 = df_2015[col].to_numpy(dtype=np.float64)
        v21 = df_2021_aligned[col].to_numpy(dtype=np.float64)
        psi = _compute_psi(v15, v21, bins=10)
        smd = _compute_smd(v15, v21)
        ks_res = ks_2samp(v15, v21)
        severity = "low" if psi < 0.1 else ("moderate" if psi < 0.25 else "high")
        drift_rows.append(
            {
                "feature": col,
                "mean_2015": round(float(np.mean(v15)), 5),
                "mean_2021": round(float(np.mean(v21)), 5),
                "std_2015": round(float(np.std(v15)), 5),
                "std_2021": round(float(np.std(v21)), 5),
                "smd_2021_vs_2015": round(smd, 5),
                "psi": round(psi, 6),
                "psi_severity": severity,
                "ks_stat": round(float(ks_res.statistic), 5),
                "ks_pvalue": float(ks_res.pvalue),
            }
        )
    drift_df = pd.DataFrame(drift_rows).sort_values("psi", ascending=False).reset_index(drop=True)
    drift_df.to_csv(V2_REPORTS_DIR / "track_b2_drift_audit.csv", index=False)

    cls21 = {
        str(int(k)): int(v) for k, v in df_2021[TARGET_COL].value_counts().sort_index().items()
    }
    provenance = {
        "kaggle_slug": "julnazz/diabetes-health-indicators-dataset",
        "source_csv": TRACK_B2_CSV.name,
        "source_size_bytes": int(b2_size),
        "source_sha256": b2_sha,
        "limitation_note": (
            "Community-derived cleaned dataset aligned to Teboul 21-feature convention "
            "(not raw CDC LLCP2021.XPT); Income {9,10,11}->8 is nominal bracket alignment "
            "(>= $75k), not inflation-adjusted purchasing power equivalence."
        ),
        "n_rows": len(df_2021),
        "n_cols": int(df_2021.shape[1]),
        "full_duplicates_count": int(df_2021.duplicated(keep="first").sum()),
        "full_duplicates_pct": round(100.0 * float(df_2021.duplicated(keep="first").mean()), 4),
        "class_counts": cls21,
        "class_proportions": {k: round(v / len(df_2021), 6) for k, v in cls21.items()},
        "income_raw_values_observed": income_raw_vals,
        "income_9_10_11_count": int(inc_9_11_mask.sum()),
        "income_9_10_11_pct": round(100.0 * float(inc_9_11_mask.mean()), 4),
        "bmi_non_integer_pct": round(100.0 * bmi_float_frac, 4),
        "domain_assertions_passed": True,
        "polarity_audit": polarity,
        "top_5_psi_features": drift_df.head(5)[["feature", "psi", "psi_severity"]].to_dict(
            orient="records"
        ),
    }
    _write_json(provenance, V2_REPORTS_DIR / "track_b2_provenance.json")

    print(
        f"[track_b2] OK | rows={len(df_2021):,}, Income(9-11)={provenance['income_9_10_11_pct']}%, "
        f"polarity={polarity['passed']}, top_psi={drift_df.iloc[0]['feature']} "
        f"({drift_df.iloc[0]['psi']:.4f})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run V2 data preprocessing & quality audits.")
    parser.add_argument(
        "--tracks",
        nargs="+",
        choices=["a", "b1", "b2", "all"],
        default=["all"],
        help="Tracks to audit (default: all).",
    )
    parser.add_argument(
        "--track-a-max-samples",
        type=int,
        default=0,
        help="Optional subsample size for Track A nested FE probe (0 = full train.parquet).",
    )
    args = parser.parse_args()
    selected = {"a", "b1", "b2"} if "all" in args.tracks else set(args.tracks)

    V2_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    if "a" in selected:
        run_track_a_audit(max_samples=args.track_a_max_samples)
    if "b1" in selected:
        run_track_b1_audit()
    if "b2" in selected:
        run_track_b2_audit()


if __name__ == "__main__":
    main()
