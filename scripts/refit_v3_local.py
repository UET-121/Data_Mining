"""Build self-contained V3-C pure-GBDT bundle and verify artifact & cross-OS refit parity.

Checks performed strictly on Dev data (``data/processed/nhanes_v3/v3_c_dev.parquet`` — ZERO holdout):
1. Builds ``models/v3/v3_c_bundle/`` with SHA-256 manifest for every active native booster.
2. Check 1 (Exact Native Artifact Parity): ``V3CommitteeServingPipeline`` vs
   ``training_v3.predict_native_model`` across 200 stratified Dev rows (asserts ``max_diff < 1e-6``).
3. Check 2 (Cross-Platform Kaggle GPU vs Windows CPU Refit Parity): refits ``cb_cls_ab0_3s``
   (seed 42) and ``xgb_cls_a025_g00`` on exact fold-0 train split ``D_{-0}`` at saved
   ``best_iteration`` and compares against Kaggle GPU native fold-0 predictions on ``D_0``.
"""

from __future__ import annotations

import json
import os
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import f1_score

from data_mining.antibias_v3 import compute_combined_sample_weights
from data_mining.bundle_v3 import (
    V3_BUNDLE_DIR,
    build_and_save_v3_bundle,
    load_v3_bundle_checked,
)
from data_mining.config import DATA_PROCESSED_DIR, REPORTS_DIR
from data_mining.distributional_v3 import (
    CumulativeLogisticPAVCalibrator,
    aggregate_5fold_committee_probs,
)
from data_mining.nhanes_clinical_v3 import ALLOWED_FEATURES_V3_C
from data_mining.paths import to_repo_relative
from data_mining.training_v3 import (
    FAIRNESS_PAIRS_V3,
    build_fairness_group_df,
    make_outer_splits,
    predict_native_model,
)

RECIPE_PATH: Path = REPORTS_DIR / "v3" / "winning_recipe_v3_v3_c.json"
ART_DIR: Path = REPORTS_DIR / "v3" / "kernel_v3_02_nhanes_s1_out" / "_tmp" / "artifacts"
ART_MANIFEST_PATH: Path = (
    REPORTS_DIR / "v3" / "kernel_v3_02_nhanes_s1_out" / "artifacts_manifest.json"
)
DEV_PARQUET: Path = DATA_PROCESSED_DIR / "nhanes_v3" / "v3_c_dev.parquet"
OUT_REPORT: Path = REPORTS_DIR / "v3" / "v3_c_artifact_parity.json"


def _stratified_sample(df: pd.DataFrame, target_col: str, n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    counts = df[target_col].value_counts(normalize=True)
    for cls, frac in counts.items():
        sub = df[df[target_col] == cls]
        k = max(2, min(len(sub), round(n * float(frac))))
        idx = rng.choice(len(sub), size=k, replace=False)
        parts.append(sub.iloc[idx])
    return pd.concat(parts, ignore_index=True).iloc[:n].reset_index(drop=True)


def _compare_probs(p_ref: np.ndarray, p_cand: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    diff = np.abs(p_ref - p_cand)
    f1_ref = float(f1_score(y_true, p_ref.argmax(axis=1), average="macro", zero_division=0))
    f1_c = float(f1_score(y_true, p_cand.argmax(axis=1), average="macro", zero_division=0))
    return {
        "max_abs_prob_diff": round(float(np.max(diff)), 7),
        "mean_abs_prob_diff": round(float(np.mean(diff)), 7),
        "prediction_agreement_rate": round(
            float(np.mean(p_ref.argmax(axis=1) == p_cand.argmax(axis=1))), 5
        ),
        "macro_f1_kaggle_native": round(f1_ref, 6),
        "macro_f1_windows_cpu_refit": round(f1_c, 6),
        "macro_f1_abs_diff": round(abs(f1_ref - f1_c), 6),
    }


def main() -> int:
    df_dev = pd.read_parquet(DEV_PARQUET).reset_index(drop=True)
    y_dev = df_dev["pure_hba1c_012"].to_numpy(dtype=int)
    feats = list(ALLOWED_FEATURES_V3_C)

    bg_df = _stratified_sample(df_dev, "pure_hba1c_012", n=50, seed=42)
    manifest_path = build_and_save_v3_bundle(
        recipe_path=RECIPE_PATH,
        artifacts_dir=ART_DIR,
        artifacts_manifest_path=ART_MANIFEST_PATH,
        shap_background_df=bg_df,
        out_dir=V3_BUNDLE_DIR,
    )
    bundle = load_v3_bundle_checked(manifest_path)
    recipe = json.loads(RECIPE_PATH.read_text(encoding="utf-8"))

    # Check 1: Exact Native Artifact Parity vs training_v3.predict_native_model
    sample_200 = _stratified_sample(df_dev, "pure_hba1c_012", n=200, seed=99)
    try:
        p_bundle = bundle["pipeline"].predict_proba(sample_200)
        n_boosters = bundle["pipeline"].n_active_boosters
    finally:
        bundle["pipeline"].close()

    fold_ref_probs = []
    for fspec in recipe["per_fold"]:
        w = np.asarray(fspec["weights"], dtype=np.float64)
        w = w / np.maximum(w.sum(), 1e-12)
        pb = sum(
            float(w_m)
            * predict_native_model(ART_DIR / fspec["member_artifact_dirs"][mid], sample_200)
            for mid, w_m in zip(recipe["member_ids"], w)
            if float(w_m) > 1e-6
        )
        cal = CumulativeLogisticPAVCalibrator.from_dict(fspec["calibrator"])
        fold_ref_probs.append(cal.transform(pb))
    p_ref = aggregate_5fold_committee_probs(fold_ref_probs)
    max_diff_exact = float(np.max(np.abs(p_bundle - p_ref)))
    if max_diff_exact >= 1e-6:
        raise RuntimeError(
            f"Native artifact parity check failed: max_abs_prob_diff={max_diff_exact:.3e} >= 1e-6"
        )

    # Check 2: Cross-Platform Local Windows CPU Refit Parity on Fold 0
    splits = make_outer_splits(df_dev, y_dev, domain="nhanes", n_splits=5, seed=42)
    tr_idx, va_idx = splits[0]
    X_tr = df_dev.iloc[tr_idx][feats].reset_index(drop=True)
    y_tr = y_dev[tr_idx]
    X_va = df_dev.iloc[va_idx][feats].reset_index(drop=True)
    y_va = y_dev[va_idx]

    # 2A. CatBoost AB-0 seed 42
    cb_dir = ART_DIR / "V3-C" / "cb_cls_ab0_3s" / "fold_0" / "members" / "seed_42"
    cb_meta = json.loads((cb_dir / "meta.json").read_text(encoding="utf-8"))
    cb_iters = int(cb_meta["best_iteration"])
    p_cb_kaggle = predict_native_model(cb_dir, X_va)
    cb_local = CatBoostClassifier(
        loss_function="MultiClass",
        iterations=cb_iters,
        learning_rate=0.03,
        depth=6,
        l2_leaf_reg=4.0,
        task_type="CPU",
        random_seed=42,
        thread_count=4,
        verbose=0,
    ).fit(X_tr, y_tr)
    p_cb_local = np.asarray(cb_local.predict_proba(X_va), dtype=np.float64)

    # 2B. XGBoost AB-1a alpha=0.25 gamma=0.0
    xgb_dir = ART_DIR / "V3-C" / "xgb_cls_a025_g00" / "fold_0"
    xgb_meta = json.loads((xgb_dir / "meta.json").read_text(encoding="utf-8"))
    xgb_iters = int(xgb_meta["best_iteration"])
    p_xgb_kaggle = predict_native_model(xgb_dir, X_va)
    g_tr = build_fairness_group_df(df_dev.iloc[tr_idx].reset_index(drop=True), domain="nhanes")
    sw_tr = compute_combined_sample_weights(
        y_tr, g_tr, FAIRNESS_PAIRS_V3, alpha=0.25, gamma=0.0
    ).weights
    xgb_local = xgb.XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        tree_method="hist",
        device="cpu",
        n_estimators=xgb_iters,
        learning_rate=0.03,
        max_depth=6,
        min_child_weight=5.0,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=4,
        verbosity=0,
    ).fit(X_tr, y_tr, sample_weight=sw_tr)
    p_xgb_local = np.asarray(xgb_local.predict_proba(X_va), dtype=np.float64)

    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "hardware": {
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "bundle_dir": to_repo_relative(V3_BUNDLE_DIR),
        "bundle_manifest_path": to_repo_relative(manifest_path),
        "n_active_boosters": n_boosters,
        "check1_exact_native_artifact_parity": {
            "n_rows": len(sample_200),
            "max_abs_prob_diff": max_diff_exact,
            "threshold": 1e-6,
            "passed": True,
        },
        "check2_cross_platform_fold0_refit_parity": {
            "cb_cls_ab0_3s_seed42": {
                "best_iteration": cb_iters,
                **_compare_probs(p_cb_kaggle, p_cb_local, y_va),
            },
            "xgb_cls_a025_g00": {
                "best_iteration": xgb_iters,
                **_compare_probs(p_xgb_kaggle, p_xgb_local, y_va),
            },
        },
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
