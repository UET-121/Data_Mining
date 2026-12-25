"""Train frozen BRFSS 2011/2013/2017 transfer teacher and evaluate full utility on NHIS Dev ONLY.

Strict contract (PLAN_v3 Rev 4 §1.5, §3.2):
- Loads ONLY ``brfss_2011.parquet``, ``brfss_2013.parquet``, and ``brfss_2017.parquet``
  (NEVER touches 2015, 2019, 2021, or 2023).
- Evaluates zero-shot calibration/PR-AUC/prior-shift AND 5-fold StratifiedGroupKFold incremental
  utility strictly on ``nhis_v3_dev.parquet`` (NEVER on ``nhis_v3_holdout_2024.parquet``!).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from data_mining.paths import to_repo_relative

from data_mining.config import (
    DATA_PROCESSED_DIR,
    MODELS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
)
from data_mining.nhis_v3 import (
    ALLOWED_FEATURES_V3_A,
    BRFSS_NHIS_SHARED_12_COLS,
    TEACHER_PROB_FEATURES_V3_A,
    harmonize_brfss_for_nhis_teacher,
    harmonize_nhis_for_brfss_teacher,
)
from data_mining.paths import to_repo_relative

TEACHER_BRFSS_YEARS: tuple[int, ...] = (2011, 2013, 2017)
TEACHER_MODEL_PATH: Path = MODELS_DIR / "v3" / "brfss_nhis_teacher_v3.joblib"
TEACHER_AUDIT_PATH: Path = REPORTS_DIR / "v3" / "brfss_nhis_teacher_audit.json"


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        df.to_parquet(tmp, index=False, compression="zstd")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _adaptive_ece_multiclass(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Average equal-mass adaptive ECE across the 3 classes (top-label OvR)."""
    y = np.asarray(y_true, dtype=int)
    eces: list[float] = []
    for c in (0, 1, 2):
        p = probs[:, c]
        yc = (y == c).astype(np.float64)
        order = np.argsort(p)
        bins = np.array_split(order, n_bins)
        ece = 0.0
        n = max(len(y), 1)
        for b in bins:
            if len(b) == 0:
                continue
            ece += (len(b) / n) * abs(float(p[b].mean() - yc[b].mean()))
        eces.append(ece)
    return float(np.mean(eces))


def _brier_multiclass(y_true: np.ndarray, probs: np.ndarray) -> float:
    y_oh = np.eye(3, dtype=np.float64)[np.asarray(y_true, dtype=int)]
    return float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))


def _eval_prob_suite(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    rec = recall_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    prec = precision_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {
        "macro_f1_argmax": round(float(f1_score(y, pred, average="macro", zero_division=0)), 5),
        "recall_per_class": {str(c): round(float(rec[c]), 5) for c in (0, 1, 2)},
        "precision_per_class": {str(c): round(float(prec[c]), 5) for c in (0, 1, 2)},
        "roc_auc_ovr_macro": round(
            float(roc_auc_score(y, p, multi_class="ovr", average="macro")), 5
        ),
        "roc_auc_per_class": {
            str(c): round(float(roc_auc_score((y == c).astype(int), p[:, c])), 5) for c in (0, 1, 2)
        },
        "pr_auc_per_class": {
            str(c): round(float(average_precision_score((y == c).astype(int), p[:, c])), 5)
            for c in (0, 1, 2)
        },
        "log_loss": round(float(log_loss(y, p, labels=[0, 1, 2])), 5),
        "brier_multiclass": round(_brier_multiclass(y, p), 5),
        "adaptive_ece_10bin": round(_adaptive_ece_multiclass(y, p, n_bins=10), 5),
        "predicted_mean_priors": {str(c): round(float(p[:, c].mean()), 5) for c in (0, 1, 2)},
        "observed_priors": {str(c): round(float((y == c).mean()), 5) for c in (0, 1, 2)},
    }


def _nested_2dof_macro_f1(
    y: np.ndarray,
    oof_probs: np.ndarray,
    fold_ids: np.ndarray,
) -> float:
    """Tune 2-DOF multipliers on 4 folds and evaluate on the held-out 5th fold (zero leakage)."""
    p = np.clip(oof_probs, 1e-7, 1.0)
    preds = np.empty(len(y), dtype=int)
    for k in np.unique(fold_ids):
        tr = fold_ids != k
        va = fold_ids == k

        def _neg_f1(log_lam: np.ndarray, mask: np.ndarray = tr) -> float:
            mult = np.array([1.0, np.exp(log_lam[0]), np.exp(log_lam[1])])
            pr = (p[mask] * mult[None, :]).argmax(axis=1)
            return -float(f1_score(y[mask], pr, average="macro", zero_division=0))

        # Coarse grid start + Powell refinement
        best_x = np.array([0.0, 0.0])
        best_val = _neg_f1(best_x)
        for l1 in (0.0, 0.7, 1.2, 1.7, 2.1):
            for l2 in (0.0, 0.5, 1.0, 1.5):
                val = _neg_f1(np.array([l1, l2]))
                if val < best_val:
                    best_val = val
                    best_x = np.array([l1, l2])
        opt = minimize(_neg_f1, best_x, method="Powell", options={"maxiter": 60})
        mult_k = np.array([1.0, np.exp(opt.x[0]), np.exp(opt.x[1])])
        preds[va] = (p[va] * mult_k[None, :]).argmax(axis=1)
    return float(f1_score(y, preds, average="macro", zero_division=0))


def _evaluate_dev_incremental_utility(
    ndf_dev: pd.DataFrame,
    teacher_probs_dev: np.ndarray,
) -> dict[str, Any]:
    """5-fold GroupCV utility check on NHIS Dev ONLY: Core V3-A vs Core V3-A + Teacher."""
    y = ndf_dev[TARGET_COL].to_numpy(dtype=int)
    groups = ndf_dev["record_group_id"].astype(str).to_numpy()
    X_core = ndf_dev[list(ALLOWED_FEATURES_V3_A)].copy()
    X_plus = X_core.copy()
    for i, col in enumerate(TEACHER_PROB_FEATURES_V3_A):
        X_plus[col] = teacher_probs_dev[:, i].astype(np.float32)

    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_core = np.zeros((len(y), 3), dtype=np.float64)
    oof_plus = np.zeros((len(y), 3), dtype=np.float64)
    fold_ids = np.zeros(len(y), dtype=np.int8)

    params = {
        "n_estimators": 250,
        "learning_rate": 0.05,
        "max_depth": 5,
        "num_leaves": 31,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }
    for k, (tr, va) in enumerate(sgkf.split(X_core, y, groups)):
        fold_ids[va] = k
        m_c = LGBMClassifier(**params).fit(X_core.iloc[tr], y[tr])
        oof_core[va] = m_c.predict_proba(X_core.iloc[va])
        m_p = LGBMClassifier(**params).fit(X_plus.iloc[tr], y[tr])
        oof_plus[va] = m_p.predict_proba(X_plus.iloc[va])

    core_eval = _eval_prob_suite(y, oof_core)
    plus_eval = _eval_prob_suite(y, oof_plus)
    core_f1_2dof = _nested_2dof_macro_f1(y, oof_core, fold_ids)
    plus_f1_2dof = _nested_2dof_macro_f1(y, oof_plus, fold_ids)
    core_eval["macro_f1_nested_2dof"] = round(core_f1_2dof, 5)
    plus_eval["macro_f1_nested_2dof"] = round(plus_f1_2dof, 5)

    delta = {
        "roc_auc_ovr": round(plus_eval["roc_auc_ovr_macro"] - core_eval["roc_auc_ovr_macro"], 5),
        "pr_auc_c1": round(
            plus_eval["pr_auc_per_class"]["1"] - core_eval["pr_auc_per_class"]["1"], 5
        ),
        "pr_auc_c2": round(
            plus_eval["pr_auc_per_class"]["2"] - core_eval["pr_auc_per_class"]["2"], 5
        ),
        "log_loss": round(plus_eval["log_loss"] - core_eval["log_loss"], 5),
        "brier_multiclass": round(plus_eval["brier_multiclass"] - core_eval["brier_multiclass"], 5),
        "macro_f1_nested_2dof": round(plus_f1_2dof - core_f1_2dof, 5),
    }
    keep_teacher = (delta["log_loss"] < 0.0) and (delta["roc_auc_ovr"] >= 0.0005)
    return {
        "core_v3a_30feat": core_eval,
        "core_v3a_plus_teacher_33feat": plus_eval,
        "delta_plus_minus_core": delta,
        "teacher_go_nogo_verdict": (
            "KEEP_FOR_ABLATION" if keep_teacher else "MARGINAL_OR_NO_GAIN_OPTIONAL_ONLY"
        ),
    }


def main() -> int:
    for forbidden in (2015, 2019, 2021, 2023):
        assert forbidden not in TEACHER_BRFSS_YEARS

    staging_dir = DATA_PROCESSED_DIR / "brfss_staging"
    xs: list[pd.DataFrame] = []
    ys: list[np.ndarray] = []
    yrs: list[np.ndarray] = []
    for yr in TEACHER_BRFSS_YEARS:
        p = staging_dir / f"brfss_{yr}.parquet"
        df = pd.read_parquet(p)
        x_yr = harmonize_brfss_for_nhis_teacher(df)
        y_yr = pd.to_numeric(df[TARGET_COL], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isin(y_yr, [0.0, 1.0, 2.0])
        xs.append(x_yr.loc[valid].reset_index(drop=True))
        ys.append(y_yr[valid].astype(np.int8))
        yrs.append(np.full(int(valid.sum()), yr, dtype=np.int16))

    X_all = pd.concat(xs, ignore_index=True)
    y_all = np.concatenate(ys)
    yr_all = np.concatenate(yrs)

    loyo_metrics: dict[str, dict[str, float]] = {}
    params = {
        "n_estimators": 400,
        "learning_rate": 0.05,
        "max_depth": 6,
        "num_leaves": 31,
        "min_child_samples": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbose": -1,
    }
    for hold_yr in TEACHER_BRFSS_YEARS:
        tr = yr_all != hold_yr
        va = yr_all == hold_yr
        clf = LGBMClassifier(**params).fit(X_all.loc[tr], y_all[tr])
        probs = clf.predict_proba(X_all.loc[va])
        loyo_metrics[str(hold_yr)] = {
            "n_val": int(va.sum()),
            "log_loss": round(float(log_loss(y_all[va], probs, labels=[0, 1, 2])), 5),
            "roc_auc_ovr": round(
                float(roc_auc_score(y_all[va], probs, multi_class="ovr", average="macro")), 5
            ),
            "macro_f1_argmax": round(
                float(f1_score(y_all[va], probs.argmax(axis=1), average="macro")), 5
            ),
        }

    teacher = LGBMClassifier(**params).fit(X_all, y_all)
    TEACHER_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": teacher,
            "feature_cols": list(BRFSS_NHIS_SHARED_12_COLS),
            "source_years": list(TEACHER_BRFSS_YEARS),
            "n_train": len(X_all),
        },
        TEACHER_MODEL_PATH,
    )

    # Emit separate frozen prob tables; evaluate strictly on NHIS Dev ONLY (NEVER Holdout 2024!)
    nhis_dir = DATA_PROCESSED_DIR / "nhis_v3"
    ndf_dev = pd.read_parquet(nhis_dir / "nhis_v3_dev.parquet")
    p_dev = teacher.predict_proba(harmonize_nhis_for_brfss_teacher(ndf_dev))
    _write_parquet_atomic(
        pd.DataFrame(
            {
                "record_group_id": ndf_dev["record_group_id"].to_numpy(),
                "teacher_p0": p_dev[:, 0].astype(np.float32),
                "teacher_p1": p_dev[:, 1].astype(np.float32),
                "teacher_p2": p_dev[:, 2].astype(np.float32),
            }
        ),
        nhis_dir / "nhis_v3_teacher_probs_dev.parquet",
    )

    ndf_hold = pd.read_parquet(nhis_dir / "nhis_v3_holdout_2024.parquet")
    p_hold = teacher.predict_proba(harmonize_nhis_for_brfss_teacher(ndf_hold))
    _write_parquet_atomic(
        pd.DataFrame(
            {
                "record_group_id": ndf_hold["record_group_id"].to_numpy(),
                "teacher_p0": p_hold[:, 0].astype(np.float32),
                "teacher_p1": p_hold[:, 1].astype(np.float32),
                "teacher_p2": p_hold[:, 2].astype(np.float32),
            }
        ),
        nhis_dir / "nhis_v3_teacher_probs_holdout_2024.parquet",
    )

    dev_zero_shot = _eval_prob_suite(ndf_dev[TARGET_COL].to_numpy(dtype=int), p_dev)
    inc_util = _evaluate_dev_incremental_utility(ndf_dev, p_dev)

    audit = {
        "source_years": list(TEACHER_BRFSS_YEARS),
        "feature_cols": list(BRFSS_NHIS_SHARED_12_COLS),
        "n_train": len(X_all),
        "class_counts": {str(c): int((y_all == c).sum()) for c in (0, 1, 2)},
        "loyo_brfss_metrics": loyo_metrics,
        "evaluation_scope_note": (
            "All teacher OOD and incremental utility evaluations below use NHIS Dev "
            "(2019, 2021-2023) ONLY; NHIS Holdout 2024 was NEVER scored or inspected."
        ),
        "nhis_dev_ood_check": dev_zero_shot,
        "incremental_utility_dev_5fold": inc_util,
        "model_path": to_repo_relative(TEACHER_MODEL_PATH),
    }
    TEACHER_AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEACHER_AUDIT_PATH.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print("[teacher] saved frozen teacher ->", TEACHER_MODEL_PATH)
    print("  NHIS Dev zero-shot:", json.dumps(dev_zero_shot))
    print("  Dev 5-fold delta:", json.dumps(inc_util["delta_plus_minus_core"]))
    print("  Verdict:", inc_util["teacher_go_nogo_verdict"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
