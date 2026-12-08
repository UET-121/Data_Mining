"""Unified evaluation metrics, Stratified 5-Fold CV, threshold optimization, and analysis helpers."""

from __future__ import annotations

import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize

from data_mining.config import (
    CLASS_IDS,
    CLASS_LABELS,
    EXPERIMENTS_CSV,
    N_SPLITS,
    RANDOM_STATE,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

EXPERIMENT_COLUMNS: list[str] = [
    "experiment_id",
    "phase",
    "agent",
    "timestamp",
    "dataset_variant",
    "model_name",
    "strategy",
    "imbalance_method",
    "params_json",
    "eval_split",
    "macro_f1",
    "macro_f1_std",
    "recall_0",
    "recall_1",
    "recall_2",
    "precision_0",
    "precision_1",
    "precision_2",
    "f1_0",
    "f1_1",
    "f1_2",
    "balanced_accuracy",
    "roc_auc_ovr_macro",
    "pr_auc_ovr_macro",
    "pr_auc_1",
    "cohen_kappa_weighted",
    "accuracy",
    "fit_time_sec",
    "notes",
]


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_proba: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute all required 3-class evaluation metrics from PLAN.md."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    labels = list(CLASS_IDS)

    recalls = recall_score(y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0)
    precisions = precision_score(
        y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0
    )
    f1s = f1_score(y_true_arr, y_pred_arr, labels=labels, average=None, zero_division=0)

    metrics: dict[str, float] = {
        "macro_f1": float(
            f1_score(y_true_arr, y_pred_arr, labels=labels, average="macro", zero_division=0)
        ),
        "recall_0": float(recalls[0]),
        "recall_1": float(recalls[1]),
        "recall_2": float(recalls[2]),
        "precision_0": float(precisions[0]),
        "precision_1": float(precisions[1]),
        "precision_2": float(precisions[2]),
        "f1_0": float(f1s[0]),
        "f1_1": float(f1s[1]),
        "f1_2": float(f1s[2]),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_arr, y_pred_arr)),
        "cohen_kappa_weighted": float(
            cohen_kappa_score(y_true_arr, y_pred_arr, labels=labels, weights="quadratic")
        ),
        "accuracy": float(np.mean(y_true_arr == y_pred_arr)),
        "roc_auc_ovr_macro": float("nan"),
        "pr_auc_ovr_macro": float("nan"),
        "pr_auc_1": float("nan"),
    }

    if y_proba is not None:
        proba = np.asarray(y_proba, dtype=np.float64)
        if proba.shape == (len(y_true_arr), len(labels)):
            row_sums = proba.sum(axis=1, keepdims=True)
            row_sums = np.where(row_sums > 0, row_sums, 1.0)
            proba = proba / row_sums
            y_bin = label_binarize(y_true_arr, classes=labels)
            try:
                metrics["roc_auc_ovr_macro"] = float(
                    roc_auc_score(y_bin, proba, average="macro", multi_class="ovr")
                )
            except ValueError:
                pass
            try:
                pr_per_class = [
                    float(average_precision_score(y_bin[:, idx], proba[:, idx]))
                    for idx in range(len(labels))
                ]
                metrics["pr_auc_ovr_macro"] = float(np.mean(pr_per_class))
                metrics["pr_auc_1"] = float(pr_per_class[1])
            except ValueError:
                pass

    return metrics


def cross_validate_model(
    estimator: Any,
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    """Run Stratified K-Fold CV strictly on training data, returning metrics and OOF predictions."""
    y_arr = np.asarray(y, dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    oof_pred = np.empty(len(y_arr), dtype=int)
    oof_proba = np.empty((len(y_arr), len(CLASS_IDS)), dtype=np.float64)
    has_proba = True
    fold_macro_f1: list[float] = []

    t0 = time.perf_counter()
    for train_idx, val_idx in skf.split(X, y_arr):
        X_tr = X.iloc[train_idx] if isinstance(X, pd.DataFrame) else X[train_idx]
        X_va = X.iloc[val_idx] if isinstance(X, pd.DataFrame) else X[val_idx]
        y_tr = y_arr[train_idx]
        y_va = y_arr[val_idx]

        est = clone(estimator)
        est.fit(X_tr, y_tr)

        val_pred = np.asarray(est.predict(X_va), dtype=int)
        oof_pred[val_idx] = val_pred
        fold_macro_f1.append(
            float(
                f1_score(y_va, val_pred, labels=list(CLASS_IDS), average="macro", zero_division=0)
            )
        )

        if has_proba and hasattr(est, "predict_proba"):
            proba = np.asarray(est.predict_proba(X_va), dtype=np.float64)
            if proba.shape == (len(val_idx), len(CLASS_IDS)):
                oof_proba[val_idx] = proba
            else:
                has_proba = False
        else:
            has_proba = False

    fit_time = time.perf_counter() - t0
    final_proba = oof_proba if has_proba else None
    summary = compute_metrics(y_arr, oof_pred, final_proba)
    summary["macro_f1_std"] = float(np.std(fold_macro_f1))
    summary["fit_time_sec"] = float(round(fit_time, 3))
    return summary, oof_pred, (oof_proba if has_proba else np.empty((0, len(CLASS_IDS))))


def apply_class_multipliers(
    y_proba: np.ndarray, multipliers: np.ndarray | list[float]
) -> np.ndarray:
    """Predict class labels by argmax(w_c * p_c)."""
    w = np.asarray(multipliers, dtype=np.float64).reshape(1, -1)
    return np.argmax(np.asarray(y_proba, dtype=np.float64) * w, axis=1).astype(int)


def optimize_thresholds(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    n_restarts: int = 15,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, dict[str, float]]:
    """Find class probability multipliers [1.0, w1, w2] maximizing Macro-F1."""
    y_arr = np.asarray(y_true, dtype=int)
    proba = np.asarray(y_proba, dtype=np.float64)
    rng = np.random.default_rng(random_state)

    def _score_weights(w1: float, w2: float) -> float:
        if w1 <= 0 or w2 <= 0:
            return 1.0
        preds = apply_class_multipliers(proba, [1.0, w1, w2])
        return -float(
            f1_score(y_arr, preds, labels=list(CLASS_IDS), average="macro", zero_division=0)
        )

    # Coarse grid search first so we start near global optimum
    w1_grid = np.geomspace(0.5, 25.0, 22)
    w2_grid = np.geomspace(0.4, 8.0, 18)
    best_val = 1.0
    candidates: list[tuple[float, float]] = [(1.0, 1.0)]
    scored_grid: list[tuple[float, float, float]] = []
    for w1 in w1_grid:
        for w2 in w2_grid:
            val = _score_weights(float(w1), float(w2))
            scored_grid.append((val, float(w1), float(w2)))
            best_val = min(best_val, val)

    scored_grid.sort(key=lambda t: t[0])
    for _, w1, w2 in scored_grid[: min(6, len(scored_grid))]:
        candidates.append((w1, w2))
    for _ in range(max(0, n_restarts - len(candidates))):
        candidates.append(
            (
                float(np.exp(rng.uniform(np.log(0.5), np.log(20.0)))),
                float(np.exp(rng.uniform(np.log(0.4), np.log(6.0)))),
            )
        )

    best_w = np.array([1.0, scored_grid[0][1], scored_grid[0][2]], dtype=np.float64)
    best_obj = scored_grid[0][0]

    for w1_init, w2_init in candidates:
        res = minimize(
            lambda x: _score_weights(float(x[0]), float(x[1])),
            x0=np.array([w1_init, w2_init], dtype=np.float64),
            method="Nelder-Mead",
            options={"maxiter": 120, "xatol": 1e-3, "fatol": 1e-4},
        )
        if res.fun < best_obj:
            best_obj = float(res.fun)
            best_w = np.array([1.0, float(res.x[0]), float(res.x[1])], dtype=np.float64)

    opt_preds = apply_class_multipliers(proba, best_w)
    metrics = compute_metrics(y_arr, opt_preds, proba)
    return best_w, metrics


def nested_cv_threshold_evaluation(
    y_true: np.ndarray | pd.Series,
    oof_proba: np.ndarray,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, dict[str, float]]:
    """Evaluate threshold tuning via inner/outer splits over OOF probabilities to prevent optimism."""
    y_arr = np.asarray(y_true, dtype=int)
    proba = np.asarray(oof_proba, dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    nested_preds = np.empty(len(y_arr), dtype=int)
    fold_weights: list[np.ndarray] = []

    for tr_idx, va_idx in skf.split(proba, y_arr):
        w_fold, _ = optimize_thresholds(
            y_arr[tr_idx], proba[tr_idx], n_restarts=10, random_state=random_state
        )
        fold_weights.append(w_fold)
        nested_preds[va_idx] = apply_class_multipliers(proba[va_idx], w_fold)

    mean_weights = np.mean(np.vstack(fold_weights), axis=0)
    metrics = compute_metrics(y_arr, nested_preds, proba)
    return mean_weights, metrics


def threshold_sweep_class1(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    w2: float = 1.0,
    w1_values: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute Class-1 recall/precision/F1 and Macro-F1 trade-off across Class-1 multipliers."""
    y_arr = np.asarray(y_true, dtype=int)
    proba = np.asarray(y_proba, dtype=np.float64)
    if w1_values is None:
        w1_values = np.geomspace(0.5, 20.0, 30)

    rows: list[dict[str, float]] = []
    for w1 in w1_values:
        preds = apply_class_multipliers(proba, [1.0, float(w1), float(w2)])
        m = compute_metrics(y_arr, preds, proba)
        rows.append(
            {
                "w1": float(w1),
                "w2": float(w2),
                "macro_f1": m["macro_f1"],
                "recall_1": m["recall_1"],
                "precision_1": m["precision_1"],
                "f1_1": m["f1_1"],
                "recall_0": m["recall_0"],
                "recall_2": m["recall_2"],
                "balanced_accuracy": m["balanced_accuracy"],
            }
        )
    return pd.DataFrame(rows)


def log_experiment(record: dict[str, Any], csv_path: Path = EXPERIMENTS_CSV) -> None:
    """Upsert an experiment row into a CSV log adhering to EXPERIMENT_COLUMNS."""
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    clean_rec: dict[str, Any] = {col: np.nan for col in EXPERIMENT_COLUMNS}
    for key, val in record.items():
        if key in clean_rec:
            clean_rec[key] = val
    if not clean_rec.get("timestamp") or pd.isna(clean_rec.get("timestamp")):
        clean_rec["timestamp"] = datetime.now(UTC).isoformat(timespec="seconds")
    if isinstance(clean_rec.get("params_json"), dict):
        clean_rec["params_json"] = json.dumps(clean_rec["params_json"], sort_keys=True)

    new_row = pd.DataFrame([clean_rec], columns=EXPERIMENT_COLUMNS)
    if csv_path.exists() and csv_path.stat().st_size > 0:
        existing = pd.read_csv(csv_path)
        for col in EXPERIMENT_COLUMNS:
            if col not in existing.columns:
                existing[col] = np.nan
        existing = existing[EXPERIMENT_COLUMNS]
        exp_id = str(clean_rec["experiment_id"])
        existing = existing[existing["experiment_id"].astype(str) != exp_id]
        combined = pd.concat([existing, new_row], ignore_index=True)
    else:
        combined = new_row

    combined.to_csv(csv_path, index=False)


def merge_experiment_logs(
    shard_paths: list[Path],
    output_path: Path = EXPERIMENTS_CSV,
) -> pd.DataFrame:
    """Merge parallel experiment shard CSVs into a single deduplicated experiments.csv."""
    frames: list[pd.DataFrame] = []
    for p in shard_paths:
        path = Path(p)
        if path.exists() and path.stat().st_size > 0:
            df = pd.read_csv(path)
            for col in EXPERIMENT_COLUMNS:
                if col not in df.columns:
                    df[col] = np.nan
            frames.append(df[EXPERIMENT_COLUMNS])

    if not frames:
        empty = pd.DataFrame(columns=EXPERIMENT_COLUMNS)
        empty.to_csv(output_path, index=False)
        return empty

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["experiment_id"], keep="last").reset_index(drop=True)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False)
    return merged


def plot_confusion_matrix(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    title: str,
    save_path: Path,
    normalize: str | None = "true",
) -> None:
    """Render and save a clean confusion matrix figure."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred_arr = np.asarray(y_pred, dtype=int)
    cm_counts = confusion_matrix(y_true_arr, y_pred_arr, labels=list(CLASS_IDS))
    if normalize:
        cm_norm = confusion_matrix(
            y_true_arr, y_pred_arr, labels=list(CLASS_IDS), normalize=normalize
        )
    else:
        cm_norm = cm_counts.astype(float)

    labels = [f"{k}: {CLASS_LABELS[k]}" for k in CLASS_IDS]
    annot = np.empty_like(cm_counts, dtype=object)
    for i in range(cm_counts.shape[0]):
        for j in range(cm_counts.shape[1]):
            if normalize:
                annot[i, j] = f"{cm_norm[i, j]:.1%}\n({cm_counts[i, j]:,})"
            else:
                annot[i, j] = f"{cm_counts[i, j]:,}"

    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        vmin=0.0,
        vmax=1.0 if normalize else None,
        ax=ax,
    )
    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("True Class")
    ax.set_title(title)
    fig.tight_layout()
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def analyze_errors(
    X_df: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    y_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """Quantify Class-1 misclassification routes (to Class 0 vs Class 2) and feature profiles."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)

    mask_true1 = y_t == 1
    n_true1 = int(mask_true1.sum())
    n_1_to_0 = int(((y_t == 1) & (y_p == 0)).sum())
    n_1_to_1 = int(((y_t == 1) & (y_p == 1)).sum())
    n_1_to_2 = int(((y_t == 1) & (y_p == 2)).sum())

    profile_cols = [
        "BMI",
        "Age",
        "GenHlth",
        "PhysHlth",
        "MentHlth",
        "HighBP",
        "HighChol",
        "HeartDiseaseorAttack",
        "DiffWalk",
        "PhysActivity",
        "Income",
    ]
    available_cols = [c for c in profile_cols if c in X_df.columns]

    masks = {
        "True0_Pred0": (y_t == 0) & (y_p == 0),
        "True1_Pred0": (y_t == 1) & (y_p == 0),
        "True1_Pred1": (y_t == 1) & (y_p == 1),
        "True1_Pred2": (y_t == 1) & (y_p == 2),
        "True2_Pred2": (y_t == 2) & (y_p == 2),
    }

    group_profiles: dict[str, dict[str, float]] = {}
    for name, mask in masks.items():
        cnt = int(mask.sum())
        if cnt > 0:
            means = X_df.loc[mask, available_cols].mean().to_dict()
            group_profiles[name] = {
                "count": cnt,
                **{k: round(float(v), 4) for k, v in means.items()},
            }
            if y_proba is not None:
                p_means = y_proba[mask].mean(axis=0)
                group_profiles[name]["mean_p0"] = round(float(p_means[0]), 4)
                group_profiles[name]["mean_p1"] = round(float(p_means[1]), 4)
                group_profiles[name]["mean_p2"] = round(float(p_means[2]), 4)
        else:
            group_profiles[name] = {"count": 0}

    return {
        "n_true_class_1": n_true1,
        "true1_pred0_count": n_1_to_0,
        "true1_pred1_count": n_1_to_1,
        "true1_pred2_count": n_1_to_2,
        "true1_pred0_pct": round(100.0 * n_1_to_0 / max(n_true1, 1), 2),
        "true1_pred1_pct": round(100.0 * n_1_to_1 / max(n_true1, 1), 2),
        "true1_pred2_pct": round(100.0 * n_1_to_2 / max(n_true1, 1), 2),
        "group_profiles": group_profiles,
    }


def analyze_fairness(
    X_df: pd.DataFrame,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> pd.DataFrame:
    """Evaluate classification metrics and recall disparities across Sex, Age, and Income."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_pred, dtype=int)
    df_eval = X_df.copy()

    df_eval["Sex_Label"] = df_eval["Sex"].map({0: "Female (0)", 1: "Male (1)"})
    df_eval["Age_Group_Label"] = np.where(
        df_eval["Age"] <= 4,
        "18-39 (Young)",
        np.where(df_eval["Age"] <= 9, "40-64 (Middle)", "65+ (Older)"),
    )
    df_eval["Income_Group_Label"] = np.where(
        df_eval["Income"] <= 3,
        "Low Income (1-3)",
        np.where(df_eval["Income"] <= 6, "Middle Income (4-6)", "High Income (7-8)"),
    )

    records: list[dict[str, Any]] = []
    attributes = [
        ("Sex", "Sex_Label", ["Female (0)", "Male (1)"]),
        ("Age_Group", "Age_Group_Label", ["18-39 (Young)", "40-64 (Middle)", "65+ (Older)"]),
        (
            "Income_Group",
            "Income_Group_Label",
            ["Low Income (1-3)", "Middle Income (4-6)", "High Income (7-8)"],
        ),
    ]

    for attr_name, col_name, order in attributes:
        sub_rows: list[dict[str, Any]] = []
        for group_val in order:
            mask = (df_eval[col_name] == group_val).to_numpy()
            if mask.sum() == 0:
                continue
            m = compute_metrics(y_t[mask], y_p[mask])
            sub_rows.append(
                {
                    "attribute": attr_name,
                    "subgroup": group_val,
                    "n_samples": int(mask.sum()),
                    "n_class_1": int((y_t[mask] == 1).sum()),
                    "n_class_2": int((y_t[mask] == 2).sum()),
                    "macro_f1": m["macro_f1"],
                    "balanced_accuracy": m["balanced_accuracy"],
                    "recall_0": m["recall_0"],
                    "recall_1": m["recall_1"],
                    "recall_2": m["recall_2"],
                    "precision_1": m["precision_1"],
                    "precision_2": m["precision_2"],
                }
            )
        if sub_rows:
            r1_vals = [r["recall_1"] for r in sub_rows]
            r2_vals = [r["recall_2"] for r in sub_rows]
            mf1_vals = [r["macro_f1"] for r in sub_rows]
            for r in sub_rows:
                r["attr_recall_1_gap"] = float(max(r1_vals) - min(r1_vals))
                r["attr_recall_2_gap"] = float(max(r2_vals) - min(r2_vals))
                r["attr_macro_f1_gap"] = float(max(mf1_vals) - min(mf1_vals))
            records.extend(sub_rows)

    return pd.DataFrame(records)
