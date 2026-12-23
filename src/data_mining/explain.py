"""SHAP tree explainability, permutation importance comparison, and fast local explanations."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline

from data_mining.config import (
    CLASS_IDS,
    CLASS_LABELS,
    ENGINEERED_COLS,
    FIGURES_DIR,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
)
from data_mining.decision_v2 import apply_decision_rule, sanitize_proba
from data_mining.hierarchical import (
    HierarchicalDiabetesClassifier,
    OrdinalDiabetesClassifier,
    ThresholdAdjustedClassifier,
)
from data_mining.imbalance import SampleWeightClassifier
from data_mining.models import SoftVotingClassifier

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LOGGER = logging.getLogger(__name__)

# Bounded in-process cache of constructed TreeExplainer objects keyed by estimator identity.
_EXPLAINER_CACHE: list[dict[str, Any]] = []
_MAX_EXPLAINER_CACHE_SIZE: int = 8


def _unwrap_tree_estimator(estimator: Any) -> Any:
    """Unwrap ThresholdAdjustedClassifier / SampleWeightClassifier to the underlying tree model."""
    est = estimator
    for _ in range(4):
        if isinstance(est, (ThresholdAdjustedClassifier, SampleWeightClassifier)):
            est = getattr(est, "estimator_", est.estimator)
        else:
            break
    return est


def normalize_shap_values(raw_values: Any, n_classes: int = 3) -> np.ndarray:
    """Normalize SHAP outputs across list-of-arrays or 3D ndarrays into float64 (n, p, n_classes)."""
    if isinstance(raw_values, (list, tuple)):
        if len(raw_values) != n_classes:
            raise ValueError(
                f"Expected {n_classes} class SHAP arrays in list/tuple, got {len(raw_values)}."
            )
        normalized_list: list[np.ndarray] = []
        for item in raw_values:
            arr = np.asarray(item, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D array per class, got shape {arr.shape}.")
            normalized_list.append(arr)
        return np.stack(normalized_list, axis=-1).astype(np.float64, copy=False)

    arr = np.asarray(raw_values, dtype=np.float64)
    if arr.ndim == 3:
        if arr.shape[2] == n_classes:
            return arr
        if arr.shape[0] == n_classes and arr.shape[2] != n_classes:
            return np.moveaxis(arr, 0, -1).astype(np.float64, copy=False)
        raise ValueError(
            f"Cannot align 3D SHAP array of shape {arr.shape} to n_classes={n_classes}."
        )
    if arr.ndim == 2 and n_classes == 1:
        return arr[:, :, np.newaxis]
    raise ValueError(f"Unsupported SHAP raw_values shape {arr.shape} for n_classes={n_classes}.")


def normalize_expected_value(expected_value: Any, n_classes: int = 3) -> np.ndarray:
    """Normalize SHAP expected_value into a 1D float64 array of shape (n_classes,)."""
    arr = np.asarray(expected_value, dtype=np.float64).ravel()
    if arr.shape != (n_classes,):
        raise ValueError(
            f"Expected {n_classes} expected values, got shape {arr.shape} ({expected_value!r})."
        )
    return arr


def _extract_binary_positive_shap(
    estimator: Any,
    explainer: shap.TreeExplainer,
    X_df: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    """Extract positive-class (y == 1) SHAP matrix (n, p) and scalar expected value."""
    base_est = _unwrap_tree_estimator(estimator)
    classes = np.asarray(getattr(base_est, "classes_", [0, 1]), dtype=int)
    pos_matches = np.where(classes == 1)[0]
    pos_idx = int(pos_matches[0]) if len(pos_matches) > 0 else 1

    raw_sv = explainer.shap_values(X_df)
    raw_ev = explainer.expected_value

    if isinstance(raw_sv, (list, tuple)):
        sv_pos = np.asarray(raw_sv[pos_idx], dtype=np.float64)
        if sv_pos.ndim == 1:
            sv_pos = sv_pos.reshape(1, -1)
        ev_arr = np.asarray(raw_ev, dtype=np.float64).ravel()
        ev_pos = float(ev_arr[pos_idx] if len(ev_arr) > 1 else ev_arr[0])
        return sv_pos, ev_pos

    arr = np.asarray(raw_sv, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[2] == 2:
        sv_pos = arr[:, :, pos_idx]
        ev_arr = np.asarray(raw_ev, dtype=np.float64).ravel()
        ev_pos = float(ev_arr[pos_idx] if len(ev_arr) > 1 else ev_arr[0])
        return sv_pos, ev_pos

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim == 2:
        ev_arr = np.asarray(raw_ev, dtype=np.float64).ravel()
        ev_pos = float(ev_arr[pos_idx] if len(ev_arr) > 1 else ev_arr[0])
        return arr, ev_pos

    raise ValueError(f"Unexpected binary SHAP array shape {arr.shape}.")


def _prepare_background_sample(
    X_transformed: pd.DataFrame,
    background_data: pd.DataFrame | None = None,
    bg_size: int = 100,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Return a clean DataFrame background sample (default 100 reproducible rows)."""
    if background_data is not None:
        if isinstance(background_data, pd.DataFrame):
            return background_data.copy()
        cols = list(X_transformed.columns) if isinstance(X_transformed, pd.DataFrame) else None
        return pd.DataFrame(background_data, columns=cols)

    n_bg = min(bg_size, len(X_transformed))
    rng = np.random.default_rng(random_state)
    bg_idx = np.sort(rng.choice(len(X_transformed), size=n_bg, replace=False))
    if isinstance(X_transformed, pd.DataFrame):
        return X_transformed.iloc[bg_idx].copy()
    return pd.DataFrame(X_transformed[bg_idx])


def _get_cached_binary_explainers(
    model: OrdinalDiabetesClassifier | HierarchicalDiabetesClassifier,
    background_data: pd.DataFrame,
) -> tuple[shap.TreeExplainer, shap.TreeExplainer]:
    """Retrieve or build probability-space TreeExplainers for 2-stage binary decompositions."""
    bg_df = (
        background_data
        if isinstance(background_data, pd.DataFrame)
        else pd.DataFrame(background_data)
    )
    bg_sig = (
        bg_df.shape,
        float(bg_df.iloc[0, 0]) if len(bg_df) > 0 else 0.0,
        float(bg_df.iloc[-1, -1]) if len(bg_df) > 0 else 0.0,
    )

    for entry in _EXPLAINER_CACHE:
        if entry["model"] is model and entry["bg_sig"] == bg_sig:
            return entry["exp_a"], entry["exp_b"]

    if isinstance(model, OrdinalDiabetesClassifier) or (
        hasattr(model, "estimator_gt0_") and hasattr(model, "estimator_gt1_")
    ):
        est_a = _unwrap_tree_estimator(model.estimator_gt0_)
        est_b = _unwrap_tree_estimator(model.estimator_gt1_)
    elif isinstance(model, HierarchicalDiabetesClassifier) or (
        hasattr(model, "stage1_estimator_") and hasattr(model, "stage2_estimator_")
    ):
        est_a = _unwrap_tree_estimator(model.stage1_estimator_)
        est_b = _unwrap_tree_estimator(model.stage2_estimator_)
    else:
        raise TypeError(f"Unsupported binary-decomposition model type: {type(model).__name__}.")

    exp_a = shap.TreeExplainer(est_a, data=bg_df, model_output="probability")
    exp_b = shap.TreeExplainer(est_b, data=bg_df, model_output="probability")

    if len(_EXPLAINER_CACHE) >= _MAX_EXPLAINER_CACHE_SIZE:
        _EXPLAINER_CACHE.pop(0)
    _EXPLAINER_CACHE.append({"model": model, "bg_sig": bg_sig, "exp_a": exp_a, "exp_b": exp_b})
    return exp_a, exp_b


def _get_cached_voting_explainers(
    model: SoftVotingClassifier,
) -> list[tuple[float, Any, shap.TreeExplainer]]:
    """Retrieve or build tree_path_dependent TreeExplainers for each SoftVotingClassifier member."""
    for entry in _EXPLAINER_CACHE:
        if entry.get("model") is model and "voting_explainers" in entry:
            return entry["voting_explainers"]

    voting_explainers: list[tuple[float, Any, shap.TreeExplainer]] = []
    for weight, est in zip(model.weights_, model.estimators_):
        base_est = _unwrap_tree_estimator(est)
        exp = shap.TreeExplainer(base_est)
        voting_explainers.append((float(weight), est, exp))

    if len(_EXPLAINER_CACHE) >= _MAX_EXPLAINER_CACHE_SIZE:
        _EXPLAINER_CACHE.pop(0)
    _EXPLAINER_CACHE.append({"model": model, "voting_explainers": voting_explainers})
    return voting_explainers


def _get_cached_kernel_explainer(
    pipeline: Any,
    bg_raw: pd.DataFrame,
) -> shap.KernelExplainer:
    """Retrieve or build end-to-end probability-space KernelExplainer on 21 raw features."""
    bg_df = (
        bg_raw[RAW_FEATURE_COLS].copy()
        if isinstance(bg_raw, pd.DataFrame)
        else pd.DataFrame(bg_raw, columns=RAW_FEATURE_COLS)
    )
    bg_arr = bg_df.to_numpy(dtype=np.float64)
    bg_sig = (bg_arr.shape, float(bg_arr[0, 0]), float(bg_arr[-1, -1]))
    for entry in _EXPLAINER_CACHE:
        if entry.get("model") is pipeline and entry.get("kernel_bg_sig") == bg_sig:
            return entry["kernel_explainer"]

    def _predict_fn(arr: np.ndarray) -> np.ndarray:
        df = pd.DataFrame(arr, columns=RAW_FEATURE_COLS)
        return sanitize_proba(pipeline.predict_proba(df))

    ke = shap.KernelExplainer(_predict_fn, bg_arr, link="identity")
    if len(_EXPLAINER_CACHE) >= _MAX_EXPLAINER_CACHE_SIZE:
        _EXPLAINER_CACHE.pop(0)
    _EXPLAINER_CACHE.append({"model": pipeline, "kernel_bg_sig": bg_sig, "kernel_explainer": ke})
    return ke


def warm_shap_explainer(bundle: dict[str, Any]) -> None:
    """Pre-build and cache SHAP explainer objects from a loaded v1 or v2 model bundle."""
    if (
        bundle.get("model_version") == "v2"
        and "pipeline" in bundle
        and "shap_background_raw" in bundle
    ):
        if bundle.get("shap_space", "probability") == "probability":
            _get_cached_kernel_explainer(bundle["pipeline"], bundle["shap_background_raw"])
        return

    estimator = bundle.get("estimator")
    if estimator is None and "pipeline" in bundle:
        estimator = bundle["pipeline"][-1]
    bg = bundle["shap_background"]
    if isinstance(estimator, (OrdinalDiabetesClassifier, HierarchicalDiabetesClassifier)):
        _get_cached_binary_explainers(estimator, bg)
    else:
        unwrapped = _unwrap_tree_estimator(estimator)
        if isinstance(unwrapped, SoftVotingClassifier):
            _get_cached_voting_explainers(unwrapped)


def compute_ordinal_shap_diagnostics(
    model: OrdinalDiabetesClassifier,
    X_sample: pd.DataFrame,
    shap_3d: np.ndarray,
    expected_values: np.ndarray,
) -> dict[str, float]:
    """Verify binary/3-class additivity and Frank-Hall non-monotonicity rate."""
    est_gt0 = _unwrap_tree_estimator(model.estimator_gt0_)
    est_gt1 = _unwrap_tree_estimator(model.estimator_gt1_)
    classes0 = np.asarray(getattr(est_gt0, "classes_", [0, 1]), dtype=int)
    classes1 = np.asarray(getattr(est_gt1, "classes_", [0, 1]), dtype=int)
    pos0 = int(np.where(classes0 == 1)[0][0]) if 1 in classes0 else 1
    pos1 = int(np.where(classes1 == 1)[0][0]) if 1 in classes1 else 1

    p_gt0 = np.asarray(est_gt0.predict_proba(X_sample), dtype=np.float64)[:, pos0]
    p_gt1 = np.asarray(est_gt1.predict_proba(X_sample), dtype=np.float64)[:, pos1]
    unclipped = np.column_stack([1.0 - p_gt0, p_gt0 - p_gt1, p_gt1])

    reconstructed = expected_values.reshape(1, 3) + shap_3d.sum(axis=1)
    unclipped_err = float(np.max(np.abs(reconstructed - unclipped)))

    non_mono_mask = p_gt0 < p_gt1
    non_mono_count = int(non_mono_mask.sum())
    non_mono_frac = float(np.mean(non_mono_mask))

    model_proba = np.asarray(model.predict_proba(X_sample), dtype=np.float64)
    mono_mask = ~non_mono_mask
    mono_err = (
        float(np.max(np.abs(reconstructed[mono_mask] - model_proba[mono_mask])))
        if np.any(mono_mask)
        else 0.0
    )
    mean_pred_diff = float(np.mean(np.abs(reconstructed - model_proba)))

    return {
        "n_samples": float(len(X_sample)),
        "non_monotonic_count": float(non_mono_count),
        "non_monotonic_fraction": non_mono_frac,
        "unclipped_max_additivity_error": unclipped_err,
        "monotonic_rows_max_additivity_error": mono_err,
        "mean_abs_diff_vs_predict_proba": mean_pred_diff,
    }


def compute_tree_shap(
    model: Any,
    X_transformed: pd.DataFrame,
    background_data: pd.DataFrame | None = None,
    max_samples: int = 1500,
    random_state: int = RANDOM_STATE,
    verify_diagnostics: bool = True,
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Compute canonical 3-class SHAP attributions (n, p, 3), expected_values (3,), and sample."""
    X_df = X_transformed if isinstance(X_transformed, pd.DataFrame) else pd.DataFrame(X_transformed)

    if max_samples is not None and len(X_df) > max_samples:
        rng = np.random.default_rng(random_state)
        sample_idx = np.sort(rng.choice(len(X_df), size=max_samples, replace=False))
        X_sample = X_df.iloc[sample_idx].copy()
    else:
        X_sample = X_df.copy()

    bg = _prepare_background_sample(
        X_df,
        background_data=background_data,
        bg_size=100,
        random_state=random_state,
    )

    if isinstance(model, OrdinalDiabetesClassifier) or (
        hasattr(model, "estimator_gt0_") and hasattr(model, "estimator_gt1_")
    ):
        exp_gt0, exp_gt1 = _get_cached_binary_explainers(model, bg)
        sv_gt0, ev_gt0 = _extract_binary_positive_shap(model.estimator_gt0_, exp_gt0, X_sample)
        sv_gt1, ev_gt1 = _extract_binary_positive_shap(model.estimator_gt1_, exp_gt1, X_sample)

        # Frank & Hall exact additive decomposition:
        # P(y=0) = 1 - P(y>0), P(y=1) = P(y>0) - P(y>1), P(y=2) = P(y>1)
        shap_0 = -sv_gt0
        shap_1 = sv_gt0 - sv_gt1
        shap_2 = sv_gt1
        shap_3d = np.stack([shap_0, shap_1, shap_2], axis=-1).astype(np.float64)
        expected_values = np.array([1.0 - ev_gt0, ev_gt0 - ev_gt1, ev_gt1], dtype=np.float64)

        if verify_diagnostics:
            diag = compute_ordinal_shap_diagnostics(model, X_sample, shap_3d, expected_values)
            LOGGER.info(
                "Ordinal SHAP diagnostics: n=%d, unclipped_max_err=%.2e, "
                "monotonic_max_err=%.2e, non_monotonic=%.4f%% (%d/%d)",
                int(diag["n_samples"]),
                diag["unclipped_max_additivity_error"],
                diag["monotonic_rows_max_additivity_error"],
                100.0 * diag["non_monotonic_fraction"],
                int(diag["non_monotonic_count"]),
                int(diag["n_samples"]),
            )
        return shap_3d, expected_values, X_sample

    if isinstance(model, HierarchicalDiabetesClassifier) or (
        hasattr(model, "stage1_estimator_") and hasattr(model, "stage2_estimator_")
    ):
        exp_s1, exp_s2 = _get_cached_binary_explainers(model, bg)
        sv_risk, ev_risk = _extract_binary_positive_shap(model.stage1_estimator_, exp_s1, X_sample)
        sv_2r, ev_2r = _extract_binary_positive_shap(model.stage2_estimator_, exp_s2, X_sample)

        # Exact Aumann-Shapley path-integral decomposition of product P(y>0) * P(y=2|y>0)
        p_risk = ev_risk + sv_risk.sum(axis=1)
        p_2r = ev_2r + sv_2r.sum(axis=1)
        w_risk = (ev_2r + 0.5 * (p_2r - ev_2r))[:, np.newaxis]
        w_2r = (ev_risk + 0.5 * (p_risk - ev_risk))[:, np.newaxis]

        shap_0 = -sv_risk
        shap_2 = w_risk * sv_risk + w_2r * sv_2r
        shap_1 = -shap_0 - shap_2
        shap_3d = np.stack([shap_0, shap_1, shap_2], axis=-1).astype(np.float64)
        expected_values = np.array(
            [1.0 - ev_risk, ev_risk * (1.0 - ev_2r), ev_risk * ev_2r],
            dtype=np.float64,
        )
        return shap_3d, expected_values, X_sample

    unwrapped = _unwrap_tree_estimator(model)
    if isinstance(unwrapped, SoftVotingClassifier) or (
        hasattr(unwrapped, "estimators_") and hasattr(unwrapped, "weights_")
    ):
        n_classes = len(CLASS_IDS)
        n_samples, n_features = X_sample.shape
        shap_3d = np.zeros((n_samples, n_features, n_classes), dtype=np.float64)
        expected_values = np.zeros(n_classes, dtype=np.float64)

        for weight, est, explainer in _get_cached_voting_explainers(unwrapped):
            sv_raw = normalize_shap_values(explainer.shap_values(X_sample), n_classes=n_classes)
            p_base = np.asarray(est.predict_proba(bg), dtype=np.float64).mean(axis=0)
            p_sample = np.asarray(est.predict_proba(X_sample), dtype=np.float64)

            # Rescale log-odds TreeSHAP per (sample, class) into probability space
            # so sum_j phi_j == P(x) - E[P(bg)] holds exactly for each member.
            sv_prob = np.zeros_like(sv_raw, dtype=np.float64)
            margin_sum = sv_raw.sum(axis=1)  # (n_samples, n_classes)
            delta_p = p_sample - p_base.reshape(1, n_classes)
            nonzero = np.abs(margin_sum) > 1e-12
            scale = np.zeros_like(margin_sum, dtype=np.float64)
            scale[nonzero] = delta_p[nonzero] / margin_sum[nonzero]
            sv_prob = sv_raw * scale[:, np.newaxis, :]

            shap_3d += weight * sv_prob
            expected_values += weight * p_base

        return shap_3d, expected_values, X_sample

    explainer = shap.TreeExplainer(unwrapped)
    shap_3d = normalize_shap_values(explainer.shap_values(X_sample), n_classes=len(CLASS_IDS))
    expected_values = normalize_expected_value(explainer.expected_value, n_classes=len(CLASS_IDS))
    return shap_3d, expected_values, X_sample


def plot_shap_global_bar(
    shap_3d: np.ndarray,
    feature_names: list[str],
    save_path: Path,
    top_n: int = 15,
) -> pd.DataFrame:
    """Plot stacked multi-class mean |SHAP| bar chart for top_n features and return summary."""
    mean_abs = np.mean(np.abs(shap_3d), axis=0)  # (p, 3)
    df = pd.DataFrame(
        {
            "feature": list(feature_names),
            "mean_abs_class0": mean_abs[:, 0],
            "mean_abs_class1": mean_abs[:, 1],
            "mean_abs_class2": mean_abs[:, 2],
            "total_mean_abs": mean_abs.sum(axis=1),
        }
    )
    df = df.sort_values("total_mean_abs", ascending=False).reset_index(drop=True)
    top_df = df.head(top_n).copy()

    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    y_pos = np.arange(len(top_df))
    colors = ["#4C72B0", "#DD8452", "#C44E52"]
    left = np.zeros(len(top_df), dtype=np.float64)

    for cls_idx, color in zip(CLASS_IDS, colors):
        vals = top_df[f"mean_abs_class{cls_idx}"].to_numpy(dtype=np.float64)
        ax.barh(
            y_pos,
            vals,
            left=left,
            color=color,
            label=f"Class {cls_idx}: {CLASS_LABELS[cls_idx]}",
            alpha=0.92,
        )
        left += vals

    for idx, total_val in enumerate(left):
        ax.text(
            total_val + left.max() * 0.012,
            idx,
            f"{total_val:.4f}",
            va="center",
            fontsize=8.5,
            color="#222222",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(top_df["feature"])
    ax.invert_yaxis()
    ax.set_xlim(0.0, left.max() * 1.15 if len(left) > 0 else 1.0)
    ax.set_xlabel("Stacked Mean |SHAP Value| (Probability Space)")
    ax.set_title(f"Global Feature Importance — Top {top_n} Features (Multi-Class Mean |SHAP|)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return df


def plot_shap_beeswarm_per_class(
    shap_3d: np.ndarray,
    X_sample: pd.DataFrame,
    save_dir: Path = FIGURES_DIR,
    max_display: int = 15,
) -> list[Path]:
    """Render and save per-class SHAP beeswarm plots (shap_beeswarm_class0/1/2.png)."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    feature_names = list(X_sample.columns)
    data_vals = X_sample.to_numpy(dtype=np.float64)
    saved_paths: list[Path] = []

    for cls_idx in CLASS_IDS:
        expl = shap.Explanation(
            values=shap_3d[:, :, cls_idx],
            data=data_vals,
            feature_names=feature_names,
        )
        fig = plt.figure(figsize=(10.5, 7.2))
        shap.plots.beeswarm(expl, max_display=max_display, show=False)
        ax = plt.gca()
        ax.set_title(f"SHAP Beeswarm — Class {cls_idx}: {CLASS_LABELS[cls_idx]}", pad=12)
        ax.set_xlabel("SHAP Value (Impact on Predicted Class Probability)")
        out_path = save_dir / f"shap_beeswarm_class{cls_idx}.png"
        fig = plt.gcf()
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths


def plot_shap_dependence(
    shap_3d: np.ndarray,
    X_sample: pd.DataFrame,
    top_features: list[str],
    class_idx: int = 2,
    prefix: str = "shap_dependence",
    save_dir: Path = FIGURES_DIR,
) -> list[Path]:
    """Render and save SHAP dependence plots for top_features on the requested class."""
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    sv_cls = shap_3d[:, :, class_idx]
    class_tag = f"class{class_idx}"

    for rank, feat in enumerate(top_features, start=1):
        fig, ax = plt.subplots(figsize=(8.2, 5.4))
        shap.dependence_plot(
            feat,
            sv_cls,
            X_sample,
            interaction_index="auto",
            show=False,
            ax=ax,
        )
        ax.set_title(f"SHAP Dependence — {feat} (Class {class_idx}: {CLASS_LABELS[class_idx]})")
        ax.set_ylabel(f"SHAP Value for {feat}")
        ax.grid(alpha=0.25, linestyle="--")

        if class_tag in prefix:
            filename = f"{prefix}_top{rank}.png"
        else:
            filename = f"{prefix}_{class_tag}_top{rank}.png"
        out_path = save_dir / filename
        fig.tight_layout()
        fig.savefig(out_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(out_path)

    return saved_paths


def plot_shap_waterfall(
    shap_3d: np.ndarray,
    expected_values: np.ndarray,
    X_sample: pd.DataFrame,
    row_idx: int,
    class_idx: int,
    title: str,
    save_path: Path,
    max_display: int = 12,
) -> Path:
    """Render and save a local SHAP waterfall plot for a single sample and class."""
    expl = shap.Explanation(
        values=shap_3d[row_idx, :, class_idx],
        base_values=float(expected_values[class_idx]),
        data=X_sample.iloc[row_idx].to_numpy(dtype=np.float64),
        feature_names=list(X_sample.columns),
    )
    fig = plt.figure(figsize=(10.2, 6.8))
    shap.plots.waterfall(expl, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.02)
    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def compute_permutation_importance_comparison(
    pipeline: Pipeline | Any,
    X_eval: pd.DataFrame,
    y_eval: pd.Series | np.ndarray,
    shap_3d: np.ndarray,
    feature_names: list[str],
    sample_size: int = 15000,
    random_state: int = RANDOM_STATE,
    n_repeats: int = 5,
    n_jobs: int = -1,
) -> pd.DataFrame:
    """Compare Macro-F1 permutation importance on transformed features vs SHAP rankings."""
    y_arr = np.asarray(y_eval, dtype=int)
    if len(X_eval) > sample_size:
        splitter = StratifiedShuffleSplit(
            n_splits=1, train_size=sample_size, random_state=random_state
        )
        sub_idx, _ = next(splitter.split(X_eval, y_arr))
        X_sub = X_eval.iloc[sub_idx].copy()
        y_sub = y_arr[sub_idx]
    else:
        X_sub = X_eval.copy()
        y_sub = y_arr

    if isinstance(pipeline, Pipeline) and len(pipeline.steps) >= 2:
        X_sub_trans = pipeline[:-1].transform(X_sub)
        estimator = pipeline[-1]
    else:
        X_sub_trans = X_sub
        estimator = pipeline

    if not isinstance(X_sub_trans, pd.DataFrame):
        X_sub_trans = pd.DataFrame(X_sub_trans, columns=feature_names)
    else:
        X_sub_trans = X_sub_trans[list(feature_names)]

    perm = permutation_importance(
        estimator,
        X_sub_trans,
        y_sub,
        scoring="f1_macro",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=n_jobs,
    )

    mean_abs = np.mean(np.abs(shap_3d), axis=0)  # (p, 3)
    if mean_abs.shape[0] != len(feature_names):
        raise ValueError(
            f"SHAP feature count ({mean_abs.shape[0]}) != feature_names ({len(feature_names)})."
        )

    df = pd.DataFrame(
        {
            "feature": list(feature_names),
            "is_engineered": [col in ENGINEERED_COLS for col in feature_names],
            "mean_abs_shap_all": mean_abs.mean(axis=1),
            "total_abs_shap_sum": mean_abs.sum(axis=1),
            "mean_abs_shap_class0": mean_abs[:, 0],
            "mean_abs_shap_class1": mean_abs[:, 1],
            "mean_abs_shap_class2": mean_abs[:, 2],
            "perm_importance_mean": perm.importances_mean.astype(np.float64),
            "perm_importance_std": perm.importances_std.astype(np.float64),
        }
    )

    df["shap_rank"] = df["mean_abs_shap_all"].rank(ascending=False, method="min").astype(int)
    df["shap_rank_class1"] = (
        df["mean_abs_shap_class1"].rank(ascending=False, method="min").astype(int)
    )
    df["shap_rank_class2"] = (
        df["mean_abs_shap_class2"].rank(ascending=False, method="min").astype(int)
    )
    df["perm_rank"] = df["perm_importance_mean"].rank(ascending=False, method="min").astype(int)
    df["rank_diff"] = df["shap_rank"] - df["perm_rank"]

    return df.sort_values("shap_rank", ascending=True).reset_index(drop=True)


def plot_feature_importance_comparison(
    comp_df: pd.DataFrame,
    save_path: Path,
    top_n: int = 15,
) -> Path:
    """Plot side-by-side comparison of SHAP importance vs Macro-F1 Permutation Importance."""
    top_df = comp_df.nsmallest(top_n, "shap_rank").copy()

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.2), sharey=True)
    y_pos = np.arange(len(top_df))

    # Panel 1: Mean |SHAP|
    shap_vals = top_df["total_abs_shap_sum"].to_numpy(dtype=np.float64)
    bar_colors = ["#DD8452" if eng else "#4C72B0" for eng in top_df["is_engineered"]]
    axes[0].barh(y_pos, shap_vals, color=bar_colors, alpha=0.9)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(top_df["feature"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Stacked Mean |SHAP Value| (Probability Space)")
    axes[0].set_title("TreeSHAP Global Importance")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    # Panel 2: Permutation Importance (Macro-F1 drop)
    perm_vals = top_df["perm_importance_mean"].to_numpy(dtype=np.float64)
    perm_stds = top_df["perm_importance_std"].to_numpy(dtype=np.float64)
    axes[1].barh(
        y_pos,
        perm_vals,
        xerr=perm_stds,
        color=bar_colors,
        alpha=0.9,
        ecolor="#333333",
        capsize=3,
    )
    axes[1].axvline(0.0, color="#333333", linewidth=0.9)
    axes[1].set_xlabel("Macro-F1 Drop on Permutation (± 1 SD)")
    axes[1].set_title("Permutation Importance (Macro-F1)")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    for idx, rank_p in enumerate(top_df["perm_rank"]):
        x_txt = max(perm_vals[idx] + perm_stds[idx], 0.0) + max(perm_vals.max(), 1e-4) * 0.02
        axes[1].text(x_txt, idx, f"#{rank_p}", va="center", fontsize=8.5, color="#222222")

    spearman = float(comp_df["shap_rank"].corr(comp_df["perm_rank"], method="spearman"))
    fig.suptitle(
        f"SHAP vs Permutation Importance (Top {top_n} Features; "
        f"All-26 Spearman ρ = {spearman:.3f}; Orange = Engineered)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def _explain_v2_single_row(
    bundle: dict[str, Any],
    row_df: pd.DataFrame,
) -> dict[str, Any]:
    """Honest tiered local explanation for V2 pipelines (end-to-end probability SHAP or labeled log-odds)."""
    pipeline = bundle["pipeline"]
    proba = sanitize_proba(pipeline.predict_proba(row_df))[0]
    decision_rule = bundle["decision_rule"]
    pred_class = int(apply_decision_rule(proba.reshape(1, 3), decision_rule)[0])
    shap_space = str(bundle.get("shap_space", "probability"))

    if shap_space == "probability":
        bg_raw = bundle["shap_background_raw"]
        nsamples = int(bundle.get("shap_kernel_nsamples", 256))
        ke = _get_cached_kernel_explainer(pipeline, bg_raw)
        raw_arr = row_df[RAW_FEATURE_COLS].to_numpy(dtype=np.float64)
        sv = ke.shap_values(raw_arr, nsamples=nsamples, l1_reg=False, silent=True)
        shap_3d = normalize_shap_values(sv, n_classes=len(CLASS_IDS))
        expected_values = normalize_expected_value(ke.expected_value, n_classes=len(CLASS_IDS))
        shap_row = shap_3d[0]  # (21, 3)
        feature_names = list(RAW_FEATURE_COLS)
        row_vals = raw_arr[0]
        # Build transformed KPI row using v1 engineer if preprocessor doesn't output all v1 cols
        if "preprocessor" in bundle:
            transformed_row = bundle["preprocessor"].transform(row_df).iloc[0]
        else:
            from data_mining.features import DiabetesFeatureEngineer

            transformed_row = DiabetesFeatureEngineer().fit_transform(row_df).iloc[0]
    else:
        # Tier C: Explicit labeled native CatBoost margin / log-odds TreeSHAP (NEVER multiplied by 100 as %!)
        from catboost import Pool

        member = pipeline.members[0]
        X_t = member.preprocessor.transform(row_df)
        est = member.estimators[0]
        pool = Pool(X_t, cat_features=member.cat_cols) if member.cat_cols else Pool(X_t)
        raw_sv = np.asarray(est.get_feature_importance(pool, type="ShapValues"), dtype=np.float64)
        # MultiClass CatBoost returns shape (1, 3, p + 1) -> transpose to (p, 3) and expected (3,)
        if raw_sv.ndim == 3 and raw_sv.shape[1] == 3:
            shap_row = raw_sv[0, :, :-1].T
            expected_values = raw_sv[0, :, -1]
        else:
            raise ValueError(f"Unexpected native CatBoost ShapValues shape: {raw_sv.shape}")
        feature_names = list(X_t.columns)
        row_vals = X_t.iloc[0].to_numpy(dtype=np.float64, copy=False)
        transformed_row = X_t.iloc[0]

    explanations = {
        cls_idx: shap.Explanation(
            values=shap_row[:, cls_idx],
            base_values=float(expected_values[cls_idx]),
            data=row_vals,
            feature_names=feature_names,
        )
        for cls_idx in CLASS_IDS
    }

    return {
        "probabilities": [float(proba[0]), float(proba[1]), float(proba[2])],
        "predicted_class": pred_class,
        "expected_values": [
            float(expected_values[0]),
            float(expected_values[1]),
            float(expected_values[2]),
        ],
        "shap_values": shap_row,
        "feature_names": feature_names,
        "transformed_row": transformed_row,
        "explanations": explanations,
        "shap_space": shap_space,
        "decision_rule": decision_rule,
    }


def explain_single_row(
    bundle: dict[str, Any],
    X_raw_row_df: pd.DataFrame | pd.Series | dict[str, Any],
) -> dict[str, Any]:
    """Compute local 3-class probabilities, polymorphic decision, and honest SHAP explanations."""
    raw_cols = list(bundle.get("raw_feature_cols", RAW_FEATURE_COLS))
    if isinstance(X_raw_row_df, pd.DataFrame):
        row_df = X_raw_row_df[raw_cols].iloc[[0]].copy()
    elif isinstance(X_raw_row_df, pd.Series):
        row_df = pd.DataFrame([X_raw_row_df.to_dict()])[raw_cols]
    elif isinstance(X_raw_row_df, dict):
        row_df = pd.DataFrame([X_raw_row_df])[raw_cols]
    else:
        raise TypeError(f"Unsupported input type for X_raw_row_df: {type(X_raw_row_df).__name__}")

    if (
        bundle.get("model_version") == "v2"
        and "pipeline" in bundle
        and "shap_background_raw" in bundle
    ):
        return _explain_v2_single_row(bundle, row_df)

    preprocessor = bundle["preprocessor"]
    estimator = bundle.get("estimator")
    if estimator is None:
        estimator = bundle["pipeline"][-1]
    bg = bundle["shap_background"]

    X_trans = preprocessor.transform(row_df)
    if not isinstance(X_trans, pd.DataFrame):
        feature_names = list(bundle["feature_names"])
        X_trans = pd.DataFrame(X_trans, columns=feature_names)
    else:
        feature_names = list(X_trans.columns)

    proba = np.asarray(estimator.predict_proba(X_trans), dtype=np.float64)[0]
    if "decision_rule" in bundle:
        decision_rule = bundle["decision_rule"]
        pred_class = int(apply_decision_rule(proba.reshape(1, 3), decision_rule)[0])
    else:
        multipliers = np.asarray(
            bundle.get("multipliers", getattr(estimator, "multipliers", (1.0, 1.0, 1.0))),
            dtype=np.float64,
        )
        decision_rule = {
            "type": "multiplier",
            "class_order": list(CLASS_IDS),
            "multipliers": [float(x) for x in multipliers],
        }
        est_classes = np.asarray(getattr(estimator, "classes_", CLASS_IDS), dtype=int)
        pred_class = int(est_classes[int(np.argmax(proba * multipliers))])

    shap_3d, expected_values, _ = compute_tree_shap(
        estimator,
        X_trans,
        background_data=bg,
        max_samples=1,
        verify_diagnostics=False,
    )
    shap_row = shap_3d[0]  # (p, 3)
    row_vals = X_trans.iloc[0].to_numpy(dtype=np.float64)

    explanations = {
        cls_idx: shap.Explanation(
            values=shap_row[:, cls_idx],
            base_values=float(expected_values[cls_idx]),
            data=row_vals,
            feature_names=feature_names,
        )
        for cls_idx in CLASS_IDS
    }

    return {
        "probabilities": [float(proba[0]), float(proba[1]), float(proba[2])],
        "predicted_class": pred_class,
        "expected_values": [
            float(expected_values[0]),
            float(expected_values[1]),
            float(expected_values[2]),
        ],
        "shap_values": shap_row,
        "feature_names": feature_names,
        "transformed_row": X_trans.iloc[0],
        "explanations": explanations,
        "shap_space": str(bundle.get("shap_space", "probability")),
        "decision_rule": decision_rule,
    }
