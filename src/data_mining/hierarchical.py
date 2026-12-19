"""Three-class decision architectures: threshold adjustment, hierarchical, ordinal, and OvR."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.validation import check_is_fitted

from data_mining.config import CLASS_IDS, N_SPLITS, RANDOM_STATE
from data_mining.evaluate import apply_class_multipliers, compute_metrics
from data_mining.imbalance import SampleWeightClassifier


def _normalize_proba_rows(proba: np.ndarray) -> np.ndarray:
    """Clip probabilities to non-negative values and normalize each row to sum to 1.0."""
    arr = np.clip(np.asarray(proba, dtype=np.float64), 0.0, None)
    row_sums = arr.sum(axis=1, keepdims=True)
    n_classes = arr.shape[1]
    uniform = np.full_like(arr, 1.0 / max(n_classes, 1))
    return np.where(row_sums > 0.0, arr / np.where(row_sums > 0.0, row_sums, 1.0), uniform)


def _extract_positive_proba(estimator: Any, X: Any) -> np.ndarray:
    """Return P(y == 1 | X) from a fitted binary classifier regardless of class column order."""
    proba = np.asarray(estimator.predict_proba(X), dtype=np.float64)
    classes = np.asarray(getattr(estimator, "classes_", [0, 1]), dtype=int)
    pos_matches = np.where(classes == 1)[0]
    if len(pos_matches) == 0:
        return np.zeros(len(proba), dtype=np.float64)
    return proba[:, int(pos_matches[0])]


def _copy_feature_metadata(source: Any, target: Any) -> None:
    """Propagate scikit-learn input feature metadata from a fitted sub-estimator."""
    if hasattr(source, "n_features_in_"):
        target.n_features_in_ = source.n_features_in_
    if hasattr(source, "feature_names_in_"):
        target.feature_names_in_ = source.feature_names_in_


def _clone_binary_estimator(
    base_estimator: BaseEstimator | None,
    class_weight: str | dict[int, float] | None = None,
    random_state: int = RANDOM_STATE,
) -> BaseEstimator:
    """Clone an estimator for binary subtasks and apply binary class weighting safely."""
    if base_estimator is None:
        est: BaseEstimator = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
        )
    else:
        est = clone(base_estimator)
        # Avoid leaking 3-class sample weight mappings into binary sub-models.
        if isinstance(est, SampleWeightClassifier):
            est = clone(est.estimator)

    params = est.get_params(deep=False)
    if params.get("objective") in ("multiclass", "multiclassova"):
        est.set_params(objective="binary")
    if "num_class" in params and params.get("num_class") is not None:
        est.set_params(num_class=None)
    if params.get("eval_metric") == "mlogloss":
        est.set_params(eval_metric="logloss")
    if params.get("loss_function") == "MultiClass":
        est.set_params(loss_function="Logloss")

    if class_weight is not None:
        if "class_weight" in params:
            est.set_params(class_weight=class_weight)
        elif "auto_class_weights" in params and class_weight == "balanced":
            est.set_params(auto_class_weights="Balanced")
        else:
            est = SampleWeightClassifier(estimator=est, class_weight=class_weight)

    return est


class ThresholdAdjustedClassifier(ClassifierMixin, BaseEstimator):
    """Post-hoc class-multiplier wrapper predicting argmax_c(w_c * p_c)."""

    def __init__(
        self,
        estimator: BaseEstimator,
        multipliers: tuple[float, ...] | list[float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.estimator = estimator
        self.multipliers = multipliers

    def fit(self, X: Any, y: Any) -> ThresholdAdjustedClassifier:
        """Fit a cloned base estimator on training data."""
        y_arr = np.asarray(y, dtype=int)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y_arr)
        self.classes_ = np.asarray(
            getattr(self.estimator_, "classes_", np.unique(y_arr)), dtype=int
        )
        _copy_feature_metadata(self.estimator_, self)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return base calibrated or uncalibrated class probabilities."""
        check_is_fitted(self, "estimator_")
        return _normalize_proba_rows(self.estimator_.predict_proba(X))

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels using argmax_c(multipliers[c] * p_c)."""
        proba = self.predict_proba(X)
        weights = np.asarray(self.multipliers, dtype=np.float64).reshape(1, -1)
        if weights.shape[1] != proba.shape[1]:
            raise ValueError(f"Expected {proba.shape[1]} multipliers, got {weights.shape[1]}.")
        return self.classes_[np.argmax(proba * weights, axis=1)]


class HierarchicalDiabetesClassifier(ClassifierMixin, BaseEstimator):
    """Two-stage hierarchical classifier: Stage 1 (0 vs 1+2), Stage 2 (1 vs 2 on y > 0)."""

    def __init__(
        self,
        stage1_estimator: BaseEstimator | None = None,
        stage2_estimator: BaseEstimator | None = None,
        stage1_class_weight: str | dict[int, float] | None = None,
        stage2_class_weight: str | dict[int, float] | None = None,
        multipliers: tuple[float, ...] | list[float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.stage1_estimator = stage1_estimator
        self.stage2_estimator = stage2_estimator
        self.stage1_class_weight = stage1_class_weight
        self.stage2_class_weight = stage2_class_weight
        self.multipliers = multipliers

    def fit(self, X: Any, y: Any) -> HierarchicalDiabetesClassifier:
        """Fit Stage 1 on all samples (0 vs 1+2) and Stage 2 strictly on y > 0 (1 vs 2)."""
        y_arr = np.asarray(y, dtype=int)
        observed = set(np.unique(y_arr).tolist())
        if not set(CLASS_IDS).issubset(observed):
            raise ValueError(f"Expected all classes {CLASS_IDS}, found {sorted(observed)}.")

        self.classes_ = np.asarray(CLASS_IDS, dtype=int)

        y_stage1 = (y_arr > 0).astype(int)
        self.stage1_estimator_ = _clone_binary_estimator(
            self.stage1_estimator,
            class_weight=self.stage1_class_weight,
        )
        self.stage1_estimator_.fit(X, y_stage1)

        risk_mask = y_arr > 0
        X_risk = X.iloc[risk_mask] if hasattr(X, "iloc") else X[risk_mask]
        y_stage2 = (y_arr[risk_mask] == 2).astype(int)
        stage2_proto = (
            self.stage2_estimator if self.stage2_estimator is not None else self.stage1_estimator
        )
        self.stage2_estimator_ = _clone_binary_estimator(
            stage2_proto,
            class_weight=self.stage2_class_weight,
        )
        self.stage2_estimator_.fit(X_risk, y_stage2)

        _copy_feature_metadata(self.stage1_estimator_, self)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return [p0, (1 - p0) * p(1|y>0), (1 - p0) * p(2|y>0)] row-normalized to 1."""
        check_is_fitted(self, ["stage1_estimator_", "stage2_estimator_"])
        p_risk = np.clip(_extract_positive_proba(self.stage1_estimator_, X), 0.0, 1.0)
        p0 = 1.0 - p_risk
        p2_given_risk = np.clip(_extract_positive_proba(self.stage2_estimator_, X), 0.0, 1.0)
        p1_given_risk = 1.0 - p2_given_risk

        probs = np.column_stack([p0, p_risk * p1_given_risk, p_risk * p2_given_risk])
        return _normalize_proba_rows(probs)

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels using class probability multipliers."""
        proba = self.predict_proba(X)
        weights = np.asarray(self.multipliers, dtype=np.float64).reshape(1, -1)
        return self.classes_[np.argmax(proba * weights, axis=1)]


class OrdinalDiabetesClassifier(ClassifierMixin, BaseEstimator):
    """Frank & Hall (2001) ordinal decomposition using binary tasks y > 0 and y > 1."""

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        estimator_gt1: BaseEstimator | None = None,
        class_weight_gt0: str | dict[int, float] | None = None,
        class_weight_gt1: str | dict[int, float] | None = None,
        multipliers: tuple[float, ...] | list[float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.estimator = estimator
        self.estimator_gt1 = estimator_gt1
        self.class_weight_gt0 = class_weight_gt0
        self.class_weight_gt1 = class_weight_gt1
        self.multipliers = multipliers

    def fit(self, X: Any, y: Any) -> OrdinalDiabetesClassifier:
        """Fit binary classifiers for (y > 0) and (y > 1)."""
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.asarray(CLASS_IDS, dtype=int)

        y_gt0 = (y_arr > 0).astype(int)
        y_gt1 = (y_arr > 1).astype(int)

        self.estimator_gt0_ = _clone_binary_estimator(
            self.estimator,
            class_weight=self.class_weight_gt0,
        )
        self.estimator_gt0_.fit(X, y_gt0)

        proto_gt1 = self.estimator_gt1 if self.estimator_gt1 is not None else self.estimator
        self.estimator_gt1_ = _clone_binary_estimator(
            proto_gt1,
            class_weight=self.class_weight_gt1,
        )
        self.estimator_gt1_.fit(X, y_gt1)

        _copy_feature_metadata(self.estimator_gt0_, self)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Compute [1 - p_gt0, max(0, p_gt0 - p_gt1), p_gt1] and normalize rows to sum to 1."""
        check_is_fitted(self, ["estimator_gt0_", "estimator_gt1_"])
        p_gt0 = np.clip(_extract_positive_proba(self.estimator_gt0_, X), 0.0, 1.0)
        p_gt1 = np.clip(_extract_positive_proba(self.estimator_gt1_, X), 0.0, 1.0)

        p0 = np.clip(1.0 - p_gt0, 0.0, 1.0)
        p1 = np.maximum(0.0, p_gt0 - p_gt1)
        p2 = p_gt1
        return _normalize_proba_rows(np.column_stack([p0, p1, p2]))

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels using class probability multipliers."""
        proba = self.predict_proba(X)
        weights = np.asarray(self.multipliers, dtype=np.float64).reshape(1, -1)
        return self.classes_[np.argmax(proba * weights, axis=1)]


class OneVsRestThresholdClassifier(ClassifierMixin, BaseEstimator):
    """One-vs-Rest binary decomposition over classes {0, 1, 2} with multiplier support."""

    def __init__(
        self,
        estimator: BaseEstimator | None = None,
        class_weight: str | dict[int, float] | None = None,
        multipliers: tuple[float, ...] | list[float] = (1.0, 1.0, 1.0),
    ) -> None:
        self.estimator = estimator
        self.class_weight = class_weight
        self.multipliers = multipliers

    def fit(self, X: Any, y: Any) -> OneVsRestThresholdClassifier:
        """Fit three binary OvR classifiers for y == 0, y == 1, and y == 2."""
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.asarray(CLASS_IDS, dtype=int)
        self.estimators_: list[BaseEstimator] = []

        for cls_id in self.classes_:
            y_bin = (y_arr == cls_id).astype(int)
            est = _clone_binary_estimator(self.estimator, class_weight=self.class_weight)
            est.fit(X, y_bin)
            self.estimators_.append(est)

        _copy_feature_metadata(self.estimators_[0], self)
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Stack positive OvR probabilities and row-normalize to sum to 1.0."""
        check_is_fitted(self, "estimators_")
        pos_cols = [np.clip(_extract_positive_proba(est, X), 0.0, 1.0) for est in self.estimators_]
        return _normalize_proba_rows(np.column_stack(pos_cols))

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels using class probability multipliers."""
        proba = self.predict_proba(X)
        weights = np.asarray(self.multipliers, dtype=np.float64).reshape(1, -1)
        return self.classes_[np.argmax(proba * weights, axis=1)]


def _fast_macro_f1_3class(y_true_arr: np.ndarray, y_pred_arr: np.ndarray) -> float:
    """Exact 3-class Macro-F1 via vectorized np.bincount (14x faster than sklearn f1_score)."""
    cm = np.bincount(y_true_arr * 3 + y_pred_arr, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    denom = 2.0 * tp + fp + fn
    f1s = np.where(denom > 0.0, 2.0 * tp / np.where(denom > 0.0, denom, 1.0), 0.0)
    return float(np.mean(f1s))


def fast_optimize_thresholds(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    n_restarts: int = 15,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, dict[str, float]]:
    """Vectorized equivalent of evaluate.optimize_thresholds maximizing 3-class Macro-F1."""
    y_arr = np.asarray(y_true, dtype=int)
    proba = np.asarray(y_proba, dtype=np.float64)
    rng = np.random.default_rng(random_state)

    def _score_weights(w1: float, w2: float) -> float:
        if w1 <= 0.0 or w2 <= 0.0:
            return 1.0
        preds = np.argmax(proba * np.array([[1.0, w1, w2]], dtype=np.float64), axis=1)
        return -_fast_macro_f1_3class(y_arr, preds)

    w1_grid = np.geomspace(0.5, 25.0, 22)
    w2_grid = np.geomspace(0.4, 8.0, 18)
    scored_grid: list[tuple[float, float, float]] = []
    for w1 in w1_grid:
        for w2 in w2_grid:
            scored_grid.append((_score_weights(float(w1), float(w2)), float(w1), float(w2)))

    scored_grid.sort(key=lambda t: t[0])
    candidates: list[tuple[float, float]] = [(1.0, 1.0)]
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


def fast_nested_cv_threshold_evaluation(
    y_true: np.ndarray | pd.Series,
    oof_proba: np.ndarray,
    n_splits: int = N_SPLITS,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, dict[str, float]]:
    """Vectorized equivalent of evaluate.nested_cv_threshold_evaluation over OOF probabilities."""
    y_arr = np.asarray(y_true, dtype=int)
    proba = np.asarray(oof_proba, dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    nested_preds = np.empty(len(y_arr), dtype=int)
    fold_weights: list[np.ndarray] = []

    for tr_idx, va_idx in skf.split(proba, y_arr):
        w_fold, _ = fast_optimize_thresholds(
            y_arr[tr_idx], proba[tr_idx], n_restarts=10, random_state=random_state
        )
        fold_weights.append(w_fold)
        nested_preds[va_idx] = apply_class_multipliers(proba[va_idx], w_fold)

    mean_weights = np.mean(np.vstack(fold_weights), axis=0)
    metrics = compute_metrics(y_arr, nested_preds, proba)
    return mean_weights, metrics
