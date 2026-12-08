"""Model factories, SoftVotingClassifier, and Optuna HPO routines for advanced models."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBClassifier

from data_mining.config import CLASS_IDS, RANDOM_STATE
from data_mining.features import build_preprocessor
from data_mining.imbalance import SampleWeightClassifier, _CappedSamplingStrategy


class FixedCatBoostClassifier(CatBoostClassifier):
    """CatBoostClassifier subclass returning 1D integer arrays from predict()."""

    def predict(
        self,
        data: Any,
        prediction_type: str = "Class",
        ntree_start: int = 0,
        ntree_end: int = 0,
        thread_count: int = -1,
        verbose: Any = None,
        task_type: Any = None,
    ) -> np.ndarray:
        """Return 1D class predictions so scikit-learn CV and OOF indexing match."""
        preds = super().predict(
            data,
            prediction_type=prediction_type,
            ntree_start=ntree_start,
            ntree_end=ntree_end,
            thread_count=thread_count,
            verbose=verbose,
            task_type=task_type,
        )
        arr = np.asarray(preds)
        if prediction_type == "Class" and arr.ndim == 2 and arr.shape[1] == 1:
            return arr.ravel().astype(int)
        return arr


def build_random_forest(
    balanced: bool = False,
    random_state: int = RANDOM_STATE,
    **overrides: Any,
) -> RandomForestClassifier:
    """Build a RandomForestClassifier with consistent defaults for tabular BRFSS data."""
    params: dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": 16,
        "min_samples_leaf": 5,
        "class_weight": "balanced" if balanced else None,
        "n_jobs": -1,
        "random_state": random_state,
    }
    params.update(overrides)
    return RandomForestClassifier(**params)


def build_extra_trees(
    balanced: bool = False,
    random_state: int = RANDOM_STATE,
    **overrides: Any,
) -> ExtraTreesClassifier:
    """Build an ExtraTreesClassifier with consistent defaults."""
    params: dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": 16,
        "min_samples_leaf": 5,
        "class_weight": "balanced" if balanced else None,
        "n_jobs": -1,
        "random_state": random_state,
    }
    params.update(overrides)
    return ExtraTreesClassifier(**params)


def build_balanced_random_forest(
    random_state: int = RANDOM_STATE,
    **overrides: Any,
) -> BalancedRandomForestClassifier:
    """Build a BalancedRandomForestClassifier compatible with imbalanced-learn >= 0.12."""
    params: dict[str, Any] = {
        "n_estimators": 200,
        "max_depth": 16,
        "min_samples_leaf": 5,
        "sampling_strategy": "all",
        "replacement": True,
        "bootstrap": False,
        "n_jobs": -1,
        "random_state": random_state,
    }
    params.update(overrides)
    return BalancedRandomForestClassifier(**params)


def build_lightgbm(
    balanced: bool = False,
    class_weight: str | dict[int, float] | None = None,
    use_sample_weight: bool = False,
    random_state: int = RANDOM_STATE,
    **overrides: Any,
) -> LGBMClassifier | SampleWeightClassifier:
    """Build a LightGBM classifier (optionally balanced or SampleWeightClassifier-wrapped)."""
    resolved_cw = "balanced" if balanced else class_weight
    params: dict[str, Any] = {
        "n_estimators": 250,
        "learning_rate": 0.05,
        "max_depth": 7,
        "num_leaves": 63,
        "min_child_samples": 30,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "n_jobs": -1,
        "random_state": random_state,
        "verbose": -1,
    }
    params.update(overrides)
    if params.get("subsample", 1.0) < 1.0 and "subsample_freq" not in overrides:
        params["subsample_freq"] = 1

    if use_sample_weight and resolved_cw is not None:
        est = LGBMClassifier(**params)
        return SampleWeightClassifier(estimator=est, class_weight=resolved_cw)

    if resolved_cw is not None:
        params["class_weight"] = resolved_cw
    return LGBMClassifier(**params)


def build_xgboost(
    balanced: bool = False,
    class_weight: str | dict[int, float] | None = None,
    random_state: int = RANDOM_STATE,
    **overrides: Any,
) -> XGBClassifier | SampleWeightClassifier:
    """Build a histogram XGBClassifier, wrapped in SampleWeightClassifier when weighted."""
    resolved_cw = "balanced" if balanced else class_weight
    params: dict[str, Any] = {
        "n_estimators": 250,
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_child_weight": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "eval_metric": "mlogloss",
        "n_jobs": -1,
        "random_state": random_state,
    }
    params.update(overrides)
    est = XGBClassifier(**params)
    if resolved_cw is not None:
        return SampleWeightClassifier(estimator=est, class_weight=resolved_cw)
    return est


def build_catboost(
    balanced: bool = False,
    class_weight: str | dict[int, float] | None = None,
    random_state: int = RANDOM_STATE,
    **overrides: Any,
) -> CatBoostClassifier | SampleWeightClassifier:
    """Build a CatBoostClassifier, wrapped in SampleWeightClassifier when weighted."""
    resolved_cw = "balanced" if balanced else class_weight
    params: dict[str, Any] = {
        "iterations": 300,
        "learning_rate": 0.06,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        "verbose": 0,
        "allow_writing_files": False,
        "thread_count": -1,
        "random_seed": random_state,
    }
    params.update(overrides)
    est = FixedCatBoostClassifier(**params)
    if resolved_cw is not None:
        return SampleWeightClassifier(estimator=est, class_weight=resolved_cw)
    return est


def build_mlp_pipeline(
    balanced: bool = False,
    sampling_targets: dict[int, int] | None = None,
    random_state: int = RANDOM_STATE,
    **overrides: Any,
) -> ImbPipeline:
    """Build an undersampled + StandardScaler + MLPClassifier pipeline for fast convergence."""
    prep = build_preprocessor(scale_numeric=True, clip_bmi=True, add_engineered=True)
    steps: list[tuple[str, Any]] = [(f"prep_{name}", clone(step)) for name, step in prep.steps]

    if balanced:
        rus_strategy: Any = "not minority"
    else:
        targets = sampling_targets if sampling_targets is not None else {0: 35_000}
        rus_strategy = _CappedSamplingStrategy(targets, mode="under")

    steps.append(
        (
            "rus",
            RandomUnderSampler(sampling_strategy=rus_strategy, random_state=random_state),
        )
    )

    mlp_params: dict[str, Any] = {
        "hidden_layer_sizes": (128, 64),
        "activation": "relu",
        "alpha": 1e-3,
        "batch_size": 512,
        "learning_rate_init": 1e-3,
        "max_iter": 60,
        "early_stopping": True,
        "n_iter_no_change": 8,
        "random_state": random_state,
    }
    mlp_params.update(overrides)
    steps.append(("clf", MLPClassifier(**mlp_params)))
    return ImbPipeline(steps=steps)


def _align_proba_columns(
    estimator: Any,
    proba: np.ndarray,
    target_classes: np.ndarray,
) -> np.ndarray:
    """Align probability matrix columns to target_classes ordering."""
    est_classes = np.asarray(getattr(estimator, "classes_", target_classes), dtype=int)
    if est_classes.shape == target_classes.shape and np.array_equal(est_classes, target_classes):
        return proba

    aligned = np.zeros((len(proba), len(target_classes)), dtype=np.float64)
    class_to_pos = {int(c): idx for idx, c in enumerate(target_classes)}
    for src_idx, cls_val in enumerate(est_classes):
        if int(cls_val) in class_to_pos:
            aligned[:, class_to_pos[int(cls_val)]] = proba[:, src_idx]
    return aligned


class SoftVotingClassifier(ClassifierMixin, BaseEstimator):
    """Top-level picklable soft-voting classifier over heterogeneous base estimators."""

    def __init__(
        self,
        estimators: list[tuple[str, BaseEstimator]],
        weights: tuple[float, ...] | list[float] | None = None,
        sample_weights: dict[str, str | dict[int, float] | None] | None = None,
    ) -> None:
        self.estimators = estimators
        self.weights = weights
        self.sample_weights = sample_weights

    def fit(self, X: Any, y: Any) -> SoftVotingClassifier:
        """Clone and fit each base estimator, recording classes_ and estimators_."""
        if not self.estimators:
            raise ValueError("estimators must be a non-empty list of (name, estimator) tuples.")

        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.asarray(np.sort(np.unique(y_arr)), dtype=int)

        if self.weights is None:
            raw_weights = np.ones(len(self.estimators), dtype=np.float64)
        else:
            raw_weights = np.asarray(self.weights, dtype=np.float64)
            if len(raw_weights) != len(self.estimators):
                raise ValueError(
                    f"Expected {len(self.estimators)} weights, got {len(raw_weights)}."
                )
            if np.any(raw_weights < 0) or raw_weights.sum() <= 0:
                raise ValueError("weights must be non-negative with positive sum.")
        self.weights_ = raw_weights / raw_weights.sum()

        self.estimators_: list[BaseEstimator] = []
        self.named_estimators_: dict[str, BaseEstimator] = {}

        for name, est in self.estimators:
            clf = clone(est)
            if (
                self.sample_weights is not None
                and name in self.sample_weights
                and self.sample_weights[name] is not None
                and not isinstance(clf, SampleWeightClassifier)
            ):
                clf = SampleWeightClassifier(
                    estimator=clf,
                    class_weight=self.sample_weights[name],
                )
            clf.fit(X, y_arr)
            self.estimators_.append(clf)
            self.named_estimators_[name] = clf

        first_est = self.estimators_[0]
        if hasattr(first_est, "n_features_in_"):
            self.n_features_in_ = first_est.n_features_in_
        if hasattr(first_est, "feature_names_in_"):
            self.feature_names_in_ = first_est.feature_names_in_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """Return weighted average class probabilities across all fitted estimators."""
        check_is_fitted(self, ["estimators_", "classes_", "weights_"])
        n_samples = len(X)
        avg_proba = np.zeros((n_samples, len(self.classes_)), dtype=np.float64)

        for weight, est in zip(self.weights_, self.estimators_):
            proba = np.asarray(est.predict_proba(X), dtype=np.float64)
            aligned = _align_proba_columns(est, proba, self.classes_)
            avg_proba += float(weight) * np.clip(aligned, 0.0, None)

        row_sums = avg_proba.sum(axis=1, keepdims=True)
        uniform = np.full_like(avg_proba, 1.0 / max(len(self.classes_), 1))
        return np.where(
            row_sums > 0.0,
            avg_proba / np.where(row_sums > 0.0, row_sums, 1.0),
            uniform,
        )

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels by argmax over averaged probabilities."""
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]


def _prepare_precomputed_folds(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
) -> list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]]:
    """Preprocess each Stratified K-Fold split strictly within fold for fast Optuna tuning."""
    y_arr = np.asarray(y_train, dtype=int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds: list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]] = []
    for tr_idx, va_idx in skf.split(X_train, y_arr):
        prep = build_preprocessor(scale_numeric=False, clip_bmi=True, add_engineered=True)
        X_tr_df = prep.fit_transform(X_train.iloc[tr_idx], y_arr[tr_idx])
        X_va_df = prep.transform(X_train.iloc[va_idx])
        folds.append((X_tr_df, y_arr[tr_idx], X_va_df, y_arr[va_idx]))
    return folds


def _run_optuna_study(
    model_name: str,
    folds: list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]],
    trial_to_estimator_fn: Callable[
        [optuna.Trial], tuple[BaseEstimator, dict[str, Any], dict[str, float]]
    ],
    n_trials: int,
    random_state: int = RANDOM_STATE,
    timeout: float | None = None,
) -> dict[str, Any]:
    """Run a TPE + MedianPruner Optuna study optimizing 3-fold CV Macro-F1."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=random_state)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    study = optuna.create_study(
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        study_name=f"optuna_{model_name.lower()}",
    )

    def objective(trial: optuna.Trial) -> float:
        estimator, _, _ = trial_to_estimator_fn(trial)
        fold_scores: list[float] = []
        for fold_idx, (X_tr, y_tr, X_va, y_va) in enumerate(folds):
            clf = clone(estimator)
            clf.fit(X_tr, y_tr)
            preds = clf.predict(X_va)
            score = float(
                f1_score(y_va, preds, labels=list(CLASS_IDS), average="macro", zero_division=0)
            )
            fold_scores.append(score)
            running_mean = float(np.mean(fold_scores))
            trial.report(running_mean, step=fold_idx)
            if fold_idx < len(folds) - 1 and trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(fold_scores))

    t0 = time.perf_counter()
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    duration = time.perf_counter() - t0

    best_trial = study.best_trial
    # Reconstruct clean model_params and class_weights from best_trial using FixedTrial.
    _, best_model_params, best_class_weights = trial_to_estimator_fn(
        optuna.trial.FixedTrial(best_trial.params)
    )

    complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    history = [
        {
            "number": int(t.number),
            "state": t.state.name,
            "value": float(t.value) if t.value is not None else None,
            "params": {
                k: (round(float(v), 6) if isinstance(v, float) else v) for k, v in t.params.items()
            },
        }
        for t in study.trials
    ]

    return {
        "model_name": model_name,
        "best_value_macro_f1": float(best_trial.value),
        "best_trial_number": int(best_trial.number),
        "best_all_params": dict(best_trial.params),
        "model_params": best_model_params,
        "class_weights": best_class_weights,
        "n_trials_total": len(study.trials),
        "n_trials_complete": len(complete_trials),
        "n_trials_pruned": len(pruned_trials),
        "duration_sec": round(float(duration), 2),
        "trials_history": history,
    }


def tune_lightgbm_optuna(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    n_trials: int = 25,
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
    timeout: float | None = None,
    precomputed_folds: list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]]
    | None = None,
) -> dict[str, Any]:
    """Tune LightGBM hyperparameters and class-weight multipliers (w1, w2) via Optuna."""
    folds = (
        precomputed_folds
        if precomputed_folds is not None
        else _prepare_precomputed_folds(
            X_train, y_train, n_splits=n_splits, random_state=random_state
        )
    )

    def _build_from_trial(
        trial: optuna.Trial,
    ) -> tuple[BaseEstimator, dict[str, Any], dict[str, float]]:
        model_params: dict[str, Any] = {
            "num_leaves": trial.suggest_int("num_leaves", 20, 120),
            "max_depth": trial.suggest_int("max_depth", 4, 12),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 150, 500, step=25),
        }
        w1 = trial.suggest_float("w1", 1.0, 15.0)
        w2 = trial.suggest_float("w2", 0.5, 6.0)
        class_weights = {"0": 1.0, "1": float(w1), "2": float(w2)}
        est = SampleWeightClassifier(
            estimator=LGBMClassifier(
                **model_params,
                subsample_freq=1,
                n_jobs=-1,
                random_state=random_state,
                verbose=-1,
            ),
            class_weight={0: 1.0, 1: float(w1), 2: float(w2)},
        )
        return est, model_params, class_weights

    return _run_optuna_study(
        model_name="LGBMClassifier",
        folds=folds,
        trial_to_estimator_fn=_build_from_trial,
        n_trials=n_trials,
        random_state=random_state,
        timeout=timeout,
    )


def tune_xgboost_optuna(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    n_trials: int = 20,
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
    timeout: float | None = None,
    precomputed_folds: list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]]
    | None = None,
) -> dict[str, Any]:
    """Tune XGBoost hyperparameters and class-weight multipliers (w1, w2) via Optuna."""
    folds = (
        precomputed_folds
        if precomputed_folds is not None
        else _prepare_precomputed_folds(
            X_train, y_train, n_splits=n_splits, random_state=random_state
        )
    )

    def _build_from_trial(
        trial: optuna.Trial,
    ) -> tuple[BaseEstimator, dict[str, Any], dict[str, float]]:
        model_params: dict[str, Any] = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 20),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-4, 10.0, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 150, 450, step=25),
        }
        w1 = trial.suggest_float("w1", 1.0, 15.0)
        w2 = trial.suggest_float("w2", 0.5, 6.0)
        class_weights = {"0": 1.0, "1": float(w1), "2": float(w2)}
        est = SampleWeightClassifier(
            estimator=XGBClassifier(
                **model_params,
                tree_method="hist",
                eval_metric="mlogloss",
                n_jobs=-1,
                random_state=random_state,
            ),
            class_weight={0: 1.0, 1: float(w1), 2: float(w2)},
        )
        return est, model_params, class_weights

    return _run_optuna_study(
        model_name="XGBClassifier",
        folds=folds,
        trial_to_estimator_fn=_build_from_trial,
        n_trials=n_trials,
        random_state=random_state,
        timeout=timeout,
    )


def tune_catboost_optuna(
    X_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    n_trials: int = 12,
    n_splits: int = 3,
    random_state: int = RANDOM_STATE,
    timeout: float | None = None,
    precomputed_folds: list[tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]]
    | None = None,
) -> dict[str, Any]:
    """Tune CatBoost hyperparameters and class-weight multipliers (w1, w2) via Optuna."""
    folds = (
        precomputed_folds
        if precomputed_folds is not None
        else _prepare_precomputed_folds(
            X_train, y_train, n_splits=n_splits, random_state=random_state
        )
    )

    def _build_from_trial(
        trial: optuna.Trial,
    ) -> tuple[BaseEstimator, dict[str, Any], dict[str, float]]:
        model_params: dict[str, Any] = {
            "depth": trial.suggest_int("depth", 4, 9),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 15.0, log=True),
            "iterations": trial.suggest_int("iterations", 200, 550, step=50),
        }
        w1 = trial.suggest_float("w1", 1.0, 15.0)
        w2 = trial.suggest_float("w2", 0.5, 6.0)
        class_weights = {"0": 1.0, "1": float(w1), "2": float(w2)}
        est = SampleWeightClassifier(
            estimator=FixedCatBoostClassifier(
                **model_params,
                verbose=0,
                allow_writing_files=False,
                thread_count=-1,
                random_seed=random_state,
            ),
            class_weight={0: 1.0, 1: float(w1), 2: float(w2)},
        )
        return est, model_params, class_weights

    return _run_optuna_study(
        model_name="CatBoostClassifier",
        folds=folds,
        trial_to_estimator_fn=_build_from_trial,
        n_trials=n_trials,
        random_state=random_state,
        timeout=timeout,
    )


def build_tuned_estimator_from_params(
    model_family: str,
    params_entry: dict[str, Any],
    use_class_weights: bool = True,
    random_state: int = RANDOM_STATE,
) -> BaseEstimator:
    """Instantiate a tuned GBDT estimator (weighted or unweighted) from saved Optuna JSON."""
    model_params = dict(params_entry["model_params"])
    cw_raw = params_entry.get("class_weights", {"0": 1.0, "1": 1.0, "2": 1.0})
    cw_dict = {int(k): float(v) for k, v in cw_raw.items()}
    family = model_family.lower()

    if family in ("lgb", "lgbm", "lgbmclassifier", "lightgbm"):
        return build_lightgbm(
            balanced=False,
            class_weight=cw_dict if use_class_weights else None,
            use_sample_weight=use_class_weights,
            random_state=random_state,
            **model_params,
        )
    if family in ("xgb", "xgbclassifier", "xgboost"):
        return build_xgboost(
            balanced=False,
            class_weight=cw_dict if use_class_weights else None,
            random_state=random_state,
            **model_params,
        )
    if family in ("catboost", "catboostclassifier", "cb"):
        return build_catboost(
            balanced=False,
            class_weight=cw_dict if use_class_weights else None,
            random_state=random_state,
            **model_params,
        )
    raise ValueError(f"Unsupported model_family '{model_family}'.")
