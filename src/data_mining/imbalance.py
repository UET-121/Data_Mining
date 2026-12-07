"""Leakage-free imbalance-handling pipelines and sample-weight wrapper for BRFSS 2015."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

import numpy as np
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import ADASYN, SMOTE, SMOTENC
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import Pipeline as SklearnPipeline
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.utils.metaestimators import available_if
from sklearn.utils.validation import check_is_fitted

from data_mining.config import BINARY_COLS, RANDOM_STATE, RAW_FEATURE_COLS
from data_mining.features import get_categorical_feature_indices

AVAILABLE_STRATEGIES: tuple[str, ...] = (
    "none",
    "class_weight",
    "undersample",
    "undersample_full",
    "smote",
    "smote_nc",
    "adasyn",
    "smote_tomek",
    "smote_enn",
    "balanced_rf",
)


def _estimator_has(attr: str) -> Callable[[SampleWeightClassifier], bool]:
    """Check whether the underlying or fitted estimator exposes a given method."""

    def check(self: SampleWeightClassifier) -> bool:
        est = getattr(self, "estimator_", self.estimator)
        return hasattr(est, attr)

    return check


class SampleWeightClassifier(ClassifierMixin, BaseEstimator):
    """Top-level picklable wrapper that applies class-weighted sample weights in fit."""

    def __init__(
        self,
        estimator: BaseEstimator,
        class_weight: str | dict[int, float] | None = "balanced",
    ) -> None:
        self.estimator = estimator
        self.class_weight = class_weight

    def fit(self, X: Any, y: Any) -> SampleWeightClassifier:
        """Fit a cloned estimator with computed sample weights."""
        y_arr = np.asarray(y)
        sample_weight = compute_sample_weight(class_weight=self.class_weight, y=y_arr)
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, y, sample_weight=sample_weight)
        if hasattr(self.estimator_, "classes_"):
            self.classes_ = np.asarray(self.estimator_.classes_)
        else:
            self.classes_ = np.unique(y_arr)
        if hasattr(self.estimator_, "n_features_in_"):
            self.n_features_in_ = self.estimator_.n_features_in_
        if hasattr(self.estimator_, "feature_names_in_"):
            self.feature_names_in_ = self.estimator_.feature_names_in_
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict class labels using the fitted wrapped estimator."""
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict(X)

    @available_if(_estimator_has("predict_proba"))
    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities using the fitted wrapped estimator."""
        check_is_fitted(self, "estimator_")
        return self.estimator_.predict_proba(X)

    @available_if(_estimator_has("decision_function"))
    def decision_function(self, X: Any) -> np.ndarray:
        """Compute decision scores using the fitted wrapped estimator."""
        check_is_fitted(self, "estimator_")
        return self.estimator_.decision_function(X)


class _CappedSamplingStrategy:
    """Picklable sampling_strategy callable that keeps targets valid for any fold size."""

    def __init__(self, targets: dict[int, int], mode: str = "under") -> None:
        self.targets = dict(targets)
        self.mode = mode

    def __call__(self, y: Any) -> dict[int, int]:
        counts = Counter(np.asarray(y, dtype=int).tolist())
        if not counts:
            return {}
        majority_count = max(counts.values())
        resolved: dict[int, int] = {}
        for cls_id, target_n in self.targets.items():
            if cls_id not in counts:
                continue
            if self.mode == "under":
                resolved[cls_id] = min(counts[cls_id], target_n)
            elif self.mode == "over":
                # Keep exact target on full BRFSS folds while capping safely on tiny test inputs.
                bounded_target = min(target_n, majority_count)
                resolved[cls_id] = max(counts[cls_id], bounded_target)
            else:
                raise ValueError(f"Unsupported sampling mode '{self.mode}'.")
        return resolved


def get_available_strategies() -> list[str]:
    """Return the ordered list of supported imbalance-handling strategies."""
    return list(AVAILABLE_STRATEGIES)


def _extract_preprocessor_steps(preprocessor: Any | None) -> list[tuple[str, Any]]:
    """Convert a preprocessor (or sklearn Pipeline) into flat imblearn-compatible steps."""
    if preprocessor is None:
        return []
    if isinstance(preprocessor, SklearnPipeline):
        return [(f"prep_{name}", clone(step)) for name, step in preprocessor.steps]
    return [("prep", clone(preprocessor))]


def _resolve_categorical_indices(
    preprocessor: Any | None,
    categorical_indices: list[int] | tuple[int, ...] | None,
) -> list[int]:
    """Resolve binary categorical column indices matching the transformed feature matrix."""
    if categorical_indices is not None:
        return list(categorical_indices)
    if preprocessor is None:
        return [RAW_FEATURE_COLS.index(col) for col in BINARY_COLS]
    add_engineered = True
    if isinstance(preprocessor, SklearnPipeline) and "engineer" in preprocessor.named_steps:
        add_engineered = bool(getattr(preprocessor.named_steps["engineer"], "add_engineered", True))
    return get_categorical_feature_indices(add_engineered=add_engineered)


def build_imbalance_pipeline(
    estimator: Any | None,
    preprocessor: Any | None,
    strategy: str = "none",
    random_state: int = RANDOM_STATE,
    categorical_indices: list[int] | tuple[int, ...] | None = None,
) -> ImbPipeline:
    """Build an imblearn Pipeline so all preprocessing and resampling stay inside CV folds."""
    if strategy not in AVAILABLE_STRATEGIES:
        raise ValueError(
            f"Unknown imbalance strategy '{strategy}'. Expected one of {AVAILABLE_STRATEGIES}."
        )
    if estimator is None and strategy != "balanced_rf":
        raise ValueError(f"estimator cannot be None for strategy '{strategy}'.")

    steps: list[tuple[str, Any]] = _extract_preprocessor_steps(preprocessor)

    if strategy == "none":
        steps.append(("clf", clone(estimator)))
        return ImbPipeline(steps=steps)

    if strategy == "class_weight":
        est = clone(estimator)
        if "class_weight" in est.get_params():
            est.set_params(class_weight="balanced")
        else:
            est = SampleWeightClassifier(estimator=est, class_weight="balanced")
        steps.append(("clf", est))
        return ImbPipeline(steps=steps)

    if strategy == "undersample":
        steps.append(
            (
                "rus",
                RandomUnderSampler(
                    sampling_strategy=_CappedSamplingStrategy({0: 35_000}, mode="under"),
                    random_state=random_state,
                ),
            )
        )
        steps.append(("clf", clone(estimator)))
        return ImbPipeline(steps=steps)

    if strategy == "undersample_full":
        steps.append(
            (
                "rus",
                RandomUnderSampler(
                    sampling_strategy="not minority",
                    random_state=random_state,
                ),
            )
        )
        steps.append(("clf", clone(estimator)))
        return ImbPipeline(steps=steps)

    if strategy == "smote":
        steps.extend(
            [
                (
                    "rus",
                    RandomUnderSampler(
                        sampling_strategy=_CappedSamplingStrategy({0: 55_000}, mode="under"),
                        random_state=random_state,
                    ),
                ),
                (
                    "smote",
                    SMOTE(
                        sampling_strategy=_CappedSamplingStrategy(
                            {1: 20_000, 2: 35_000}, mode="over"
                        ),
                        random_state=random_state,
                    ),
                ),
                ("clf", clone(estimator)),
            ]
        )
        return ImbPipeline(steps=steps)

    if strategy == "smote_nc":
        cat_idx = _resolve_categorical_indices(preprocessor, categorical_indices)
        steps.extend(
            [
                (
                    "rus",
                    RandomUnderSampler(
                        sampling_strategy=_CappedSamplingStrategy({0: 35_000}, mode="under"),
                        random_state=random_state,
                    ),
                ),
                (
                    "smote_nc",
                    SMOTENC(
                        categorical_features=cat_idx,
                        sampling_strategy=_CappedSamplingStrategy({1: 15_000}, mode="over"),
                        random_state=random_state,
                    ),
                ),
                ("clf", clone(estimator)),
            ]
        )
        return ImbPipeline(steps=steps)

    if strategy == "adasyn":
        steps.extend(
            [
                (
                    "rus",
                    RandomUnderSampler(
                        sampling_strategy=_CappedSamplingStrategy({0: 45_000}, mode="under"),
                        random_state=random_state,
                    ),
                ),
                (
                    "adasyn",
                    ADASYN(
                        sampling_strategy=_CappedSamplingStrategy({1: 16_000}, mode="over"),
                        random_state=random_state,
                    ),
                ),
                ("clf", clone(estimator)),
            ]
        )
        return ImbPipeline(steps=steps)

    if strategy == "smote_tomek":
        steps.extend(
            [
                (
                    "rus",
                    RandomUnderSampler(
                        sampling_strategy=_CappedSamplingStrategy({0: 35_000}, mode="under"),
                        random_state=random_state,
                    ),
                ),
                (
                    "smote_tomek",
                    SMOTETomek(
                        smote=SMOTE(
                            sampling_strategy=_CappedSamplingStrategy({1: 15_000}, mode="over"),
                            random_state=random_state,
                        ),
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
                ("clf", clone(estimator)),
            ]
        )
        return ImbPipeline(steps=steps)

    if strategy == "smote_enn":
        steps.extend(
            [
                (
                    "rus",
                    RandomUnderSampler(
                        sampling_strategy=_CappedSamplingStrategy({0: 35_000}, mode="under"),
                        random_state=random_state,
                    ),
                ),
                (
                    "smote_enn",
                    SMOTEENN(
                        smote=SMOTE(
                            sampling_strategy=_CappedSamplingStrategy({1: 15_000}, mode="over"),
                            random_state=random_state,
                        ),
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
                ("clf", clone(estimator)),
            ]
        )
        return ImbPipeline(steps=steps)

    # strategy == "balanced_rf"
    steps.append(
        (
            "clf",
            BalancedRandomForestClassifier(
                n_estimators=150,
                max_depth=16,
                min_samples_leaf=5,
                sampling_strategy="all",
                replacement=True,
                bootstrap=False,
                n_jobs=-1,
                random_state=random_state,
            ),
        )
    )
    return ImbPipeline(steps=steps)
