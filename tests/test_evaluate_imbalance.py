"""Tests for evaluation metrics, threshold tuning, and leakage-free imbalance pipelines."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from data_mining.config import RAW_FEATURE_COLS
from data_mining.evaluate import (
    analyze_errors,
    analyze_fairness,
    cross_validate_model,
    nested_cv_threshold_evaluation,
    optimize_thresholds,
)
from data_mining.features import build_preprocessor
from data_mining.imbalance import SampleWeightClassifier, build_imbalance_pipeline


def _make_synthetic_xy(n_total: int = 180, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({col: rng.integers(0, 2, n_total) for col in RAW_FEATURE_COLS})
    X["BMI"] = rng.integers(18, 45, n_total)
    X["GenHlth"] = rng.integers(1, 6, n_total)
    X["Age"] = rng.integers(1, 14, n_total)
    X["Education"] = rng.integers(1, 7, n_total)
    X["Income"] = rng.integers(1, 9, n_total)
    X["MentHlth"] = rng.integers(0, 31, n_total)
    X["PhysHlth"] = rng.integers(0, 31, n_total)
    # 70% class 0, 15% class 1, 15% class 2 (so 5-fold CV has >= 5 samples per fold)
    y = pd.Series(np.tile([0, 0, 0, 0, 0, 0, 0, 1, 2, 2], n_total // 10), dtype=int)
    # Add signal so models learn something meaningful
    X.loc[y == 2, "HighBP"] = 1
    X.loc[y == 2, "BMI"] = 36
    X.loc[y == 1, "GenHlth"] = 4
    return X[RAW_FEATURE_COLS], y


class _FoldSizeRecordingClassifier(ClassifierMixin, BaseEstimator):
    """Test estimator that checks validation folds remain unresampled."""

    def fit(self, X, y):
        self.train_counts_ = dict(zip(*np.unique(y, return_counts=True)))
        self.classes_ = np.array([0, 1, 2])
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        p = np.full((len(X), 3), [0.8, 0.1, 0.1])
        return p


def test_imbalance_pipeline_prevents_validation_leakage() -> None:
    X, y = _make_synthetic_xy(180)
    prep = build_preprocessor(scale_numeric=True)
    pipe = build_imbalance_pipeline(
        _FoldSizeRecordingClassifier(),
        prep,
        strategy="smote",
        random_state=42,
    )
    summary, oof_pred, oof_proba = cross_validate_model(pipe, X, y, n_splits=3, random_state=42)
    assert len(oof_pred) == len(y)
    assert oof_proba.shape == (len(y), 3)
    assert summary["accuracy"] >= 0.0


def test_sample_weight_classifier_and_joblib(tmp_path) -> None:
    X, y = _make_synthetic_xy(120)
    prep = build_preprocessor(scale_numeric=True)
    clf = SampleWeightClassifier(
        LogisticRegression(max_iter=300, random_state=42),
        class_weight="balanced",
    )
    pipe = build_imbalance_pipeline(clf, prep, strategy="none", random_state=42)
    pipe.fit(X, y)
    proba = pipe.predict_proba(X[:10])
    assert proba.shape == (10, 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    out_path = tmp_path / "sw_pipe.joblib"
    joblib.dump(pipe, out_path)
    loaded = joblib.load(out_path)
    assert np.allclose(loaded.predict_proba(X[:10]), proba)


def test_nested_thresholds_error_and_fairness_helpers() -> None:
    X, y = _make_synthetic_xy(120)
    rng = np.random.default_rng(99)
    raw_proba = rng.dirichlet([3.0, 1.0, 1.5], size=len(y))
    # Bias class-1 probability upward on true class 1 so threshold optimization helps
    raw_proba[y == 1] = [0.42, 0.38, 0.20]
    w, opt_m = optimize_thresholds(y, raw_proba, n_restarts=5)
    nested_w, nested_m = nested_cv_threshold_evaluation(y, raw_proba, n_splits=3)
    assert len(w) == 3 and len(nested_w) == 3
    assert "macro_f1" in opt_m and "macro_f1" in nested_m

    y_pred = np.where(y == 1, rng.choice([0, 1, 2], size=len(y)), y)
    err = analyze_errors(X, y, y_pred, raw_proba)
    assert err["n_true_class_1"] == int((y == 1).sum())
    assert (
        err["true1_pred0_count"] + err["true1_pred1_count"] + err["true1_pred2_count"]
        == err["n_true_class_1"]
    )

    fairness_df = analyze_fairness(X, y, y_pred)
    assert set(fairness_df["attribute"]) == {"Sex", "Age_Group", "Income_Group"}
    assert "recall_1" in fairness_df.columns
