"""Tests for model factories, SoftVoting, Hierarchical, Ordinal, and OvR classifiers."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.base import is_classifier
from sklearn.linear_model import LogisticRegression

from data_mining.config import RAW_FEATURE_COLS
from data_mining.features import build_preprocessor
from data_mining.hierarchical import (
    HierarchicalDiabetesClassifier,
    OneVsRestThresholdClassifier,
    OrdinalDiabetesClassifier,
    ThresholdAdjustedClassifier,
    fast_nested_cv_threshold_evaluation,
    fast_optimize_thresholds,
)
from data_mining.models import (
    SoftVotingClassifier,
    build_balanced_random_forest,
    build_catboost,
    build_extra_trees,
    build_lightgbm,
    build_mlp_pipeline,
    build_random_forest,
    build_xgboost,
)


def _make_xy(n_total: int = 120, seed: int = 11) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({col: rng.integers(0, 2, n_total) for col in RAW_FEATURE_COLS})
    X["BMI"] = rng.integers(18, 45, n_total)
    X["GenHlth"] = rng.integers(1, 6, n_total)
    X["Age"] = rng.integers(1, 14, n_total)
    X["Education"] = rng.integers(1, 7, n_total)
    X["Income"] = rng.integers(1, 9, n_total)
    X["MentHlth"] = rng.integers(0, 31, n_total)
    X["PhysHlth"] = rng.integers(0, 31, n_total)
    y = pd.Series(np.tile([0, 0, 0, 0, 1, 1, 2, 2], n_total // 8), dtype=int)
    X.loc[y == 2, "HighBP"] = 1
    X.loc[y == 2, "BMI"] = 36
    X.loc[y == 1, "GenHlth"] = 4
    return X[RAW_FEATURE_COLS], y


def test_model_factories_and_soft_voting(tmp_path) -> None:
    X, y = _make_xy(96)
    prep = build_preprocessor(scale_numeric=False)
    X_proc = prep.fit_transform(X, y)

    estimators = [
        ("rf", build_random_forest(balanced=True, n_estimators=10, max_depth=4)),
        ("et", build_extra_trees(balanced=True, n_estimators=10, max_depth=4)),
        ("brf", build_balanced_random_forest(n_estimators=10, max_depth=4)),
        ("lgbm", build_lightgbm(n_estimators=12, max_depth=4, num_leaves=15)),
        ("xgb", build_xgboost(balanced=True, n_estimators=12, max_depth=3)),
        ("cat", build_catboost(iterations=12, depth=4)),
    ]
    for _, est in estimators:
        assert is_classifier(est)

    voter = SoftVotingClassifier(
        estimators=[
            ("lgbm", build_lightgbm(n_estimators=12, max_depth=4, num_leaves=15)),
            ("xgb", build_xgboost(n_estimators=12, max_depth=3)),
            ("cat", build_catboost(iterations=12, depth=4)),
        ]
    )
    assert is_classifier(voter)
    voter.fit(X_proc, y)
    proba = voter.predict_proba(X_proc[:12])
    preds = voter.predict(X_proc[:12])
    assert proba.shape == (12, 3)
    assert preds.shape == (12,)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)

    mlp_pipe = build_mlp_pipeline(max_iter=5, hidden_layer_sizes=(16,))
    mlp_pipe.fit(X, y)
    assert mlp_pipe.predict_proba(X[:8]).shape == (8, 3)

    voter_path = tmp_path / "voter.joblib"
    joblib.dump(voter, voter_path)
    loaded = joblib.load(voter_path)
    assert np.allclose(loaded.predict_proba(X_proc[:12]), proba)


def test_three_class_architectures_and_joblib(tmp_path) -> None:
    X, y = _make_xy(120)
    prep = build_preprocessor(scale_numeric=True)
    X_proc = prep.fit_transform(X, y)

    base_bin = LogisticRegression(max_iter=300, random_state=42)
    base_lgbm = build_lightgbm(n_estimators=15, max_depth=4, num_leaves=15)

    models = [
        ThresholdAdjustedClassifier(
            LogisticRegression(max_iter=300, random_state=42),
            multipliers=(1.0, 4.0, 2.0),
        ),
        HierarchicalDiabetesClassifier(
            stage1_estimator=base_bin,
            stage2_estimator=base_bin,
            multipliers=(1.0, 3.0, 1.5),
        ),
        OrdinalDiabetesClassifier(
            estimator=base_lgbm,
            multipliers=(1.0, 6.0, 2.0),
        ),
        OneVsRestThresholdClassifier(
            estimator=base_bin,
            multipliers=(1.0, 3.5, 1.8),
        ),
    ]

    for idx, clf in enumerate(models):
        assert is_classifier(clf)
        clf.fit(X_proc, y)
        proba = clf.predict_proba(X_proc[:16])
        preds = clf.predict(X_proc[:16])
        assert proba.shape == (16, 3)
        assert preds.shape == (16,)
        assert np.all(proba >= 0.0)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        assert set(preds.tolist()).issubset({0, 1, 2})

        p = tmp_path / f"arch_{idx}.joblib"
        joblib.dump(clf, p)
        loaded = joblib.load(p)
        assert np.allclose(loaded.predict_proba(X_proc[:16]), proba)
        assert np.array_equal(loaded.predict(X_proc[:16]), preds)


def test_fast_threshold_helpers() -> None:
    rng = np.random.default_rng(42)
    y = np.tile([0, 0, 0, 1, 2], 24)
    proba = rng.dirichlet([3.0, 1.0, 1.5], size=len(y))
    proba[y == 1] = [0.40, 0.40, 0.20]
    w, m = fast_optimize_thresholds(y, proba, n_restarts=5)
    nw, nm = fast_nested_cv_threshold_evaluation(y, proba, n_splits=3)
    assert len(w) == 3 and len(nw) == 3
    assert m["macro_f1"] > 0.0 and nm["macro_f1"] > 0.0
