"""Tests for unsupervised clustering, association rules, and SHAP explainability."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from data_mining.clustering import HealthProfileClusterer
from data_mining.config import MODELS_DIR, RAW_FEATURE_COLS, TARGET_COL
from data_mining.explain import (
    compute_tree_shap,
    explain_single_row,
    normalize_expected_value,
    normalize_shap_values,
)
from data_mining.hierarchical import OrdinalDiabetesClassifier
from data_mining.models import build_lightgbm
from data_mining.rules import discretize_for_rules, mine_association_rules


def _sample_xy(n: int = 90, seed: int = 77) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({col: rng.integers(0, 2, n) for col in RAW_FEATURE_COLS})
    X["BMI"] = rng.integers(18, 45, n)
    X["GenHlth"] = rng.integers(1, 6, n)
    X["Age"] = rng.integers(1, 14, n)
    X["Education"] = rng.integers(1, 7, n)
    X["Income"] = rng.integers(1, 9, n)
    X["MentHlth"] = rng.integers(0, 31, n)
    X["PhysHlth"] = rng.integers(0, 31, n)
    y = pd.Series(np.tile([0, 0, 0, 1, 2, 2], n // 6), dtype=int)
    X.loc[y == 2, ["HighBP", "HighChol"]] = 1
    X.loc[y == 2, "GenHlth"] = 4
    X.loc[y == 1, "BMI"] = 33
    return X[RAW_FEATURE_COLS], y


def test_discretize_and_mine_rules() -> None:
    X, y = _sample_xy(90)
    tx_no_target = discretize_for_rules(X, y_series=None)
    assert all(pd.api.types.is_bool_dtype(dt) for dt in tx_no_target.dtypes)
    assert "Diabetes=2" not in tx_no_target.columns

    tx_with_target = discretize_for_rules(X, y_series=y)
    assert all(pd.api.types.is_bool_dtype(dt) for dt in tx_with_target.dtypes)
    assert {"Diabetes=0", "Diabetes=1", "Diabetes=2"}.issubset(tx_with_target.columns)

    rules_fp = mine_association_rules(
        tx_with_target,
        target_item="Diabetes=2",
        algorithm="fpgrowth",
        min_support=0.05,
        min_confidence=0.2,
        min_lift=1.0,
        max_len=3,
    )
    assert not rules_fp.empty
    assert set(rules_fp["consequent_str"]) == {"Diabetes=2"}


def test_shap_normalization_and_ordinal_tree_shap() -> None:
    arr_3d = np.ones((5, 4, 3))
    assert normalize_shap_values(arr_3d, n_classes=3).shape == (5, 4, 3)

    list_3 = [np.ones((5, 4)), np.zeros((5, 4)), -np.ones((5, 4))]
    norm = normalize_shap_values(list_3, n_classes=3)
    assert norm.shape == (5, 4, 3)
    assert np.all(norm[:, :, 2] == -1.0)
    assert normalize_expected_value([0.7, 0.1, 0.2], n_classes=3).shape == (3,)

    X, y = _sample_xy(90)
    clf = OrdinalDiabetesClassifier(
        estimator=build_lightgbm(n_estimators=10, max_depth=3, num_leaves=8),
        multipliers=(1.0, 2.0, 1.5),
    )
    clf.fit(X, y)
    shap_3d, ev, X_sample = compute_tree_shap(
        clf, X, background_data=X.iloc[:30], max_samples=20, verify_diagnostics=True
    )
    assert shap_3d.shape == (20, len(RAW_FEATURE_COLS), 3)
    assert ev.shape == (3,)
    assert len(X_sample) == 20
    assert np.allclose(shap_3d.sum(axis=2), 0.0, atol=1e-9)
    assert np.isclose(ev.sum(), 1.0, atol=1e-9)


def test_clustering_rejects_target_column() -> None:
    X, y = _sample_xy(60)
    X_with_target = X.copy()
    X_with_target[TARGET_COL] = y
    clusterer = HealthProfileClusterer(n_clusters=3, n_init=2, max_iter=10)
    with pytest.raises(ValueError, match=TARGET_COL):
        clusterer.fit(X_with_target)

    clusterer.fit(X, y_train=y)
    assert len(clusterer.profiles_df_) == 3
    single = clusterer.predict_profile(X.iloc[[0]])
    assert single["cluster_id"] in {0, 1, 2}


def test_saved_artifacts_load_and_infer() -> None:
    cluster_path = MODELS_DIR / "cluster_model.joblib"
    bundle_path = MODELS_DIR / "final_model_bundle.joblib"
    assert cluster_path.exists(), "cluster_model.joblib missing"
    assert bundle_path.exists(), "final_model_bundle.joblib missing"

    cluster_model = joblib.load(cluster_path)
    bundle = joblib.load(bundle_path)

    sample_row = pd.DataFrame(
        [
            {
                "HighBP": 1,
                "HighChol": 1,
                "CholCheck": 1,
                "BMI": 32,
                "Smoker": 0,
                "Stroke": 0,
                "HeartDiseaseorAttack": 0,
                "PhysActivity": 1,
                "Fruits": 1,
                "Veggies": 1,
                "HvyAlcoholConsump": 0,
                "AnyHealthcare": 1,
                "NoDocbcCost": 0,
                "GenHlth": 3,
                "MentHlth": 2,
                "PhysHlth": 5,
                "DiffWalk": 0,
                "Sex": 1,
                "Age": 9,
                "Education": 5,
                "Income": 6,
            }
        ]
    )[RAW_FEATURE_COLS]

    prof = cluster_model.predict_profile(sample_row)
    assert "cluster_id" in prof and "cluster_name" in prof and "diabetes_rates" in prof

    exp = explain_single_row(bundle, sample_row)
    assert len(exp["probabilities"]) == 3
    assert np.isclose(sum(exp["probabilities"]), 1.0, atol=1e-6)
    assert exp["predicted_class"] in (0, 1, 2)
    assert exp["shap_values"].shape == (len(bundle["feature_names"]), 3)
