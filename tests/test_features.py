"""Tests for feature engineering, BMI clipping, ColumnTransformer, and feature names."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_mining.config import BINARY_COLS, ENGINEERED_COLS, RAW_FEATURE_COLS
from data_mining.features import (
    DiabetesFeatureEngineer,
    build_preprocessor,
    get_categorical_feature_indices,
    get_transformed_feature_names,
)


def _sample_features(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    df = pd.DataFrame({col: rng.integers(0, 2, n) for col in RAW_FEATURE_COLS})
    df["BMI"] = rng.integers(15, 65, n)
    df["GenHlth"] = rng.integers(1, 6, n)
    df["Age"] = rng.integers(1, 14, n)
    df["Education"] = rng.integers(1, 7, n)
    df["Income"] = rng.integers(1, 9, n)
    df["MentHlth"] = rng.integers(0, 31, n)
    df["PhysHlth"] = rng.integers(0, 31, n)
    return df[RAW_FEATURE_COLS]


def test_who_bmi_and_engineered_formulas() -> None:
    X = _sample_features(6)
    X["BMI"] = [17, 22, 27, 32, 37, 85]
    X["Age"] = [2, 4, 5, 9, 10, 13]
    X["HighBP"] = [0, 1, 1, 1, 1, 1]
    X["HighChol"] = [0, 0, 1, 1, 1, 1]
    X["HeartDiseaseorAttack"] = [0, 0, 0, 1, 1, 1]
    X["Stroke"] = [0, 0, 0, 0, 1, 1]
    X["PhysActivity"] = [1, 1, 0, 0, 0, 0]
    X["Fruits"] = [1, 1, 1, 0, 0, 0]
    X["Veggies"] = [1, 1, 1, 1, 0, 0]
    X["Smoker"] = [0, 0, 1, 1, 1, 1]
    X["HvyAlcoholConsump"] = [0, 0, 0, 0, 1, 1]
    X["MentHlth"] = [0, 5, 10, 15, 20, 30]
    X["PhysHlth"] = [0, 2, 5, 10, 15, 30]

    eng = DiabetesFeatureEngineer(clip_bmi=True, add_engineered=True)
    out = eng.fit_transform(X)

    assert list(out["BMI"]) == [17, 22, 27, 32, 37, 70]
    assert list(out["BMI_Category"]) == [0, 1, 2, 3, 4, 5]
    assert list(out["Age_Group"]) == [0, 0, 1, 1, 2, 2]
    assert list(out["CardioRiskScore"]) == [0, 1, 2, 3, 4, 4]
    assert list(out["LifestyleScore"]) == [5, 5, 3, 2, 0, 0]
    assert list(out["TotalUnhealthyDays"]) == [0, 7, 15, 25, 35, 60]
    assert list(eng.get_feature_names_out()) == RAW_FEATURE_COLS + ENGINEERED_COLS


def test_preprocessor_scaling_and_categorical_indices() -> None:
    X = _sample_features(40)
    prep_scaled = build_preprocessor(scale_numeric=True, clip_bmi=True, add_engineered=True)
    out_scaled = prep_scaled.fit_transform(X)

    expected_names = get_transformed_feature_names(add_engineered=True)
    assert list(out_scaled.columns) == expected_names
    assert np.isclose(out_scaled["BMI"].mean(), 0.0, atol=1e-6)
    assert np.isclose(out_scaled["BMI"].std(ddof=0), 1.0, atol=1e-6)

    cat_idx = get_categorical_feature_indices(add_engineered=True)
    assert [expected_names[i] for i in cat_idx] == BINARY_COLS
    for col in BINARY_COLS:
        assert set(out_scaled[col].unique()).issubset({0, 1})

    prep_unscaled = build_preprocessor(scale_numeric=False, clip_bmi=True, add_engineered=True)
    out_unscaled = prep_unscaled.fit_transform(X)
    assert list(out_unscaled.columns) == expected_names
    assert out_unscaled["BMI"].equals(X["BMI"].clip(12, 70))
