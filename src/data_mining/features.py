"""Feature engineering, scikit-learn preprocessing pipelines, and feature selection."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import RFE, chi2, mutual_info_classif
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_mining.config import (
    BINARY_COLS,
    CONTINUOUS_COLS,
    ENGINEERED_COLS,
    ORDINAL_COLS,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
)


def _bmi_to_who_category(bmi: np.ndarray) -> np.ndarray:
    """Map numeric BMI values into 6 ordered WHO categories (0=Underweight .. 5=Obesity III)."""
    cats = np.zeros(len(bmi), dtype=np.int8)
    cats[(bmi >= 18.5) & (bmi < 25.0)] = 1
    cats[(bmi >= 25.0) & (bmi < 30.0)] = 2
    cats[(bmi >= 30.0) & (bmi < 35.0)] = 3
    cats[(bmi >= 35.0) & (bmi < 40.0)] = 4
    cats[bmi >= 40.0] = 5
    return cats


def _age_code_to_group(age_code: np.ndarray) -> np.ndarray:
    """Group 13 BRFSS age brackets into 3 life-stage tiers (0: 18-39, 1: 40-64, 2: 65+)."""
    groups = np.ones(len(age_code), dtype=np.int8)
    groups[age_code <= 4] = 0
    groups[age_code >= 10] = 2
    return groups


class DiabetesFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless row-wise feature engineering and optional BMI clipping for BRFSS 2015."""

    def __init__(
        self,
        clip_bmi: bool = True,
        bmi_min: float = 12.0,
        bmi_max: float = 70.0,
        add_engineered: bool = True,
    ) -> None:
        self.clip_bmi = clip_bmi
        self.bmi_min = bmi_min
        self.bmi_max = bmi_max
        self.add_engineered = add_engineered

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: pd.Series | None = None
    ) -> DiabetesFeatureEngineer:
        """Validate input columns and record fitted feature metadata."""
        df = self._to_dataframe(X)
        missing = [c for c in RAW_FEATURE_COLS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required input features: {missing}")
        self.n_features_in_ = len(RAW_FEATURE_COLS)
        self.feature_names_in_ = np.asarray(RAW_FEATURE_COLS, dtype=object)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        """Apply optional BMI clipping and compute engineered domain features."""
        df = self._to_dataframe(X)[RAW_FEATURE_COLS].copy()
        if self.clip_bmi:
            df["BMI"] = df["BMI"].clip(lower=self.bmi_min, upper=self.bmi_max)

        if self.add_engineered:
            bmi_vals = df["BMI"].to_numpy(dtype=np.float64)
            age_vals = df["Age"].to_numpy(dtype=np.float64)
            df["BMI_Category"] = _bmi_to_who_category(bmi_vals)
            df["Age_Group"] = _age_code_to_group(age_vals)
            df["CardioRiskScore"] = (
                df["HighBP"] + df["HighChol"] + df["HeartDiseaseorAttack"] + df["Stroke"]
            ).astype(np.int8)
            df["LifestyleScore"] = (
                df["PhysActivity"]
                + df["Fruits"]
                + df["Veggies"]
                + (1 - df["Smoker"])
                + (1 - df["HvyAlcoholConsump"])
            ).astype(np.int8)
            df["TotalUnhealthyDays"] = (df["MentHlth"] + df["PhysHlth"]).astype(np.int16)

        return df

    def get_feature_names_out(
        self, input_features: list[str] | np.ndarray | None = None
    ) -> np.ndarray:
        """Return exact output feature names in DataFrame column order."""
        cols = list(RAW_FEATURE_COLS)
        if self.add_engineered:
            cols.extend(ENGINEERED_COLS)
        return np.asarray(cols, dtype=object)

    @staticmethod
    def _to_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X
        arr = np.asarray(X)
        if arr.ndim != 2 or arr.shape[1] != len(RAW_FEATURE_COLS):
            raise ValueError(
                f"Expected 2D input with {len(RAW_FEATURE_COLS)} columns, got shape {arr.shape}."
            )
        return pd.DataFrame(arr, columns=RAW_FEATURE_COLS)


def get_transformed_feature_names(add_engineered: bool = True) -> list[str]:
    """Return ordered feature names produced by build_preprocessor()."""
    numeric_cols = CONTINUOUS_COLS + ORDINAL_COLS + (ENGINEERED_COLS if add_engineered else [])
    return [*numeric_cols, *BINARY_COLS]


def get_categorical_feature_indices(add_engineered: bool = True) -> list[int]:
    """Return exact column indices of binary categorical columns after build_preprocessor()."""
    ordered = get_transformed_feature_names(add_engineered=add_engineered)
    return [i for i, col in enumerate(ordered) if col in BINARY_COLS]


def build_preprocessor(
    scale_numeric: bool = True,
    clip_bmi: bool = True,
    add_engineered: bool = True,
) -> Pipeline:
    """Build reusable feature engineering + ColumnTransformer preprocessing pipeline."""
    numeric_cols = CONTINUOUS_COLS + ORDINAL_COLS + (ENGINEERED_COLS if add_engineered else [])
    num_transformer = StandardScaler() if scale_numeric else "passthrough"

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", num_transformer, numeric_cols),
            ("bin", "passthrough", BINARY_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    pipeline = Pipeline(
        steps=[
            (
                "engineer",
                DiabetesFeatureEngineer(
                    clip_bmi=clip_bmi,
                    add_engineered=add_engineered,
                ),
            ),
            ("transform", col_transformer),
        ]
    )
    pipeline.set_output(transform="pandas")
    return pipeline


def _stratified_subsample(
    X: pd.DataFrame,
    y: pd.Series,
    max_samples: int,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    if len(X) <= max_samples:
        return X, y
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=max_samples, random_state=random_state)
    idx, _ = next(splitter.split(X, y))
    return X.iloc[idx], y.iloc[idx]


def compute_feature_selection(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    random_state: int = RANDOM_STATE,
    mi_sample_size: int = 50_000,
    rfe_sample_size: int = 80_000,
) -> pd.DataFrame:
    """Rank features using Mutual Information, Chi-square, and LightGBM RFE on training data."""
    eng = DiabetesFeatureEngineer(clip_bmi=True, add_engineered=True)
    X_eng = eng.fit_transform(X_train)
    feature_names = list(X_eng.columns)

    # 1. Mutual Information on stratified subsample for speed & discrete feature handling
    X_mi, y_mi = _stratified_subsample(X_eng, y_train, mi_sample_size, random_state=random_state)
    discrete_mask = [col not in CONTINUOUS_COLS for col in feature_names]
    mi_scores = mutual_info_classif(
        X_mi, y_mi, discrete_features=discrete_mask, random_state=random_state
    )

    # 2. Chi-square on full non-negative training features
    chi2_scores, chi2_pvals = chi2(X_eng.clip(lower=0), y_train)

    # 3. Recursive Feature Elimination with LightGBM
    X_rfe, y_rfe = _stratified_subsample(X_eng, y_train, rfe_sample_size, random_state=random_state)
    rfe_estimator = LGBMClassifier(
        n_estimators=80,
        max_depth=6,
        learning_rate=0.08,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    rfe = RFE(estimator=rfe_estimator, n_features_to_select=10, step=1)
    rfe.fit(X_rfe, y_rfe)

    result = pd.DataFrame(
        {
            "feature": feature_names,
            "is_engineered": [col in ENGINEERED_COLS for col in feature_names],
            "mi_score": mi_scores,
            "chi2_stat": chi2_scores,
            "chi2_pvalue": chi2_pvals,
            "rfe_ranking": rfe.ranking_.astype(int),
            "rfe_selected_top10": rfe.support_.astype(bool),
        }
    )
    result["mi_rank"] = result["mi_score"].rank(ascending=False, method="min").astype(int)
    result["chi2_rank"] = result["chi2_stat"].rank(ascending=False, method="min").astype(int)
    result["rfe_rank"] = result["rfe_ranking"]
    result["avg_rank"] = (result["mi_rank"] + result["chi2_rank"] + result["rfe_rank"]) / 3.0
    result = result.sort_values(["avg_rank", "mi_score"], ascending=[True, False]).reset_index(
        drop=True
    )
    return result
