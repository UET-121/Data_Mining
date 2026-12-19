"""Core unit tests for config, data, features, and evaluation modules."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_mining.config import RAW_FEATURE_COLS, TARGET_COL
from data_mining.data import split_and_save, validate_dataset
from data_mining.evaluate import compute_metrics, optimize_thresholds
from data_mining.features import DiabetesFeatureEngineer, build_preprocessor


def _make_synthetic_df(
    n_per_class: tuple[int, int, int] = (40, 10, 20), seed: int = 42
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_total = sum(n_per_class)
    data: dict[str, np.ndarray] = {
        "HighBP": rng.integers(0, 2, n_total),
        "HighChol": rng.integers(0, 2, n_total),
        "CholCheck": rng.integers(0, 2, n_total),
        "BMI": rng.integers(15, 78, n_total),
        "Smoker": rng.integers(0, 2, n_total),
        "Stroke": rng.integers(0, 2, n_total),
        "HeartDiseaseorAttack": rng.integers(0, 2, n_total),
        "PhysActivity": rng.integers(0, 2, n_total),
        "Fruits": rng.integers(0, 2, n_total),
        "Veggies": rng.integers(0, 2, n_total),
        "HvyAlcoholConsump": rng.integers(0, 2, n_total),
        "AnyHealthcare": rng.integers(0, 2, n_total),
        "NoDocbcCost": rng.integers(0, 2, n_total),
        "GenHlth": rng.integers(1, 6, n_total),
        "MentHlth": rng.integers(0, 31, n_total),
        "PhysHlth": rng.integers(0, 31, n_total),
        "DiffWalk": rng.integers(0, 2, n_total),
        "Sex": rng.integers(0, 2, n_total),
        "Age": rng.integers(1, 14, n_total),
        "Education": rng.integers(1, 7, n_total),
        "Income": rng.integers(1, 9, n_total),
    }
    labels = np.concatenate(
        [
            np.zeros(n_per_class[0], dtype=np.int8),
            np.ones(n_per_class[1], dtype=np.int8),
            np.full(n_per_class[2], 2, dtype=np.int8),
        ]
    )
    df = pd.DataFrame(data)[RAW_FEATURE_COLS]
    df.insert(0, TARGET_COL, labels)
    return df


def test_validate_and_split_no_overlap(tmp_path) -> None:
    df = _make_synthetic_df()
    # Add an explicit duplicate row
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    summary = validate_dataset(df)
    assert summary["missing_total"] == 0
    assert summary["full_duplicates_count"] >= 1

    train_raw, test_raw = split_and_save(df, deduplicate=False, output_dir=tmp_path, suffix="")
    assert len(train_raw) + len(test_raw) == len(df)
    tr_idx = set(np.load(tmp_path / "train_indices.npy").tolist())
    te_idx = set(np.load(tmp_path / "test_indices.npy").tolist())
    assert tr_idx.isdisjoint(te_idx)

    train_dedup, test_dedup = split_and_save(
        df, deduplicate=True, output_dir=tmp_path, suffix="_dedup"
    )
    assert len(train_dedup) + len(test_dedup) < len(df)
    assert pd.concat([train_dedup, test_dedup], ignore_index=True).duplicated().sum() == 0


def test_feature_engineer_and_preprocessor() -> None:
    df = _make_synthetic_df()
    X = df[RAW_FEATURE_COLS].copy()
    X.iloc[0, X.columns.get_loc("BMI")] = 95

    eng = DiabetesFeatureEngineer(clip_bmi=True, add_engineered=True)
    X_eng = eng.fit_transform(X)
    assert X_eng["BMI"].max() <= 70
    for col in (
        "BMI_Category",
        "Age_Group",
        "CardioRiskScore",
        "LifestyleScore",
        "TotalUnhealthyDays",
    ):
        assert col in X_eng.columns

    prep = build_preprocessor(scale_numeric=True, clip_bmi=True, add_engineered=True)
    X_proc = prep.fit_transform(X)
    assert isinstance(X_proc, pd.DataFrame)
    assert X_proc.shape == (len(X), 26)
    assert set(X_proc["HighBP"].unique()).issubset({0, 1})


def test_compute_metrics_and_threshold_opt() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 2, 2, 2])
    y_proba = np.array(
        [
            [0.80, 0.15, 0.05],
            [0.75, 0.15, 0.10],
            [0.65, 0.25, 0.10],
            [0.45, 0.35, 0.20],
            [0.40, 0.35, 0.25],
            [0.10, 0.20, 0.70],
            [0.15, 0.25, 0.60],
            [0.20, 0.15, 0.65],
        ]
    )
    base_pred = np.argmax(y_proba, axis=1)
    base_metrics = compute_metrics(y_true, base_pred, y_proba)
    assert base_metrics["recall_1"] == 0.0

    w, opt_metrics = optimize_thresholds(y_true, y_proba, n_restarts=8)
    assert len(w) == 3
    assert opt_metrics["macro_f1"] >= base_metrics["macro_f1"]
