"""Tests for dataset loading, validation, schema integrity, and train/test splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_mining.config import (
    DATA_PROCESSED_DIR,
    RAW_DATA_PATH,
    RAW_FEATURE_COLS,
    TARGET_COL,
)
from data_mining.data import (
    load_raw_data,
    load_test_data,
    load_train_data,
    split_and_save,
    validate_dataset,
)


def test_raw_dataset_and_processed_splits_exist_and_valid() -> None:
    if RAW_DATA_PATH.exists():
        raw_df = load_raw_data(RAW_DATA_PATH)
        assert raw_df.shape == (253680, 22)
        assert set(raw_df.columns) == {TARGET_COL, *RAW_FEATURE_COLS}
        summary = validate_dataset(raw_df)
        assert summary["missing_total"] == 0
        assert summary["class_counts"] == {0: 213703, 1: 4631, 2: 35346}

    for suffix, dedup in [("", False), ("_dedup", True)]:
        tr_path = DATA_PROCESSED_DIR / f"train{suffix}.parquet"
        te_path = DATA_PROCESSED_DIR / f"test{suffix}.parquet"
        tr_idx_path = DATA_PROCESSED_DIR / f"train_indices{suffix}.npy"
        te_idx_path = DATA_PROCESSED_DIR / f"test_indices{suffix}.npy"
        if tr_path.exists() and te_path.exists():
            X_tr, y_tr = load_train_data(deduplicated=dedup)
            X_te, y_te = load_test_data(deduplicated=dedup)
            assert list(X_tr.columns) == RAW_FEATURE_COLS
            assert list(X_te.columns) == RAW_FEATURE_COLS
            assert set(y_tr.unique()) == {0, 1, 2}
            assert set(y_te.unique()) == {0, 1, 2}

            tr_idx = set(np.load(tr_idx_path).tolist())
            te_idx = set(np.load(te_idx_path).tolist())
            assert len(tr_idx) == len(X_tr)
            assert len(te_idx) == len(X_te)
            assert tr_idx.isdisjoint(te_idx)


def test_deduplication_happens_before_split(tmp_path) -> None:
    rng = np.random.default_rng(123)
    base = pd.DataFrame(
        {col: rng.integers(0, 2, size=60) for col in RAW_FEATURE_COLS},
    )
    base["BMI"] = rng.integers(18, 40, size=60)
    base["GenHlth"] = rng.integers(1, 6, size=60)
    base["Age"] = rng.integers(1, 14, size=60)
    base["Education"] = rng.integers(1, 7, size=60)
    base["Income"] = rng.integers(1, 9, size=60)
    base["MentHlth"] = rng.integers(0, 31, size=60)
    base["PhysHlth"] = rng.integers(0, 31, size=60)
    base.insert(0, TARGET_COL, np.tile([0, 0, 0, 1, 2, 2], 10))

    # Duplicate exact rows across classes
    df_with_dups = pd.concat([base, base.iloc[:20]], ignore_index=True)
    tr_d, te_d = split_and_save(df_with_dups, deduplicate=True, output_dir=tmp_path, suffix="_d")
    combined = pd.concat([tr_d, te_d], ignore_index=True)
    assert combined.duplicated().sum() == 0
