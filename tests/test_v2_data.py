"""Verify Track A dataset and split-manifest invariants from docs/PLAN_v2.md."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from data_mining.config import (
    CLASS_IDS,
    DATA_PROCESSED_DIR,
    PROJECT_ROOT,
    RAW_DATA_PATH,
    RAW_FEATURE_COLS,
    TARGET_COL,
)


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_track_a_manifest_and_split_invariants() -> None:
    manifest_path = PROJECT_ROOT / "data" / "manifests" / "track_a.json"
    assert manifest_path.is_file(), "data/manifests/track_a.json missing"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    file_meta = manifest["files"][RAW_DATA_PATH.name]
    assert RAW_DATA_PATH.is_file(), f"Missing raw CSV at {RAW_DATA_PATH}"
    # Invariant 1: exact size and SHA-256 against committed manifest.
    assert RAW_DATA_PATH.stat().st_size == file_meta["size"]
    assert _sha256_file(RAW_DATA_PATH) == file_meta["sha256"]

    # Invariant 2 & 3: exact shape and column schema.
    raw_df = pd.read_csv(RAW_DATA_PATH)
    assert raw_df.shape == (253_680, file_meta["n_cols"])
    assert set(raw_df.columns) == {TARGET_COL, *RAW_FEATURE_COLS}

    # Invariant 4: exact class distribution.
    counts = raw_df[TARGET_COL].astype(int).value_counts().sort_index().to_dict()
    assert counts == {0: 213_703, 1: 4_631, 2: 35_346}

    # Invariant 5: train/test indices cover full dataset without overlap (duplicates retained).
    train_idx_path = DATA_PROCESSED_DIR / "train_indices.npy"
    test_idx_path = DATA_PROCESSED_DIR / "test_indices.npy"
    train_path = DATA_PROCESSED_DIR / "train.parquet"
    test_path = DATA_PROCESSED_DIR / "test.parquet"
    assert train_idx_path.is_file() and test_idx_path.is_file()
    assert train_path.is_file() and test_path.is_file()

    train_idx = np.load(train_idx_path)
    test_idx = np.load(test_idx_path)
    assert len(train_idx) == 202_944
    assert len(test_idx) == 50_736
    assert len(set(train_idx.tolist()) & set(test_idx.tolist())) == 0
    assert len(train_idx) + len(test_idx) == len(raw_df)

    # Invariant 6: head/tail rows match split positions and all 3 classes exist in both splits.
    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    assert set(train_df[TARGET_COL].unique().tolist()) == set(CLASS_IDS)
    assert set(test_df[TARGET_COL].unique().tolist()) == set(CLASS_IDS)
    assert np.allclose(
        raw_df.iloc[train_idx[:5]][RAW_FEATURE_COLS].to_numpy(),
        train_df.iloc[:5][RAW_FEATURE_COLS].to_numpy(),
    )
    assert np.allclose(
        raw_df.iloc[test_idx[-5:]][RAW_FEATURE_COLS].to_numpy(),
        test_df.iloc[-5:][RAW_FEATURE_COLS].to_numpy(),
    )
