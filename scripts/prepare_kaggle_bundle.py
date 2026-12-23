"""Build the private Kaggle utility dataset bundle (flat layout + v2_code_bundle.zip)
containing split indices, Track A 6-invariant manifest, 100-row parity fixture, and
single-source-of-truth V2 Python modules without exposing any secrets.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from data_mining.config import (
    CLASS_IDS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    PROJECT_ROOT,
    RAW_DATA_FILENAME,
    RAW_FEATURE_COLS,
    TARGET_COL,
)

KAGGLE_USERNAME = "datuet"
BUNDLE_SLUG = "brfss-v2-bundle"
BUNDLE_DIR = PROJECT_ROOT / "kaggle_kernels" / "dataset_bundle"

SRC_FILES_TO_SYNC: tuple[str, ...] = (
    "__init__.py",
    "config.py",
    "features.py",
    "features_v2.py",
    "decision_v2.py",
    "brfss_raw.py",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _sha256_int64(arr: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(arr, dtype=np.int64).tobytes()).hexdigest()


def build_bundle() -> Path:
    raw_csv = DATA_RAW_DIR / RAW_DATA_FILENAME
    train_pq = DATA_PROCESSED_DIR / "train.parquet"
    train_idx_path = DATA_PROCESSED_DIR / "train_indices.npy"
    test_idx_path = DATA_PROCESSED_DIR / "test_indices.npy"

    for req in (raw_csv, train_pq, train_idx_path, test_idx_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required Track A artifact missing: {req}")

    df_raw = pd.read_csv(raw_csv)
    train_idx = np.load(train_idx_path).astype(np.int64)
    test_idx = np.load(test_idx_path).astype(np.int64)
    assert set(train_idx.tolist()).isdisjoint(set(test_idx.tolist()))

    # Verify 100% row-for-row parity between raw_csv.iloc[train_idx] and train.parquet!
    df_train_from_raw = df_raw.iloc[train_idx].reset_index(drop=True)
    df_train_pq = pd.read_parquet(train_pq)
    expected_cols = [TARGET_COL, *RAW_FEATURE_COLS]
    assert list(df_raw.columns) == expected_cols
    assert list(df_train_pq.columns) == expected_cols
    raw_mat = np.rint(df_train_from_raw.to_numpy(dtype=np.float64)).astype(np.int64)
    pq_mat = np.rint(df_train_pq.to_numpy(dtype=np.float64)).astype(np.int64)
    if not np.array_equal(raw_mat, pq_mat):
        raise RuntimeError("CRITICAL: raw_csv.iloc[train_indices] != train.parquet!")

    edge_rows = pd.concat([df_train_from_raw.head(5), df_train_from_raw.tail(5)], ignore_index=True)
    edge_hash = hashlib.sha256(
        np.rint(edge_rows.to_numpy(dtype=np.float64)).astype(np.int64).tobytes()
    ).hexdigest()[:16]

    y_all = np.rint(df_raw[TARGET_COL].to_numpy(dtype=np.float64)).astype(np.int64)
    y_train = np.rint(df_train_from_raw[TARGET_COL].to_numpy(dtype=np.float64)).astype(np.int64)

    manifest = {
        "schema_version": "2.0.0",
        "raw_csv_filename": RAW_DATA_FILENAME,
        "raw_csv_size": raw_csv.stat().st_size,
        "raw_csv_sha256": _sha256_file(raw_csv),
        "raw_csv_sha256_prefix": _sha256_file(raw_csv)[:16],
        "n_rows": len(df_raw),
        "n_cols": len(df_raw.columns),
        "columns": list(df_raw.columns),
        "schema_hash": hashlib.sha256(",".join(df_raw.columns).encode("utf-8")).hexdigest()[:16],
        "raw_class_counts": {str(c): int(np.sum(y_all == c)) for c in CLASS_IDS},
        "train_class_counts": {str(c): int(np.sum(y_train == c)) for c in CLASS_IDS},
        "train_indices_sha256_prefix": _sha256_int64(train_idx)[:16],
        "test_indices_sha256_prefix": _sha256_int64(test_idx)[:16],
        "train_edge_rows_sha256_prefix": edge_hash,
        "duplicates_retained": True,
        "verified_parity_with_train_parquet": True,
    }

    if BUNDLE_DIR.exists():
        shutil.rmtree(BUNDLE_DIR)
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    shutil.copy2(train_idx_path, BUNDLE_DIR / "train_indices.npy")
    shutil.copy2(test_idx_path, BUNDLE_DIR / "test_indices.npy")
    (BUNDLE_DIR / "dataset_manifest_track_a.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    # Fixed 100-row parity fixture from train split for Kaggle vs local refit check
    parity_fixture = df_train_from_raw.iloc[:100][RAW_FEATURE_COLS].copy()
    parity_fixture.to_parquet(BUNDLE_DIR / "parity_fixture_100.parquet", index=False)

    # Pack code into a flat archive file (.tar.gz / .pkg.zip) so Kaggle preserves exact tree
    # Note: Kaggle auto-unpacks top-level .zip files on upload, so we name it .pyz_bundle
    # (a standard zip file that Kaggle keeps intact verbatim as a single file!).
    pkg_path = BUNDLE_DIR / "v2_code_bundle.bin"
    with zipfile.ZipFile(pkg_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in SRC_FILES_TO_SYNC:
            zf.write(
                PROJECT_ROOT / "src" / "data_mining" / fname,
                arcname=f"src/data_mining/{fname}",
            )
        zf.write(
            PROJECT_ROOT / "kaggle_kernels" / "common" / "__init__.py",
            arcname="common/__init__.py",
        )
        zf.write(
            PROJECT_ROOT / "kaggle_kernels" / "common" / "utils.py",
            arcname="common/utils.py",
        )

    metadata = {
        "title": "BRFSS V2 Split Manifest & Code Bundle",
        "id": f"{KAGGLE_USERNAME}/{BUNDLE_SLUG}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    (BUNDLE_DIR / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[bundle] Built flat Kaggle dataset bundle at {BUNDLE_DIR}")
    print(f"[bundle] Files: {[p.name for p in sorted(BUNDLE_DIR.iterdir())]}")
    return BUNDLE_DIR


if __name__ == "__main__":
    build_bundle()
    sys.exit(0)
