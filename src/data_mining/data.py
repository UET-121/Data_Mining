"""Dataset downloading, loading, validation, and reproducible stratified splitting."""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from data_mining.config import (
    CLASS_IDS,
    CLASS_LABELS,
    CONTINUOUS_COLS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RANDOM_STATE,
    RAW_DATA_FILENAME,
    RAW_DATA_PATH,
    RAW_FEATURE_COLS,
    TARGET_COL,
    TEST_SIZE,
)

KAGGLE_PUBLIC_ZIP_URL: str = (
    "https://www.kaggle.com/api/v1/datasets/download/alexteboul/diabetes-health-indicators-dataset"
)


def download_dataset(dest_dir: Path = DATA_RAW_DIR, force: bool = False) -> Path:
    """Download and extract the BRFSS 2015 three-class diabetes dataset CSV."""
    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    csv_path = dest_dir / RAW_DATA_FILENAME

    if csv_path.exists() and csv_path.stat().st_size > 1_000_000 and not force:
        return csv_path

    zip_path = dest_dir / "diabetes_brfss2015.zip"
    req = urllib.request.Request(
        KAGGLE_PUBLIC_ZIP_URL,
        headers={"User-Agent": "Mozilla/5.0 (compatible; DataMiningProject/1.0)"},
    )
    with urllib.request.urlopen(req, timeout=120) as response, zip_path.open("wb") as out_file:
        shutil.copyfileobj(response, out_file)

    if not zipfile.is_zipfile(zip_path):
        zip_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded payload from {KAGGLE_PUBLIC_ZIP_URL} is not a valid zip archive."
        )

    with zipfile.ZipFile(zip_path, "r") as zf:
        matching = [m for m in zf.namelist() if m.endswith(RAW_DATA_FILENAME)]
        if not matching:
            raise FileNotFoundError(
                f"{RAW_DATA_FILENAME} not found in downloaded archive: {zf.namelist()}"
            )
        with zf.open(matching[0]) as src, csv_path.open("wb") as dst:
            shutil.copyfileobj(src, dst)

    zip_path.unlink(missing_ok=True)
    return csv_path


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load raw BRFSS 2015 CSV, validate schema, and cast columns to compact integer types."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at {path}. Run download_dataset() first.")

    df = pd.read_csv(path)
    expected_cols = {TARGET_COL, *RAW_FEATURE_COLS}
    missing_cols = expected_cols - set(df.columns)
    extra_cols = set(df.columns) - expected_cols
    if missing_cols or extra_cols:
        raise ValueError(
            f"Unexpected schema. Missing={sorted(missing_cols)}, Extra={sorted(extra_cols)}"
        )

    ordered_cols = [TARGET_COL, *RAW_FEATURE_COLS]
    df = df[ordered_cols].copy()

    if df.isna().any().any():
        na_counts = df.isna().sum()
        raise ValueError(
            f"Unexpected missing values in raw data: {na_counts[na_counts > 0].to_dict()}"
        )

    for col in ordered_cols:
        vals = df[col].to_numpy(dtype=np.float64)
        if not np.allclose(vals, np.round(vals)):
            raise ValueError(f"Column {col} contains non-integer values.")
        target_dtype = np.int16 if col in CONTINUOUS_COLS else np.int8
        df[col] = np.round(vals).astype(target_dtype)

    observed_classes = set(df[TARGET_COL].unique().tolist())
    if observed_classes != set(CLASS_IDS):
        raise ValueError(f"Unexpected target classes: {sorted(observed_classes)}")

    return df


def validate_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Run comprehensive schema, duplicate, outlier, and class-distribution checks."""
    n_rows, n_cols = df.shape
    missing_per_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}

    class_counts = {int(k): int(v) for k, v in df[TARGET_COL].value_counts().sort_index().items()}
    class_props = {k: round(v / n_rows, 6) for k, v in class_counts.items()}

    full_dup_mask = df.duplicated(keep="first")
    full_dup_count = int(full_dup_mask.sum())
    dup_by_class = {int(k): int(df.loc[full_dup_mask, TARGET_COL].eq(k).sum()) for k in CLASS_IDS}

    feat_dup_mask = df.duplicated(subset=RAW_FEATURE_COLS, keep="first")
    feat_dup_count = int(feat_dup_mask.sum())

    label_cardinality = df.groupby(RAW_FEATURE_COLS, sort=False)[TARGET_COL].nunique()
    conflicting_groups = int((label_cardinality > 1).sum())
    conflicting_keys = label_cardinality[label_cardinality > 1].index
    if conflicting_groups > 0:
        conflict_mask = df.set_index(RAW_FEATURE_COLS).index.isin(conflicting_keys)
        conflicting_rows = int(conflict_mask.sum())
    else:
        conflicting_rows = 0

    feature_ranges = {
        col: {
            "min": int(df[col].min()),
            "max": int(df[col].max()),
            "nunique": int(df[col].nunique()),
            "dtype": str(df[col].dtype),
        }
        for col in df.columns
    }

    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "columns": df.columns.tolist(),
        "missing_total": int(sum(missing_per_col.values())),
        "missing_per_column": missing_per_col,
        "class_counts": class_counts,
        "class_labels": {str(k): v for k, v in CLASS_LABELS.items()},
        "class_proportions": class_props,
        "full_duplicates_count": full_dup_count,
        "full_duplicates_pct": round(100.0 * full_dup_count / n_rows, 4),
        "full_duplicates_by_class": dup_by_class,
        "feature_only_duplicates_count": feat_dup_count,
        "conflicting_feature_groups": conflicting_groups,
        "conflicting_feature_rows": conflicting_rows,
        "bmi_min": int(df["BMI"].min()),
        "bmi_max": int(df["BMI"].max()),
        "bmi_gt_70_count": int((df["BMI"] > 70).sum()),
        "bmi_lt_12_count": int((df["BMI"] < 12).sum()),
        "feature_ranges": feature_ranges,
    }


def split_and_save(
    df: pd.DataFrame,
    deduplicate: bool = False,
    output_dir: Path = DATA_PROCESSED_DIR,
    suffix: str = "",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform stratified 80/20 split (after optional pre-split deduplication) and save artifacts."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df_work = df.copy()
    if deduplicate:
        df_work = df_work.drop_duplicates(keep="first")

    orig_indices = df_work.index.to_numpy(dtype=np.int64)
    train_pos, test_pos = train_test_split(
        np.arange(len(df_work)),
        test_size=TEST_SIZE,
        stratify=df_work[TARGET_COL].to_numpy(),
        random_state=RANDOM_STATE,
    )

    train_idx = orig_indices[train_pos]
    test_idx = orig_indices[test_pos]

    train_df = df_work.iloc[train_pos].reset_index(drop=True)
    test_df = df_work.iloc[test_pos].reset_index(drop=True)

    train_df.to_parquet(output_dir / f"train{suffix}.parquet", index=False)
    test_df.to_parquet(output_dir / f"test{suffix}.parquet", index=False)
    np.save(output_dir / f"train_indices{suffix}.npy", train_idx)
    np.save(output_dir / f"test_indices{suffix}.npy", test_idx)

    return train_df, test_df


def load_train_data(
    deduplicated: bool = False,
    data_dir: Path = DATA_PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load ONLY the training split for EDA/CV/tuning/unsupervised discovery."""
    suffix = "_dedup" if deduplicated else ""
    path = Path(data_dir) / f"train{suffix}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Processed training split not found at {path}.")
    df = pd.read_parquet(path)
    return df[RAW_FEATURE_COLS].copy(), df[TARGET_COL].astype(int).copy()


def load_test_data(
    deduplicated: bool = False,
    data_dir: Path = DATA_PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load the held-out test split. RESERVED EXCLUSIVELY FOR WEEK 5 FINAL EVALUATION."""
    suffix = "_dedup" if deduplicated else ""
    path = Path(data_dir) / f"test{suffix}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Processed test split not found at {path}.")
    df = pd.read_parquet(path)
    return df[RAW_FEATURE_COLS].copy(), df[TARGET_COL].astype(int).copy()
