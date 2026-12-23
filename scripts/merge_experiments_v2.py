"""Merge immutable per-kernel raw CSV logs into the single canonical reports/v2/experiments_v2.csv."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from data_mining.config import REPORTS_DIR

CANONICAL_CSV: Path = REPORTS_DIR / "v2" / "experiments_v2.csv"

REQUIRED_COLUMNS: list[str] = [
    "experiment_id",
    "track",
    "tier",
    "model_family",
    "strategy",
    "feature_set",
    "cv_protocol",
    "n_outer_folds",
    "n_seeds",
    "macro_f1_mean",
    "macro_f1_std",
    "f1_c0",
    "f1_c1",
    "f1_c2",
    "recall_c0",
    "recall_c1",
    "recall_c2",
    "precision_c0",
    "precision_c1",
    "precision_c2",
    "balanced_accuracy",
    "roc_auc_ovr",
    "pr_auc_ovr",
    "pr_auc_c1",
    "logloss",
    "balanced_logloss",
    "ece",
    "cohen_kappa_weighted",
    "accuracy",
    "decision_rule",
    "fit_time_sec",
    "source_kernel",
    "timestamp_utc",
    "notes",
]


def merge_logs(v2_dir: Path = REPORTS_DIR / "v2", out_csv: Path = CANONICAL_CSV) -> pd.DataFrame:
    log_files = sorted(v2_dir.glob("kernel_*_out/log*.csv"))
    frames: list[pd.DataFrame] = []
    for lf in log_files:
        if lf.stat().st_size == 0:
            continue
        df = pd.read_csv(lf)
        for col in REQUIRED_COLUMNS:
            if col not in df.columns:
                df[col] = ""
        frames.append(df[REQUIRED_COLUMNS])

    if not frames:
        raise FileNotFoundError(f"No kernel log CSV files found under {v2_dir}")

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["experiment_id"], keep="last")
    merged = merged.sort_values(
        by=["track", "macro_f1_mean", "pr_auc_c1"], ascending=[True, False, False]
    ).reset_index(drop=True)

    # Validate zero NaN in core metrics
    for col in ("macro_f1_mean", "roc_auc_ovr", "pr_auc_c1"):
        if merged[col].isna().any():
            raise ValueError(f"Canonical experiment log contains NaN in required metric '{col}'")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)
    print(f"[merge] Wrote {len(merged)} unique experiments to {out_csv}")
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge per-kernel V2 experiment logs.")
    parser.add_argument("--v2-dir", type=Path, default=REPORTS_DIR / "v2")
    parser.add_argument("--out-csv", type=Path, default=CANONICAL_CSV)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    df = merge_logs(args.v2_dir, args.out_csv)
    if args.validate:
        assert df["experiment_id"].is_unique
        print("[merge] Validation PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
