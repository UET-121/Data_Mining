"""Merge PLAN_v3 experiment logs into canonical reports/v3/experiments_v3.csv.

Completely independent from ``scripts/merge_experiments_v2.py`` (uses ``REQUIRED_COLUMNS_V3``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from data_mining.config import REPORTS_DIR
from data_mining.training_v3 import REQUIRED_COLUMNS_V3

CANONICAL_V3_CSV: Path = REPORTS_DIR / "v3" / "experiments_v3.csv"


def merge_v3_logs(
    v3_dir: Path = REPORTS_DIR / "v3",
    out_csv: Path = CANONICAL_V3_CSV,
) -> pd.DataFrame:
    patterns = (
        "kernel_v3_*_out/log_*.csv",
        "k03_out/log_k03.csv",
        "holdout_*_log.csv",
    )
    log_files: list[Path] = []
    for pat in patterns:
        log_files.extend(sorted(v3_dir.glob(pat)))

    frames: list[pd.DataFrame] = []
    for lf in log_files:
        if lf.stat().st_size == 0:
            continue
        df = pd.read_csv(lf)
        for col in REQUIRED_COLUMNS_V3:
            if col not in df.columns:
                df[col] = ""
        frames.append(df[REQUIRED_COLUMNS_V3])

    if not frames:
        raise FileNotFoundError(f"No V3 log CSV files found under {v3_dir}")

    merged = pd.concat(frames, ignore_index=True)
    merged = merged.drop_duplicates(subset=["experiment_id"], keep="last")
    sort_vals = pd.to_numeric(merged["macro_f1_2dof"], errors="coerce").fillna(-1.0)
    merged = merged.assign(_sort_f1=sort_vals)
    merged = (
        merged.sort_values(by=["track", "stage", "_sort_f1"], ascending=[True, True, False])
        .drop(columns=["_sort_f1"])
        .reset_index(drop=True)
    )

    # Validate zero NaN on core metrics for status == "ok"
    ok_rows = merged.loc[merged["status"] == "ok"]
    for col in ("macro_f1_default", "macro_f1_2dof", "roc_auc_ovr", "logloss"):
        vals = pd.to_numeric(ok_rows[col], errors="coerce")
        if vals.isna().any():
            bad_ids = ok_rows.loc[vals.isna(), "experiment_id"].tolist()[:5]
            raise ValueError(
                f"experiments_v3.csv contains NaN in required metric '{col}' for ok rows: {bad_ids}"
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_csv, index=False)
    print(f"[merge_v3] Wrote {len(merged)} unique V3 experiments to {out_csv}")
    return merged


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge PLAN_v3 experiment CSV logs.")
    parser.add_argument("--v3-dir", type=Path, default=REPORTS_DIR / "v3")
    parser.add_argument("--out-csv", type=Path, default=CANONICAL_V3_CSV)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()
    df = merge_v3_logs(args.v3_dir, args.out_csv)
    if args.validate:
        assert df["experiment_id"].is_unique
        assert list(df.columns) == REQUIRED_COLUMNS_V3
        print("[merge_v3] Validation PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
