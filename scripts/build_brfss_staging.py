"""Build clean, harmonized, deduplicated BRFSS staging Parquet files (Step 1)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from data_mining.brfss_raw import DEFAULT_STAGING_YEARS, run_staging_pipeline
from data_mining.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, REPORTS_DIR


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stream BRFSS 2011-2023 raw files into harmonized clean Parquet staging."
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=list(DEFAULT_STAGING_YEARS),
        help="BRFSS years to process (default: 2011 2013 2015 2017 2019 2023)",
    )
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR, help="raw data directory")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DATA_PROCESSED_DIR / "brfss_staging",
        help="output directory for staged Parquet files",
    )
    parser.add_argument(
        "--audit-path",
        type=Path,
        default=REPORTS_DIR / "v2" / "brfss_staging_audit.json",
        help="output JSON audit report path",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=50_000,
        help="rows per streaming chunk",
    )
    parser.add_argument(
        "--no-dedup",
        action="store_true",
        help="retain exact duplicate rows instead of deduplicating",
    )
    parser.add_argument(
        "--skip-merged",
        action="store_true",
        help="do not build brfss_extended_clean.parquet",
    )
    args = parser.parse_args(argv)
    run_staging_pipeline(
        years=args.years,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        audit_path=args.audit_path,
        chunksize=args.chunksize,
        deduplicate=not args.no_dedup,
        build_merged=not args.skip_merged,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
