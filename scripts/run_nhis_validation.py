"""Build NHIS Sample Adult (2019–2024) clean dataset, HHX overlap audit & GroupCV benchmark."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from data_mining.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, REPORTS_DIR
from data_mining.nhis import (
    NHIS_DEFAULT_YEARS,
    build_nhis_clean_dataset,
    run_nhis_validation,
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=DATA_RAW_DIR / "nhis")
    parser.add_argument(
        "--out-parquet",
        type=Path,
        default=DATA_PROCESSED_DIR / "nhis" / "nhis_adults_clean.parquet",
    )
    parser.add_argument("--report-dir", type=Path, default=REPORTS_DIR / "v2" / "nhis")
    parser.add_argument("--figures-dir", type=Path, default=REPORTS_DIR / "v2" / "figures")
    parser.add_argument("--years", nargs="+", type=int, default=list(NHIS_DEFAULT_YEARS))
    args = parser.parse_args(argv)

    print(f"[nhis] Building harmonized dataset for years={args.years}...")
    df, build_meta = build_nhis_clean_dataset(
        raw_dir=args.raw_dir, out_path=args.out_parquet, years=args.years
    )
    print(
        f"  -> {build_meta['rows_total_valid']:,} valid rows saved to {args.out_parquet} "
        f"(2019-2020 HHX overlap flagged: {build_meta['rows_2020_hhx_reinterview_overlap']:,})"
    )

    print("[nhis] Running yearly distribution, SMD, geometry & 5-fold GroupCV probe...")
    summary = run_nhis_validation(
        df, build_meta=build_meta, report_dir=args.report_dir, figures_dir=args.figures_dir
    )
    print(
        f"  -> Pooled counts: {summary['pooled_counts']} | "
        f"D_M(0,1)={summary['mahalanobis']['dm_0_1']}, "
        f"D_M(1,2)={summary['mahalanobis']['dm_1_2']}, "
        f"D_M(0,2)={summary['mahalanobis']['dm_0_2']}, "
        f"Prop-Odds cos={summary['proportional_odds_cosine']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
