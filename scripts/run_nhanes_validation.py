"""Run Step 2: NHANES (2017-2020 & 2021-2023) lab-validated diabetes audit & benchmark."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from data_mining.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, REPORTS_DIR
from data_mining.nhanes import (
    build_nhanes_clean_dataset,
    compute_discordance_audit,
    plot_nhanes_discordance,
    plot_nhanes_signal_ceiling,
    run_signal_ceiling_benchmark,
    write_json_atomic,
)
from data_mining.paths import to_repo_relative


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build NHANES adult dataset, self-report vs ADA lab audit, and signal ceiling."
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=DATA_RAW_DIR / "nhanes", help="raw NHANES XPT directory"
    )
    parser.add_argument(
        "--out-parquet",
        type=Path,
        default=DATA_PROCESSED_DIR / "nhanes" / "nhanes_adults_clean.parquet",
        help="output harmonized NHANES Parquet path",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=REPORTS_DIR / "v2" / "nhanes",
        help="output directory for CSV/JSON validation reports",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=REPORTS_DIR / "v2" / "figures",
        help="output directory for figures",
    )
    args = parser.parse_args(argv)

    print("[nhanes] Building harmonized adult dataset (2005-2023, 8 cycles)...")
    df, build_meta = build_nhanes_clean_dataset(raw_dir=args.raw_dir, out_path=args.out_parquet)
    print(f"  -> {build_meta['rows_total_adults']:,} adult rows saved to {args.out_parquet}")

    print("[nhanes] Computing self-report vs ADA lab discordance audit...")
    rates_df, cm_df, audit_meta = compute_discordance_audit(df)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    rates_df.to_csv(args.report_dir / "undiagnosed_rates_by_cycle.csv", index=False)
    cm_df.to_csv(args.report_dir / "self_report_vs_lab_confusion.csv", index=False)

    print("[nhanes] Running 5-fold CV signal-ceiling benchmark...")
    bench_df = run_signal_ceiling_benchmark(df)
    bench_df.to_csv(args.report_dir / "nhanes_signal_ceiling.csv", index=False)

    fig1 = plot_nhanes_discordance(
        rates_df, cm_df, save_path=args.figures_dir / "nhanes_self_report_vs_lab.png"
    )
    fig2 = plot_nhanes_signal_ceiling(
        bench_df, save_path=args.figures_dir / "nhanes_signal_ceiling.png"
    )

    summary = {
        "build": build_meta,
        "audit_meta": audit_meta,
        "pooled_rates": rates_df[rates_df["cycle"] == "pooled"].to_dict(orient="records"),
        "signal_ceiling": bench_df.to_dict(orient="records"),
        "figures": [to_repo_relative(fig1), to_repo_relative(fig2)],
    }
    summary_path = args.report_dir / "nhanes_validation_summary.json"
    write_json_atomic(summary, summary_path)

    print(f"[nhanes] Summary written to {summary_path}")
    print(bench_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
