"""Build NHIS V3 Dev/Holdout parquets, semantic crosswalk CSV, and schema audit JSON."""

from __future__ import annotations

from data_mining.nhis_v3 import build_nhis_v3_datasets


def main() -> int:
    audit = build_nhis_v3_datasets()
    print("[nhis_v3] built datasets ->", audit["output_dir"])
    print("  record_group_id overlap:", audit["record_group_id_overlap"])
    print("  composite collision:", audit["composite_quasi_id_dev_vs_holdout"])
    for key in ("dev_summary", "holdout_2024_summary"):
        s = audit[key]
        print(
            f"  {key}: n={s['n_rows']} classes={s['class_counts']} "
            f"ratio={s['ratio_0_1_2']} k4_bag={s['k4_bag_ratio']} "
            f"strata={s['n_strata_total']} psu_c1={s['n_psu_with_c1']}/{s['n_psu_total']} "
            f"psu_c2={s['n_psu_with_c2']}/{s['n_psu_total']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
