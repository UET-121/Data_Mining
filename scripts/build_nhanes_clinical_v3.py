"""Build physically-separated NHANES clinical V3 Dev & Holdout parquets and audit JSON."""

from __future__ import annotations

import json

from data_mining.nhanes_clinical_v3 import build_nhanes_v3_datasets


def main() -> int:
    audit = build_nhanes_v3_datasets()
    print("[nhanes_v3] built datasets ->", audit["output_dir"])
    print("  SEQN overlap Dev/Holdout:", audit["seqn_dev_holdout_overlap"])
    print("  RIDEXPRG 4-way:", audit["ridexprg_4way_counts"])
    for key in (
        "V3-C_dev",
        "V3-C_holdout_2021_2023",
        "V3-C-OGTT_dev_2005_2014",
        "V3-C-OGTT_holdout_2015_2016",
        "V3-B2_dev",
        "V3-B2_holdout_2021_2023",
        "V3-B1a_dev",
        "V3-B1a_holdout_2021_2023",
    ):
        st = audit["tracks"][key]
        print(
            f"  {key}: n={st['n_rows']} classes={st['class_counts']} "
            f"c2%={st['class_pcts']['2']}% strata={st['n_strata_with_c2']}/{st['n_strata_total']} "
            f"psu={st['n_psu_with_c2']}/{st['n_psu_total']}"
        )
    print("  Med skip audit:", json.dumps(audit["medication_skip_audit_v3c"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
