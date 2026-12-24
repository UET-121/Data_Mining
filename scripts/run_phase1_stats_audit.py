"""Run Phase 1 statistical validation audit (M=200 CI coverage sim + real V3-C Dev check).

Outputs ``reports/v3/phase1_ci_simulation_audit.json`` (NEVER touches any locked holdout!).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from data_mining.antibias_v3 import (
    run_ci_coverage_simulation,
    stratified_bootstrap_macro_f1,
    survey_jackknife_weighted_macro_f1,
)
from data_mining.config import DATA_PROCESSED_DIR, REPORTS_DIR

OUT_PATH: Path = REPORTS_DIR / "v3" / "phase1_ci_simulation_audit.json"


def main() -> int:
    nominal = run_ci_coverage_simulation(
        n_sim=200, n_boot=400, n_strata=15, seed=42, sparse_c2=False
    )
    sparse = run_ci_coverage_simulation(n_sim=200, n_boot=400, n_strata=15, seed=42, sparse_c2=True)

    # Real V3-C Dev (2005-2020 ONLY — NEVER holdout!) ADA FPG rule verification
    v3c_dev = pd.read_parquet(DATA_PROCESSED_DIR / "nhanes_v3" / "v3_c_dev.parquet")
    y_dev = v3c_dev["pure_hba1c_012"].to_numpy(dtype=int)
    fpg = v3c_dev["FPG_bridged"].to_numpy(dtype=float)
    pred_ada = np.where(fpg >= 126.0, 2, np.where(fpg >= 100.0, 1, 0))
    strata_boot = v3c_dev["cycle"].astype(str) + "_" + v3c_dev["pure_hba1c_012"].astype(str)
    boot_dev = stratified_bootstrap_macro_f1(
        y_dev, pred_ada, strata_labels=strata_boot.to_numpy(), n_boot=2000, seed=42
    )
    jk_dev = survey_jackknife_weighted_macro_f1(
        y_dev,
        pred_ada,
        v3c_dev["w_pooled_saf"].to_numpy(),
        v3c_dev["strat_cycle"].to_numpy(),
        v3c_dev["psu_cycle"].to_numpy(),
    )

    payload = {
        "schema_version": "1.0.0",
        "evaluation_scope": "Monte Carlo superpopulation + real V3-C Dev (2005-2020 ONLY)",
        "simulation_nominal_well_powered": nominal,
        "simulation_v3c_sparse_stress": sparse,
        "real_v3c_dev_ada_fpg_check": {
            "n_rows": len(v3c_dev),
            "unweighted_bootstrap_2000": boot_dev,
            "weighted_jackknife_and_taylor": jk_dev,
        },
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PATH.with_name(OUT_PATH.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, OUT_PATH)
    finally:
        tmp.unlink(missing_ok=True)

    print("[stats_audit] saved ->", OUT_PATH)
    print("  Nominal sim:", json.dumps(nominal))
    print("  Sparse V3-C sim:", json.dumps(sparse))
    print(
        "  Real V3-C Dev Taylor cross-check:",
        jk_dev["taylor_crosscheck"],
        "status:",
        jk_dev["ci_status"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
