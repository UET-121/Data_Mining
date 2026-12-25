"""Official PLAN_v3 (Rev 4 #33) End-to-End Ensemble SHAP Additivity & Latency Gate Benchmark.

Protocol (strictly NO surrogates, NO base-model shortcuts, Dev data only):
- Loads the FULL self-contained ``models/v3/v3_c_bundle/`` pure-GBDT 5-fold calibrated committee.
- Predict-only: 10 warm-up + 200 timed single-row calls on Windows CPU.
- End-to-End Ensemble SHAP (``KernelExplainer(pipeline.predict_proba, bg=25, link="identity",
  l1_reg=False, nsamples=140)`` over ALL active boosters + blending + PAV calibration +
  5-fold aggregation):
    * Additivity gate: ``max_additivity_error < 1e-4`` across 50 diverse rows.
    * Latency gate: ``e2e_shap_p95_ms < 150.0`` across 10 warm-up + 200 timed single-row calls.
"""

from __future__ import annotations

import json
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_mining.bundle_v3 import (
    V3_BUNDLE_DIR,
    V3_MANIFEST_FILENAME,
    explain_v3_end_to_end,
    load_v3_bundle_checked,
)
from data_mining.config import DATA_PROCESSED_DIR, REPORTS_DIR
from data_mining.paths import to_repo_relative

DEV_PARQUET: Path = DATA_PROCESSED_DIR / "nhanes_v3" / "v3_c_dev.parquet"
OUT_REPORT: Path = REPORTS_DIR / "v3" / "latency_shap_benchmark_v3.json"


def _diverse_rows(df: pd.DataFrame, n_per_class: int = 20) -> pd.DataFrame:
    parts = [df[df["pure_hba1c_012"] == c].head(n_per_class) for c in (0, 1, 2)]
    return pd.concat(parts, ignore_index=True)


def run_benchmark(
    bundle_dir: Path = V3_BUNDLE_DIR,
    n_warmup: int = 10,
    n_timed: int = 200,
    n_additivity: int = 50,
    bg_n: int = 25,
    nsamples: int = 140,
) -> dict[str, Any]:
    t_load0 = time.perf_counter()
    bundle = load_v3_bundle_checked(bundle_dir / V3_MANIFEST_FILENAME)
    cold_load_ms = (time.perf_counter() - t_load0) * 1000.0
    pipeline = bundle["pipeline"]
    feats = list(bundle["feature_names"])

    df_dev = pd.read_parquet(DEV_PARQUET)
    sample_df = _diverse_rows(df_dev, n_per_class=20)[feats].reset_index(drop=True)

    try:
        # 1. Predict-only benchmark (10 warm-up + 200 timed single-row calls)
        for i in range(n_warmup):
            row = sample_df.iloc[[i % len(sample_df)]]
            _ = pipeline.predict(row)

        pred_ms: list[float] = []
        for i in range(n_timed):
            row = sample_df.iloc[[i % len(sample_df)]]
            t0 = time.perf_counter()
            _ = pipeline.predict(row)
            pred_ms.append((time.perf_counter() - t0) * 1000.0)

        # 2. End-to-End Ensemble SHAP benchmark (10 warm-up + 200 timed single-row calls)
        for i in range(n_warmup):
            row = sample_df.iloc[[i % len(sample_df)]]
            _ = explain_v3_end_to_end(bundle, row, bg_n=bg_n, nsamples=nsamples)

        shap_ms: list[float] = []
        add_errs: list[float] = []
        for i in range(n_timed):
            row = sample_df.iloc[[i % len(sample_df)]]
            t0 = time.perf_counter()
            res = explain_v3_end_to_end(bundle, row, bg_n=bg_n, nsamples=nsamples)
            shap_ms.append((time.perf_counter() - t0) * 1000.0)
            if i < n_additivity:
                add_errs.append(float(res["additivity_error"]))
    finally:
        pipeline.close()

    pred_arr = np.asarray(pred_ms, dtype=np.float64)
    shap_arr = np.asarray(shap_ms, dtype=np.float64)
    err_arr = np.asarray(add_errs, dtype=np.float64)

    max_err = float(np.max(err_arr))
    e2e_p95 = float(np.percentile(shap_arr, 95))
    add_ok = bool(max_err < 1e-4)
    lat_ok = bool(e2e_p95 < 150.0)
    gate_ok = add_ok and lat_ok

    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "bundle_dir": to_repo_relative(bundle_dir),
        "track": bundle["track"],
        "n_features": len(feats),
        "n_active_boosters": int(pipeline.n_active_boosters),
        "shap_space": "probability",
        "shap_method": "KernelExplainer(full_5fold_calibrated_committee, link=identity, l1_reg=False)",
        "bg_n": bg_n,
        "nsamples": nsamples,
        "cold_load_ms": round(cold_load_ms, 2),
        "n_warmup": n_warmup,
        "n_timed_calls": n_timed,
        "predict_only_ms": {
            "p50": round(float(np.percentile(pred_arr, 50)), 2),
            "p95": round(float(np.percentile(pred_arr, 95)), 2),
            "mean": round(float(np.mean(pred_arr)), 2),
            "max": round(float(np.max(pred_arr)), 2),
        },
        "e2e_shap_ms": {
            "p50": round(float(np.percentile(shap_arr, 50)), 2),
            "p95": round(e2e_p95, 2),
            "mean": round(float(np.mean(shap_arr)), 2),
            "max": round(float(np.max(shap_arr)), 2),
        },
        "additivity_error": {
            "n_rows_checked": n_additivity,
            "max": max_err,
            "p95": float(np.percentile(err_arr, 95)),
            "threshold": 1e-4,
        },
        "additivity_gate_passed": add_ok,
        "latency_gate_passed": lat_ok,
        "serving_gate_passed": gate_ok,
        "deployment_status": (
            "ELIGIBLE_FOR_GLUCOLENS_V3"
            if gate_ok
            else "RESEARCH_ONLY_GATE_FAILED_NO_SURROGATE_WAIVER"
        ),
    }
    OUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT_REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_benchmark()
