"""End-to-end serving latency benchmark protocol (5 warm-up + 50 timed calls, p50/p95/max)."""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from data_mining.bundle_v2 import V2_BUNDLE_PATH, load_model_bundle_checked
from data_mining.config import DATA_PROCESSED_DIR, RAW_FEATURE_COLS, REPORTS_DIR, TARGET_COL
from data_mining.explain import explain_single_row, warm_shap_explainer
from data_mining.paths import to_repo_relative


def run_benchmark(bundle_path: Path = V2_BUNDLE_PATH, n_warmup: int = 5, n_calls: int = 50) -> dict:
    t_load0 = time.perf_counter()
    bundle = load_model_bundle_checked(bundle_path)
    warm_shap_explainer(bundle)
    cold_load_ms = (time.perf_counter() - t_load0) * 1000.0

    df = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")
    # Pick diverse profiles across all 3 classes
    rows = []
    for c in (0, 1, 2):
        sub = df[df[TARGET_COL] == c][RAW_FEATURE_COLS].head(20)
        rows.append(sub)
    sample_df = pd.concat(rows, ignore_index=True)

    for i in range(n_warmup):
        _ = explain_single_row(bundle, sample_df.iloc[[i % len(sample_df)]])

    latencies_ms: list[float] = []
    for i in range(n_calls):
        row = sample_df.iloc[[i % len(sample_df)]]
        t0 = time.perf_counter()
        _ = explain_single_row(bundle, row)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms, dtype=np.float64)
    report = {
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "bundle_path": to_repo_relative(bundle_path),
        "bundle_size_mb": round(bundle_path.stat().st_size / 1e6, 3),
        "model_version": bundle.get("model_version"),
        "shap_space": bundle.get("shap_space"),
        "n_features_explained": len(bundle.get("feature_names", [])),
        "n_bg": len(bundle["shap_background_raw"])
        if "shap_background_raw" in bundle
        else len(bundle.get("shap_background", [])),
        "shap_kernel_nsamples": bundle.get("shap_kernel_nsamples"),
        "cold_load_and_warm_ms": round(cold_load_ms, 2),
        "n_warmup": n_warmup,
        "n_timed_calls": n_calls,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
    }
    out_path = REPORTS_DIR / "v2" / "latency_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_benchmark()
    sys.exit(0)
