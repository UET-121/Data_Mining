---
license: mit
language:
  - en
  - vi
library_name: catboost
tags:
  - tabular-classification
  - diabetes
  - prediabetes
  - hba1c
  - nhanes
  - catboost
  - lightgbm
  - xgboost
  - shap
  - healthcare
  - research-only
metrics:
  - f1
  - roc_auc
model-index:
  - name: GlucoLens V3-C (5-Fold Calibrated Pure-GBDT Committee)
    results:
      - task:
          type: tabular-classification
          name: Three-Class Pure HbA1c Screening (NHANES 2021-2023 Holdout)
        dataset:
          name: US NHANES 2021-2023 Fasting Never-Clinician-Told Adults (n=2,159)
          type: nhanes
          split: locked_temporal_holdout_2021_2023
        metrics:
          - type: f1
            name: Unweighted Macro-F1 (Headline)
            value: 0.65788
          - type: f1
            name: Survey-Weighted Jackknife Macro-F1
            value: 0.672278
          - type: roc_auc
            name: ROC-AUC OvR
            value: 0.87771
---

# GlucoLens V3-C — Three-Class Diabetes Screening Model (NHANES Pure-GBDT Committee)

> **Educational & Research Use Only / Chỉ phục vụ mục đích học tập & nghiên cứu.**
> This model does **not** constitute a medical diagnosis and does **not** replace laboratory HbA1c testing or professional clinical advice.
> Mô hình này **không** thay thế xét nghiệm HbA1c lâm sàng hay chẩn đoán của bác sĩ.

## 1. Overview & Architecture

`GlucoLens V3-C` is a self-contained, CPU-only, checksum-verified (`schema_version = "3.0.0"`) ensemble designed for **three-class pure HbA1c screening** on the **GlucoLens** Streamlit application.

- **Architecture:** `pure_gbdt_committee` — 5-Fold Calibrated Committee combining **48 active native boosters** across CatBoost (`.cbm`), LightGBM (`.txt`), and XGBoost (`.ubj`).
- **Calibration:** Per-fold Cumulative Logistic PAV calibration (`CumulativeLogisticPAVCalibrator`) aggregated across 5 outer folds.
- **Decision Rule:** Class-multiplier argmax on calibrated probabilities with class order `[0, 1, 2]`:
  - `multipliers = [1.0, 1.80124086, 1.73283657]`
- **Selective Triage (Secondary S2):** Simplex log-margin threshold `s2_tau_ref_median = 0.59366919` (`refer_flag = margin < tau_ref`).
- **Runtime:** Pure CPU — zero PyTorch / ONNX / Cleanlab dependencies (`has_torch_artifacts = false`).
- **Bundle Size:** ~90.2 MB (110 files: `bundle_manifest.json`, `shap_background.parquet`, and 108 native artifact/metadata files under `artifacts/fold_0..4/`).

### Active Ensemble Members

| Member ID | Family | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `cb_cls_ab0_3s` | CatBoost (3-seed) | 0.4073 | 0.1539 | 0.5049 | 0.3168 | 0.3092 |
| `cb_cls_a00_g025` | CatBoost (γ=0.25) | 0.0000 | 0.1374 | 0.0000 | 0.0000 | 0.1899 |
| `lgbm_cls_ab0_hpo_3s` | LightGBM (HPO 3-seed) | 0.2712 | 0.0000 | 0.1344 | 0.1583 | 0.1173 |
| `xgb_cls_ab0_3s` | XGBoost (3-seed) | 0.0000 | 0.2047 | 0.0038 | 0.0101 | 0.0000 |
| `xgb_cls_a025_g00` | XGBoost (α=0.25) | 0.2567 | 0.3566 | 0.3181 | 0.3189 | 0.3164 |
| `cb_cls_a00_g05` | CatBoost (γ=0.50) | 0.0647 | 0.1474 | 0.0388 | 0.1958 | 0.0672 |

## 2. Target & Population Scope

- **Target (`pure_hba1c_012`):** Pure laboratory HbA1c cutpoints (no self-report mixing):
  - `0` — Normal / No Diabetes (`HbA1c < 5.7%`)
  - `1` — Prediabetes (`5.7% ≤ HbA1c < 6.5%`)
  - `2` — Diabetes (`HbA1c ≥ 6.5%`)
- **Population Scope:** US NHANES Fasting Never-Clinician-Told Adults (age `≥ 18` years, fasting `≥ 8` hours, `DIQ010 = 2` and `DIQ160 = 2`, non-pregnant).
- **Inputs:** **64 clinical, anthropometric, lifestyle, CBC, biochemistry, lipid, and derived biomarker features** (`FPG_bridged` in `mg/dL`, `TG_bridged` in `mg/dL`, `INS_bridged` in `µU/mL`, `WHtR`, `MAP`, `eGFR_CKD_EPI_2021`, `TyG`, `HOMA-IR`, `HOMA-B`, `QUICKI`, `AIP`, etc.). Full ordered feature schema is stored in `bundle_manifest.json`.

## 3. Locked Temporal Holdout Evaluation (NHANES 2021–2023)

- **Holdout Status:** `semi_blind_locked_from_rev1` (`n = 2,159`; Class 0: `1,666`, Class 1: `455`, Class 2: `38`)
- **Reference Dev Outer CV (`n = 14,424`):** LogLoss `0.4616`, Multiclass Brier `0.2903`, Adaptive ECE-10 `0.0065`

| Metric | Value | 95% CI / Notes |
| --- | ---: | --- |
| **Unweighted Macro-F1 (Headline)** | **0.6579** | BCa CI `[0.6020, 0.7115]`, Percentile CI `[0.5994, 0.7066]` |
| **Survey-Weighted Jackknife Macro-F1** | **0.6723** | 95% CI `[0.6061, 0.7385]` (SE `0.0311`, `df = 15`) |
| F1 — Class 0 / 1 / 2 | `0.8421` / `0.5453` / `0.5862` | — |
| Recall — Class 0 / 1 / 2 | `0.7893` / `0.6813` / `0.4474` | Class 2 CI `[0.2895, 0.6053]` |
| ROC-AUC (OvR) | `0.8777` | — |
| PR-AUC — Class 1 / Class 2 | `0.5113` / `0.7476` | — |
| Calibration (LogLoss / Brier / Adaptive ECE-10) | `0.4350` / `0.2740` / `0.0399` | Holdout (`n = 2,159`) |
| Δ Macro-F1 vs ADA FPG Cutoffs (`0.5726`) | `+0.0853` | Paired bootstrap 95% CI `[0.0313, 0.1299]` |
| Δ Macro-F1 vs Calibrated FPG-only (`0.5826`) | `+0.0753` | Paired bootstrap 95% CI `[0.0429, 0.1117]` |
| Secondary S2 Triage (auto-only Macro-F1) | `0.7048` | Coverage `71.10%` (`28.90%` refer rate at `τ_ref = 0.5937`) |

> **Honest Verdict (`Tier 3`):** Point estimate `0.6579` is below the aspirational `0.80` target (`gap = 0.1421`), reflecting the inherent clinical overlap around the `5.7%` and `6.5%` HbA1c cutpoints (`in_band_macro_f1 = 0.4243`, `n = 505`).

## 4. Latency & Exact Probability-Space SHAP Benchmark

Measured on Windows 11 CPU (Intel Core, 16 logical CPUs, Python `3.12.10`, 10 warmup / 200 timed calls, 50 rows checked for additivity):

| Benchmark | p50 | p95 | Mean | Max | Status |
| --- | ---: | ---: | ---: | ---: | --- |
| Cold load | — | — | `1315.39 ms` | — | — |
| Predict-only (`predict_with_triage`) | `9.39 ms` | `10.63 ms` | `9.47 ms` | `12.49 ms` | — |
| End-to-end exact `KernelExplainer` SHAP (`bg_n=25`, `nsamples=140`) | `769.41 ms` | `895.27 ms` | `772.83 ms` | `919.06 ms` | Latency > `150 ms` |
| SHAP Additivity Error (`max |p - (E[p] + Σφ)|`) | — | `5.55e-17` | — | `5.55e-17` | **PASS** (`< 1e-4`) |

- **Deployment Status:** `RESEARCH_ONLY_GATE_FAILED_NO_SURROGATE_WAIVER` (exact probability-space SHAP is triggered on-demand in GlucoLens rather than replaced with an approximate surrogate).

## 5. Provenance & Integrity Hashes

- `schema_version`: `3.0.0`
- `feature_schema_hash`: `ce3a28fd9c8df43baf6240016591acb65cae581f3fb413e97fb8eae4b24012f0`
- `recipe_sha256`: `17b77d7c8e6bf8903bd916b7684597398c00cdcc33f958012569e8f84376733e`
- `dev_data_sha256`: `cefe69dcad4b8f54a92233695dbfebe25b215e49696b6c6680943a9ddcf33650`
- `artifacts_manifest_sha256`: `952d54f1fe22f98fdb9dc5c09071135fd9caea694068f94b35af4a8fda3ba8c2`
- `created_utc`: `2026-12-23T23:42:43.693112+00:00`

Every native booster file and `shap_background.parquet` has its SHA-256 hash recorded in `bundle_manifest.json` and verified fail-fast on load.

## 6. Usage

### Inside the GlucoLens repository (recommended)

```python
from pathlib import Path
from data_mining.bundle_v3 import (
    download_v3_bundle_from_hf,
    explain_v3_end_to_end,
    load_v3_bundle_checked,
)

bundle_dir = Path("models/v3/v3_c_bundle")
download_v3_bundle_from_hf(bundle_dir, repo_id="Dante1802/GlucoLens")

bundle = load_v3_bundle_checked(bundle_dir, verify_checksums=True)
try:
    sample = bundle["shap_background_raw"].iloc[[0]]
    pred = bundle["pipeline"].predict_with_triage(sample)
    shap_res = explain_v3_end_to_end(bundle, sample, bg_n=25, nsamples=140)
    print(pred["predicted_class"], pred["probabilities"], shap_res["additivity_error"])
finally:
    bundle["pipeline"].close()
```

### Direct download via `huggingface_hub`

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Dante1802/GlucoLens",
    repo_type="model",
    local_dir="models/v3/v3_c_bundle",
    allow_patterns=["bundle_manifest.json", "shap_background.parquet", "artifacts/**"],
)
```

### CLI helper

```bash
uv run python scripts/hf_v3_bundle.py download --repo-id Dante1802/GlucoLens
```

## 7. Limitations & Ethical Considerations

- Trained and evaluated on US NHANES adult survey data; performance may shift on non-US populations (e.g., Vietnamese clinical cohorts with different BMI/WHtR distributions and assay calibrations).
- NHANES 2021–2023 switched HbA1c analyzers mid-cycle (Tosoh G8 to Bio-Rad D-100); CDC left values unadjusted, introducing boundary measurement uncertainty near `5.7%` and `6.5%`.
- Class 2 (undiagnosed diabetes) has only `n = 38` cases in the holdout (`recall = 0.4474`), so wide uncertainty intervals apply.
- Must **not** be deployed for automated clinical decision-making without external validation, regulatory review, and physician oversight.
