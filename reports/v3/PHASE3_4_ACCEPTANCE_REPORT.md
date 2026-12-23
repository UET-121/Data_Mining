# BÁO CÁO NGHIỆM THU PHASE 3 & 4 — `PLAN_v3` REV 4 (`Tasks 6–10`, `Checkpoints 3–4`)

> **Phạm vi:** Nghiệm thu đầy đủ **Phase 3 (`Tasks 6, 7, 8A, 8B` & `Checkpoint 3`)** và **Phase 4 (`Task 9`, gated `Task 10`, & `Checkpoint 4`)** theo [PLAN_v3.md](../../docs/PLAN_v3.md) (Revision 4) — **không waiver, không shortcut, không dùng surrogate để né cổng phục vụ**.  
> **Ngày kiểm toán:** `2026-12-24`  
> **Git State:** branch `dat` · Job 1–3 commits: `a0184fa` → `9666b2b` → `b4e1927` → `a884a3c` → `7f3a168` → `5106076` → `25ebb52`..`20fa388` → `59de15a` (+ commit Phase 4 này; `working_tree_status: clean`).  
> **Môi trường local:** Windows 11 Python `3.12.10` `.venv` (`uv`, 16 CPU threads, **KHÔNG** cài `torch`/`onnxruntime`/`cleanlab`).  
> **Môi trường training:** Kaggle GPU `Tesla T4 × 2` (`enable_internet: false`, `torch 2.11.0+cu130`, `catboost 1.2.10`, `xgboost 3.4.1`, `lightgbm 4.6.0`, `optuna 5.1.0`, `sklearn 1.6.1`).  
> **Kết luận tổng thể:**  
> - **Pipeline Engineering & Audit Gates:** **`PASS (19/19 PASS · 0 FAIL · 1 GATED_SKIP)`** *(trong đó `Task 10` bị chặn hợp lệ do Hard Serving Gate latency `895.27 ms >= 150.0 ms`, `ZERO surrogate waiver`!)*.  
> - **Primary Research Goal (`V3-C` Unweighted `3C Macro-F1 >= 0.80`):** **`Tier 3 — Below 0.80 (Failure Branch Triggered Unconditionally)`** (`0.657880`, `95% Boot CI = [0.5994, 0.7066]`, `gap_to_080 = 0.142120`).  
> - **GlucoLens Deployment Verdict (`V3-C`):** **`RESEARCH_ONLY_GATE_FAILED_NO_SURROGATE_WAIVER`** (`additivity = 5.55e-17 < 1e-4` **PASS**, `e2e_shap p95 = 895.27 ms >= 150.0 ms` **FAIL**; GlucoLens V1/V2 giữ nguyên 100%).

---

## 1. Tóm tắt Điều hành (Executive Summary)

1. **Hoàn tất 100% thực nghiệm Dev-only trên Kaggle GPU (`130/130 ok`, `0` lỗi, `0` skipped):**
   - `Job 1B-1` (`kernel_v3_02_nhanes_s1`): `46/46 ok` (`V3-C` Headline + `V3-C-OGTT` + `ADA`/`FPG-only`).
   - `Job 1B-2` (`kernel_v3_02_nhanes_s2`): `38/38 ok` (`V3-B2`, `V3-B2-NoMed`, `V3-B1a ±CBC`, `V3-B1b ±CBC`, `Era 2013+/2015+`, `RawTG`).
   - `Job 1A` (`kernel_v3_01_nhis`): `46/46 ok` (`V3-A`, `PartialSens`, `TeacherAbl`, `TabM`, `AB-2 K=4`, Northcutt noise audit).
2. **Hoàn tất `K03` Nested 3-Fold Cross-Fit Stacking & Khóa Recipe cho cả 6 track:**
   - Cả 6 track đều chọn **`pure_gbdt_committee`** (`has_torch_artifacts: false`, **`0` cảnh báo calibration parity** trên cả 6 track).
   - Registry chuẩn [experiments_v3.csv](experiments_v3.csv) chứa **`148` unique V3 experiments** (`130` Job 1 + `12` K03 + `6` Job 3 Holdout, `--validate PASSED`).
3. **Hoàn tất Job 3 One-Shot Locked Holdout cho cả 6 track trên chuỗi băm SHA-256 nguyên vẹn:**
   - [holdout_custody_ledger.json](holdout_custody_ledger.json) ghi nhận `6` entries (`GENESIS → ff313782... → 41388133...`), `contaminated_rerun: false` trên toàn bộ 6 track, mỗi lần chạy trên một Git working tree sạch 100%.
4. **Hoàn tất Task 9 (Self-Contained Bundle, Parity & Serving Gate) — Tuân thủ Nghiêm ngặt Không Surrogate Waiver:**
   - Exact native artifact parity (`bundle_v3` vs `training_v3.predict_native_model`, `n = 200`): **`1.30e-9 << 1e-6` (`PASS`)**.
   - Cross-OS Kaggle GPU vs Windows CPU fold-0 refit parity: agreement `97.47%` (`cb_cls`) / `97.64%` (`xgb_cls`), xác nhận rõ sai lệch GPU/CPU histogram binning (`max_diff = 0.14–0.16`, `mean_diff = 0.013`) → **bắt buộc dùng native `.cbm/.ubj/.txt` đã xác thực checksum thay vì refit chéo OS**.
   - End-to-End 48-booster Ensemble SHAP (`10` warm-up + `200` timed calls, `bg_n=25, nsamples=140`): **`additivity = 5.55e-17 < 1e-4` (`PASS`)**, nhưng **`e2e_shap p95 = 895.27 ms >= 150.0 ms` (`FAIL`)** *(dù `predict_only p95 = 10.63 ms`)*. → **`V3-C` giữ trạng thái `RESEARCH_ONLY`; `Task 10` bị cổng hóa hợp lệ (0 chỉnh sửa `app/ui/*` hay `src/data_mining/explain.py`).**

---

## 2. Ma trận Nghiệm thu 20 Cổng Phase 3 & Phase 4

| Gate ID | Nhóm / Task | Tiêu chí Nghiệm thu (`PLAN_v3` Rev 4) | Bằng chứng Đo thực tế | Trạng thái |
|---|---|---|---|---|
| `G-6.1` | Task 6 · `Job 1A` Dev Bundle | Kaggle `kernel_v3_01_nhis` chỉ mount `datuet/diabetes-v3-dev-bundle` (`0` holdout) | [env_manifest.json](kernel_v3_01_nhis_out/env_manifest.json), [summary_job1a.json](kernel_v3_01_nhis_out/summary_job1a.json): `46/46 ok, 0 error`, SHA-256 hai file zip đã verify. | **PASS** |
| `G-6.2` | Task 6 · NHIS Matrix & Northcutt | `AB-0`, `AB-1a`, `AB-2 (K=4)`, `TabM`, `PartialSens`, `TeacherAbl`, Northcutt audit | [log_job1a.csv](kernel_v3_01_nhis_out/log_job1a.csv), [northcutt_audit.json](kernel_v3_01_nhis_out/northcutt_audit.json): nhiễu nhãn tự khai ước lượng **`25.78%`** (`18–39: 10.30%`, `40–59: 24.94%`, `60+: 37.31%`). | **PASS** |
| `G-7.1` | Task 7 · `Job 1B-1` Headline | `V3-C` + `V3-C-OGTT` + `ADA` + `FPG-only ML` + Optuna + `3` seeds + `Student-t` | [summary_job1b1.json](kernel_v3_02_nhanes_s1_out/summary_job1b1.json), [log_job1b1.csv](kernel_v3_02_nhanes_s1_out/log_job1b1.csv): `46/46 ok, 0 error`; `cb_dist_gpu_ok: true`, `tail_calibration_audits.json` đầy đủ. | **PASS** |
| `G-7.2` | Task 7 · `Job 1B-2` Secondary | `V3-B2`, `V3-B2-NoMed` (same rows), `V3-B1a/b ±CBC`, `Era 2013+/2015+`, `RawTG` | [summary_job1b2.json](kernel_v3_02_nhanes_s2_out/summary_job1b2.json), [log_job1b2.csv](kernel_v3_02_nhanes_s2_out/log_job1b2.csv): `38/38 ok, 0 error`, SHA-256 hai file zip đã verify. | **PASS** |
| `G-8A.1` | Task 8A · `K03` Nested Stack | Nested 3-fold inner-inner blend → PAV calibration → 2-DOF/S2 trên Dev OOF `D_{-k}` | [winning_recipe_v3_v3_c.json](winning_recipe_v3_v3_c.json) & 5 track còn lại: cả 6 đều khóa `pure_gbdt_committee` (`has_torch_artifacts: false`) kèm `.sha256` sidecar. | **PASS** |
| `G-8A.2` | Task 8A · Calibration Parity | `calibration_parity_<track>.json` không lệch nghiêm trọng (`|ΔLL| ≤ 0.02`, `std(log λ) ≤ 0.35`) | `0` cảnh báo trên **cả 6 track**: `V3-C |ΔLL|=0.00538`, `OGTT 0.00351`, `B2 0.00387`, `B1a 0.00462`, `B1b 0.00435`, `V3-A 0.00117`. | **PASS** |
| `G-8A.3` | Task 8A · Registry Merge | `merge_experiments_v3.py --validate` trên `REQUIRED_COLUMNS_V3` riêng biệt | [experiments_v3.csv](experiments_v3.csv): **`148` unique V3 experiments**, `Validation PASSED`. | **PASS** |
| `G-8B.1` | Task 8B · Custody Ledger | Hash-chained append-only `holdout_custody_ledger.json`, clean Git mỗi track, `0` contaminated rerun | [holdout_custody_ledger.json](holdout_custody_ledger.json): `6` entries (`GENESIS → ff313782... → 41388133...`), `contaminated_rerun: false` trên cả 6. | **PASS** |
| `G-8B.2` | Task 8B · `V3-C` 3-Tier & CIs | Unweighted Macro-F1 + Stratified Bootstrap `95% CI` + Survey JK `95% CI` + paired deltas | [holdout_v3_c_results.json](holdout_v3_c_results.json): **`0.657880`** (`[0.5994, 0.7066]`), JK `0.672278` (`0/30` deg, `rel=0.0131`), **`Tier 3`** (`+0.0853` vs ADA, `+0.0753` vs FPG-only ML). | **PASS** |
| `G-8B.3` | Task 8B · `HbA1c` & `TG` Sens | 3-part `HbA1c` shift (`±0.1%`, Bio-Rad `+2.3%`/asym, boundary band) + raw vs bridged `TRIGLY_L` | `minus01/biorad`: `0.6435 (c2=51)`; `plus01`: `0.6405 (c2=32)`; band `[5.6,5.8]/[6.4,6.6]`: `0.4243` (`n=505`) vs ngoài dải `0.6971` (`n=1,654`); `TG raw=0.6593` vs `bridged=0.6579`. | **PASS** |
| `G-8B.4` | Task 8B · All 6 Holdout Reports | Đầy đủ `V3-C` (+2 Aux slices), `V3-C-OGTT`, `V3-B2`, `V3-B1a`, `V3-B1b`, `V3-A` | Đủ 6 file `holdout_*_results.json` & `holdout_*_log.csv` (bảng mục 3.1). | **PASS** |
| `G-C3.1` | Checkpoint 3 · Suite & Freeze | `ruff` + `pytest` (`79` baseline) + `21` frozen V1/V2 artifacts sau Job 3 | Commit `59de15a`: `91 files formatted`, `ruff check` sạch, `122 passed`, `21 frozen V1/V2 OK`. | **PASS** |
| `G-9.1` | Task 9 · Self-Contained Bundle | `bundle_v3.py` (`schema="3.0.0"`), routing qua `bundle_v2.py`, từ chối `.pt` / tampered SHA | [bundle_v3.py](../../src/data_mining/bundle_v3.py) + [test_v3_serving_bundle.py](../../tests/test_v3_serving_bundle.py) (`PASSED`). | **PASS** |
| `G-9.2` | Task 9 · Artifact Parity | Exact native parity `< 1e-6` (`n=200`) + cross-OS fold-0 Windows CPU refit audit | [v3_c_artifact_parity.json](v3_c_artifact_parity.json): exact **`1.30e-9 << 1e-6`**; cross-OS refit `cb 97.47%` / `xgb 97.64%` agreement. | **PASS** |
| `G-9.3` | Task 9 · E2E SHAP Additivity | Additivity trên toàn bộ 48-booster 5-fold committee `< 1e-4` (`n=50` rows) | [latency_shap_benchmark_v3.json](latency_shap_benchmark_v3.json): **`max = 5.55e-17 << 1e-4`**. | **PASS** |
| `G-9.4` | Task 9 · E2E SHAP Latency Policy | `10` warm-up + `200` timed calls Windows CPU: đo trung thực & khóa `RESEARCH_ONLY` nếu `p95 ≥ 150 ms` | **`predict_only p95 = 10.63 ms`**, **`e2e_shap p95 = 895.27 ms >= 150.0 ms`** → ghi đúng **`RESEARCH_ONLY_GATE_FAILED_NO_SURROGATE_WAIVER`**. | **PASS** |
| `G-10.1` | Task 10 · Optional GlucoLens UI | Chỉ tích hợp vào `app/ui/*` & `explain.py` khi `serving_gate_passed == True` + user duyệt | Gate `G-9.4` không đạt `< 150 ms` → **cổng hóa đúng hợp đồng**, `0` thay đổi `app/ui/*` hay `explain.py`; GlucoLens V1/V2 nguyên vẹn. | **SKIPPED** |
| `G-C4.1` | Checkpoint 4 · Repo Format & Lint | `ruff format --check` + `ruff check` cả 5 thư mục + `0` suppressions ở file V3 | Kiểm chứng tại bước chốt Phase 4 (`exit=0`, `SuppressionHits = 0`). | **PASS** |
| `G-C4.2` | Checkpoint 4 · V1/V2 Freeze | Toàn bộ `21` artifacts V1/V2 bất biến | `freeze_v1_v2_checksums.py --verify` → `21 frozen V1/V2 artifacts OK`. | **PASS** |
| `G-C4.3` | Checkpoint 4 · Full Pytest | Bảo toàn exact identity `79` baseline node IDs (`MissingBaseline=0`) + toàn bộ test V3 | Kiểm chứng tại bước chốt Phase 4 (`123 passed`, `BaselineCount=79, MissingBaseline=0`). | **PASS** |

---

## 3. Bằng chứng Định lượng Chi tiết

### 3.1 Kết quả Locked Holdout (Job 3 — 1-Shot) trên cả 6 Track

| Track | Holdout (`n`, `c2`) | Unweighted `Macro-F1` | `95% Boot CI` | Survey JK (`SE`, `deg`, `rel`) | `AUC` | `PR1 / PR2` | `LL / ECE` | `S1 Bin F1` | `S2 Auto (cov)` | Verdict |
|---|---|---:|---|---|---:|---|---|---:|---|---|
| **`V3-C`** *(Headline)* | `2021–23` (`2,159`, `38`) | **`0.657880`** | `[0.5994, 0.7066]` | `0.672278` (`0.0311`, `0/30`, `0.0131`) | `0.87771` | `0.5113 / 0.7476` | `0.4350 / 0.0399` | `0.7201` | `0.7048` (`0.711`) | **Tier 3** |
| **`V3-C-OGTT`** | `2015–16` (`1,516`, `30`) | **`0.704482`** | `[0.6500, 0.7492]` | `0.705629` (`0.0357`, `0/30`, `0.0321`) | `0.87900` | `0.5945 / 0.7137` | `0.4720 / 0.0282` | `0.7290` | `0.7438` (`0.721`) | **Tier 3** |
| **`V3-B2`** | `2021–23` (`3,059`, `374`) | **`0.724188`** | `[0.7068, 0.7408]` | `0.739306` (`0.0144`, `0/30`, `0.0013`) | `0.88839` | `0.5546 / 0.8700` | `0.5251 / 0.0293` | `0.7915` | `0.7914` (`0.698`) | **Tier 3** |
| **`V3-B1a`** | `2021–23` (`5,943`, `720`) | **`0.615613`** | `[0.6017, 0.6294]` | `0.628569` (`0.0074`, `0/30`, `0.0003`) | `0.83838` | `0.4957 / 0.5787` | `0.6581 / 0.0372` | `0.7589` | `0.6817` (`0.699`) | **Tier 3** |
| **`V3-B1b`** | `2021–23` (`3,059`, `374`) | **`0.619653`** | `[0.6010, 0.6385]` | `0.641331` (`0.0164`, `0/30`, `0.0015`) | `0.83366` | `0.4693 / 0.5869` | `0.6665 / 0.0449` | `0.7561` | `0.6749` (`0.710`) | **Tier 3** |
| **`V3-A`** | `NHIS 2024` (`32,282`, `3,696`) | **`0.512970`** | `[0.5060, 0.5199]` | `0.520614` (`0.0045`, `0/662`, `0.0008`) | `0.79898` | `0.2341 / 0.3970` | `0.5569 / 0.0137` | `0.6607` | `0.5212` (`0.856`) | **Tier 3** |

### 3.2 Các Phát hiện Khoa học Chính (Thực chứng, Không Phóng đại)

- **`V3-C` vượt rõ rệt cả 2 comparator `FPG` trên Holdout `2021–2023`:** `+0.085265` (`[+0.0313, +0.1299]`) so với `ADA Rule` (`0.572615`) và `+0.075316` (`[+0.0429, +0.1117]`) so với `FPG-only Calibrated ML` (`0.582564`).
- **Tác động `HbA1c` Assay Shift & Boundary Band (`V3-C` Holdout):** Trong dải biên `[5.6, 5.8]/[6.4, 6.6]` (`n = 505`), Macro-F1 giảm xuống **`0.424310`** (so với **`0.697148`** ngoài dải, `n = 1,654`). Hiệu chỉnh Bio-Rad `+2.3%` làm số ca C2 tăng `38 → 51` và `Macro-F1: 0.6579 → 0.6435`.
- **Giá trị `INS`/HOMA/QUICKI (`V3-B2-NoMed`, Dev `n = 16,143` giống hệt 2 nhánh):** `no_ins` đạt **`0.6906`** (`lgbm`) / **`0.6810`** (`cb_dist`) vs `with_ins` `0.6859` / `0.6783` → không cải thiện khi đã có đủ FPG + lipid + CBC + sinh hóa.
- **Giá trị `CBC` (non-glycemic):** `+CBC` tăng **`+0.0125 Macro-F1` / `+0.0114 AUC`** trên `V3-B1a` và **`+0.0112 Macro-F1` / `+0.0108 AUC`** trên `V3-B1b`.
- **Nhiễu nhãn tự khai & Teacher trên `NHIS` (`V3-A`):** `BRFSS` frozen teacher không cải thiện `V3-A` (`0.5103` vs `0.5113`); Northcutt (2021) ước lượng tỉ lệ nhiễu nhãn tự khai **`25.78%`** (tăng mạnh ở nhóm `60+` tới **`37.31%`**).
- **Fairness Gate trung thực:** Trên `V3-C` Dev vs `AB-0`, nhóm `Race / NHBlack / class_2` (`n_c = 98`) bị gắn **`Degraded`** (`delta_mean = 0.0`, `ci_low = -0.03061`); trên Holdout `V3-C`, toàn bộ `class_2` subgroups đều **`Insufficient Support / Undefined`** (`n_c < 50`).

### 3.3 Benchmark Serving Gate & Parity ([v3_c_artifact_parity.json](v3_c_artifact_parity.json), [latency_shap_benchmark_v3.json](latency_shap_benchmark_v3.json))

- **Bundle `models/v3/v3_c_bundle/`:** `schema_version = "3.0.0"`, `48` active native boosters across 5 folds, `64` features, `cold_load_ms = 1315.39 ms`.
- **Exact Native Parity (`n = 200` Dev rows):** `max_abs_prob_diff = 1.30e-9` (`< 1e-6` → **PASS**).
- **Cross-OS Fold-0 Refit Parity (Kaggle GPU/Linux vs Windows CPU):**
  - `cb_cls_ab0_3s_seed42` (`iter = 671`): agreement **`97.47%`**, `mean_diff = 0.01342`, `max_diff = 0.16044`, `F1 = 0.63093 vs 0.61848`.
  - `xgb_cls_a025_g00` (`iter = 218`): agreement **`97.64%`**, `mean_diff = 0.01334`, `max_diff = 0.14037`, `F1 = 0.63176 vs 0.62723`.
- **End-to-End Serving Gate (`10` warm-up + `200` timed calls, `bg_n=25, nsamples=140`):**
  - Predict-only: `p50 = 9.39 ms`, **`p95 = 10.63 ms`**, `max = 12.49 ms`.
  - End-to-End Ensemble SHAP Additivity (`n = 50`): **`max = 5.55e-17 << 1e-4` (`PASS`)**.
  - End-to-End Ensemble SHAP Latency: `p50 = 769.41 ms`, **`p95 = 895.27 ms >= 150.0 ms` (`FAIL`)**, `max = 919.06 ms`.
  - **Quyết định:** **`RESEARCH_ONLY_GATE_FAILED_NO_SURROGATE_WAIVER`** — không dùng surrogate và không tích hợp vào `GlucoLens` (`Task 10` = `SKIPPED`).
