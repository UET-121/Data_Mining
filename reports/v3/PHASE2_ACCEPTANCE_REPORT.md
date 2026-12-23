# BÁO CÁO NGHIỆM THU PHASE 2 — `PLAN_v3` REV 4 (`Tasks 4–5` & `Checkpoint 2`)

> **Phạm vi:** Nghiệm thu đầy đủ **Phase 2 (`Tasks 4–5` & `Checkpoint 2`)** theo [PLAN_v3.md](../../docs/PLAN_v3.md) (Revision 4), không waiver scope và không shortcut.  
> **Ngày kiểm toán:** `2026-12-23`  
> **Git State:** branch `dat` · Commit code/tests/manifests Phase 2: `0a23688` (+ commit báo cáo này; `working_tree_status: clean`).  
> **Môi trường:** Windows Python `3.12.10` `.venv` (`uv`, `numpy 2.5.5`, `pandas 3.1.2`, `scipy 1.18.1`, `sklearn 1.9.1`, `lightgbm 4.7.0`, `xgboost 3.4.1`, `catboost 1.2.10`, `shap 0.54.1`, `pyarrow 26.0.1` — **KHÔNG** cài `torch` / `onnxruntime` / `cleanlab`).  
> **Kết luận tổng thể:** **`PASS (15/15 PASS · 0 FAIL)`**

---

## 1. Tóm tắt Phạm vi & Thành phần Hoàn thành Phase 2

1. **Task 4 — Distributional `HbA1c`, `13`-Quantile CDF, PAV Calibration & S2 Triage ([distributional_v3.py](../../src/data_mining/distributional_v3.py), `kaggle_kernels/common/torch_v3.py`, [test_v3_distributional.py](../../tests/test_v3_distributional.py) `7/7` passed):**
   - `CatBoostDistributionalHbA1c` (`RMSEWithUncertainty`, `posterior_sampling=False`, đối chiếu `RawFormulaVal` `log σ` vs default `σ²`, LogNormal CDF, bảo vệ `AB-0` unweighted, native `.cbm` + JSON roundtrip).
   - `LGBMQuantile13HbA1c` trên lưới thống nhất **`QUANTILE_GRID_13`** (`{0.05..0.98}`, `13` nút), nội suy CDF tie-safe right-continuous piecewise-linear, ngoại suy đuôi shifted-Gaussian (`ε = 0.05 %HbA1c` tuyến tính / `ε_log = 0.008` log), bảo vệ `AB-0`, native `13` `.txt` + JSON roundtrip.
   - `compute_tail_calibration_audit`, `CumulativeLogisticPAVCalibrator` (PAV đơn điệu + JSON roundtrip), `select_cutpoints_on_inner_oof` (`5.65/6.45` vs `5.70/6.50`), `SimplexNormalizedMarginTriage` (`coverage >= 0.75`), và quy tắc tổng hợp `5`-Fold Calibrated Committee + geometric-mean $\bar{\lambda}$ + median $\bar{\tau}_{\text{ref}}$.
   - Module GPU-side `kaggle_kernels/common/torch_v3.py` chứa `MenonLogitAdjustedCrossEntropyLoss`, `TabMClassifierV3`, `StudentTDistributionalHbA1cNet` (thuần AST/ruff + đóng gói vào `v3_code_bundle.bin`, không cài `torch` vào `.venv` Windows).
2. **Task 5 — Kaggle Offline Bundles & 4-Layer Anti-Leakage Suite ([prepare_kaggle_v3_bundle.py](../../scripts/prepare_kaggle_v3_bundle.py), [kaggle_v3_bundles_manifest.json](../../data/manifests/kaggle_v3_bundles_manifest.json), [test_v3_leakage.py](../../tests/test_v3_leakage.py) `4/4` passed):**
   - Tách vật lý hoàn toàn `kaggle_kernels/v3_dev_bundle/` (`8` Dev parquets + `v3_code_bundle.bin` `44,546 B` thuần V3, **`0` file holdout**) khỏi `kaggle_kernels/v3_holdout_bundle/` (`8` Holdout parquets).
   - Preflight offline xác thực SHA-256, quét AST forbidden-ref, và subprocess import cô lập từ thư mục tạm (`--verify-offline-preflight`).
   - Bộ kiểm định chống rò rỉ 4 lớp (Layer 1 AST + allowlist disjointness, Layer 2 negative-control injection, Layer 3 proxy diagnostic alert `OvR-AUC > 0.96`, Layer 4 fold-isolation + shuffled-train canary).
3. **Checkpoint 2 — Formatting, Lint, V1/V2 Freeze & Full Pytest:**
   - `ruff format --check src app tests scripts kaggle_kernels` → **`85 files already formatted` (`exit=0`)**.
   - `ruff check src app tests scripts kaggle_kernels` → **`All checks passed!` (`exit=0`)**, `SuppressionHits = 0`.
   - `freeze_v1_v2_checksums.py --verify` → **`verified 21 frozen V1/V2 artifacts OK` (`exit=0`)**.
   - `pytest -v --tb=short` → **`115 passed, 2 warnings in 29.52s`** (`BaselineCount=79, MissingBaseline=0`).

---

## 2. Ma trận Nghiệm thu 15 Cổng Phase 2

| Gate ID | Nhóm / Task | Tiêu chí Nghiệm thu (`PLAN_v3` Rev 4) | Bằng chứng Đo thực tế | Trạng thái |
|---|---|---|---|---|
| `G-4.1` | Task 4 · Pure CPU Deps & PyTorch Spec | `0` import `torch`/`onnxruntime`/`cleanlab` trong `distributional_v3.py`; `torch_v3.py` AST hợp lệ với đủ 3 class | `test_no_forbidden_imports_and_torch_v3_syntax` PASSED; xác nhận có `MenonLogitAdjustedCrossEntropyLoss`, `TabMClassifierV3`, `StudentTDistributionalHbA1cNet`. | **PASS** |
| `G-4.2` | Task 4 · CatBoost Distributional `HbA1c` | `catboost 1.2.10` `RMSEWithUncertainty` (`posterior_sampling=False`), `RawFormulaVal` `exp(col1)` khớp default `sqrt(col1)`, LogNormal CDF, AB-0 guard, native `.cbm` parity | `test_catboost_rmse_with_uncertainty_live_raw_vs_default_parity` PASSED (`rtol=1e-3, atol=1e-5`; LogNormal `P(Y=0)=0.5` tại `μ=log(5.65)`; `sample_weight` phi đơn vị → `ValueError`; native save/load `atol=1e-6`). | **PASS** |
| `G-4.3` | Task 4 · `13`-Quantile Tie-Safe CDF & Tails | Thống nhất `QUANTILE_GRID_13` (`len=13`, gồm `0.97, 0.98`), `ε=0.05` / `ε_log=0.008`, tie-safe inversion, AB-0 guard, native 13 `.txt` parity | `test_13_quantile_tie_safe_inversion_and_tail_extrapolation` PASSED (đã test all-13-tied, partial-tie, lower-tail, upper-tail trên cả linear & log; native save/load `atol=1e-6`). | **PASS** |
| `G-4.4` | Task 4 · Tail Calibration Audit | Xuất đủ `obs_ge_6_5`, `pred_ge_6_5`, `obs_ge_7_0`, `pred_ge_7_0`, `tail_brier_c2`, `upper_knot_pinball`/`upper_knot_coverage` tại `{0.95, 0.97, 0.98}` | `test_tail_calibration_audit_metrics` PASSED (đầy đủ 7 khóa & 3 nút đuôi `{"0.95", "0.97", "0.98"}`). | **PASS** |
| `G-4.5` | Task 4 · Cumulative PAV Calibrator & Cutpoints | Ép đơn điệu `0 <= P(Y<=0) <= P(Y<=1) <= 1`, clip `[1e-6, 1.0]`, JSON roundtrip, chọn cutpoint `5.65/6.45` vs `5.70/6.50` trên inner OOF | `test_cumulative_logistic_pav_calibrator_monotonic_and_json_roundtrip` PASSED (input biên cực đoan hợp lệ, JSON `atol=1e-12`); `select_cutpoints_on_inner_oof` chọn đúng `midpoint_5.65_6.45` (`[5.65, 6.45]`). | **PASS** |
| `G-4.6` | Task 4 · S2 Triage & 5-Fold Committee | `SimplexNormalizedMarginTriage` (`coverage >= 0.75`, đủ chỉ số S2); công thức gộp 5-fold mean calibrated probs, geometric-mean `λ_1, λ_2` (`λ_0=1`), median `τ_ref` | `test_cutpoint_continuity_selector_and_s2_simplex_triage` & `test_5fold_committee_aggregation_exact_math` PASSED (`atol=1e-12` / `1e-9`); [test_v3_distributional.py](../../tests/test_v3_distributional.py) `7/7` PASSED. | **PASS** |
| `G-5.1` | Task 5 · Physical Dev vs Holdout Bundles | Tách vật lý `v3_dev_bundle` (`8` Dev parquets + `v3_code_bundle.bin`, `0` holdout) khỏi `v3_holdout_bundle` (`8` Holdout parquets); đọc `KAGGLE_USERNAME` từ env | [kaggle_v3_bundles_manifest.json](../../data/manifests/kaggle_v3_bundles_manifest.json): `zero_holdout_in_dev_bundle: true`, `dev_bundle.id="datuet/diabetes-v3-dev-bundle"`, `holdout_bundle.id="datuet/diabetes-v3-holdout-bundle"`, `v3_code_bundle.bin` `44,546 B` (`6` src + `2` common thuần V3), kèm `env_lockfile`. | **PASS** |
| `G-5.2` | Task 5 · Kaggle Offline Preflight | Verify SHA-256 `8` Dev + `8` Holdout, `0` holdout trong Dev, AST scan trên module đóng gói, và subprocess import cô lập | `uv run python scripts/prepare_kaggle_v3_bundle.py` (gồm `--verify-offline-preflight`) → `preflight OK: 8 dev + 8 holdout verified, zero holdout in dev, isolated offline import OK` (`exit=0`). | **PASS** |
| `G-5.3` | Task 5 · Anti-Leakage Layers 1 & 2 | Layer 1 AST `0` forbidden refs trên `10` file V3 + allowlist/metadata/partial disjoint + `0` token holdout trong Dev bundle; Layer 2 từ chối negative-control injection | `test_layer1_ast_isolation_and_allowlist_disjointness` & `test_layer2_negative_control_injection_rejected` PASSED (`15` cột NHANES cấm & `11` cột NHIS cấm đều ném `ValueError`). | **PASS** |
| `G-5.4` | Task 5 · Anti-Leakage Layer 3 Proxy Diagnostic | Cảnh báo điều tra đơn biến `OvR-AUC > 0.96` *(chỉ là tín hiệu điều tra, không phải bằng chứng không leakage)*: bắt biến leak giả lập, `0` alert trên Dev thật | `test_layer3_value_based_proxy_diagnostic_alert_on_real_dev` PASSED: biến giả lập `y + N(0, 0.05)` kích hoạt alert; `v3_c_dev.parquet` (`n=14,424`, `59` features) `max=0.95153` (`0` alerts); `nhis_v3_dev.parquet` (`n=20,000` sample, `30` features) `max=0.7423` (`0` alerts). | **PASS** |
| `G-5.5` | Task 5 · Anti-Leakage Layer 4 Isolation & Canary | Bất biến fold-train-only (`assert_array_equal` không chạm nhãn val) + shuffled-train 3-fold CV canary nằm trong `[0.44, 0.56]` (`0.50 ± 3·SE`) | `test_layer4_fold_isolation_and_shuffled_train_canary` PASSED: bit-exact trên `CatBoostDistributionalHbA1c` & `LGBMQuantile13HbA1c`; `2,000` dòng `v3_c_dev` xáo nhãn → `OOF macro OvR-AUC = 0.51253`; [test_v3_leakage.py](../../tests/test_v3_leakage.py) `4/4` PASSED. | **PASS** |
| `G-C2.1` | Checkpoint 2 · Repo-Wide Formatting | `ruff format --check` sạch trên cả 5 thư mục | `uv run ruff format --check src app tests scripts kaggle_kernels` → **`85 files already formatted` (`exit=0`)**. | **PASS** |
| `G-C2.2` | Checkpoint 2 · Lint & Zero Suppressions | `ruff check` sạch trên cả 5 thư mục + `0` `# noqa` / `# type: ignore` / `pytest.skip` ở file Phase 2 | `uv run ruff check src app tests scripts kaggle_kernels` → **`All checks passed!` (`exit=0`)**; `SuppressionHits = 0` trên cả `5` file Phase 2. | **PASS** |
| `G-C2.3` | Checkpoint 2 · V1/V2 Freeze Integrity | Toàn bộ `21` artifacts V1/V2 bất biến so với manifest khóa sạch | `uv run python scripts/freeze_v1_v2_checksums.py --verify` → **`verified 21 frozen V1/V2 artifacts OK` (`exit=0`)**. | **PASS** |
| `G-C2.4` | Checkpoint 2 · Full Pytest & Clean Git | Toàn bộ suite xanh, bảo toàn exact identity `79` baseline node IDs (`MissingBaseline=0`), commit sạch | `uv run pytest -v --tb=short` → **`115 passed, 2 warnings in 29.52s`** (`79` baseline + `25` Phase 1 + `11` Phase 2); committed sạch tại `0a23688` (`git status --short` rỗng). | **PASS** |

---

## 3. Bằng chứng Định lượng Chi tiết

### 3.1 Kiểm kê Kaggle Dev vs Holdout Bundles ([kaggle_v3_bundles_manifest.json](../../data/manifests/kaggle_v3_bundles_manifest.json))

**Code Bundle (`dev_bundle` duy nhất):** `v3_code_bundle.bin` · `44,546` B · SHA-256 `ccd5c7f3ff0e...` · đóng gói `6` module `src/` (`__init__.py`, `config.py`, `nhanes_clinical_v3.py`, `nhis_v3.py`, `antibias_v3.py`, `distributional_v3.py`) + `2` module `common/` (`__init__.py`, `torch_v3.py`).

| Bundle | Tên file | Kích thước (`n_rows × n_cols`) | Dung lượng (bytes) | SHA-256 (12 ký tự đầu) |
|---|---|---|---:|---|
| Dev | `v3_c_dev.parquet` | `14,424 × 99` | `2,726,222` | `cefe69dcad4b` |
| Dev | `v3_c_aux_toldpre_dev.parquet` | `1,040 × 99` | `293,929` | `389df73c27cb` |
| Dev | `v3_c_aux_borderline_dev.parquet` | `340 × 99` | `147,491` | `6f8ab224a358` |
| Dev | `v3_c_ogtt_dev_2005_2014.parquet` | `8,983 × 100` | `1,777,142` | `9afc3093fe13` |
| Dev | `v3_b2_dev.parquet` | `18,366 × 99` | `3,474,554` | `ea83b3955750` |
| Dev | `v3_b1a_dev.parquet` | `40,602 × 86` | `4,065,852` | `41b1d174dccc` |
| Dev | `nhis_v3_dev.parquet` | `117,317 × 42` | `3,920,044` | `25cfce5a7926` |
| Dev | `nhis_v3_teacher_probs_dev.parquet` | `117,317 × 4` | `2,212,053` | `2721673184f3` |
| Holdout | `v3_c_holdout_2021_2023.parquet` | `2,159 × 99` | `457,530` | `6b330e6622de` |
| Holdout | `v3_c_aux_toldpre_holdout.parquet` | `345 × 99` | `136,789` | `23193db32bd2` |
| Holdout | `v3_c_aux_borderline_holdout.parquet` | `91 × 99` | `84,124` | `9956d0ba6d7a` |
| Holdout | `v3_c_ogtt_holdout_2015_2016.parquet` | `1,516 × 100` | `377,901` | `ba8960ad2b91` |
| Holdout | `v3_b2_holdout_2021_2023.parquet` | `3,059 × 99` | `619,405` | `633c13c44962` |
| Holdout | `v3_b1a_holdout_2021_2023.parquet` | `5,943 × 86` | `678,095` | `469979f2cbef` |
| Holdout | `nhis_v3_holdout_2024.parquet` | `32,282 × 42` | `1,132,093` | `8920b688fec6` |
| Holdout | `nhis_v3_teacher_probs_holdout_2024.parquet` | `32,282 × 4` | `659,622` | `4e547c9fec29` |

### 3.2 Kết quả Kiểm định Anti-Leakage 4 Lớp trên Dữ liệu Thực

- **Layer 1 (AST & Allowlist Isolation):** `0` tham chiếu cấm trên `10` module V3; toàn bộ allowlist rời rạc khỏi metadata & nhóm `Partial`; `zero_holdout_in_dev_bundle = true`.
- **Layer 2 (Negative-Control Injection):** `15/15` cột NHANES cấm & `11/11` cột NHIS cấm bị từ chối với `ValueError`.
- **Layer 3 (Proxy Diagnostic Alert — `PLAN_v3` Rev 4 #16):** Biến leak giả lập kích hoạt alert `> 0.96`; trên Dev thực, `v3_c_dev.parquet` (`n = 14,424`, `59` features) đạt `max_single_feature_ovr_auc = 0.95153` (`0` alerts) và `nhis_v3_dev.parquet` (`20,000` sample, `30` features) đạt `max_single_feature_ovr_auc = 0.7423` (`0` alerts). *Lưu ý phương pháp luận: ngưỡng `OvR-AUC ≤ 0.96` chỉ là tín hiệu điều tra, **KHÔNG** phải bằng chứng đơn lẻ chứng minh không có leakage.*
- **Layer 4 (Fold-Isolation & Shuffled-Train Canary):** Bit-exact `assert_array_equal` cho `CatBoostDistributionalHbA1c` & `LGBMQuantile13HbA1c`; shuffled-train 3-fold CV `LGBMClassifier` trên `2,000` dòng `v3_c_dev` thật đạt `OOF macro OvR-AUC = 0.51253` (nằm gọn trong `[0.44, 0.56]`).

### 3.3 Các Lỗi Thực tế Đã Phát hiện & Vá qua Preflight Trước Khi Khóa Phase 2

- AST scanner của preflight phát hiện file V2 cũ `kaggle_kernels/common/utils.py` chứa chuỗi `test_indices` → đã loại khỏi `COMMON_MODULES_TO_PACK` để `v3_code_bundle.bin` thuần V3 100%.
- Subprocess import cô lập phát hiện `nhis_v3.py` import `map_age_to_brfss` từ chuỗi legacy `nhanes.py → evaluate.py` → đã inline hàm `_map_age_to_brfss` (6 dòng) vào `nhis_v3.py` và loại `nhanes.py` khỏi `SRC_MODULES_TO_PACK`.
- Layer 1 AST scan phát hiện chuỗi literal `"kaggle.json"` trong docstring của `prepare_kaggle_v3_bundle.py` → đã sửa thành `"credential files"`.
- Sửa `import os` thừa (`F401`) trong `distributional_v3.py` và nhánh `if` lồng nhau (`SIM102`) trong `test_v3_leakage.py`.

---

## 4. Lưu ý Quản trị Minh bạch Trước Khi Vào Phase 3 (`0` Blocker)

1. **`kaggle_kernels/common/torch_v3.py` nằm trong `.gitignore` (`kaggle_kernels/*`):** file đã được kiểm AST/ruff và đóng gói trực tiếp vào `v3_code_bundle.bin` (`44,546 B`, SHA-256 `ccd5c7f3ff0e...`), nhưng không được Git track. Runtime `torch` forward/backward sẽ được xác minh trực tiếp trong **Job 1 Pilot Preflight trên Kaggle GPU (`2×T4`)** vì `.venv` Windows local cố ý không cài `torch`.
2. **Làm mới `git_commit_sha` trong `kaggle_v3_bundles_manifest.json` trước khi upload Kaggle:** manifest hiện tại được sinh ngay trước commit `0a23688` nên đang ghi SHA commit Phase 1 `f09e9f058666d60ad790fdb0103e5a11c91b25ce`. Trước khi upload `v3_dev_bundle` ở mở đầu Phase 3 (`Task 6`), cần chạy lại `uv run python scripts/prepare_kaggle_v3_bundle.py` để đồng bộ `git_commit_sha` với commit HEAD sạch mới nhất.
