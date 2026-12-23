# BÁO CÁO NGHIỆM THU PHASE 1 (REV 2) — `PLAN_v3` REV 4 (`Tasks 0–3` & `Checkpoint 1`)

> **Phạm vi:** Nghiệm thu đóng toàn bộ 6 khoản nợ tồn đọng của **Phase 1 (`Tasks 0–3` & `Checkpoint 1`)** theo [PLAN_v3.md](../../docs/PLAN_v3.md) (Revision 4), không làm lại Phase 1 và **không hạ chuẩn/không waiver scope**.  
> **Ngày kiểm toán:** `2026-12-23`  
> **Git State:** branch `dat` · Commit 1 (legacy format AST-identical): `b5d128a` · Commit 2 (Phase 1 V3 + audits) & Commit 3 (clean freeze manifest) ngay sau báo cáo này (`working_tree_status: clean`).  
> **Môi trường:** Windows Python `3.12.10` `.venv` (`uv`, **KHÔNG** cài `torch` / `onnxruntime` / `cleanlab`).  
> **Kết luận tổng thể:** **`PASS (22/22 PASS · 0 FAIL)`**

---

## 1. Tóm tắt Đóng 6 Khoản Nợ Tồn đọng

1. **Đóng `G-1.5` & `G-2.3` (`Race/Ethnicity` + `SMD` định lượng Austin 2009):** Đã bổ sung `smd_definition` (công thức continuous `ddof=1` và binary/category SMD kèm ngưỡng `<0.10 / 0.10–0.20 / >0.20`), `by_race` (`RIDRETH1` trên NHANES; `HISPALLP_A` trên NHIS), `p_kept/p_drop/smd` cho mọi nhóm, và `smd_continuous` vào cả [nhanes_clinical_audit.json](nhanes_clinical_audit.json) lẫn [nhis_schema_audit.json](nhis_schema_audit.json).
2. **Khóa Git State sạch:** Khôi phục nguyên trạng 6 file V2 thay đổi do đường dẫn OS/thời gian chạy (`git checkout --`), tách riêng Commit 1 (`b5d128a`) chỉ format 3 file legacy (chứng minh AST-identical), Commit 2 lưu toàn bộ Phase 1 V3 + audit reports, Commit 3 làm mới [v1_v2_frozen_checksums.json](../../data/manifests/v1_v2_frozen_checksums.json) với `working_tree_status: "clean"` và `dirty_files: []`.
3. **Sửa NHIS Audit (`AGEP_A` & `PREGNOW_A` đối chiếu codebook NCHS):** Đã bổ sung `codebook_verification_age_pregnow` từng năm (`2019, 2021–2024`) và unit tests biên (`AGEP_A == 85`, `{97, 98, 99}`, `PREGNOW_A == 8`).
4. **Kiểm định Thống kê mở rộng (`Macro-F1`, `Recall Class 2`, Monte Carlo CI Coverage):** Bổ sung `recall_c2` vào cả Bootstrap & Jackknife + `recall_c2_rel_diff` vào cross-check Taylor (`max_rel_diff = 0.00117` trên `V3-C_dev` thật); chạy `M = 200` mô phỏng tại [phase1_ci_simulation_audit.json](phase1_ci_simulation_audit.json) (đủ lực lẫn stress test `n_2 ≈ 38`).
5. **Báo cáo Assay `HbA1c` & Đánh giá Teacher đầy đủ (Dev ONLY):** Xuất [nhanes_hba1c_assay_audit.json](nhanes_hba1c_assay_audit.json) (8 chu kỳ + Bio-Rad `+2.3%` làm dịch chuyển **`223/2,159` dòng = `10.329%`**, `c2: 38 → 51`!) và mở rộng [brfss_nhis_teacher_audit.json](brfss_nhis_teacher_audit.json) với 5-fold GroupCV incremental utility **chỉ trên NHIS Dev** → kết luận **`MARGINAL_OR_NO_GAIN_OPTIONAL_ONLY`** (không đưa mặc định vào `V3-A`!).
6. **Giải quyết `G-5.1b` không waiver:** Format 3 file legacy (`scripts/analyze_data_structure_and_models.py`, `src/data_mining/nhanes.py`, `src/data_mining/nhis.py`) và chứng minh **`ast.dump(before) == ast.dump(after)`** → `uv run ruff format --check src app tests scripts kaggle_kernels` đạt **`81 files already formatted` (`exit=0`)**.

---

## 2. Ma trận Nghiệm thu 22 Cổng Phase 1 (Revision 2)

| Gate ID | Nhóm / Task | Tiêu chí Nghiệm thu (`PLAN_v3` Rev 4) | Bằng chứng Đo thực tế (Rev 2) | Trạng thái |
|---|---|---|---|---|
| `G-0.1` | Task 0 · Freeze | Manifest V1/V2 gắn `git_commit_sha`, `git_branch`, `working_tree_status`, loại trừ `test*.parquet`, `test_indices*.npy`, `explain.py`, `app/ui/*` | [v1_v2_frozen_checksums.json](../../data/manifests/v1_v2_frozen_checksums.json) (`21` files V1/V2, làm mới sau Commit 2 với `working_tree_status="clean"`, `dirty_files=[]`); `freeze_v1_v2_checksums.py --verify` → `exit=0`. | **PASS** |
| `G-0.2` | Task 0 · Baseline IDs | Bảo toàn exact identity `79` pytest node IDs gốc (`MissingBaseline=0`) | [v1_v2_baseline_nodeids.txt](../../tests/v1_v2_baseline_nodeids.txt) (`79` node IDs); `test_v3_compat.py` `2/2` passed; full `pytest` tái chạy sau Commit 3 (`BaselineCount=79, MissingBaseline=0`). | **PASS** |
| `G-0.3` | Task 0 · Secret & Test Guard | Không mở, đọc hay hash `test*.parquet`, `test_indices*.npy`, `kaggle.json` | Chỉ xuất hiện như hằng số danh sách cấm trong `freeze_v1_v2_checksums.py` & `test_v3_compat.py`; `0` thao tác đọc/hash. | **PASS** |
| `G-1.1` | Task 1 · NHANES Download | Tải & xác thực SAS XPT magic + SHA-256 cho `72` module thiếu (`2005–2023`) | [nhanes_clinical_v3.json](../../data/manifests/nhanes_clinical_v3.json): `72/72` file verified (`0` lỗi). | **PASS** |
| `G-1.2` | Task 1 · Assay Bridging & `HbA1c` | Khóa verbatim CDC equations + báo cáo đầy đủ dịch chuyển `HbA1c` 8 chu kỳ & Bio-Rad `+2.3%` | [nhanes_assay_equations_v3.json](../../data/manifests/nhanes_assay_equations_v3.json) & [nhanes_hba1c_assay_audit.json](nhanes_hba1c_assay_audit.json) (`2021–2023` `V3-C`: `minus01` / `biorad_2p3pct` / `biorad_asym` đều dịch `223` dòng = `10.329%`, `c2: 38 → 51`; `plus01` dịch `149` dòng = `6.901%`, `c2: 38 → 32`). | **PASS** |
| `G-1.3` | Task 1 · Cohort `V3-C` Lock | Khóa `V3-C = Fasting Never-Clinician-Told Adults` (Option A, `PHAFSTHR≥8h`, `RIDEXPRG` 4 nhánh, skip-pattern honest) | `v3_c_dev.parquet` `(14424, 98+)`, `v3_c_holdout_2021_2023.parquet` `(2159, 98+)`; `DIQ010=[2.0]`, `DIQ160=[2.0]`, `min PHAFSTHR=8.0`; `RIDEXPRG`: `structural_na=42,219, not_pregnant=9,998, pregnant=810, cannot_ascertain_or_untested=1,106`. | **PASS** |
| `G-1.4` | Task 1 · Allowlist & Split | Strict allowlist từng track, `0` cột thiếu, `SEQN` overlap `0`, tách vật lý `12` Parquet | `V3-C missing allowed cols: []`; `seqn_dev_holdout_overlap = 0`; `test_v3_nhanes_clinical.py` `7/7` passed. | **PASS** |
| `G-1.5` | Task 1 · Attrition & SMD | Báo cáo attrition theo `class`, `Sex`, `Age_Group`, `PIR_Tier`, **`Race/Ethnicity` (`RIDRETH1`)** + định nghĩa & số **`SMD` Austin 2009** | **Đã vá trong Rev 2:** [nhanes_clinical_audit.json](nhanes_clinical_audit.json) chứa đủ `smd_definition`, `by_race` (`5` nhóm + `SMD`), `p_kept/p_drop/smd` mọi danh mục, `smd_continuous` (`RIDAGEYR, BMXBMI, INDFMPIR, HbA1c_pct`). `V3-C` Dev `max_abs_demographic_smd=0.1796`; Holdout `max_abs_demographic_smd=0.203` (`NH Black=-0.1325, NH White=+0.1069, BMXBMI=-0.2249, HbA1c=-0.5583`). | **PASS** |
| `G-1.6` | Task 1 · Support & Power | Exact post-`FASTQX` counts & Class-2 PSU/strata support (`n_c2 ≥ 20`) | `V3-C_dev`: `n=14,424, c2=323 (2.239%), 108/114 strata, 166/233 PSUs`; `V3-C_holdout`: `n=2,159, c2=38 (1.760%), 13/15 strata, 22/30 PSUs`; `OGTT_holdout`: `n=1,516, c2=30, 13/15 strata, 16/30 PSUs`. | **PASS** |
| `G-2.1` | Task 2 · NHIS Split & Codebook | Dev `{2019, 2021–2023}` (loại `2020`) vs Holdout `2024`, đối chiếu `AGEP_A`/`PREGNOW_A` với codebook NCHS, `record_group_id` overlap `0` | [nhis_schema_audit.json](nhis_schema_audit.json) bổ sung `codebook_verification_age_pregnow` cả 5 năm (`males_with_non_na_pregnow=0`, `fem_18_49_na_pregnow=0`, `fem_50_85_non_na_pregnow=0`, `AGEP_A=85` giữ `1,002–1,203`/năm, `AGEP_A ∈ {97,99}` loại sạch kể cả nữ được hỏi `PREGNOW_A`); `test_v3_nhis.py` `6/6` passed (`AGEP_A=85/97/98/99`, `PREGNOW_A=8`). | **PASS** |
| `G-2.2` | Task 2 · Core Crosswalk | Loại toàn bộ biến `Partial` (`URBRRL → URBRRL23`) khỏi allowlist chính `V3-A` | [nhis_semantic_crosswalk.csv](nhis_semantic_crosswalk.csv) & `assert_valid_nhis_v3_features` từ chối `URBRRL_partial` mặc định. | **PASS** |
| `G-2.3` | Task 2 · NHIS Attrition & SMD | Báo cáo attrition theo `class`, `Sex`, `Age_Group`, `PIR_Tier`, **`Race/Ethnicity` (`HISPALLP_A`)** + định nghĩa & số **`SMD` Austin 2009** | **Đã vá trong Rev 2:** [nhis_schema_audit.json](nhis_schema_audit.json) chứa đầy đủ `attrition_dev` & `attrition_holdout_2024` kèm `smd_definition`, `by_race` (`7` nhóm), `smd_continuous` (`AGEP_A_18_85`, `POVRATTC_A_clip10`). Dev `max_abs_demographic_smd=0.8222`, `AGEP_A_18_85=+1.007` (phản ánh trực tiếp loại thai kỳ `18–49`). | **PASS** |
| `G-2.4` | Task 2 · BRFSS Teacher Full Eval | Frozen teacher `BRFSS 2011/2013/2017` (`12` biến), đánh giá đầy đủ zero-shot + 5-fold GroupCV utility **chỉ trên NHIS Dev** | [brfss_nhis_teacher_audit.json](brfss_nhis_teacher_audit.json): zero-shot OOD `AUC=0.79094, PR1=0.16932, PR2=0.37773, LogLoss=0.60642, Brier=0.29636, ECE=0.04965` (prior shift Class 1: `0.01573 vs 0.09014` → `recall_1=0.0`); 5-fold Dev utility `Core 30` vs `+Teacher 33`: `ΔAUC=+0.00033, ΔPR1=+0.00047, ΔPR2=-0.00394, ΔLogLoss=-0.00008, ΔF1_2DOF=-0.00086` → **`MARGINAL_OR_NO_GAIN_OPTIONAL_ONLY`**. | **PASS** |
| `G-3.1` | Task 3 · Pure Deps | `0` import `torch`/`onnxruntime`/`cleanlab` trong `antibias_v3.py` | `test_no_forbidden_imports_in_antibias_v3` PASSED. | **PASS** |
| `G-3.2` | Task 3 · Anti-Bias Math | `AB-1a` chặn regression, `K=4` disjoint bagging, smooth ramp `n/(n+30)`, 3-level ESS skip-and-log | `5/5` tests anti-bias trong `tests/test_v3_antibias.py` PASSED. | **PASS** |
| `G-3.3` | Task 3 · Fairness & Noise | 4-state fairness gate & exact NumPy Northcutt confident joint | `test_four_state_fairness_gate` & `test_northcutt_confident_joint_exact_numpy` PASSED. | **PASS** |
| `G-3.4` | Task 3 · Bootstrap CI | Stratified bootstrap `95% CI` (Percentile + BCa + paired delta + **`recall_c2`**) | `test_stratified_bootstrap_ci_and_paired_delta` PASSED (có đủ `recall_c2`). | **PASS** |
| `G-3.5` | Task 3 · Survey Variance & Sim | Jackknife vs Taylor (`<10%` cả `recall_c2`) + Monte Carlo CI coverage (`M=200`) | [phase1_ci_simulation_audit.json](phase1_ci_simulation_audit.json): Real `V3-C_dev` `max_rel_diff=0.00117` (`recall_c2_rel_diff=0.00117 << 10%`); Nominal `M=200`: Boot/JK `Macro-F1=0.910/0.915`, `Recall_2=0.915/0.905`; Sparse `V3-C` (`c2≈38`): Boot/JK `Macro-F1=0.915 (±0.0394) / 0.955 (±0.0483)`, `Recall_2=0.960 (±0.1549) / 0.965 (±0.1755)`; `test_v3_antibias.py` `10/10` passed. | **PASS** |
| `G-5.1a` | Checkpoint 1 · V3 Format | `ruff format --check` trên toàn bộ file V3 mới | Đạt `0` file cần format. | **PASS** |
| `G-5.1b` | Checkpoint 1 · Repo Format | `ruff format --check src app tests scripts kaggle_kernels` (toàn bộ 5 thư mục, **không waiver**) | **Đã vá trong Rev 2 (Commit `b5d128a`):** format 3 file legacy với kiểm tra **`ast.dump(before) == ast.dump(after)`** (`0` đổi logic) → **`81 files already formatted` (`exit=0`)**. | **PASS** |
| `G-5.2` | Checkpoint 1 · Lint & Suppressions | `ruff check` cả 5 thư mục + `0` suppression trong code V3 mới | `uv run ruff check src app tests scripts kaggle_kernels` → **`All checks passed!` (`exit=0`)** (sau sửa `B023` ở `train_brfss_nhis_teacher.py`); `0` `# noqa`/`# type: ignore`/`pytest.skip`. | **PASS** |
| `G-5.3` | Checkpoint 1 · Full Pytest | Toàn bộ suite `pytest` xanh trên clean working tree (`BaselineCount=79, MissingBaseline=0`) | Tái xác minh ở bước chốt sau Commit 3 (`104 passed`: `79` baseline + `25` V3 unit tests: `2` compat + `7` NHANES + `6` NHIS + `10` antibias). | **PASS** |

---

## 3. Bằng chứng Chi tiết Mới Bổ sung trong Revision 2

### 3.1 Kiểm định `AGEP_A` & `PREGNOW_A` đối chiếu Codebook NCHS (`nhis_schema_audit.json`)
| Năm | `AGEP_A == 85` (top-code giữ) | `AGEP_A ∈ {97,98,99}` (loại) | Nam `PREGNOW_A` non-NaN | Nữ `18–49` `PREGNOW_A` NaN | Nữ `50–85` `PREGNOW_A` non-NaN | Nữ `AGEP_A ∈ {97,99}` được hỏi `PREGNOW_A` (loại ở Step 1) |
|---:|---:|---|---:|---:|---:|---|
| `2019` | `1,203` | `97:73, 98:0, 99:8` | `0` | `0` | `0` | `{2.0: 49}` |
| `2021` | `1,032` | `97:76, 98:0, 99:10` | `0` | `0` | `0` | `{2.0: 60, 7.0: 1}` |
| `2022` | `1,002` | `97:59, 98:0, 99:5` | `0` | `0` | `0` | `{2.0: 41}` |
| `2023` | `1,111` | `97:59, 98:0, 99:6` | `0` | `0` | `0` | `{2.0: 37}` |
| `2024` | `1,189` | `97:48, 98:0, 99:4` | `0` | `0` | `0` | `{2.0: 30}` |

### 3.2 Kết luận Thực chứng cho 2 Đầu vào Nhạy cảm Trước Khi Vào Pipeline Chính (Phase 2+)
- **`HbA1c` (`GHB_L` Tosoh G8 → Bio-Rad D-100):** `23.39%` dòng `V3-C` Holdout `2021–2023` nằm trong dải biên `[5.6, 5.8]` hoặc `[6.4, 6.6]`; hiệu chỉnh mô phỏng `+2.3%` làm đổi nhãn **`223/2,159` dòng (`10.329%`)** và tăng số ca Class 2 từ **`38 → 51` (`+34%`)**. **Chính sách Phase 3/4:** giữ nhãn gốc `5.7/6.5` cho Headline và bắt buộc báo cáo song song 3 sensitivity cutpoints trong Job 3.
- **Frozen BRFSS `2011/2013/2017` Teacher (`NHIS Dev` 5-fold GroupCV):** `Core 30` (`AUC=0.80637, PR2=0.40200, LogLoss=0.50580, Macro-F1_2DOF=0.51057`) vs `+Teacher 33` (`AUC=0.80670, PR2=0.39806, LogLoss=0.50572, Macro-F1_2DOF=0.50972`) → **`ΔMacro-F1_2DOF = -0.00086, ΔPR2 = -0.00394`** → **KHÔNG đưa vào pipeline chính `V3-A`**; chỉ giữ như nhánh ablation tùy chọn.
