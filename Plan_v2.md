# KẾ HOẠCH V2 – NÂNG CẤP HIỆU NĂNG DỰ ĐOÁN TIỂU ĐƯỜNG 3 LỚP (BRFSS) TRÊN KAGGLE TESLA T4 × 2

> **Tài liệu:** Spec Delta & Kế hoạch Triển khai Chi tiết (`PLAN_v2`) — *Trạng thái: **Proposed (Chưa triển khai)***
> **Kế thừa từ:** [PLAN.md](PLAN.md) (baseline v1 đã hoàn tất Tuần 1–5 và ứng dụng GlucoLens)
> **Mục tiêu ưu tiên:** Tối đa hóa **Macro-F1** (tuân thủ nghiêm ngặt chống rò rỉ dữ liệu)
> **Phạm vi dữ liệu:** Triển khai song song **Track A** (21 biến BRFSS 2015 chuẩn) và **Track B** (B1: CDC BRFSS 2015 gốc đầy đủ + B2: Kiểm định ngoài BRFSS 2021)
> **Hạ tầng huấn luyện:** Kaggle **GPU Tesla T4 × 2** (`machine_shape: "NvidiaTeslaT4"`, CLI `2.2.4`, API key cục bộ tại `C:\Users\Dat\.kaggle\kaggle.json`)
> **Phương pháp luận lập kế hoạch:** Áp dụng 4 skill `spec-driven-development`, `planning-and-task-breakdown`, `constraint-driven-development`, và `doubt-driven-development`.

---

## 1. Tổng quan & Mục tiêu V2 (Spec Delta từ `PLAN.md`)

### 1.1 Baseline v1 đã kiểm chứng (Mốc đối chiếu bắt buộc)

| Chỉ số | Nested 5-Fold CV (`train.parquet`, `n = 202,944`) | Held-Out Test (`test.parquet`, `n = 50,736`) |
|---|---:|---:|
| Mô hình | `OrdinalDiabetesClassifier` (Frank & Hall `LGBMClassifier`) | Đóng băng từ CV, nhân `[1.0, 14.4636, 2.5257]` |
| **Macro-F1 (metric chính)** | **0.4672 ± 0.0027** | **0.4683** |
| F1 từng lớp (`0 / 1 / 2`) | `0.8884 / 0.0527 / 0.4605` | `0.8886 / 0.0581 / 0.4582` |
| Recall từng lớp (`0 / 1 / 2`) | `0.8666 / 0.0686 / 0.5106` | `0.8671 / 0.0724 / 0.5104` |
| Precision từng lớp (`0 / 1 / 2`) | `0.9113 / 0.0428 / 0.4193` | `0.9111 / 0.0486 / 0.4157` |
| Balanced Accuracy | `0.4819` | `0.4833` |
| ROC-AUC (OvR Macro) | `0.7798` | `0.7797` |
| PR-AUC (OvR Macro) | `0.4762` | `0.4765` |
| **PR-AUC Class 1 (Prediabetes)** | **`0.0336`** | **`0.0365`** *(baseline ngẫu nhiên `0.0183`)* |
| Weighted Cohen's Kappa | `0.3845` | `0.3819` |
| Accuracy *(tham khảo)* | `0.8024` | `0.8029` |

### 1.2 Chẩn đoán 4 nút thắt kỹ thuật của v1

1. **Model thắng cuộc v1 xếp hạng xác suất thua `CatBoost`:**
   - `Ordinal (LGBM)`: `ROC-AUC = 0.7798`, `PR-AUC_1 = 0.0336`.
   - `CatBoost (unweighted, mới tune 9/12 trial hoàn chỉnh)`: `ROC-AUC = 0.7882` (`+0.0084`), `PR-AUC_1 = 0.0364` (`+8.3%` tương đối). Bản `CatBoost` mặc định chưa tune (`adv_catboost_none`, 300 trees) đã đạt `ROC-AUC = 0.7883`, `PR-AUC OvR = 0.4773`.
2. **Optuna v1 tối ưu sai hàm mục tiêu và bị nghẽn tài nguyên CPU:**
   - Gắn chặt `sample_weight (w1, w2)` vào `argmax Macro-F1` trên 3-fold CV với chỉ `12–25` trials (không early stopping, không khai báo `cat_features`).
   - `XGBoost` chọn cấu hình có dấu hiệu overfit (`max_depth=9, min_child_weight=2, reg_lambda=0.0025, n_estimators=150`); `CatBoost` thiếu độ sâu và số cây (`depth=6, iterations=250, l2_leaf_reg=5.24`).
3. **Luật quyết định v1 thiếu thành phần offset ($-\beta_c$):**
   - `src/data_mining/evaluate.py` chỉ tìm `argmax_c (w_c · p_c)`. Theo định lý tối ưu F-measure (Lipton et al., 2014; Narasimhan et al., 2015), quy tắc Bayes tối ưu cho Macro-F1 trên xác suất đã hiệu chuẩn có dạng affine `argmax_c (α_c · p_c − β_c)` với $\alpha_c = \frac{2}{N_c + \hat{N}_c}$ và $\beta_c = \frac{F1_c}{N_c + \hat{N}_c}$.
4. **Feature engineering v1 còn mỏng ở vùng ranh giới Lớp 1 vs Lớp 2:**
   - Trên `train.parquet`, Lớp 1 gần như trùng Lớp 2 ở `MentHlth` (`4.512` vs `4.461`), `Age` (`9.086` vs `9.379`), `CholCheck` (`0.985` vs `0.993`), `Income` (`5.359` vs `5.208`), nhưng thấp hơn rõ ở `HighBP` (`0.627` vs `0.754`), `DiffWalk` (`0.276` vs `0.372`), `GenHlth` (`2.979` vs `3.292`), `BMI` (`30.684` vs `31.988`).
   - Nếu giữ `F1_0 ≈ 0.892`, `F1_2 ≈ 0.470`, chỉ cần nâng `F1_1` từ `0.05 → 0.10` sẽ đưa `Macro-F1` lên `0.4873`, và `0.15` sẽ đưa lên `0.5040`.

### 1.3 Kỳ vọng thực tế & trần dữ liệu (Chống kỳ vọng ảo)

- Dataset gốc `alexteboul/diabetes-health-indicators-dataset` (`253,680 × 22`) có `23,899` dòng trùng hoàn toàn (`9.42%`; `23,648` thuộc Lớp 0, `2` Lớp 1, `249` Lớp 2), `25,772` dòng trùng đặc trưng, và `1,834` nhóm trùng đặc trưng nhưng nhãn trái ngược (`6,120` dòng).
- Riêng trong `train.parquet` (`202,944` dòng, `184,443` hồ sơ duy nhất): có `1,305` nhóm xung đột nhãn (`4,037` dòng), trong đó `238 / 3,705 = 6.42%` ca Tiền tiểu đường trùng y hệt 21 đặc trưng với lớp khác. Dữ liệu hoàn toàn không có `HbA1c`, glucose đói, tiền sử gia đình.
- **Mục tiêu định lượng thực tế (không leakage):**
  - **Track A** (21 biến gốc BRFSS 2015): `Nested 5-Fold CV Macro-F1 = 0.480 – 0.505`, `ROC-AUC OvR >= 0.793`, `PR-AUC_1 >= 0.040`. *(Mọi bài Kaggle báo `F1 = 0.85+` trên bộ 3 lớp này hầu hết đều bị leakage do SMOTE trước khi chia train/test.)*
  - **Track B1** (CDC BRFSS 2015 gốc đầy đủ ~430k dòng, bổ sung biến sàng lọc *trước chẩn đoán*): đo lường khách quan mức tăng thực sự vượt trần 21 biến thông qua thí nghiệm đối chứng tách nhiễu cỡ mẫu vs đặc trưng.
  - **Track B2** (BRFSS 2021, `diabetes_012_health_indicators_BRFSS2021.csv`): kiểm chứng ngoài hoàn toàn sạch trên năm khảo sát mới (khác phân phối `Income` và dịch chuyển tỷ lệ nền Tiền tiểu đường).

### 1.4 Giả định công khai (Explicit Assumptions)

1. `C:\Users\Dat\.kaggle\kaggle.json` hợp lệ và tài khoản còn GPU quota (`Tesla T4 × 2`, `30 giờ/tuần`, `12 giờ/phiên`, `4 CPU cores`, `~29 GB RAM`, `20 GB /kaggle/working`). **Không bao giờ đọc, in hoặc commit nội dung file này.**
2. Môi trường local giữ nguyên Python `3.12.10` (`scikit-learn==1.9.1`, `numpy==2.5.5`, `pandas==3.1.2`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `catboost==1.2.10`, `shap==0.54.1`, `joblib==1.6.0`), **không bắt buộc cài `torch` local**.
3. `models/final_model_bundle.joblib`, `reports/final_test_results.json`, và `src/data_mining/features.py` (v1) được giữ nguyên để bảo toàn baseline `0.4672` CV / `0.4683` Test và toàn bộ 22 unit/UI tests hiện có.
4. `test.parquet` đã từng được mở 1 lần ở v1 (`final_ordinal_lgbm_test_once`). Vì vậy mọi quyết định của v2 **chỉ** dùng Nested 5-Fold CV trên `train.parquet`; lần đánh giá lại trên `test.parquet` (nếu thực hiện ở cuối v2) phải ghi nhãn minh bạch là `test_v2_recheck`, và **Track B2 (BRFSS 2021)** đóng vai trò kiểm định ngoài độc lập không ô nhiễm.

### 1.5 Phạm vi loại trừ (Out of Scope / Deferred)

- **Tuần 6** (bỏ qua hoàn toàn theo yêu cầu gốc): báo cáo PDF hoàn chỉnh, bộ slide 15–20 trang, kịch bản thuyết trình/Q&A.
- **Tích hợp trực tiếp mô hình Track B1 (>21 biến) vào form 21 câu hỏi của GlucoLens:** Tách riêng thành báo cáo/thử nghiệm nghiên cứu (nếu Track B1 tăng vượt trội mới xem xét tạo chế độ "Extended Mode" ở V3).
- **Cài đặt `torch` / GPU CUDA vào `.venv` Windows local:** Toàn bộ huấn luyện Deep Tabular chạy trên Kaggle; file `.joblib` phục vụ local không chứa đối tượng PyTorch.
- **Thay đổi/xóa các tệp v1:** `docs/PLAN.md`, `src/data_mining/features.py`, `models/final_model_bundle.joblib`, `reports/final_test_results.json`.

---

## 2. Bản đồ Năng lực & Đồ thị Phụ thuộc (Capability Map)

| Module ID | Trách nhiệm chính | Đầu ra chính | Phụ thuộc |
|---|---|---|---|
| `v2-kaggle-infra` | Chuẩn hóa Kaggle CLI (`machine_shape: "NvidiaTeslaT4"`), private dataset chứa dữ liệu & chỉ mục `train_indices.npy` (checksum int64), cấu trúc 4 kernel độc lập có checkpoint & giới hạn thread | `kaggle_kernels/`, manifest SHA-256, smoke test T4 × 2 | — |
| `v2-fe-pipeline` | Module riêng `src/data_mining/features_v2.py` (nhánh cây & nhánh neural/linear), OOF m-smoothed TE an toàn, audit chống ghi nhớ dòng trùng bằng `StratifiedGroupKFold(5)`, ablation đa metric | `src/data_mining/features_v2.py`, `reports/v2/fe_ablation.csv`, `tests/test_v2_features.py` | `v2-kaggle-infra` |
| `v2-track-a-models` | Huấn luyện đa họ mô hình tối ưu xác suất (5-Fold Outer CV + inner val early stopping + multi-seed) trên 2 kernel song song: GBDT (`CatBoost/XGB/LGBM` Flat+Ordinal+Hierarchical) & Deep Tabular (`ResNet+PLR`, `TabM`, `FT-Transformer` pure PyTorch) + `Spline LR` | `reports/v2/oof/*.npy`, `reports/v2/model_params/*.json`, `reports/v2/experiments_v2_track_a.csv` | `v2-fe-pipeline` |
| `v2-calibration-decision` | Calibration (`Temperature` / `Dirichlet`, clip `ε=1e-6`), `SLSQP` Blending, Shallow Meta-Stacker (lồng nghiêm ngặt trong 5-Fold Outer CV), so sánh luật quyết định `Multiplier (2-DOF)` vs `Gauge-Fixed Affine (4-DOF)` + bootstrap 95% CI | `src/data_mining/decision_v2.py`, `reports/v2/stacking_results.json`, `reports/v2/selected_model_config_v2.json` | `v2-track-a-models` |
| `v2-track-b-data` | Track B1 (`cdc/behavioral-risk-factor-surveillance-system` `2015.csv` với strict allowlist + sentinel decoder + thí nghiệm đối chứng tách cỡ mẫu/đặc trưng) & Track B2 (`julnazz/.../BRFSS2021.csv` kiểm định ngoài + prior-shift EM) | `src/data_mining/brfss_raw.py`, `reports/v2/track_b1_results.csv`, `reports/v2/track_b2_external_2021.json` | `v2-kaggle-infra`, `v2-fe-pipeline` *(B2 cần thêm `v2-calibration-decision`)* |
| `v2-app-integration` | Refit portable trong `.venv` local (native files + JSON, không unpickle xuyên OS/torch), sửa probability-space SHAP cho CatBoost (`get_feature_importance(type='ShapValues')` / tổng tuyến tính), hỗ trợ đa hình `decision_rule` (`multiplier`/`affine`), phiên bản hóa `final_model_bundle_v2.joblib`, cập nhật GlucoLens & `fairness_analysis_v2.csv` | `models/final_model_bundle_v2.joblib`, `reports/v2/fairness_analysis_v2.csv`, cập nhật `explain.py` & `app/ui/`, `tests/test_v2_*.py` | `v2-calibration-decision`, `v2-track-b-data` |

```mermaid
flowchart LR
    INFRA["v2-kaggle-infra"] --> FE["v2-fe-pipeline"]
    INFRA --> B1["v2-track-b-data (B1: CDC 2015)"]
    FE --> GBDT["v2-track-a-models (Kernel 01: GBDT + Linear)"]
    FE --> DEEP["v2-track-a-models (Kernel 02: Deep Tabular)"]
    GBDT --> STACK["v2-calibration-decision (Kernel 03)"]
    DEEP --> STACK
    STACK --> B2["v2-track-b-data (B2: BRFSS 2021)"]
    STACK --> APP["v2-app-integration (Local Refit + GlucoLens)"]
    B1 --> APP
    B2 --> APP
```

**Thứ tự build:** `v2-kaggle-infra` → (`v2-fe-pipeline` ∥ `Track B1`) → (`Kernel 01 GBDT` ∥ `Kernel 02 Deep`) → `Kernel 03 Stacking & Decision` → (`Track B2 External 2021` ∥ `v2-app-integration`).

---

## 3. Hợp đồng Chất lượng & Ràng buộc (`constraint-driven-development`)

### 3.1 Floor bắt buộc (không thương lượng)

- **Bảo mật & Secrets:** Không đọc, in, log hoặc commit `C:\Users\Dat\.kaggle\kaggle.json`. Không để token trong code, notebook output hay `kernel-metadata.json`.
- **Chống thoái lui mã nguồn:** Không thêm comment `# noqa` / `# type: ignore` mới để né kiểm tra; không xóa, `.skip` hoặc nới lỏng assertion của 22 test hiện có; không để stub rỗng / placeholder.
- **Bảo toàn baseline v1:** Tuyệt đối không ghi đè `models/final_model_bundle.joblib`, `reports/final_test_results.json`, `reports/experiments.csv` (v1), `src/data_mining/features.py` (v1). Mọi artifact v2 lưu dưới `reports/v2/`, `models/*_v2.*`, `reports/experiments_v2.csv`.
- **Kỷ luật ML:** Không resample (SMOTE/ADASYN/undersample) trước split; không dùng `test.parquet` trong bất kỳ bước chọn feature, HPO, early stopping, calibration, stacking hoặc thresholding nào; không gọi `train_indices.npy` mà bỏ qua kiểm tra checksum `int64.tobytes()`.

### 3.2 Các cổng chất lượng cơ học (Enforced Quality Gates)

| Hạng mục | Ngưỡng / Quy tắc | Lệnh kiểm tra | Thời điểm chạy |
|---|---|---|---|
| Formatting | 0 khác biệt | `uv run ruff format --check src app tests kaggle_kernels` | Sau mỗi task |
| Lint | 0 lỗi | `uv run ruff check src app tests kaggle_kernels` | Sau mỗi task |
| Test v1 + v2 | 100% pass (≥ 22 test v1 + test v2 mới) | `uv run pytest -v` | Mọi checkpoint |
| Split Parity (Kaggle ↔ Local) | Raw bytes SHA-256 trùng khớp `train_indices` (`2162c3c35f4f58b5`) & `test_indices` (`356732ff1bfaf0ce`) | Assert trong đầu mỗi Kaggle kernel & `tests/test_v2_data.py` | Trước khi train |
| Anti-Leakage Audit | 0 tham chiếu `test.parquet` / `load_test_data` trong Kernel 01–03 & FE v2; ghi log cả `StratifiedGroupKFold(5)` | Script audit tự động trong `tests/test_v2_leakage.py` | Checkpoint 1, 3 |
| CDC Sentinel Decoder | 100% case test (`WEIGHT2`, `HTM4`, `WTKG3`, `PHYSHLTH=88`, `SLEPTIM1=77/99`, `DIABETE3`, `CHCKIDNY` tách Tier 2) pass | `uv run pytest tests/test_v2_brfss_raw.py -v` | Checkpoint 4 |
| SHAP Integrity & Latency | Additivity error `< 1e-4`; probability range `[0, 1]`; độ trễ warm `explain_single_row()` `< 150 ms`/dòng | `uv run pytest tests/test_v2_explain_app.py -v` | Checkpoint 4 |
| Track B2 Schema Audit | Đủ 21 cột đúng tên, `Income` clip về `[1, 8]`, `CholCheck` prevalence trong khoảng `[0.90, 0.99]`, `Diabetes_012` ∈ `{0,1,2}` | Assert trong Kernel 04 | Checkpoint 4 |

### 3.3 Ratchets & Chống Winner's Curse (Quy tắc Promote Model v2)

| Chỉ số | Mốc v1 hiện tại (Nested 5-Fold CV) | Điều kiện Promote v2 thay v1 trên GlucoLens |
|---|---:|---|
| **Macro-F1 (chính)** | **`0.4672 ± 0.0027`** | Cao hơn v1 **và** `95% CI` của paired bootstrap `(MacroF1_v2 − MacroF1_v1)` trên 5 outer folds > `0` *(nếu ensemble phức tạp hơn 1 model GBDT, yêu cầu `Δ ≥ +0.005` để biện minh độ phức tạp)* |
| **ROC-AUC OvR** | `0.7798` *(CatBoost v1: `0.7882`)* | Không thấp hơn `0.7882` (mục tiêu `≥ 0.793`) |
| **PR-AUC Class 1** | `0.0336` *(CatBoost v1: `0.0364`)* | Không thấp hơn `0.0364` (mục tiêu `≥ 0.040`) |
| **NN Inclusion Rule** | — | Chỉ đưa NN (TabM / ResNet+PLR / FT-Transformer) vào serving bundle nếu nâng `Nested-CV Macro-F1 ≥ +0.002` so với pure-GBDT blend *(do chi phí phục vụ / giải thích SHAP không-cây)* |
| **Rule Simplicity Rule** | Multiplier (2-DOF) | Chỉ thay Multiplier bằng Gauge-Fixed Affine (4-DOF) nếu thắng chắc trên Nested 5-Fold CV (`Δ > 0` ở ≥ 4/5 folds) |

### 3.4 Ranh giới 3 tầng (Boundaries)

- **Always do:** Lưu OOF/predictions từng fold dạng `.npy`; ghi log mọi thí nghiệm vào `reports/experiments_v2.csv`; giữ seed cố định; kiểm tra `ruff` + `pytest` trước khi kết thúc mỗi phase.
- **Ask first:** Cài thêm bất kỳ package Python mới nào vào `pyproject.toml` local (đặc biệt `torch`, `onnxruntime`); thay đổi UI GlucoLens sang dùng Track B1 (>21 câu hỏi); chạy lại `test.parquet` lần 2; ghi đè bất kỳ file v1 nào.
- **Never do:** Đọc/in/commit `kaggle.json`; chạy `pip install` trên Kaggle ghi đè `numpy`/`sklearn`/`torch` CUDA binaries có sẵn; đưa biến rò rỉ (`PREDIAB1`, `PDIABTST`, `INSULIN`, `DIABAGE2`, `DOCTDIAB`, `CHECKUP1`, `PNEUVAC3`, `BPMEDS`, `_STATE`, `_LLCPWT`, v.v.) vào Track B1; dùng `vanthieu/.../2023.csv` (18 cột, nhãn nhị phân) để đánh giá zero-shot Track A 3 lớp.

---

## 4. Kiến trúc Kỹ thuật Chi tiết — Track A (21 biến BRFSS 2015 chuẩn)

### 4.1 Thiết kế Cross-Validation Không Rò rỉ & Đối chiếu Công bằng

- **Thống nhất 5-Fold Outer CV (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`)** giống hệt v1 (`80%` train/fold = ~`162,355` dòng, `20%` val/fold = ~`40,589` dòng). *Không đổi sang 10-Fold cho Stage 2 để tránh lệch cỡ dữ liệu train (`+12.5%`) làm so sánh với v1 thiếu công bằng.* Để giảm phương sai như 10-Fold, dùng **3-seed bagging** bên trong mỗi outer fold cho các mô hình cuối cùng.
- **Chống early-stopping & Optuna OOF leakage:** Bên trong mỗi outer fold `k`, tách riêng **inner train (85%) / inner val (15% stratified)** chỉ dùng cho early stopping (và dùng inner 3-fold cho Optuna / Target Encoding), sau đó **refit mô hình ở `best_iteration` cố định** (hoặc dùng trung bình 3 inner splits) rồi mới dự đoán trên outer val fold `k`. Nhờ đó mảng OOF `202,944 × 3` đi vào Calibration, Stacking và Thresholding hoàn toàn sạch.
- **Kiểm toán chống ghi nhớ dòng trùng (`StratifiedGroupKFold(5)`):** Song song với `StratifiedKFold(5)` (bám sát phân phối thực tế v1), tạo thêm hàm audit nhóm theo `hash(21 raw features)` để đo chính xác chênh lệch `Log-Loss` và `PR-AUC_1` giữa 2 chế độ — đảm bảo không chấp nhận cấu hình TE hoặc cây quá sâu chỉ học thuộc dòng trùng giữa các fold.

### 4.2 Feature Engineering v2 (`src/data_mining/features_v2.py` — 2 nhánh riêng)

*Không chỉnh sửa `src/data_mining/features.py` v1 để bảo toàn 22 test hiện có và schema v1.*

**A. Nhánh Cây (Tree/GBDT) — giữ nguyên 26 cột v1 + thêm đặc trưng có giá trị chia tách thực:**
- **Cột v1 giữ nguyên (tương thích KPI UI):** 21 biến gốc (`BMI` clip `[12, 70]`) + `BMI_Category`, `Age_Group`, `CardioRiskScore`, `LifestyleScore`, `TotalUnhealthyDays`.
- **Tương tác & chênh lệch không sập giá trị:**
  - `BP_Chol_State = 2 * HighBP + HighChol` (mã 4 trạng thái `{0: neither, 1: Chol only, 2: BP only, 3: both}` — thay cho `HighBP - HighChol` vốn gộp `(0,0)` và `(1,1)` thành `0`!).
  - `PhysShareOfUnhealthy = PhysHlth / (PhysHlth + MentHlth + 1)` + giữ kèm `TotalUnhealthyDays` (thay cho `PhysHlth - MentHlth` vốn gộp `(0,0)` và `(30,30)` thành `0` — trực tiếp khai thác đặc điểm Lớp 1 có `MentHlth` cao tương đương Lớp 2 nhưng `PhysHlth` thấp hơn).
  - `BMI_x_Age = BMI * Age`, `BMI_x_GenHlth = BMI * GenHlth`, `CardioRisk_x_Age = CardioRiskScore * Age`, `GenHlth_per_Lifestyle = GenHlth / (LifestyleScore + 1)`.
  - `CholCheck_x_Age = CholCheck * Age` *(đã **loại bỏ** `CholCheck * HighBP` vì `CholCheck == 1` chiếm >96% gây cộng tuyến)*.
  - `HasUnmetNeed = NoDocbcCost * (1 - AnyHealthcare)` và `NoDocbcCost_x_LowIncome = NoDocbcCost * (Income <= 3)`.
- **Xử lý Categorical an toàn cho CatBoost:**
  - **Không** truyền 14 biến nhị phân `{0, 1}` vào `cat_features` (chỉ có 1 cách tách duy nhất, thêm chi phí CTR vô ích).
  - **Giữ bản sao numeric gốc** của `GenHlth`, `Age`, `Education`, `Income`, `BMI_Category`, `Age_Group` (bảo toàn tách ngưỡng đơn điệu như `Age >= 8`), chỉ tạo thêm cột bản sao `_cat` (dtype string) cho CatBoost Ordinal/Hierarchical hoặc thử nghiệm CPU CTR.
- **Out-of-Fold m-Smoothed Target Encoding (riêng biệt cho `P(y=1)` và `P(y=2)`):**
  - Fit **strictly** trong inner CV fold; ép khóa trên các nhóm **2 chiều mật độ cao** (không dùng float `BMI` và không dùng cặp 3 chiều thưa `520` cells!): `(Age_Group, BMI_Category)`, `(GenHlth, BMI_Category)`, `(BP_Chol_State, Age_Group)`, `(BP_Chol_State, DiffWalk)`, `(Income, GenHlth)`, `(Age, GenHlth)`.
  - Smoothing mạnh `m ∈ {50, 100, 200}`; **tắt TE khi đưa vào CatBoost cùng lúc với native ordered target stats** (tránh mã hóa kép!).
- **Loại bỏ khỏi v2:** Chỉ số cụm K-Means / GMM theo từng fold *(do hoán vị nhãn cụm giữa các fold phá hỏng Meta-Stacker và EM dễ sụp covariance trên 14 biến nhị phân + `PhysHlth`/`MentHlth` ~65–70% giá trị 0)*.

**B. Nhánh Neural / Linear:**
- Bổ sung `log1p(PhysHlth)`, `log1p(MentHlth)`, `log1p(TotalUnhealthyDays)` + chuẩn hóa (`StandardScaler` / `QuantileTransformer` fit trong fold).
- `SplineTransformer` **chỉ** áp trên các cột liên tục/thứ bậc (`BMI`, `PhysHlth`, `MentHlth`, `Age`, `GenHlth`, `Education`, `Income`), **không** áp lên 14 biến nhị phân `{0, 1}` để tránh ma trận cộng tuyến suy biến.

**C. Quy tắc Ablation Pruning (Nhóm feature → giữ khi cải thiện đa metric):**
- Đánh giá từng nhóm feature riêng lẻ (tương tác / `BP_Chol_State` + `PhysShare` / TE 2 chiều) trên cùng 5 outer folds bằng **bộ 3 metric**: **(1) Class-1 PR-AUC**, **(2) Macro ROC-AUC OvR**, **(3) Class-Balanced MultiClass Log-Loss** *(không dùng unweighted Log-Loss đơn lẻ vì 98.17% do Lớp 0 và 2 chi phối)*.

### 4.3 Danh mục Mô hình & Phân tải trên Kaggle `Tesla T4 × 2`

**Lưu ý tài nguyên Kaggle:** T4 × 2 chỉ cấp **4 CPU cores** và ~29 GB RAM. Do đó **không chạy đồng thời GBDT + PyTorch + LightGBM CPU trong 1 notebook**! Tách thành **2 kernel GPU độc lập** (chạy song song 2 phiên, hoặc chạy tuần tự 2 subprocess cô lập `CUDA_VISIBLE_DEVICES=0` / `1`, `OMP_NUM_THREADS=2`, tuyệt đối không `fork()` sau khi khởi tạo CUDA):

#### Kernel 01 — `brfss-v2-track-a-gbdt` (~45–75 phút, có checkpoint sau mỗi họ model)
1. **CatBoost GPU (Flat + Ordinal + Hierarchical):**
   - `task_type="GPU"`, `border_count=254` *(khớp CPU thay vì mặc định `128`)*, `bootstrap_type="Bernoulli"` khi tune `subsample`, early stopping tới `4,500` iterations, `lr ∈ [0.01, 0.05]`, `depth ∈ [4, 8]`, `l2_leaf_reg ∈ [1, 30]`, `random_strength`.
   - *Lưu ý kỹ thuật đã kiểm chứng:* Trên GPU với `loss_function="MultiClass"`, CatBoost ép `max_ctr_complexity=1`; do đó chạy thêm biến thể **CatBoost CPU Binary Ordinal** (`y > 0`, `y > 1`, `max_ctr_complexity=3` trên các bản sao `_cat`) với budget gọn (`30` trials) để kiểm chứng lợi ích CTR đa chiều thực sự!
   - Budget: `80–100` Optuna trials (Flat `MultiClass`), `60` trials (Ordinal/Hierarchical).
2. **XGBoost GPU (`tree_method="hist", device="cuda"`):**
   - Sửa triệt để lỗi overfit của v1 (`max_depth=3..7`, `min_child_weight=15..150`, `reg_alpha ∈ [1e-2, 20]`, `reg_lambda ∈ [0.5, 50]`, `max_delta_step ∈ [0, 5]`, `colsample_bytree ∈ [0.4, 0.9]`, `subsample ∈ [0.5, 0.95]`, early stopping tới `4,000` trees).
   - Chạy Flat + Ordinal + Hierarchical (`100` Optuna trials).
3. **LightGBM (`GBDT` + `extra_trees=True`) + Spline Logistic Regression:**
   - Do chỉ có 4 CPU cores, giới hạn budget hợp lý: `50` trials GBDT + `30` trials `extra_trees=True` (`min_child_samples ∈ [50, 300]`, `num_leaves ∈ [15, 95]`, early stopping trên inner val).
   - `LogisticRegression` (L2 / ElasticNet) với `SplineTransformer` chỉ trên cột liên tục/thứ bậc.
4. **Sửa lỗi non-monotonic & `p_1 == 0` cho Ordinal:**
   - So sánh 2 cách khôi phục đơn điệu đối xứng: (a) clip `p_1 = max(eps, p_gt0 - p_gt1)` + row-normalize, vs (b) **isotropic / pool-adjacent-violators projection** (`p_gt0' = max(p_gt0, (p_gt0+p_gt1)/2)`, `p_gt1' = min(p_gt1, (p_gt0+p_gt1)/2)`) — sau đó **luôn clip mọi xác suất tối thiểu `eps = 1e-6` trước khi re-normalize** để tránh `-inf`/`NaN` trong `log(p)` ở Stage 3!

#### Kernel 02 — `brfss-v2-track-a-deep-tabular` (~35–60 phút, pure PyTorch — KHÔNG `pip install` thư viện rủi ro!)
*Tự cài đặt gọn bằng PyTorch sẵn có trên Kaggle để tránh lỗi xung đột `numpy`/`sklearn`/`torch` CUDA:*
1. **ResNet-Tabular + Periodic Linear Numerical Embeddings (PLR)** (Gorishniy et al., 2022) — embeddings riêng cho `BMI`, `Age`, `MentHlth`, `PhysHlth`, `GenHlth`, `Education`, `Income`.
2. **TabM-style BatchEnsemble MLP** (`k = 16..32` implicit ensemble heads chung backbone, tốc độ cực nhanh trên T4!).
3. **FT-Transformer** (compact `d_token=64..128`, `n_blocks=2..3`, `n_heads=4..8`, dropout `0.1–0.3`).
4. **Huấn luyện ổn định số trên T4 (`sm_75`, không `bf16`):**
   - Dùng `fp16` AMP **CHỈ** cho matmul/Linear, ép **`softmax`, `log`, `loss` ở `fp32`** kèm `GradScaler` + gradient clipping `1.0`.
   - Với **Logit-Adjusted CE** (Menon et al., 2021): khi đánh giá early stopping và xuất OOF probabilities để blend cùng model CE chuẩn, **bắt buộc trừ ngược `τ · log(π_c)`** khỏi logit để đưa về đúng hậu nghiệm chuẩn $P(y=c|x)$!
   - Với **Ordinal head:** dùng **unconstrained dual-threshold BCE** (so với **CORAL** bị giới hạn proportional-odds) và `batch_size = 1024..2048` (đảm bảo mỗi batch có ~`18–37` mẫu Lớp 1, tránh gradient noise).
   - Phân chia: `GPU 0` chạy `FT-Transformer` (`CUDA_VISIBLE_DEVICES=0`), `GPU 1` chạy `ResNet+PLR` + `TabM` (`CUDA_VISIBLE_DEVICES=1`).

### 4.4 Calibration, Stacking & Ensemble (`Kernel 03: brfss-v2-track-a-stack-decision`)

- Toàn bộ đầu vào là mảng OOF sạch `(202,944, 3)` (`float64`, clip `ε = 1e-6`, re-normalize), **tất cả đều lồng nghiêm ngặt trong 5-Fold Outer CV** (chỉ fit calibrator / SLSQP / meta-stacker trên 4 fold, đánh giá trên fold thứ 5!):
  1. **Calibration:** So sánh `Identity`, `Temperature Scaling` (1 tham số — ổn định nhất), `Vector Scaling` (6 tham số), `Dirichlet Calibration` (L2-regularized — Kull et al., 2019), và `Platt/Isotonic` cho nhánh nhị phân Ordinal/Hierarchical.
  2. **Ensemble Blending:** Non-negative `SLSQP` tối ưu `MultiClass Log-Loss` và bản tối ưu `Class-Balanced Log-Loss / Macro ROC-AUC`.
  3. **Level-2 Meta-Stacker:** Ridge/LogisticRegression L2 mạnh (và đối chứng LGBM nông `max_depth=2, min_child_samples=500`) trên **OOF log-probabilities** + tập nhỏ biến ngữ cảnh sạch (`Age`, `GenHlth`, `BMI`, `CardioRiskScore`, `CholCheck`, *không dùng cluster ID!*).

### 4.5 Tối ưu Quyết định Chuẩn Bayes cho `Macro-F1` (`src/data_mining/decision_v2.py`)

Trên xác suất OOF đã calibrated & stacked (lồng nghiêm ngặt trong **Nested 5-Fold Outer CV**):
1. **Baseline Rule (2-DOF):** `argmax_c (w_c · p_c)` với `w_0 = 1.0`.
2. **Gauge-Fixed Affine Macro-F1 Plug-in Rule (4-DOF):**
   $$\hat{y}(x) = \arg\max_{c \in \{0,1,2\}} (\alpha_c \, p_c(x) - \beta_c), \quad \text{khóa gauge: } \alpha_0 = 1, \;\beta_0 = 0$$
   - Giải bằng **damped fixed-point iteration** (`α_c^(t+1) = (1−λ) α_c^(t) + λ · 2/(N_c + N̂_c)` chuẩn hóa theo `α_0`, `β_c^(t+1) = (1−λ) β_c^(t) + λ · F1_c/(N_c + N̂_c)`, **khởi tạo từ nghiệm multiplier tốt nhất** thay vì `argmax` để tránh nổ `α_1 ≈ 109.5`!), tinh chỉnh thêm bằng Powell/Nelder-Mead có phạt L2 nhẹ chống overfit 4 tham số trên ~`370` mẫu Lớp 1 mỗi fold.
3. **Full 3×3 Utility Matrix (5-DOF, cố định `U_{0,0}=1, U_{0,k}=0`):** Chỉ giữ nếu vượt rõ Affine & Multiplier ở ≥ 4/5 outer folds.
4. **Kiểm định thống kê ghép cặp:** Chạy `1,000` bootstrap resamples theo mẫu trên dự đoán outer OOF để tính `95% CI` của `Δ Macro-F1 (v2 − v1)` trước khi chốt winner!
5. **Xuất kèm bảng tham chiếu 3 profile ngưỡng:** *Balanced Macro-F1* (mặc định v2), *High-Sensitivity Screening* (`Recall_1 ≈ 25–40%`), *Calibrated Probabilities Only*.

---

## 5. Kiến trúc Kỹ thuật Chi tiết — Track B (Mở rộng Dữ liệu & Kiểm định Ngoài)

### 5.1 Track B1 — CDC BRFSS 2015 Đầy đủ (`cdc/behavioral-risk-factor-surveillance-system`)

- **Nguồn dữ liệu đã xác minh:** `2015.csv` (`541,280,489` bytes, ~441k dòng × ~330 cột) và `2015_formats.json` (`80,516` bytes).
- **Strict Codebook Allowlist (KHÔNG dùng denylist mù!):**
  - *Nhóm biến lõi (ánh xạ tương đương 21 biến v1):* `DIABETE3` (target), `BPHIGH4`, `TOLDHI2`, `BLOODCHO`/`CHOLCHK`, `_BMI5`, `SMOKE100`, `CVDSTRK3`, `CVDCRHD4`/`CVDINFR4`, `EXERANY2`, `_FRTLT1`, `_VEGLT1`, `_RFDRHV5`, `HLTHPLN1`, `MEDCOST`, `GENHLTH`, `MENTHLTH`, `PHYSHLTH`, `DIFFWALK`, `SEX`, `_AGEG5YR`, `EDUCA`, `INCOME2`.
  - *Tier 1 — Biến mở rộng sạch, không nhân quả ngược (pre-screening):*
    - Nhân trắc liên tục: `HTM4` (cm), `WTKG3 / 100` (kg), `_BMI5 / 100`.
    - Giấc ngủ & nhân khẩu học: `SLEPTIM1`, `_RACE`, `MARITAL`, `EMPLOY1`, `RENTHOM1`, `VETERAN3`, `CHILDREN`.
    - Lối sống mở rộng: `USENOW3`, `STRENGTH`, `_FRUTSUM`, `_VEGESUM`, `_PAINDX1`, `DRNKANY5`.
    - Chức năng & tinh thần: `POORHLTH`, `DECIDE`, `DIFFDRES`, `DIFFALON`.
  - *Tier 2 — Bệnh nền (tách riêng làm thí nghiệm độ nhạy, KHÔNG gộp mù vào Tier 1):* `HAVARTH3`, `ASTHMA3`, `ADDEPEV2`, `CHCCOPD1`, `CHCSCNCR`, `CHCOCNCR`. Riêng **`CHCKIDNY`** (bệnh thận — có nguy cơ biến chứng đái tháo đường gây nhân quả ngược) được tách riêng làm đối chứng `Tier 2 + CHCKIDNY`.
  - *Danh sách cấm tuyệt đối (xác nhận loại bỏ khỏi allowlist):* `PREDIAB1`, `PDIABTST`, `INSULIN`, `DIABAGE2`, `BLDSUGAR`, `FEETCHK*`, `DOCTDIAB`, `CHKHEMO3`, `EYEEXAM`, `DIABEYE`, `DIABEDU`, `BLIND`, `VIDFCLT2`, `VIEYEXM2`, `VICTRCT4`, `PNEUVAC3`, `FLUSHOT6`, `CHECKUP1`, `PERSDOC2`, `BPMEDS`, `_STATE`, `SEQNO`, `IDATE`, `_LLCPWT`, `_PSU`, `DISPCODE`, `QSTVER`, và mọi cột có pattern `NaN` phụ thuộc trực tiếp vào `DIABETE3` *(sẽ kiểm tra tự động bằng tỷ lệ missing theo từng lớp `0/1/2`: loại bỏ nếu max-min missingness gap > 15 điểm %!)*.

- **Bảng Giải mã Sentinel CDC Bắt buộc (`src/data_mining/brfss_raw.py` + unit test):**

| Biến raw CDC 2015 | Quy tắc giải mã chuẩn | Lý do |
|---|---|---|
| `DIABETE3` | `3 → 0`, `2 → 0` (thai kỳ), `4 → 1` (tiền tiểu đường), `1 → 2` (tiểu đường), **drop** `7, 9, NaN` | Khớp định nghĩa 3 lớp `Diabetes_012` |
| `HTM4`, `WTKG3`, `_BMI5` | Dùng trực tiếp `HTM4` (cm), `WTKG3 / 100` (kg), `_BMI5 / 100` | Tránh hoàn toàn `HEIGHT3` (packed base-12 + `9000` cm offset) và `WEIGHT2` (`9000` kg offset)! |
| `PHYSHLTH`, `MENTHLTH`, `POORHLTH` | `88 → 0`, `77 / 99 → NaN`, valid `[0, 30]` | `88` là **0 ngày**, không phải 88 ngày |
| `SLEPTIM1` | `77 / 99 → NaN`, valid `[1, 24]` | `77/99` là Don't know / Refused |
| Nhị phân (`1=Yes, 2=No`) | `1 → 1`, `2 → 0`, `7 / 9 / NaN → NaN` *(riêng `BPHIGH4`: `3=No/borderline→0`, `4=pregnancy→0` theo chuẩn Teboul)* | Không nhầm mã `2` thành giá trị số lớn hơn `1` |
| `_FRUTSUM`, `_VEGESUM`, `EXEROFT1`, `ALCDAY5` | Đối chiếu `2015_formats.json` trước khi decode (xử lý `555/888→0`, `777/999→NaN`) | Tránh mã tuần/tháng lẫn lộn |

- **Thiết kế Thí nghiệm Đối chứng Tách Nhiễu (bắt buộc để kết luận khoa học):**
  - Vì Teboul (`253,680` dòng) đã xóa ~`42.5%` dòng thiếu dữ liệu từ `2015.csv` (~`441k`), **KHÔNG** so trực tiếp B1 (430k) với Track A (253k). Thay vào đó chạy ma trận **2 × 3 trên 5-Fold Stratified CV**:
    1. **Cùng split ~430k dòng** (GBDT xử lý native `NaN`; NN/Linear dùng Median/MostFrequent imputer + missing indicator): `21 core features` vs `21 + Tier 1` vs `21 + Tier 1 + Tier 2` *(+ kiểm tra độ nhạy `CHCKIDNY`)*.
    2. **Tập con complete-case khớp ~253k dòng:** `21 core features` vs `21 + Tier 1` vs `21 + Tier 1 + Tier 2`.
  - Kết quả tách bạch chính xác: **(a) +Δ do thêm ~177k mẫu**, **(b) +Δ do thêm đặc trưng Tier 1 sạch**, **(c) +Δ do thêm bệnh nền Tier 2 / nguy cơ nhân quả ngược `CHCKIDNY`**.

### 5.2 Track B2 — Kiểm định Ngoài Độc lập (External Validation — BRFSS 2021)

- **Nguồn dữ liệu chính đã xác minh:** `julnazz/diabetes-health-indicators-dataset` → `diabetes_012_health_indicators_BRFSS2021.csv` (`16,968,928` bytes, 21 cột + `Diabetes_012`).
- **Xử lý rõ các dataset khác đã kiểm tra:**
  - `vanthieu/diabetes-health-indicators-brfss-2015-2023`: tệp `cdc_brfss_diabetes_2023.csv` **bị loại khỏi đánh giá zero-shot Track A** vì chỉ có `18` cột (thiếu `Fruits`, `Veggies`, `HvyAlcoholConsump`, `AnyHealthcare`) và target nhị phân `Diabetes_binary`. Các file `2017/2019/2021` chỉ chạy phụ lục nếu vượt qua script kiểm toán schema tự động.
- **Kiểm toán Schema & Chống Lệch Mã hóa trước khi suy luận:**
  1. Kiểm tra đủ 22 cột, mapping **`Income` (`9, 10, 11 → 8` vì BRFSS 2021 dùng `INCOME3` 1–11)**, ghi chú rõ lạm phát 2015→2021 làm dịch nghĩa bậc thu nhập.
  2. Kiểm tra **độ trôi tỷ lệ nền** (prevalence sanity check — bắt lỗi recode âm thầm): `CholCheck` (kỳ vọng `~92–97%`), `HighBP`, `HighChol`, `Sex`, `AnyHealthcare`, `Diabetes_012` (Lớp 1 ở 2021 tăng từ `1.83%` → `~2.3–2.5%`).
  3. Xử lý **float `BMI` ở 2021** (làm tròn `np.rint()` trước mọi feature rời rạc/TE cần integer, giữ float liên tục cho cây/NN).
- **3 Nhóm metric báo cáo (tránh nhầm lẫn prior shift với suy giảm model):**
  1. **Threshold-free (quan trọng nhất):** `ROC-AUC OvR Macro`, `PR-AUC OvR Macro`, `PR-AUC_1`, `Log-Loss`, `ECE` (Expected Calibration Error).
  2. **Frozen 2015 decision rule:** Đo trực tiếp `Macro-F1` / `Recall` / `Precision` khi áp nguyên luật quyết định của 2015 sang 2021.
  3. **Prior-shift adjusted (Saerens et al., 2002 EM algorithm):** Điều chỉnh prior không dùng nhãn của tập 2021, sau đó áp cùng quy tắc Bayes Affine 2015 — tách biệt rõ **tụt điểm do dịch chuyển dân số** vs **tụt điểm do mô hình tổng quát kém**.

---

## 6. Kiến trúc Phục vụ Local, Tương thích GlucoLens & SHAP (`< 150 ms`)

1. **Chuyển giao Artifact Portable (chống lỗi pickle xuyên OS / Python / `torch`):**
   - Kaggle **KHÔNG** xuất trực tiếp `joblib` pickle chứa scikit-learn/numpy/torch Linux object để nạp vào Windows `.venv`.
   - Kaggle chỉ xuất: (a) `best_params.json`, (b) `oof_*.npy` & `meta_config.json`, (c) native model files (`catboost.cbm`, `xgb.ubj`, `lgbm.txt`) và (d) báo cáo JSON/CSV.
   - Sau khi chọn cấu hình thắng cuộc, chạy script `scripts/refit_v2_local.py` trong `.venv` Windows (Python `3.12.10`, `sklearn 1.9.1`) để fit & đóng gói `models/final_model_bundle_v2.joblib` **hoàn toàn tương thích local**.
2. **Sửa dứt điểm lỗi `shap==0.54.1` trên `CatBoost` & Log-Odds Corruption:**
   - Đã kiểm chứng lỗi local: `shap.TreeExplainer(cb, data=bg, model_output="probability")` crash với `AttributeError: 'TreeEnsemble' object has no attribute 'values'` trên `catboost==1.2.10` + `shap==0.54.1`, và multiclass `TreeExplainer(base_est)` không truyền `model_output="probability"` sẽ trả về **log-odds** (khiến GlucoLens hiển thị sai `%`).
   - **Giải pháp chuẩn hóa trong `src/data_mining/explain.py` (tương thích ngược v1):**
     - Với `CatBoost` (Flat/Binary/Ordinal): dùng **native `model.get_feature_importance(Pool, type='ShapValues')`** (chạy C++ siêu nhanh `< 10 ms`/dòng, không crash!) và chiếu sang không gian xác suất có chuẩn hóa additive (**exact probability margin-to-prob Shapley scaling** hoặc **linearized background-centered probability attribution** kiểm chứng sai số `< 1e-4`!), hoặc refit surrogate/verify exact additivity bằng test tự động.
     - Với tổ hợp tuyến tính nhiều GBDT (`blend = Σ w_m · p_m`): tổng SHAP chính xác `Σ w_m · SHAP_m` — giữ nguyên tính cộng tính `ev + Σ shap = pred_proba`!
     - Với model có NN/Meta-Stacker: chỉ đưa NN vào bundle nếu vượt GBDT blend `Δ Macro-F1 ≥ +0.002` (nếu đưa vào, ghi chú rõ trong UI hoặc dùng ONNX + cached background Kernel/Deep explainer với thông báo thời gian tải).
3. **Chuẩn hóa `decision_rule` đa hình & UI GlucoLens động (bảo toàn 22 test v1):**
   - `bundle["decision_rule"]`: dict `{"type": "multiplier", "multipliers": [...]}` hoặc `{"type": "affine", "alpha": [...], "beta": [...]}` — `explain_single_row()` gọi chung helper `apply_decision_rule(proba, decision_rule)` thay vì hardcode `proba * multipliers`.
   - `app/ui/views.py` & `app/ui/charts.py`: đọc động số lượng đặc trưng (`len(feature_names)` thay vì `"All 26..."`), đọc động nhãn CV (`bundle["cv_label"]`), kiểm tra sự tồn tại + ép kiểu an toàn cho KPI (`BMI_Category`, `Age_Group`, `CardioRiskScore`, `LifestyleScore`, `TotalUnhealthyDays`), hỗ trợ `float BMI` bằng `np.rint()` khi lookup TE/categorical, và hiển thị plain-language labels cho đặc trưng v2 trong `app/ui/content.py`.
   - Đọc `bundle.get("fairness_path")` (mặc định v1 → `reports/fairness_analysis.csv`, v2 → `reports/v2/fairness_analysis_v2.csv`) để không bao giờ hiển thị số fairness cũ của v1 cạnh model v2.
   - `tests/test_ui_app.py`: giữ nguyên 100% assertion khi chạy với bundle v1; nếu promote v2 làm mặc định, xác minh cả 3 `EXAMPLE_PROFILES` hiển thị hợp lý (không sửa test mù quáng để hợp thức hóa lỗi — chỉ cập nhật khi có lý do tài liệu hóa rõ ràng nếu profile fictional thay đổi lớp dự đoán).

---

## 7. Kiến trúc Thực thi trên Kaggle (`4 Kernels` + Lệnh CLI)

```text
kaggle_kernels/
├── common/                          # Utility đồng bộ v2 (checksum, inner CV, checkpoint, portable export)
├── kernel_01_track_a_gbdt/          # CatBoost GPU + XGBoost GPU + LGBM CPU + Spline LR
│   ├── kernel-metadata.json
│   └── run_track_a_gbdt.py
├── kernel_02_track_a_deep/          # Pure PyTorch: ResNet+PLR, TabM, FT-Transformer (T4 x2 song song)
│   ├── kernel-metadata.json
│   └── run_track_a_deep.py
├── kernel_03_track_a_stack/         # Calibration + SLSQP Blend + Meta-Stacker + Affine Rule + Bootstrap
│   ├── kernel-metadata.json
│   └── run_track_a_stack.py
└── kernel_04_track_b_cdc_2021/      # Track B1 (CDC 2015 allowlist) + Track B2 (BRFSS 2021 external)
    ├── kernel-metadata.json
    └── run_track_b_cdc_2021.py
```

**Mẫu `kernel-metadata.json` (chuẩn Kaggle CLI `2.2.4` cho `GPU T4 × 2`):**
```json
{
  "id": "<kaggle_username>/brfss-v2-track-a-gbdt",
  "title": "BRFSS V2 Track A GBDT",
  "code_file": "run_track_a_gbdt.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": false,
  "machine_shape": "NvidiaTeslaT4",
  "dataset_sources": [
    "alexteboul/diabetes-health-indicators-dataset",
    "<kaggle_username>/brfss-v2-split-indices"
  ],
  "competition_sources": [],
  "kernel_sources": [],
  "model_sources": []
}
```
*(Ghi chú: `enable_internet: false` để chạy hoàn toàn ổn định offline bằng preinstalled Kaggle stack, không bị lỗi pip/mạng hoặc xung đột CUDA!)*

**Chuỗi lệnh vận hành (thực thi ở bước triển khai sau khi được duyệt):**
```powershell
kaggle datasets create -p kaggle_kernels/dataset_bundle --dir-mode zip
kaggle kernels push -p kaggle_kernels/kernel_01_track_a_gbdt
kaggle kernels status <kaggle_username>/brfss-v2-track-a-gbdt
kaggle kernels output <kaggle_username>/brfss-v2-track-a-gbdt -p reports/v2/kernel_01_out
```

**Dự toán tài nguyên GPU (`Tesla T4 × 2`, 30h/tuần):**
- Kernel 00 (smoke test T4 × 2 & checksum): `~0.1 giờ`
- Kernel 01 (Track A GBDT + Optuna + 3-seed 5-fold refit): `~1.0 – 1.5 giờ`
- Kernel 02 (Track A Deep Tabular trên 2 GPU song song): `~0.8 – 1.2 giờ`
- Kernel 03 (Calibration + Stacking + Decision Rule + Bootstrap): `~0.3 – 0.5 giờ`
- Kernel 04 (Track B1 CDC 2015 + Track B2 BRFSS 2021): `~1.0 – 1.8 giờ`
- **Tổng dự toán:** **`~3.2 – 5.1 giờ`** (~`11%–17%` hạn mức GPU tuần).

---

## 8. Phân rã Công việc & Checkpoints (`planning-and-task-breakdown`)

> **Theo dõi tác vụ:** Checklist chính nằm ngay trong file này (`docs/PLAN_v2.md`); có thể đồng bộ sang `tasks/todo.md` khi bắt đầu triển khai. Mỗi task cỡ `S` hoặc `M` (≤ 5 file).

### Phase 1: Nền tảng, Kiểm toán Kaggle & Feature Engineering v2

- [ ] **Task 1: Thiết lập hạ tầng Kaggle & private split dataset**
  - **Mô tả:** Tạo `kaggle_kernels/common/` (hàm kiểm tra checksum `int64.tobytes()`, checkpointing `/kaggle/working`, export JSON/npy portable), đóng gói `train_indices.npy` (`2162c3c35f4f58b5`) thành private dataset `<username>/brfss-v2-split-indices`, và chạy 1 smoke-test kernel xác nhận nhận diện đủ `2 × Tesla T4`, `4` CPU cores, phiên bản `catboost`/`xgboost`/`lightgbm`/`torch`/`sklearn`, không cần internet.
  - **Acceptance criteria:**
    - Smoke kernel hoàn tất với `nvidia-smi` thấy 2 GPU Tesla T4.
    - Checksum `train_indices` & `test_indices` trùng khớp tuyệt đối với local.
    - Không đọc/in/commit nội dung `kaggle.json`.
  - **Verification:** `kaggle kernels status` = `complete`; `kaggle kernels output` tải về `env_manifest.json` hợp lệ.
  - **Dependencies:** None.
  - **Files likely touched:** `kaggle_kernels/common/utils.py`, `kaggle_kernels/dataset_bundle/dataset-metadata.json`, `kaggle_kernels/kernel_00_smoke/` (`kernel-metadata.json`, `smoke_test.py`).
  - **Estimated scope:** Medium (4 files).

- [ ] **Task 2: Xây dựng `features_v2.py` (2 nhánh) & test chống leakage**
  - **Mô tả:** Cài đặt `src/data_mining/features_v2.py` tách biệt hoàn toàn với `features.py` v1, hỗ trợ nhánh Tree (`BP_Chol_State`, `PhysShareOfUnhealthy`, tương tác lâm sàng, bản sao `_cat` không ép binary, inner-OOF m-smoothed TE cho `P(y=1)`/`P(y=2)` trên cặp 2D với `BMI_Category` integerized) và nhánh Neural/Linear (`log1p`, `SplineTransformer` chỉ trên liên tục/thứ bậc). Thêm helper `StratifiedGroupKFold(5)` nhóm theo hash 21 biến.
  - **Acceptance criteria:**
    - Giữ nguyên 26 cột của v1 không bị xóa/đổi tên.
    - TE không leakage (strictly fit trên inner train, xử lý unseen key an toàn và float `BMI`).
    - Toàn bộ 22 test v1 + unit test mới cho `features_v2` pass.
  - **Verification:** `uv run pytest tests/test_v2_features.py tests/test_features.py tests/test_core.py -v` và `uv run ruff check src/data_mining/features_v2.py tests/test_v2_features.py`.
  - **Dependencies:** None *(chạy song song Task 1)*.
  - **Files likely touched:** `src/data_mining/features_v2.py`, `tests/test_v2_features.py`.
  - **Estimated scope:** Small (2 files).

- [ ] **Task 3: Chạy Ablation Feature Engineering v2 (5-Fold + GroupKFold audit)**
  - **Mô tả:** Đánh giá tuần tự từng nhóm đặc trưng (`baseline_26`, `+interactions`, `+state_and_share`, `+te_2d`, `+spline_linear`) bằng `CatBoost`/`LightGBM` nhanh trên `train.parquet` với cả `StratifiedKFold(5)` và `StratifiedGroupKFold(5)`. Chỉ giữ nhóm cải thiện bộ 3 `PR-AUC_1`, `Macro ROC-AUC OvR`, và `Class-Balanced Log-Loss`.
  - **Acceptance criteria:**
    - Lưu `reports/v2/fe_ablation.csv` và `reports/v2/selected_features_v2.json`.
    - Báo cáo chênh lệch `StratifiedKFold` vs `StratifiedGroupKFold` để kiểm soát memoization dòng trùng.
    - 0 truy cập `test.parquet`.
  - **Verification:** Kiểm tra CSV không có `NaN`; assert `eval_split != "test*"` trong log.
  - **Dependencies:** Task 2.
  - **Files likely touched:** `src/data_mining/fe_ablation_v2.py`, `reports/v2/fe_ablation.csv`, `reports/v2/selected_features_v2.json`.
  - **Estimated scope:** Medium (3 files).

#### 🚩 Checkpoint 1: Foundation & FE v2 (Fail-Fast)
- [ ] Kaggle `NvidiaTeslaT4` trả về đúng 2 GPU T4 & checksum split khớp 100%.
- [ ] `features_v2.py` pass unit test, 22 test v1 không vỡ, `ruff check` sạch.
- [ ] Đã chốt tập đặc trưng v2 dựa trên ablation đa metric (không leakage).

---

### Phase 2: Track A — Huấn luyện Đa Họ Mô hình trên Kaggle `Tesla T4 × 2`

- [ ] **Task 4: Viết & chạy Kernel 01 (`brfss-v2-track-a-gbdt`)**
  - **Mô tả:** Triển khai `run_track_a_gbdt.py` với subprocess GPU isolation (`CUDA_VISIBLE_DEVICES=0/1`, `OMP_NUM_THREADS=2`), checkpoint sau từng model. Huấn luyện + Optuna (inner val early stopping, tách riêng probability learning khỏi thresholding!) cho: `CatBoost GPU` (Flat, Ordinal + monotonic projection + `eps=1e-6`, Hierarchical, + CPU Binary Ordinal CTR `max_ctr_complexity=3`), `XGBoost GPU` (Flat, Ordinal, Hierarchical — regularize mạnh sửa lỗi overfit v1), `LightGBM` (GBDT + `extra_trees=True`), và `Spline LogisticRegression`. Bagging 3 seeds trên 5 outer folds.
  - **Acceptance criteria:**
    - Xuất đầy đủ OOF `(202944, 3)` `float64` (không `NaN`, không exact `0.0`), `best_params.json`, native model files (`.cbm`, `.ubj`, `.txt`), và log `experiments_v2_gbdt.csv`.
    - Kiểm chứng `CatBoost` + `XGBoost` `ROC-AUC OvR` cải thiện hoặc giữ ≥ v1 `0.7882`.
  - **Verification:** `kaggle kernels status` = `complete`; script local kiểm tra shape, range `[1e-6, 1]`, row-sum ≈ `1.0` của mọi file `.npy`.
  - **Dependencies:** Checkpoint 1.
  - **Files likely touched:** `kaggle_kernels/kernel_01_track_a_gbdt/kernel-metadata.json`, `kaggle_kernels/kernel_01_track_a_gbdt/run_track_a_gbdt.py`.
  - **Estimated scope:** Small (2 files).

- [ ] **Task 5: Viết & chạy Kernel 02 (`brfss-v2-track-a-deep-tabular`)**
  - **Mô tả:** Triển khai pure-PyTorch `run_track_a_deep.py` (không `pip install` rủi ro): `ResNet-Tabular + PLR`, `TabM (BatchEnsemble MLP k=16..32)`, và `FT-Transformer` chạy song song GPU 0 (`FT-Transformer`) & GPU 1 (`ResNet+PLR`, `TabM`) với `fp16` matmul + **`fp32` loss/softmax** + `GradScaler`. Thử nghiệm `Standard CE`, `Logit-Adjusted CE` (trừ ngược `τ·log(π)` trước khi xuất hậu nghiệm!), và `Unconstrained Ordinal Dual-BCE` (`batch_size=1024..2048`).
  - **Acceptance criteria:**
    - Không có `NaN`/`Inf` gradient hay loss spike trong 5 folds.
    - Xuất OOF `(202944, 3)` (đã hiệu chỉnh prior nếu dùng Logit-Adjusted CE), config tốt nhất, và log `experiments_v2_deep.csv`.
  - **Verification:** Kiểm tra tải output đầy đủ, row-sum = `1.0 ± 1e-6`, `ROC-AUC` từng mô hình > `0.775`.
  - **Dependencies:** Checkpoint 1 *(chạy song song Task 4)*.
  - **Files likely touched:** `kaggle_kernels/kernel_02_track_a_deep/kernel-metadata.json`, `kaggle_kernels/kernel_02_track_a_deep/run_track_a_deep.py`.
  - **Estimated scope:** Small (2 files).

#### 🚩 Checkpoint 2: Đa họ Mô hình Track A Hoàn tất
- [ ] Mọi OOF `.npy` từ Kernel 01 & 02 đã tải về `reports/v2/oof/` và qua audit sanity (`shape`, `finite`, `sum=1`).
- [ ] Ghi nhận đầy đủ `Log-Loss`, `Balanced Log-Loss`, `ROC-AUC OvR`, `PR-AUC_1` từng họ model vào `reports/experiments_v2.csv`.

---

### Phase 3: Track A — Calibration, Stacking & Tối ưu Quyết định Bayes

- [ ] **Task 6: Cài đặt `src/data_mining/decision_v2.py` (Gauge-Fixed Affine + Bootstrap)**
  - **Mô tả:** Cài đặt các hàm thuần toán học, có unit test: `apply_decision_rule(proba, rule)` (hỗ trợ cả `multiplier` và `affine`), `fit_temperature_scaling`, `fit_dirichlet_calibration`, `optimize_affine_macro_f1` (khóa gauge `α_0=1, β_0=0`, damped fixed-point khởi tạo từ best multiplier + Powell/Nelder-Mead có regularization), `paired_bootstrap_delta_macro_f1`, và `saerens_em_prior_adjust` (cho Track B2).
  - **Acceptance criteria:**
    - Khôi phục chính xác nghiệm lý thuyết trên dữ liệu tổng hợp mất cân bằng 46:1.
    - Chống blowup khi `p_1` nhỏ (`clip eps=1e-6`) và giữ `α_0=1, β_0=0` để trung bình được qua các fold.
  - **Verification:** `uv run pytest tests/test_v2_decision.py -v` và `uv run ruff check src/data_mining/decision_v2.py`.
  - **Dependencies:** Task 2 *(có thể viết sớm song song Phase 2)*.
  - **Files likely touched:** `src/data_mining/decision_v2.py`, `tests/test_v2_decision.py`.
  - **Estimated scope:** Small (2 files).

- [ ] **Task 7: Chạy Kernel 03 (hoặc local) — Calibration, Stacking, Decision Rule & Selection**
  - **Mô tả:** Lồng nghiêm ngặt trong 5-Fold Outer CV trên toàn bộ OOF sạch từ Task 4 & 5: (1) Calibration (`Identity` / `Temperature` / `Vector` / `Dirichlet`), (2) `SLSQP` Blending (`Log-Loss` & `Balanced Log-Loss`), (3) Level-2 Meta-Stacker (Logistic/Ridge L2 mạnh + LGBM depth-2 trên OOF logits + context features sạch không chứa cluster ID), (4) so sánh `Multiplier (2-DOF)` vs `Gauge-Fixed Affine (4-DOF)` vs `3×3 Utility (5-DOF)`, (5) kiểm định bootstrap ghép cặp 1,000 vòng vs v1 và áp quy tắc NN Inclusion (`Δ ≥ +0.002`) + Simplicity Rule.
  - **Acceptance criteria:**
    - Không có leakage giữa Stage 3 và Stage 4 (mọi bước fit chỉ trên 4 outer train folds).
    - Xuất `reports/v2/stacking_results.json`, `reports/v2/decision_profiles.json` (3 profile: Balanced Macro-F1 / High-Recall Screening / Calibrated), và `reports/v2/selected_model_config_v2.json`.
  - **Verification:** Kiểm tra `tests/test_v2_leakage.py` pass; in bảng so sánh đầy đủ `v1 vs best single v2 vs GBDT blend vs full ensemble`.
  - **Dependencies:** Checkpoint 2, Task 6.
  - **Files likely touched:** `kaggle_kernels/kernel_03_track_a_stack/kernel-metadata.json`, `kaggle_kernels/kernel_03_track_a_stack/run_track_a_stack.py`, `reports/v2/selected_model_config_v2.json`.
  - **Estimated scope:** Medium (3 files).

#### 🚩 Checkpoint 3: Chốt Candidate Track A v2
- [ ] Xác nhận candidate thắng cuộc đáp ứng Quality Ratchet (`Nested-CV Macro-F1 > 0.4672` & `95% CI > 0` — hoặc ghi nhận trung thực nếu không vượt rõ và dừng promote!).
- [ ] Review nhanh kết quả với người dùng trước khi mở `test.parquet` lần 2 (chỉ nếu được phép) và trước khi cập nhật GlucoLens.

---

### Phase 4: Track B — CDC BRFSS 2015 Đầy đủ & Kiểm định Ngoài BRFSS 2021

- [ ] **Task 8: Xây dựng `src/data_mining/brfss_raw.py` (Allowlist + Sentinel Decoder + Tests)**
  - **Mô tả:** Viết bộ nạp & giải mã `2015.csv` theo strict allowlist (Tier 1, Tier 2, tách riêng `CHCKIDNY`), đọc `2015_formats.json`, chuyển `HTM4`, `WTKG3/100`, `_BMI5/100`, `PHYSHLTH/MENTHLTH/POORHLTH` (`88→0`), `SLEPTIM1`, binary (`1/2→1/0`), và **audit tự động skip-pattern missingness gap theo `DIABETE3`** (>15 pp → tự động flag/loại!).
  - **Acceptance criteria:**
    - 100% biến cấm (`PREDIAB1`, `PDIABTST`, `INSULIN`, `DIABAGE2`, `CHECKUP1`, `PNEUVAC3`, `BPMEDS`, `_STATE`, `_LLCPWT`, ...) bị chặn bằng unit test.
    - 100% test sentinel edge cases pass (`88→0`, `77/99→NaN`, `WEIGHT2` không được dùng).
  - **Verification:** `uv run pytest tests/test_v2_brfss_raw.py -v`.
  - **Dependencies:** Task 1.
  - **Files likely touched:** `src/data_mining/brfss_raw.py`, `tests/test_v2_brfss_raw.py`.
  - **Estimated scope:** Small (2 files).

- [ ] **Task 9: Chạy Kernel 04 (`brfss-v2-track-b-cdc-and-2021`)**
  - **Mô tả:**
    - **Track B1:** Tải `cdc/behavioral-risk-factor-surveillance-system` (`2015.csv`, `2015_formats.json`), chạy thí nghiệm đối chứng **2 × 3** trên cùng split 80/20: (`~430k full` và `~253k complete-case`) × (`21 core` / `21 + Tier 1` / `21 + Tier 1 + Tier 2` / `+CHCKIDNY`) dùng mô hình thắng cuộc Track A (CatBoost/XGBoost GPU hỗ trợ native `NaN`).
    - **Track B2:** Tải `julnazz/diabetes-health-indicators-dataset` (`diabetes_012_health_indicators_BRFSS2021.csv`), chạy schema & prevalence audit (`Income` `9–11→8`, `CholCheck ~96%`, float `BMI`), đánh giá frozen Track A v2 + v1 trên 3 nhóm metric: Threshold-free (`ROC-AUC`, `PR-AUC_1`, `Log-Loss`, `ECE`), Frozen 2015 rule, và Prior-shift EM adjusted (Saerens et al., 2002).
  - **Acceptance criteria:**
    - Lưu `reports/v2/track_b1_results.csv`, `reports/v2/track_b1_skip_audit.csv`, `reports/v2/track_b2_external_2021.json`.
    - Báo cáo rõ từng thành phần tăng điểm: cỡ mẫu vs Tier 1 vs Tier 2 vs `CHCKIDNY`.
  - **Verification:** Kiểm tra JSON/CSV đầy đủ, 0 leakage feature lọt vào `track_b1_results.csv`.
  - **Dependencies:** Task 7, Task 8 *(Track B1 có thể chạy độc lập ngay sau Task 8!)*.
  - **Files likely touched:** `kaggle_kernels/kernel_04_track_b_cdc_2021/kernel-metadata.json`, `kaggle_kernels/kernel_04_track_b_cdc_2021/run_track_b_cdc_2021.py`, `reports/v2/track_b1_results.csv`, `reports/v2/track_b2_external_2021.json`.
  - **Estimated scope:** Medium (4 files).

---

### Phase 5: Tích hợp Local, SHAP Chính xác & Cập nhật GlucoLens

- [ ] **Task 10: Refit portable local & đóng gói `models/final_model_bundle_v2.joblib`**
  - **Mô tả:** Viết `scripts/refit_v2_local.py` đọc `selected_model_config_v2.json`, fit lại toàn bộ pipeline Track A v2 **trong `.venv` Windows local** (zero cross-OS pickle!), thực hiện (nếu người dùng xác nhận) **1 lần duy nhất** `test_v2_recheck` trên `test.parquet` ghi rõ nhãn tái kiểm tra, sinh `reports/v2/error_analysis_v2.json` và `reports/v2/fairness_analysis_v2.csv`, đóng gói `models/final_model_bundle_v2.joblib` *(giữ nguyên hoàn toàn file v1!)*.
  - **Acceptance criteria:**
    - `joblib.load("models/final_model_bundle_v2.joblib")` chạy mượt mà trên `.venv` không cần `torch`.
    - Artifact v1 vẫn tồn tại nguyên vẹn.
  - **Verification:** `uv run python scripts/refit_v2_local.py --verify-only` & kiểm tra checksum file v1 không đổi.
  - **Dependencies:** Checkpoint 3.
  - **Files likely touched:** `scripts/refit_v2_local.py`, `models/final_model_bundle_v2.joblib`, `reports/v2/error_analysis_v2.json`, `reports/v2/fairness_analysis_v2.csv`.
  - **Estimated scope:** Medium (4 files).

- [ ] **Task 11: Nâng cấp `explain.py` & `app/ui/` cho SHAP CatBoost, `decision_rule` đa hình & schema v2**
  - **Mô tả:** Bổ sung trong `src/data_mining/explain.py`: (a) CatBoost native `get_feature_importance(Pool, type='ShapValues')` quy đổi xác suất có kiểm chứng additivity `< 1e-4`; (b) tổ hợp SHAP tuyến tính cho GBDT blend; (c) helper `apply_decision_rule(proba, rule)` hỗ trợ cả `multiplier` và `affine`. Cập nhật `app/ui/state.py`, `app/ui/charts.py`, `app/ui/views.py`, `app/ui/content.py` để render động số lượng feature, nhãn CV, `decision_rule`, nhãn tiếng Anh dễ hiểu cho đặc trưng v2, `fairness_analysis_v2.csv`, và ép kiểu an toàn cho KPI + `float BMI`. Hỗ trợ biến cấu hình `MODEL_VERSION=v1|v2` (mặc định an toàn giữ v1 cho tới khi nghiệm thu).
  - **Acceptance criteria:**
    - `explain_single_row()` tương thích 100% cả bundle v1 và bundle v2, warm latency `< 150 ms`/dòng, additivity error `< 1e-4`, KHÔNG bao giờ trả log-odds giả dạng `%`.
    - Giao diện GlucoLens hiển thị đúng biểu đồ quyết định dù là `multiplier` hay `affine`.
  - **Verification:** `uv run pytest tests/test_v2_explain_app.py tests/test_ui_app.py -v` và `uv run ruff check src app tests`.
  - **Dependencies:** Task 10.
  - **Files likely touched:** `src/data_mining/explain.py`, `app/ui/state.py`, `app/ui/charts.py`, `app/ui/views.py`, `app/ui/content.py`.
  - **Estimated scope:** Medium (5 files).

- [ ] **Task 12: Kiểm thử tích hợp toàn diện, AppTest & cập nhật `README.md`**
  - **Mô tả:** Viết `tests/test_v2_explain_app.py` kiểm tra round-trip v2, SHAP additivity `< 1e-4`, latency `< 150 ms`, `affine`/`multiplier` UI rendering, fairness file khớp version. Cập nhật bảng tổng hợp kết quả v1 vs v2 (Track A + Track B1 + Track B2) trong `README.md`.
  - **Acceptance criteria:**
    - `uv run ruff format --check src app tests` sạch.
    - `uv run ruff check src app tests` 0 lỗi.
    - `uv run pytest -v` pass 100% (mọi test v1 + toàn bộ test v2).
    - Headless Streamlit startup với `MODEL_VERSION=v2` trả HTTP `200 ok`.
  - **Verification:** Chạy đầy đủ lệnh kiểm thử ở mục 3.2.
  - **Dependencies:** Task 9, Task 11.
  - **Files likely touched:** `tests/test_v2_explain_app.py`, `tests/test_v2_leakage.py`, `README.md`.
  - **Estimated scope:** Small (3 files).

#### 🚩 Checkpoint 4: Hoàn tất V2
- [ ] Tất cả Quality Gates tại Mục 3.2 đạt 100%.
- [ ] Bảng so sánh trung thực v1 vs Track A v2 vs Track B1 vs Track B2 (external 2021) đã sẵn sàng.
- [ ] GlucoLens chạy mượt với cả v1 và v2 (`< 150 ms`/dòng, không lỗi log-odds SHAP).

### 8.1 Cơ hội chạy song song (Parallelization Opportunities)

- **Song song 1:** `Task 1` (Kaggle infra) ∥ `Task 2` (`features_v2.py`) ∥ `Task 6` (`decision_v2.py`) ∥ `Task 8` (`brfss_raw.py`).
- **Song song 2 (sau Checkpoint 1):** `Task 4` (`Kernel 01 GBDT`) ∥ `Task 5` (`Kernel 02 Deep Tabular`) ∥ `Task 9 - phần Track B1`.
- **Phải tuần tự:** `Task 2 → Task 3 → (Task 4, 5) → Task 7 → Task 10 → Task 11 → Task 12`.

---

## 9. Nhật ký Kiểm định Phản biện (`doubt-driven-development` Log)

Trước khi chốt `PLAN_v2.md`, một **fresh-context adversarial review** độc lập đã rà soát bản đề xuất ban đầu đối chiếu trực tiếp với mã nguồn repo, `.venv`, và đặc tả CDC BRFSS. Tất cả các phát hiện nghiêm trọng (**Valid + actionable**) đã được hóa giải ngay trong kế hoạch này:

| # | Lỗ hổng được phát hiện | Cách hóa giải trong `PLAN_v2.md` |
|---|---|---|
| 1 | `shap.TreeExplainer(cb, data=bg, model_output="probability")` crash ngay trong `.venv` (`catboost==1.2.10` + `shap==0.54.1`) | Dùng native `CatBoost.get_feature_importance(Pool, type='ShapValues')` + quy đổi xác suất có test additivity `< 1e-4` (Mục 6.2, Task 11) |
| 2 | `explain.py:328` trả log-odds cho Flat GBDT, khiến UI hiển thị sai baseline `%` âm | Chuẩn hóa 100% probability-space SHAP trước khi render UI + unit test (Mục 6.2, Task 11) |
| 3 | Unpickle `.joblib` xuyên OS/phiên bản + thiếu `torch` local gây crash GlucoLens | Kaggle chỉ xuất JSON/npy/native model; refit portable local trong `.venv` Windows (Mục 6.1, Task 10) |
| 4 | Affine/utility rule phá vỡ `explain_single_row()` và `views.py` vốn hardcode `P × Multiplier` | Chuẩn hóa `bundle["decision_rule"]` đa hình (`multiplier` / `affine`) + gauge-fixing `α_0=1, β_0=0` (Mục 4.5, 6.3, Task 6 & 11) |
| 5 | Sửa đè `features.py` & bundle v1 làm vỡ 22 test hiện có và mất mốc so sánh v1 | Tách `features_v2.py`, `final_model_bundle_v2.joblib`, `reports/v2/`, `fairness_analysis_v2.csv` (Mục 3.1, 4.2, 6.3) |
| 6 | Un-nested early stopping + OOF leakage + 10-fold lệch cỡ train so với v1 | Thống nhất **5-Fold Outer CV** + inner val slice + 3-seed bagging + nested Stage 3/4 + paired bootstrap CI (Mục 3.3, 4.1, 4.4) |
| 7 | `HighBP - HighChol` và `PhysHlth - MentHlth` sập giá trị; `CholCheck * HighBP` cộng tuyến >96%; K-Means/GMM theo fold bị hoán vị ID | Đổi sang `BP_Chol_State` (4 trạng thái), `PhysShareOfUnhealthy`, bỏ `CholCheck * HighBP`, bỏ K-Means/GMM trong fold (Mục 4.2) |
| 8 | CatBoost GPU ép `max_ctr_complexity=1` với `MultiClass`, binary `cat_features` vô ích, `subsample` lỗi với Bayesian bootstrap | Dùng bản sao `_cat` không ép binary, `border_count=254`, `bootstrap_type="Bernoulli"`, thêm CPU Binary Ordinal CTR (Mục 4.3) |
| 9 | Logit-Adjusted CE lệch thang xác suất khi blend SLSQP; AMP `fp16` NaN trên T4 | Trừ ngược `τ·log(π)` trước early stopping & blend; ép `fp32` softmax/loss + `GradScaler` (Mục 4.3) |
| 10 | Track B1 denylist dễ lọt `CHCKIDNY`/`CHECKUP1`/`PNEUVAC3`/`BPMEDS`/skip-pattern NaN & sai sentinel `+9000`/`88=0` | Strict codebook allowlist + tách Tier 2/`CHCKIDNY` + dùng `HTM4`/`WTKG3` + sentinel tests + kiểm soát 2×3 cỡ mẫu/đặc trưng (Mục 5.1, Task 8–9) |
| 11 | `vanthieu/.../2023.csv` chỉ có 18 cột & nhãn nhị phân; `Income` 2021 mã `1–11` & dịch chuyển prior Lớp 1 | Chọn `julnazz/.../BRFSS2021.csv` làm Track B2 chính; clip `Income` `9–11→8`; báo cáo threshold-free + Saerens EM prior adjustment (Mục 5.2, Task 9) |
| 12 | `split_and_save` không nhận `random_state`; `.npy` SHA-256 dễ lỗi header xuyên OS | Upload trực tiếp `train_indices.npy` làm private dataset & hash `idx.astype(np.int64).tobytes()` (Mục 3.2, Task 1) |

*(Ghi chú quy trình: theo `doubt-driven-development`, lượt kiểm định trên là single-model fresh-context review; cross-model review qua CLI ngoài sẽ được hỏi ý kiến người dùng trước khi kết thúc lượt.)*

---

## 10. Bảng Rủi ro & Phương án Dự phòng

| Rủi ro | Mức độ | Dấu hiệu nhận biết | Phương án dự phòng |
|---|---|---|---|
| Phiên Kaggle gần chạm trần 12h hoặc nghẽn 4 CPU cores | Cao | Kernel chạy >6h chưa xong LightGBM | Checkpoint mỗi fold/model vào `/kaggle/working`; hạ budget trials LightGBM xuống `30`, tách riêng Kernel `LGBM` nếu cần |
| `Macro-F1` Track A không vượt nổi `0.475` dù tối ưu mạnh | Trung bình | `ROC-AUC` tăng (`0.793+`) nhưng `F1_1` vẫn `~0.06–0.07` | Báo cáo trung thực trần Bayes do xung đột nhãn `6.42%` & thiếu `HbA1c`; nhấn mạnh cải thiện `ROC-AUC`, `PR-AUC_1`, `Log-Loss` và kết quả Track B1 |
| `CatBoost` / `XGBoost` phiên bản Kaggle khác local gây lệch nhẹ khi refit | Trung bình | `Δ Log-Loss` refit local vs Kaggle `> 0.002` | Pin cùng hyperparameter & `border_count=254`, chạy kiểm tra 1-fold parity trong `scripts/refit_v2_local.py` trước khi đóng gói |
| Ensemble phức tạp (có NN) làm SHAP chậm `> 150 ms` | Trung bình | Benchmark `explain_single_row()` vượt ngưỡng | Áp dụng quy tắc `Δ ≥ +0.002` — nếu NN không vượt rõ thì serve pure-GBDT blend; nếu vượt thì distill 1 model cây giải thích kèm thông báo rõ trong UI |
| `test.parquet` bị ô nhiễm do đã xem 1 lần ở v1 | Cao | Cám dỗ chọn model bằng số `test_v2_recheck` | Cấm tuyệt đối chọn model/ngưỡng từ `test.parquet`; dùng **Track B2 (BRFSS 2021)** làm trọng tài độc lập |
| `cdc/behavioral-risk-factor-surveillance-system` `2015.csv` có cột khác tên `2015_formats.json` | Thấp | Schema assert trong Task 8/9 báo thiếu cột | Đọc header 1 dòng đầu + đối chiếu `2015_formats.json`, sửa mapping trước khi train B1 |

---

## 11. Câu hỏi Mở Cần Xác nhận Trước Khi Triển khai (Approval Gate)

1. **Tái kiểm tra `test.parquet`:** Sau khi chốt winner Track A v2 bằng Nested 5-Fold CV, bạn muốn giữ `test.parquet` khóa kín (chỉ dùng **BRFSS 2021** làm kiểm định ngoài độc lập), hay cho phép chạy đúng **1 lần `test_v2_recheck`** để so trực tiếp với `0.4683` của v1 *(có ghi chú minh bạch)*?
2. **Mức mặc định trên GlucoLens:** Sau khi hoàn tất v2, có tự động chuyển mặc định của `app/streamlit_app.py` sang bundle v2 *(chỉ khi đạt Quality Ratchet Mục 3.3)*, hay giữ `MODEL_VERSION=v1` mặc định và để người dùng chuyển qua biến môi trường?
3. **Phê duyệt bắt đầu triển khai:** Xác nhận bạn đồng ý với `docs/PLAN_v2.md` để tôi bắt đầu **Phase 1 (Task 1–3)** ở lượt tiếp theo.
