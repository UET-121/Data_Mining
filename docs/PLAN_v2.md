# KẾ HOẠCH V2 (REV 2) – NÂNG CẤP HIỆU NĂNG DỰ ĐOÁN TIỂU ĐƯỜNG 3 LỚP (BRFSS) TRÊN KAGGLE TESLA T4 × 2

> **Tài liệu:** Spec Delta & Kế hoạch Triển khai Chi tiết (`PLAN_v2`, **Revision 2 — Hậu kiểm định phản biện Cross-Model**) — *Trạng thái: **Proposed (Chưa triển khai)***
> **Kế thừa từ:** [PLAN.md](PLAN.md) (baseline v1 đã hoàn tất Tuần 1–5 và ứng dụng GlucoLens)
> **Mục tiêu ưu tiên:** Tối đa hóa **Macro-F1** dưới quy trình Nested Cross-Fitting hoàn toàn chống rò rỉ dữ liệu
> **Phạm vi dữ liệu:** Triển khai cả **Track A** (21 biến BRFSS 2015 chuẩn) và **Track B** (B1: CDC BRFSS 2015 gốc `2015.csv` + B2: Kiểm định ngoài theo thời gian BRFSS 2021)
> **Hạ tầng huấn luyện:** Kaggle **GPU Tesla T4 × 2** (`machine_shape: "NvidiaTeslaT4"`, CLI `2.2.4`, API key cục bộ tại `C:\Users\Dat\.kaggle\kaggle.json`)
> **Phương pháp luận lập kế hoạch:** Áp dụng 4 skill `spec-driven-development`, `planning-and-task-breakdown`, `constraint-driven-development`, và `doubt-driven-development` (đã qua **2 vòng phản biện**: Vòng 1 single-model + Vòng 2 cross-model 47 phát hiện — xem Mục 9).

---

## 1. Tổng quan, Mục tiêu & Ranh giới Sử dụng V2 (Spec Delta từ `PLAN.md`)

### 1.1 Baseline v1 đã kiểm chứng (Mốc đối chiếu bắt buộc)

| Chỉ số | Nested 5-Fold CV (`train.parquet`, `n = 202,944`) | Held-Out Test (`test.parquet`, `n = 50,736`) |
|---|---:|---:|
| Mô hình | `OrdinalDiabetesClassifier` (Frank & Hall `LGBMClassifier`, 1-seed) | Đóng băng từ CV, nhân `[1.0, 14.4636, 2.5257]` |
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
   - Gắn chặt `sample_weight (w1, w2)` vào `argmax Macro-F1` với chỉ `12–25` trials (không early stopping, không khai báo `cat_features`).
   - `XGBoost` chọn cấu hình có dấu hiệu overfit (`max_depth=9, min_child_weight=2, reg_lambda=0.0025, n_estimators=150`); `CatBoost` thiếu độ sâu và số cây (`depth=6, iterations=250, l2_leaf_reg=5.24`).
3. **Luật quyết định v1 bị giới hạn ở dạng nhân thuần (`argmax_c (w_c · p_c)`):**
   - Trong bài toán tối ưu chỉ số phân thức cấp tập mẫu (batch-level non-decomposable utility) như Macro-F1, các nghiên cứu F-measure (Parambath et al., 2014; Narasimhan et al., 2015) gợi ý một lớp quy tắc ứng viên dạng affine $\hat{y}(x) = \arg\max_c (\alpha_c p_c(x) - \beta_c)$ trong đó hệ số $(\alpha_c, \beta_c)$ phụ thuộc nội sinh vào phân bố dự đoán trên toàn quần thể. Đây là **thuật toán xấp xỉ plug-in cấp batch ứng viên** (không đảm bảo tự động hội tụ về cực đại toàn cục trên mọi mẫu hữu hạn), nên cần kiểm chứng trực tiếp bằng Nested CV so với baseline Multiplier (2-DOF) (chi tiết tại Mục 4.5).
4. **Feature engineering v1 còn mỏng ở vùng ranh giới Lớp 1 vs Lớp 2:**
   - Trên `train.parquet`, Lớp 1 gần như trùng Lớp 2 ở `MentHlth` (`4.512` vs `4.461`), `Age` (`9.086` vs `9.379`), `CholCheck` (`0.985` vs `0.993`), `Income` (`5.359` vs `5.208`), nhưng thấp hơn rõ ở `HighBP` (`0.627` vs `0.754`), `DiffWalk` (`0.276` vs `0.372`), `GenHlth` (`2.979` vs `3.292`), `BMI` (`30.684` vs `31.988`).
   - **Minh họa độ nhạy số học *(giả định cố định hai lớp còn lại — KHÔNG phải dự báo hiệu năng)*:** Nếu giả định lý tưởng `F1_0 ≈ 0.892` và `F1_2 ≈ 0.470` không đổi, nâng `F1_1` từ `0.05 → 0.10` sẽ cho `Macro-F1 = 0.4873`. Trong thực tế, 3 chỉ số `F1_0 / F1_1 / F1_2` **liên kết chặt chẽ với nhau**: đẩy ngưỡng dự đoán thêm Lớp 1 sẽ lấy mẫu từ Lớp 0 và Lớp 2, có thể làm giảm `F1_0` hoặc `F1_2` nếu khả năng tách xác suất (`PR-AUC_1`) không thực sự tăng.

### 1.3 Kỳ vọng thực tế & trần dữ liệu (Chống kỳ vọng ảo)

- Dataset gốc `alexteboul/diabetes-health-indicators-dataset` (`253,680 × 22`, `22,738,151` bytes, `sha256[:16] = a971809d0786d2d7`) có `23,899` dòng trùng hoàn toàn (`9.42%`: `23,648` Lớp 0, `2` Lớp 1, `249` Lớp 2), `25,772` dòng trùng đặc trưng, và `1,834` nhóm trùng đặc trưng nhưng nhãn trái ngược (`6,120` dòng).
- Riêng trong `train.parquet` (`202,944` dòng, `184,443` hồ sơ duy nhất): có `1,305` nhóm xung đột nhãn (`4,037` dòng), trong đó `238 / 3,705 = 6.42%` ca Tiền tiểu đường trùng y hệt 21 đặc trưng với lớp khác. Dữ liệu hoàn toàn thiếu xét nghiệm sinh hóa (`HbA1c`, glucose đói, OGTT, tiền sử gia đình).
- **Mục tiêu định lượng thận trọng (không leakage):**
  - **Track A** (21 biến gốc BRFSS 2015, mẫu không trọng số khảo sát): mục tiêu thực tế `Nested 5-Fold CV Macro-F1 = 0.475 – 0.495` *(khả năng vượt `0.490` phụ thuộc trực tiếp vào mức tăng thực sự của `PR-AUC_1`)*, mục tiêu xếp hạng `ROC-AUC OvR ≥ 0.790`, `PR-AUC_1 ≥ 0.039`. Nếu sau tối ưu triệt để Macro-F1 dừng ở trần ~`0.472–0.478`, báo cáo trung thực trần Bayes của 21 biến.
  - **Track B1** (CDC BRFSS 2015 gốc `2015.csv`, ~430k dòng hợp lệ): định lượng khách quan đóng góp tách bạch của (a) nhóm đặc trưng mở rộng (phân tầng rủi ro nhân quả ngược), (b) cỡ mẫu thuần túy qua lặp lấy mẫu con phân tầng trên cùng quần thể, (c) độ lệch chọn mẫu complete-case, và (d) độ nhạy đánh giá có trọng số khảo sát `_LLCPWT`.
  - **Track B2** (BRFSS 2021, `julnazz/.../BRFSS2021.csv`): kiểm định chuyển giao theo thời gian (temporal external evaluation) hoàn toàn sạch ngoài tập 2015, lấy kết quả **không điều chỉnh (unadjusted)** làm chính và coi Saerens EM là phân tích độ nhạy phụ.

### 1.4 Giả định công khai (Explicit Assumptions)

1. `C:\Users\Dat\.kaggle\kaggle.json` hợp lệ và tài khoản còn GPU quota (`Tesla T4 × 2`, `30 giờ/tuần`, `12 giờ/phiên`, `4 CPU cores`, `~29 GB RAM`, `20 GB /kaggle/working`). **Không bao giờ đọc, in hoặc commit nội dung file này.**
2. Môi trường local giữ nguyên Python `3.12.10` (`scikit-learn==1.9.1`, `numpy==2.5.5`, `pandas==3.1.2`, `lightgbm==4.7.0`, `xgboost==3.4.1`, `catboost==1.2.10`, `shap==0.54.1`, `joblib==1.6.0`), **không cài `torch` local**.
3. `models/final_model_bundle.joblib`, `reports/final_test_results.json`, `reports/experiments.csv` (v1), và `src/data_mining/features.py` (v1) được đóng băng hoàn toàn để bảo toàn baseline v1 và toàn bộ 22 test hiện có.
4. `test.parquet` đã từng được mở 1 lần ở v1 (`final_ordinal_lgbm_test_once`). Mọi quyết định của v2 **chỉ** dựa trên Nested 5-Fold CV trên `train.parquet`. Việc chạy lại `test.parquet` lần 2 (nếu được người dùng phê duyệt tại Mục 11.2) phải gắn nhãn `test_v2_recheck`; **Track B2 (BRFSS 2021)** làm trọng tài kiểm định theo thời gian độc lập.

### 1.5 Phạm vi loại trừ (Out of Scope / Deferred)

- **Tuần 6** (loại trừ hoàn toàn theo yêu cầu gốc): báo cáo PDF hoàn chỉnh, bộ slide 15–20 trang, kịch bản thuyết trình/Q&A.
- **Tích hợp trực tiếp mô hình Track B1 (>21 biến) vào form 21 câu hỏi của GlucoLens:** Giữ tách biệt trong báo cáo nghiên cứu Track B1; chỉ xem xét chế độ "Extended Mode" ở V3 nếu Track B1 mang lại bước nhảy rõ rệt.
- **Cài đặt `torch` / CUDA / `onnxruntime` vào `.venv` Windows local** mà chưa qua cổng hỏi người dùng ("Ask first" tại Mục 3.4).
- **Chỉnh sửa hoặc ghi đè bất kỳ artifact v1 nào.**

### 1.6 Ranh giới Mục đích Sử dụng & Bối cảnh Lâm sàng (Intended Use — GlucoLens)

- **Bản chất nhãn dự đoán:** Nhãn `Diabetes_012` được xây dựng từ **câu trả lời tự khai khảo sát qua điện thoại** (`DIABETE3` trong CDC BRFSS: *"(Ever told) you have diabetes?"*), **KHÔNG** phải chẩn đoán xác nhận bằng xét nghiệm lâm sàng (`HbA1c`, glucose huyết tương đói, OGTT).
- **Mục đích sử dụng cho phép:** Trình diễn nghiên cứu khoa học dữ liệu và giáo dục sức khỏe cộng đồng nhằm minh họa mối liên hệ thống kê giữa các yếu tố nguy cơ khảo sát với trạng thái tự khai tiểu đường 3 lớp.
- **Mục đích ngoài phạm vi (cấm suy diễn):**
  - Không dùng để chẩn đoán cá nhân, không dùng để theo dõi/điều trị người đã được chẩn đoán tiểu đường, và không thay thế bác sĩ hay xét nghiệm máu.
  - **Xác suất đầu ra (`predict_proba`)** chỉ là **ước lượng hậu nghiệm của mô hình trên tập mẫu người tham gia khảo sát BRFSS 2015**, KHÔNG phải xác suất nguy cơ lâm sàng cá nhân đã hiệu chuẩn trên quần thể bệnh viện. Giao diện GlucoLens bắt buộc hiển thị rõ sự phân biệt giữa *ước lượng xác suất mô hình khảo sát*, *nhãn phân loại theo luật tối ưu Macro-F1*, và *chẩn đoán y khoa*.

---

## 2. Bản đồ Năng lực & Đồ thị Phụ thuộc (Capability Map)

| Module ID | Trách nhiệm chính | Đầu ra chính | Phụ thuộc |
|---|---|---|---|
| `v2-kaggle-infra` | Chuẩn hóa Kaggle CLI (`NvidiaTeslaT4`), đóng gói **Track A Dataset & Split Manifest** (6 bất biến checksum), khung checkpoint nguyên tử + guard 10h + Optuna SQLite resume + giới hạn thread theo thư viện, và **Kernel 00 Smoke + Pilot Benchmark** chạy thật cả 5 stack (`CatBoost GPU`, `XGBoost GPU`, `LGBM`, `PyTorch AMP+GradScaler`, `Optuna`) | `kaggle_kernels/common/`, `dataset_manifest_track_a.json`, `env_manifest.json` (có pilot timings thực đo) | — |
| `v2-fe-pipeline` | `PreprocessorV2` đơn nguồn sự thật (`src/data_mining/features_v2.py`, `schema_version="2.0.0"`) gồm `CrossFittedTargetEncoderV2` có đặc tả 5 ngữ cảnh, `MODEL_SCHEMAS_V2`, và kiểm toán chống leakage AST + runtime canary + `StratifiedGroupKFold(5)` | `src/data_mining/features_v2.py`, `tests/test_v2_features.py`, `tests/test_v2_leakage.py` | `v2-kaggle-infra` |
| `v2-track-a-models` | **True Nested Cross-Fitting (`5 outer × 4 inner`)** trên 3 kernel tách biệt tải GPU/CPU: **Kernel 01A** (`CatBoost GPU` + `XGBoost GPU`), **Kernel 01B** (`LightGBM` + `CatBoost CPU CTR` + `Spline LR`, CPU-only tiết kiệm GPU quota!), **Kernel 02** (`ResNet+PLR`, `TabM`, `FT-Transformer` pure PyTorch); tách rõ `Tier 1 (1-seed)` vs `Tier 2 (3-seed)` | `reports/v2/oof_inner/`, `reports/v2/oof_outer/`, `reports/v2/kaggle_native_refs/`, `reports/v2/experiments_v2.csv` | `v2-fe-pipeline` |
| `v2-calibration-decision` | `decision_v2.py` (`sanitize_proba`, Calibration, Candidate Plug-in Affine Optimizer có guard hội tụ/dao động, Cluster-Aware Paired Bootstrap, Saerens EM) + **Kernel 03** lồng hoàn toàn trong 5 outer folds trên inner-OOF sạch `P_in^{(k)}` (KHÔNG dùng outer-OOF!) | `src/data_mining/decision_v2.py`, `reports/v2/stacking_results.json`, `reports/v2/winning_recipe_v2.json` | `v2-track-a-models` |
| `v2-track-b-data` | **Track B1** (`brfss_raw.py` + manifest split độc lập trên `2015.csv`, phân tầng Tier 1A/1B/2A/2B, kiểm toán codebook & nhân trắc, thí nghiệm 3 nhánh tách biệt đặc trưng / lặp lấy mẫu cỡ mẫu / selection bias + độ nhạy trọng số `_LLCPWT`) & **Track B2** (`BRFSS2021.csv` kiểm toán 4 lớp domain/polarity/provenance, đánh giá unadjusted là chính + PSI + độ nhạy Saerens EM) | `src/data_mining/brfss_raw.py`, `reports/v2/track_b1_*.{csv,json}`, `reports/v2/track_b2_*.json` | `v2-kaggle-infra`, `v2-fe-pipeline` *(B2 cần thêm `v2-calibration-decision`)* |
| `v2-app-integration` | Refit local authoritative (`scripts/refit_v2_local.py`) từ `winning_recipe_v2.json` + kiểm tra parity vs Kaggle native refs; `bundle_manifest` + fail-fast loader; **SHAP trung thực phân tầng** (exact probability TreeSHAP hoặc end-to-end probability SHAP 21 biến gốc, hoặc fallback Log-Odds gắn nhãn rõ — cấm quy đổi giả!); `ModelContext` bất biến cho `MODEL_VERSION`; test tương thích & fault-injection | `models/final_model_bundle_v2.joblib`, `.manifest.json`, `reports/v2/latency_benchmark.json`, `reports/v2/fairness_analysis_v2.csv`, cập nhật `explain.py` & `app/ui/`, `tests/test_v2_*.py` | `v2-calibration-decision`, `v2-track-b-data` |

```mermaid
flowchart LR
    INFRA["v2-kaggle-infra (Kernel 00 Smoke + Pilot)"] --> FE["v2-fe-pipeline (PreprocessorV2)"]
    INFRA --> B1["v2-track-b-data (Kernel 04A: B1 CDC 2015)"]
    FE --> GBDT_GPU["Kernel 01A: GBDT GPU"]
    FE --> GBDT_CPU["Kernel 01B: GBDT CPU + Linear"]
    FE --> DEEP["Kernel 02: Deep Tabular GPU"]
    GBDT_GPU --> STACK["Kernel 03: True Nested Stack & Decision"]
    GBDT_CPU --> STACK
    DEEP --> STACK
    STACK --> B2["Kernel 04B: B2 External 2021"]
    STACK --> APP["v2-app-integration (Local Refit + SHAP + GlucoLens)"]
    B1 --> APP
    B2 --> APP
```

**Thứ tự build:** `v2-kaggle-infra` → (`v2-fe-pipeline` ∥ `brfss_raw.py` ∥ `decision_v2.py`) → (`Kernel 01A` ∥ `Kernel 01B` ∥ `Kernel 02` ∥ `Kernel 04A B1`) → `Kernel 03 Stacking & Decision` → (`Kernel 04B B2` ∥ `Local Refit + SHAP + GlucoLens`).

---

## 3. Hợp đồng Chất lượng & Ràng buộc (`constraint-driven-development`)

### 3.1 Floor bắt buộc (không thương lượng)

- **Bảo mật & Secrets:** Tuyệt đối không đọc, in, log hoặc commit `C:\Users\Dat\.kaggle\kaggle.json`. Không để token/API key trong code, notebook output hay `kernel-metadata.json`.
- **Chống thoái lui mã nguồn:** Không thêm `# noqa` / `# type: ignore` mới để né kiểm tra; không xóa, `.skip` hoặc nới lỏng assertion của 22 test v1 hiện có; không để stub rỗng / placeholder.
- **Bảo toàn baseline v1:** Tuyệt đối không ghi đè `models/final_model_bundle.joblib`, `reports/final_test_results.json`, `reports/experiments.csv` (v1), `src/data_mining/features.py` (v1), `docs/PLAN.md`. Mọi artifact v2 nằm dưới `reports/v2/`, `models/*_v2.*`, và sổ đăng ký duy nhất **`reports/v2/experiments_v2.csv`**.
- **Kỷ luật ML & Chống Leakage:** Không resample trước split; không dùng `test.parquet` trong bất kỳ bước chọn feature, HPO, early stopping, calibration, stacking, hay thresholding nào; **mọi bước học cấp 2 (Calibration, Blending, Stacking, Decision Rule) chỉ được fit trên inner-OOF $P_{\text{in}}^{(k)}$ tạo ra hoàn toàn bên trong $D_{-k}$** — tuyệt đối không dùng outer-OOF nối từ 5 fold!

### 3.2 Các cổng chất lượng cơ học & Ma trận Kiểm thử Lỗi theo Thành phần

| Hạng mục | Ngưỡng / Quy tắc bắt buộc | Lệnh / Cơ chế kiểm tra | Thời điểm chạy |
|---|---|---|---|
| Formatting & Lint | 0 khác biệt format; 0 lỗi lint | `uv run ruff format --check src app tests kaggle_kernels scripts` & `uv run ruff check ...` | Sau mỗi task |
| Test v1 + v2 | 100% pass (22 test v1 + toàn bộ ma trận test v2 bên dưới) | `uv run pytest -v` | Mọi checkpoint |
| **Track A Dataset & Split Manifest** | Khớp cả **6 bất biến**: raw CSV SHA-256 (`a971809d0786d2d7`, `22,738,151` B), số dòng (`253,680`), schema hash (`22` cột), phân bố nhãn gốc (`213703/4631/35346`), `train_indices` (`2162c3c35f4f58b5`) & `test_indices` (`356732ff1bfaf0ce`), checksum 5 dòng đầu/cuối & `duplicates_retained=true` | Assert đầu mỗi Kaggle kernel & `tests/test_v2_data.py` | Trước khi train |
| **Track B1 Split Manifest (độc lập)** | Lưu `reports/v2/track_b1_split_manifest.json` riêng biệt (`2015.csv` SHA-256, `raw_row_id` trước khi lọc `DIABETE3`, hash phân chia 5 outer folds); **không** gán `train_indices.npy` của Track A cho CDC `2015.csv` | Assert trong `brfss_raw.py` & Kernel 04A | Checkpoint 4 |
| **Anti-Leakage Audit (AST + Runtime Canary)** | (1) AST kiểm tra 0 import/tham chiếu `test.parquet`/`load_test_data`; (2) Runtime assert `D_{-k} ∩ D_k = ∅`, `D_{-k,-j} ∩ D_{-k,j} = ∅`, khớp `fit_index_sha256`; (3) **Label-Permutation Canary Test:** xáo trộn nhãn `y` trên `D_k` phải giữ nguyên bit-for-bit đầu ra feature transform, dự đoán base model và tham số decision rule của fold `k` | `uv run pytest tests/test_v2_leakage.py -v` | Checkpoint 1, 3 |
| **Canonical Experiment Registry** | Mọi log thô từ từng kernel hợp nhất vào duy nhất `reports/v2/experiments_v2.csv` theo schema cố định, khóa chính `experiment_id` duy nhất, 0 giá trị `NaN` ở metric chính | `scripts/merge_experiments_v2.py --validate` | Checkpoint 2, 3, 4 |
| **SHAP 6 Invariants & Latency Protocol** | Xem Mục 6.2: additivity `< 1e-4` trên **cả 3 lớp** so với `predict_proba()`, baseline khớp `E[f(X_bg)]`, zero-sum theo lớp, kiểm tra đơn điệu, đồng thuận độc lập `r > 0.98` với Monte Carlo reference; benchmark end-to-end `p50`/`p95` lưu `reports/v2/latency_benchmark.json` | `uv run pytest tests/test_v2_explain_app.py -v` | Checkpoint 5 |
| **Track B2 Schema Audit (4 lớp)** | (1) Exact value domains toàn bộ 22 cột; (2) Frequency tables + **Polarity/Monotonicity check** (phát hiện lỗi đảo mã nhị phân); (3) Provenance manifest; (4) Prevalence bounds làm diagnostic phụ | Assert trong Kernel 04B | Checkpoint 4 |

**Ma trận Kiểm thử Chế độ Lỗi bắt buộc cho mã v2 (Component Failure-Mode Test Matrix):**

| Thành phần | Chế độ lỗi phải có unit/integration test chặn | File test |
|---|---|---|
| `features_v2.py` | Self-target leakage (canary test), unseen/missing TE composite key (`NaN`/out-of-range), float BMI integerization, train-vs-serving fixture parity (`atol=1e-12`), frozen `_cat` vocabulary fallback, bảo toàn đủ 26 cột v1 | `tests/test_v2_features.py`, `tests/test_v2_leakage.py` |
| `decision_v2.py` | Phục hồi đúng nghiệm trên dữ liệu 46:1, **fallback khi fixed-point dao động/không hội tụ**, ổn định số khi `p_1 → 0`, gauge lock (`α_0=1, β_0=0`), `sanitize_proba` clip→renorm post-invariants, từ chối thứ tự lớp sai (`[0,2,1]`) | `tests/test_v2_decision.py` |
| `brfss_raw.py` | Chặn 100% biến cấm, toàn bộ edge case sentinel (`88→0`, `77/99→NaN`, `BPHIGH4=3/4→0`, đủ 6 mã `DIABETE3`), phát hiện chiều cao/cân nặng/BMI phi sinh lý & lệch `bmi_derived vs _BMI5`, phân loại 6 kiểu missingness | `tests/test_v2_brfss_raw.py` |
| `bundle_loader` & `ModelContext` | Từ chối bundle sai SHA-256 manifest, fail-fast khi lệch `schema_version` / feature hash / số lớp, adapter tương thích ngược bundle v1 thật, xử lý an toàn khi thiếu file `fairness_analysis_v2.csv`, 1 `ModelContext` bất biến nhất quán trên mọi trang UI (không trộn v1 fairness với v2 prediction) | `tests/test_v2_compat.py` |
| `explain.py` & `app/ui/` | Đủ 6 bất biến SHAP trên cả 3 lớp, đối chiếu Monte Carlo reference, không bao giờ nhân `100` trên giá trị Log-Odds, render cả `multiplier` & `affine`, AppTest headless pass với cả `MODEL_VERSION=v1` và `v2` | `tests/test_v2_explain_app.py`, `tests/test_ui_app.py` |

### 3.3 Hệ thống Xếp hạng Chọn Mô hình & Chống Winner's Curse (Lexicographic Hierarchy)

Để loại bỏ mâu thuẫn khi các metric trái chiều và giảm rủi ro chọn trúng nhiễu do thử nhiều họ mô hình:

1. **Tầng 1 — Cổng Đủ Điều Kiện (Eligibility & Non-Regression Floor so với v1 winner `Ordinal LGBM`):**
   - Pipeline 100% Nested Cross-Fitting không rò rỉ (pass `test_v2_leakage.py`), xác suất đã sanitize & đo `ECE`.
   - Không thoái lui xếp hạng xác suất so với v1 winner (`Ordinal LGBM`): **`ROC-AUC OvR ≥ 0.7800`** và **`PR-AUC_1 ≥ 0.0340`**. *(Các mốc CatBoost v1 `0.7882 / 0.0364` được đặt làm **mục tiêu phấn đấu**, KHÔNG làm quyền phủ quyết mâu thuẫn đối với ứng viên có Nested-CV Macro-F1 cao hơn rõ rệt.)*
2. **Tầng 2 — Tiêu chí Chính:** Cao nhất về **Outer Nested 5-Fold CV Macro-F1** (tính trên 5 outer folds `D_1..D_5` hoàn toàn bất khả xâm phạm trong suốt quá trình chọn feature, HPO, calibration, stacking và thresholding).
3. **Tầng 3 — Cổng Tiết kiệm Độ phức tạp & Bằng chứng Chống Nhiễu (Parsimony & Fold Consistency Gate):**
   - **Promote v2 thay v1:** Yêu cầu `Δ Macro-F1 (v2 − v1) > 0` trên **`≥ 4/5` outer folds** VÀ `95% CI` của **Cluster-Aware Paired Bootstrap** (Mục 4.5) > `0`.
   - **Thay bậc đơn giản bằng bậc phức tạp hơn** *(chỉ chấp nhận khi thắng trên `≥ 4/5` outer folds VÀ vượt biên độ phức tạp đăng ký trước)*:
     - `Tier 2 (3-seed)` thay `Tier 1 (1-seed)`: yêu cầu `Δ Macro-F1 ≥ +0.0015`.
     - `Affine (4-DOF)` thay `Multiplier (2-DOF)`: yêu cầu `Δ Macro-F1 ≥ +0.0020`.
     - `Pure-GBDT Blend / Stack` thay `Single Model`: yêu cầu `Δ Macro-F1 ≥ +0.0020`.
     - `GBDT + Deep Tabular (NN)` thay `Pure-GBDT Blend`: yêu cầu `Δ Macro-F1 ≥ +0.0030` *(do chi phí phục vụ và giải thích phi-cây)*.
4. **Tầng 4 — Quy tắc Phân xử Hòa (Tie-Breaker khi `|Δ Macro-F1| < 0.0010`):**
   - Ưu tiên theo thứ tự nghiêm ngặt: **`PR-AUC_1` > `ROC-AUC OvR` > `Class-Balanced Log-Loss` > Kiến trúc phục vụ đơn giản hơn (ít mô hình hơn / hỗ trợ Exact TreeSHAP)**.

### 3.4 Ranh giới 3 tầng (Boundaries)

- **Always do:** Lưu cả `P_in^{(k)}` và `P_out^{(k)}` dạng `.npy`; ghi log mọi thí nghiệm vào sổ duy nhất `reports/v2/experiments_v2.csv`; ghi SHA-256 vào manifest; chạy `ruff` + `pytest` trước khi khép mỗi phase.
- **Ask first:** Cài thêm bất kỳ package Python mới nào vào `pyproject.toml` local (ví dụ `onnxruntime`, `torch`); đổi UI GlucoLens sang Track B1 (>21 câu hỏi); mở lại `test.parquet` lần 2 (`test_v2_recheck`); thay mặc định GlucoLens từ `v1` sang `v2`.
- **Never do:** Đọc/in/commit `kaggle.json`; chạy `pip install` trên Kaggle ghi đè binary CUDA sẵn có; trộn outer-OOF để fit meta-model/calibrator/threshold; đưa biến rò rỉ (`PREDIAB1`, `PDIABTST`, `INSULIN`, `DIABAGE2`, `DOCTDIAB`, `CHECKUP1`, `PNEUVAC3`, `BPMEDS`, `_STATE`, `_LLCPWT`, v.v.) vào ma trận dự báo `X` của Track B1; gọi phép quy đổi log-odds heuristic là "exact probability-space Shapley"; dùng `vanthieu/.../2023.csv` (18 cột nhị phân) để đánh giá zero-shot Track A 3 lớp.

---

## 4. Kiến trúc Kỹ thuật Chi tiết — Track A (21 biến BRFSS 2015 chuẩn)

### 4.1 Kiến trúc True Nested Cross-Fitting Không Rò rỉ (`5 Outer × 4 Inner`)

Khắc phục triệt để lỗ hổng rò rỉ tầng 2 (khi fit meta-model trên outer-OOF từ các base model đã thấy fold đích) và lỗ hổng rò rỉ chọn đặc trưng/HPO trên 5 outer folds:

- **Vòng ngoài (Outer Isolation Boundary):** Chia cố định `train.parquet` (`202,944` dòng) thành 5 outer folds $D_1, \dots, D_5$ bằng `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` (trùng khớp v1). Với **mỗi** outer fold $k \in \{1..5\}$, tập $D_k$ (~`40,589` dòng) bị **cô lập tuyệt đối** khỏi MỌI bước học sau trên $D_{-k}$ (~`162,355` dòng):
  1. **Chọn nhóm đặc trưng lồng trong $D_{-k}$ (Nested Feature-Group Selection):** Đánh giá 4 nhóm đặc trưng đăng ký trước (`G0: v1_26`, `G1: +state_share`, `G2: +clinical_interactions`, `G3: +oof_te_2d`) bằng inner 4-fold CV **chỉ trong $D_{-k}$** với probe cố định (`CatBoost`/`LGBM` mặc định) trên bộ 3 metric (`PR-AUC_1`, `Macro ROC-AUC`, `Class-Balanced Log-Loss`). Ghi lại nhóm được chọn $S_k^*$ cho từng fold vào `reports/v2/nested_fe_selection.json` để theo dõi độ ổn định chọn đặc trưng (`5/5`, `4/5`, ...).
  2. **Tối ưu siêu tham số đơn định không chồng lấn (Deterministic Nested Optuna trong $D_{-k}$):**
     - Tách $D_{-k}$ theo phân tầng (seed `42 + k`) thành 3 phần rời nhau hoàn toàn: **`70% hpo_fit` / `10% hpo_es` / `20% hpo_val`** (~`113.6k / 16.2k / 32.5k` dòng, có ~`595` mẫu Lớp 1 trong `hpo_val`).
     - Mỗi trial Optuna huấn luyện trên `hpo_fit`, early-stopping **chỉ** trên `hpo_es`, và tính hàm mục tiêu Optuna (`Class-Balanced MultiClass Log-Loss`, có log kèm `PR-AUC_1`) **chỉ** trên `hpo_val` chưa từng bị chạm bởi early stopping.
  3. **Inner Cross-Fitting (`K_inner = 4` phân tầng strictly trong $D_{-k}$):**
     - Với `best_params_k` từ bước 2, chia $D_{-k}$ thành 4 inner folds $D_{-k,1}, \dots, D_{-k,4}$.
     - Với mỗi $j \in \{1..4\}$: tách $D_{-k,-j}$ (~`121.8k`) thành `88% fit / 12% es`, fit `PreprocessorV2` + base model $m$ trên `fit`, early-stop trên `es` ghi nhận `best_iter_{k,j}`, rồi dự đoán trên tập $D_{-k,j}$ (~`40.6k`) hoàn toàn chưa nhìn thấy để ghép thành mảng **Inner-OOF sạch $P_{\text{in}}^{(k, m)}$** cỡ $(|D_{-k}|, 3)$.
     - *Bảo đảm toán học:* Không một base model nào sinh ra $P_{\text{in}}^{(k, m)}$ từng thấy bất kỳ dòng hay nhãn nào của $D_k$, và không một dòng nào trong $D_{-k}$ tự sinh dự đoán từ model đã thấy chính nó!
  4. **Outer-Fold Base Refit (1 quy tắc đơn định duy nhất — loại bỏ mọi mơ hồ):**
     - Đặt số vòng lặp cố định $T_k = \max\left(50,\; \operatorname{round}(\operatorname{median}_j(\text{best\_iter}_{k,j}))\right)$.
     - Refit base model $m$ trên **100% tập $D_{-k}$** đúng $T_k$ vòng (không early-stop thêm trên $D_k$!) → dự đoán $P_{\text{out}}^{(k, m)}$ trên $D_k$.
     - **Tách riêng 4 tầng so sánh công bằng với v1:**
       - `Tier 0`: Baseline v1 (`Ordinal LGBM`, 1-seed, CV `0.4672`).
       - `Tier 1`: Đơn mô hình v2, **1-seed (`seed=42`)** — so sánh trực diện 1-đổi-1 với v1.
       - `Tier 2`: Đơn mô hình v2, **3-seed bagging** — chạy lặp bước refit trên cùng 100% $D_{-k}$ và cùng $T_k$ với 3 seed `{42, 1042, 2042}` rồi lấy trung bình xác suất `(p_1 + p_2 + p_3)/3` (cô lập đúng lợi ích bagging hạt giống).
       - `Tier 3`: Tổ hợp đa họ đã hiệu chuẩn / Meta-Stacker (cô lập đúng lợi ích ensembling).
  5. **Học Tầng 2 hoàn toàn bên trong $D_{-k}$ (Kernel 03):**
     - Toàn bộ **Calibrator**, **SLSQP Blender**, **Level-2 Meta-Stacker**, và **Decision Rule** của outer fold $k$ được fit **duy nhất trên $(P_{\text{in}}^{(k, :)}, y_{-k})$** (dùng inner-CV bên trong $D_{-k}$ để chọn giữa các ứng viên calibrator/stacker/rule).
     - Cuối cùng áp toàn bộ pipeline đã đóng băng của fold $k$ lên $P_{\text{out}}^{(k, :)}$ của $D_k$ chưa từng chạm tới → ghi nhận dự đoán $\hat{y}_k$, xác suất $P_{\text{final}, k}$ và metric của fold $k$.
- **Kiểm toán chống ghi nhớ dòng trùng (`StratifiedGroupKFold(5)`):** Chạy song song quy trình kiểm toán phân nhóm theo `hash(21 raw features)` (chặn trùng hồ sơ giữa train và val) để đo chính xác độ chênh `Log-Loss` và `PR-AUC_1`, phát hiện sớm cấu hình cây quá sâu hoặc TE học thuộc dòng trùng.

### 4.2 Hợp đồng Tiền xử lý Đơn nguồn Sự thật (`PreprocessorV2` — `src/data_mining/features_v2.py`)

*Giữ nguyên 100% `src/data_mining/features.py` v1. Mọi môi trường (Kaggle training, local refit, GlucoLens serving, SHAP explainer) dùng chung một lớp `PreprocessorV2` có `schema_version = "2.0.0"` và `transform_spec` tuần tự hóa ra JSON thuần.*

**A. Đăng ký Schema theo Họ Mô hình (`MODEL_SCHEMAS_V2` — xóa bỏ mâu thuẫn Categorical):**

| Tên Schema | Áp dụng cho | Đặc trưng bao gồm | Xử lý Categorical & TE |
|---|---|---|---|
| `tree_numeric` | `CatBoost GPU`, `XGBoost GPU`, `LightGBM GBDT/ET` | 26 cột v1 (`BMI` clip `[12,70]`, `BMI_Category`, `Age_Group`, `CardioRiskScore`, `LifestyleScore`, `TotalUnhealthyDays`) + nhóm `G1` (`BP_Chol_State`, `PhysShareOfUnhealthy`) + nhóm `G2` (tương tác lâm sàng) + tùy chọn `G3` (`CrossFittedTargetEncoderV2`) | **Không** thêm cột `_cat`; mọi cột là `float32`/`int32` số học thuần, giữ tách ngưỡng đơn điệu |
| `tree_catboost_cat` | Chỉ thí nghiệm **`CatBoost CPU Binary Ordinal CTR`** (`max_ctr_complexity=3`) | `tree_numeric` (**bắt buộc TẮT `G3` OOF TE** để tránh mã hóa kép!) + đúng 7 cột bản sao string cố định: `GenHlth_cat`, `Age_cat`, `Education_cat`, `Income_cat`, `BMI_Category_cat`, `Age_Group_cat`, `BP_Chol_State_cat` | **Không** truyền 14 biến nhị phân `{0,1}` vào `cat_features`; 7 cột `_cat` ép qua bảng từ vựng đông cứng (`frozen_vocab` + `"__MISSING__"` / `"__UNKNOWN__"`) |
| `neural_linear` | `ResNet+PLR`, `TabM`, `FT-Transformer`, `Spline LogisticRegression` | 26 cột v1 + `G1` + `G2` + `log1p(PhysHlth)`, `log1p(MentHlth)`, `log1p(TotalUnhealthyDays)` + `StandardScaler` / `QuantileTransformer` (fit trong fold) | `SplineTransformer` **chỉ** áp lên 7 biến liên tục/thứ bậc (`BMI`, `PhysHlth`, `MentHlth`, `Age`, `GenHlth`, `Education`, `Income`), tuyệt đối không áp lên 14 biến nhị phân |

*Chi tiết các nhóm đặc trưng ứng viên đăng ký trước (không có K-Means/GMM, không có `HighBP - HighChol`, `PhysHlth - MentHlth`, `CholCheck * HighBP`):*
- `G0`: 26 cột v1 nguyên bản (bảo toàn 100% tương thích KPI GlucoLens).
- `G1`: `BP_Chol_State = 2 * HighBP + HighChol` (4 trạng thái `{0,1,2,3}`), `PhysShareOfUnhealthy = PhysHlth / (PhysHlth + MentHlth + 1)`.
- `G2`: `BMI_x_Age`, `BMI_x_GenHlth`, `CardioRisk_x_Age`, `GenHlth_per_Lifestyle = GenHlth / (LifestyleScore + 1)`, `CholCheck_x_Age`, `HasUnmetNeed = NoDocbcCost * (1 - AnyHealthcare)`, `NoDocbcCost_x_LowIncome = NoDocbcCost * (Income <= 3)`.
- `G3`: Out-of-Fold m-Smoothed Target Encoding trên 6 cặp 2 chiều mật độ cao (`(Age_Group, BMI_Category)`, `(GenHlth, BMI_Category)`, `(BP_Chol_State, Age_Group)`, `(BP_Chol_State, DiffWalk)`, `(Income, GenHlth)`, `(Age, GenHlth)` — dùng `BMI_Category` đã rời rạc hóa sau `np.rint(BMI)` với float BMI).

**B. Hợp đồng Đầy đủ cho `CrossFittedTargetEncoderV2` (5 Ngữ cảnh + Fallback + Tuần tự hóa):**
- **Công thức m-estimate riêng cho từng lớp $c \in \{1, 2\}$ trên tập huấn luyện $S$:**
  $$\text{TE}_c^{(S)}(g) = \frac{\sum_{i \in S,\; g_i = g} \mathbb{I}(y_i = c) + m \cdot \pi_c^{(S)}}{|i \in S : g_i = g| + m}, \qquad \pi_c^{(S)} = \frac{1}{|S|} \sum_{i \in S} \mathbb{I}(y_i = c)$$
  với $m = 100$ cố định (hoặc chọn trong $\{50, 100, 200\}$ strictly bên trong $D_{-k}$).
- **Quy tắc sinh biểu diễn ở đủ 5 ngữ cảnh (chặn hoàn toàn self-target leakage):**
  1. *Dòng inner-train ($D_{-k,-j}$):* mã hóa bằng sub-OOF nội bộ (`K_te = 4` phân tầng bên trong $D_{-k,-j}$) → nhãn dòng $i$ **không bao giờ** xuất hiện trong chính vector TE của dòng $i$.
  2. *Dòng inner-val ($D_{-k,j}$):* tra cứu từ bảng TE fit trên **100% $D_{-k,-j}$** (prior $\pi_c^{(D_{-k,-j})}$).
  3. *Refit outer-train ($D_{-k}$) & đánh giá outer-val ($D_k$):* dòng thuộc $D_{-k}$ dùng `K_te = 4` OOF nội bộ của $D_{-k}$; dòng thuộc $D_k$ tra cứu từ bảng TE fit trên **100% $D_{-k}$** (prior $\pi_c^{(D_{-k})}$). *(Ghi chú minh bạch: có độ lệch phương sai rất nhỏ giữa sub-OOF train và full-map val, được kiềm chế mạnh nhờ $m \ge 100$ trên các ô 2 chiều mật độ hàng trăm–nghìn mẫu.)*
  4. *Refit cuối trên toàn bộ `train.parquet` ($D_{\text{train}}$):* dòng train dùng `K_te = 5` OOF nội bộ; **bảng tra cứu đông cứng dùng cho suy luận (frozen serving lookup map)** fit trên 100% $D_{\text{train}}$ ($\pi_1 = 0.018256, \pi_2 = 0.139334$).
  5. *Tổ hợp khóa chưa thấy / giá trị thiếu tại suy luận (unseen/missing fallback):* mọi thành phần khóa ép thành chuỗi chuẩn hóa nguyên (`"__MISSING__"` nếu `NaN`), khóa ghép `f"{a}__{b}"` chưa xuất hiện trong bảng tra cứu tự động trả về đúng prior đông cứng $\pi_c^{(S)}$ (tuyệt đối không tính lại từ batch người dùng!).
- **Tuần tự hóa & Kiểm chứng Parity:** Lưu bảng tra cứu `{pair: {key_str: [te_1, te_2]}}`, `priors`, `m`, `frozen_vocab`, và thống kê scaler dưới dạng JSON trong `PreprocessorV2`; test `tests/test_v2_features.py` xác minh parity train-serving với `atol=1e-12` trên bộ fixture 21 biến (gồm float BMI, giá trị biên, khóa chưa từng thấy).

### 4.3 Danh mục Mô hình, Phân tải T4 × 2 & Bảng Dự toán Số lần Fit Thực tế

**Quy tắc phân bổ phần cứng Kaggle (loại bỏ mâu thuẫn 2 GPU & CPU thread):**
- Mỗi phiên Kaggle kernel nhận **1 môi trường phần cứng độc lập** (`2 × Tesla T4`, `4 CPU cores`, `~29 GB RAM`). Hai kernel riêng biệt KHÔNG dùng chung GPU vật lý; `CUDA_VISIBLE_DEVICES=0/1` chỉ phân chia GPU 0 và GPU 1 cho tối đa **2 subprocess cô lập (`subprocess.Popen`, cấm `fork()` sau khởi tạo CUDA) bên trong CÙNG 1 phiên kernel** sau khi kiểm tra `torch.cuda.device_count() == 2` (tự động fallback chạy tuần tự trên `cuda:0` nếu Kaggle chỉ cấp 1 GPU!).
- **Quản trị Thread theo thư viện (trước khi `import numpy/torch`):**
  - Chế độ 2 GPU subprocess song song trên 4 CPU cores: mỗi subprocess khóa `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`, `CatBoost(thread_count=2)`, `XGBoost(nthread=2)`, `torch.set_num_threads(2)`, `DataLoader(num_workers=1, pin_memory=True)`.
  - Chế độ CPU thuần (**Kernel 01B** & **Kernel 03**, tắt GPU để tiết kiệm quota!): chạy tuần tự từng model với `n_jobs=4` / `thread_count=4`, tuyệt đối không tranh chấp CPU với kernel GPU.

**Bảng Dự toán Số Lần Fit & Thời gian Thực tế (True Nested `5 Outer × 4 Inner`):**
*(Thời gian cụ thể sẽ được hiệu chỉnh lại từ đo đạc thực tế `env_manifest.json` của **Kernel 00 Pilot Benchmark** trước khi đẩy Kernel 01A–02!)*

| Kernel | Phần cứng | Họ mô hình & Cấu hình | Số fit Nested HPO + Inner CF + Outer Refit (3-seed) | Dự toán Wall-Clock |
|---|---|---|---|---:|
| **Kernel 00** `smoke-pilot` | `2×T4 GPU` | Mini-train thật 10k dòng trên cả 5 stack + đo tốc độ fit chuẩn + kiểm tra 2 GPU & manifest Track A | 5 mini-fits + 1 pilot timing | `~0.15 giờ` |
| **Kernel 01A** `track-a-gbdt-gpu` | `2×T4 GPU` (`GPU0`: CB, `GPU1`: XGB) | **GPU 0:** `CatBoost GPU Flat` (`25` trials/fold, `border_count=254`, `Bernoulli`, early stop ≤4,000) + `CatBoost GPU Ordinal` (`20` trials × 2 binary heads, kiểm chứng 2 phương pháp chiếu đơn điệu clip vs PAV + `sanitize_proba`)<br>**GPU 1:** `XGBoost GPU Flat` (`30` trials, `depth=3..7`, `min_child_weight=15..150`, `reg_lambda=0.5..50`) + `XGBoost GPU Ordinal` (`20` trials × 2) + `XGBoost GPU Hierarchical` (`20` trials × 2) | **GPU 0:** `160` multiclass + `270` binary fits<br>**GPU 1:** `185` multiclass + `540` binary fits | `~2.0 – 3.5 giờ` *(song song 2 GPU, dư an toàn trần 12h)* |
| **Kernel 01B** `track-a-gbdt-cpu` | **CPU-only** (`4 cores`, `0` GPU quota!) | `LightGBM GBDT` (`20` trials/fold), `LightGBM ExtraTrees` (`15` trials/fold), `CatBoost CPU Binary Ordinal CTR` (`12` trials × 2 heads trên schema `tree_catboost_cat` với `max_ctr_complexity=3`), `Spline LogisticRegression` (grid `10` mức `C`) | `135` + `110` + `170` binary + `75` linear fits | `~2.0 – 3.5 giờ` *(0 GPU quota!)* |
| **Kernel 02** `track-a-deep` | `2×T4 GPU` (`GPU0`: FT-T, `GPU1`: ResNet+TabM) | Pure PyTorch (`fp16` matmul, **`fp32` softmax/log/loss**, `GradScaler`, `grad_clip=1.0`, `batch_size=1024..2048`, `max_epochs=40, patience=6`): `ResNet+PLR`, `TabM (k=16..32)`, `FT-Transformer (d=64..128, L=2..3)` — thử `Standard CE`, `Logit-Adjusted CE` (bắt buộc trừ ngược `τ·log(π)` trước khi xuất xác suất!), `Unconstrained Dual-BCE Ordinal` | Curated `8–10` configs/fold × 5 + `20` inner CF + `15` outer refits / họ | `~2.0 – 3.5 giờ` |
| **Kernel 03** `track-a-stack` | **CPU-only** (hoặc local) | True Nested Calibration + SLSQP Blend + Shallow Meta-Stacker + Multiplier vs Affine + Cluster-Aware Paired Bootstrap (`B=2,000`) | Toàn bộ trên mảng `P_in^{(k)}` sạch | `~0.3 – 0.5 giờ` *(0 GPU quota!)* |
| **Kernel 04** `track-b-cdc-2021` | `2×T4 GPU` | **04A (B1):** 3 thí nghiệm đối chứng trực giao trên `2015.csv` (feature-set 4 tầng / `R=3` repeated subsampling / complete-case bias + `_LLCPWT` sensitivity)<br>**04B (B2):** Audit 4 lớp + đánh giá frozen v1 & v2 trên `BRFSS2021.csv` + PSI + Saerens EM sensitivity | CatBoost/XGBoost GPU Nested 5-Fold | `~2.0 – 3.5 giờ` |
| **Tổng dự toán GPU** | `Tesla T4 × 2` | `Kernel 00 + 01A + 02 + 04` *(Kernel 01B & 03 chạy CPU-only)* | — | **`~6.2 – 10.7 giờ` (~21%–36% quota 30h/tuần)** |

*Tiêu chí nghiệm thu bắt buộc cho Deep Tabular (Kernel 02 — khắc phục proxy yếu):* Không chỉ kiểm tra `ROC-AUC ≥ 0.780`, mỗi họ DL phải báo cáo đầy đủ **Nested 5-Fold CV Macro-F1** (áp dụng nested Multiplier rule), **`PR-AUC_1 ≥ 0.0336`**, **`Class-Balanced Log-Loss`**, và **`ECE`** (xác nhận hậu nghiệm sau trừ ngược `τ·log(π)` đã hiệu chuẩn), rồi qua cổng `NN Inclusion Margin` (`Δ Macro-F1 ≥ +0.003` so với pure-GBDT blend trên `≥ 4/5` outer folds).

### 4.4 Chuẩn hóa Xác suất, Calibration & Stacking Đúng Chuẩn Nested (Kernel 03)

- **Hàm chuẩn hóa xác suất đơn định `sanitize_proba(P, eps=1e-6)` (khắc phục mâu thuẫn clip vs normalize):**
  1. Kiểm tra `P.ndim == 2`, `P.shape[1] == 3`, `np.all(np.isfinite(P))`, `np.all(P >= -1e-12)`.
  2. Clip trước: `P = np.clip(P, eps, 1.0)`.
  3. Chuẩn hóa tổng hàng sau: `P = P / P.sum(axis=1, keepdims=True)`.
  4. Bất biến đầu ra kiểm thử chính xác: mọi phần tử hữu hạn, $\ge \frac{\varepsilon}{1 + 3\varepsilon} > 0.99 \times 10^{-6}$, $\le 1.0$, và `row_sum == 1.0 ± 1e-12`.
- **Toàn bộ tầng 2 chạy độc lập trên $P_{\text{in}}^{(k)}$ của từng outer fold $k$ (chống rò rỉ tầng 2):**
  1. **Calibration (so sánh trên inner-CV trong $D_{-k}$):** `Identity`, `Temperature Scaling` (1 tham số), `Vector Scaling` (6 tham số), `Dirichlet Calibration` (L2-regularized — Kull et al., 2019), và `Platt` cho nhánh nhị phân Ordinal/Hierarchical.
  2. **Ensemble Blending:** Non-negative `SLSQP` tối ưu `MultiClass Log-Loss` và `Class-Balanced Log-Loss` trên $P_{\text{in}}^{(k)}$.
  3. **Level-2 Meta-Stacker:** `LogisticRegression` (L2 mạnh) và đối chứng `LGBM` nông (`max_depth=2, min_child_samples=500`) trên **inner-OOF log-probabilities** (`log(sanitize_proba(P_in))`) + tập nhỏ biến ngữ cảnh sạch (`Age`, `GenHlth`, `BMI`, `CardioRiskScore`, `CholCheck`, *không dùng cluster ID*).

### 4.5 Thuật toán Tối ưu Ngưỡng Ứng viên Dạng Affine & Kiểm định Thống kê (`src/data_mining/decision_v2.py`)

Trên xác suất inner-OOF $P_{\text{in}}^{(k)}$ đã calibrated/stacked (fit strictly trong $D_{-k}$, đánh giá trên $D_k$ chưa chạm tới):

1. **Baseline Rule (2-DOF):** $\hat{y}(x) = \arg\max_c (w_c p_c(x))$ với $w_0 = 1.0$.
2. **Candidate Batch-Level Plug-in Affine Macro-F1 Optimizer (4-DOF, khóa gauge $\alpha_0 = 1, \beta_0 = 0$):**
   - **Hàm mục tiêu thực nghiệm có điều chuẩn:**
     $$\max_{\alpha_1, \alpha_2 > 0,\; \beta_1, \beta_2 \in \mathbb{R}} \; \widehat{\text{MacroF1}}\!\left(y_{-k},\; \arg\max_{c} (\alpha_c p_c - \beta_c)\right) - \gamma \left((\log \alpha_1)^2 + (\log \alpha_2)^2 + \beta_1^2 + \beta_2^2\right)$$
     với $\gamma$ cố định hoặc chọn strictly bằng inner-CV trong $D_{-k}$.
   - **Thuật toán lặp damped fixed-point có cơ chế chặn dao động/phân kỳ:**
     - Khởi tạo $\theta^{(0)}$ từ nghiệm Multiplier tốt nhất (đảm bảo $\hat{N}_1 > 0$, tránh bùng nổ $\alpha_1 \approx 109.5$).
     - Lịch damping cố định $\lambda = 0.5$ (tự động giảm nửa $\lambda \leftarrow \max(0.1, \lambda / 2)$ nếu hàm mục tiêu giảm; **không** tune $\lambda$ trên outer val), tối đa `T = 50` vòng lặp, dừng sớm khi $\|\theta^{(t+1)} - \theta^{(t)}\|_\infty < 10^{-4}$.
     - **Chống không hội tụ & dao động:** Lưu liên tục `best_theta` có hàm mục tiêu thực nghiệm cao nhất qua mọi bước lặp $t = 0 \dots T$. Nếu thuật toán dao động hoặc không hội tụ, trả về đơn định `best_theta` (đảm bảo ít nhất ngang bằng Multiplier trên tập fit).
     - Tinh chỉnh cục bộ bằng Powell/Nelder-Mead đa điểm khởi tạo (`theta_multiplier`, `best_theta_fp`) trên cùng hàm mục tiêu có phạt $\gamma$.
   - *Cam kết trung thực:* Đây là phương pháp tối ưu ứng viên cấp batch, **KHÔNG** tuyên bố tối ưu Bayes toàn cục trên mẫu hữu hạn; chỉ được chọn thay Multiplier nếu vượt biên độ `+0.0020` trên `≥ 4/5` outer folds $D_1 \dots D_5$!
3. **Full 3×3 Utility Matrix (5-DOF):** Giữ tùy chọn đối chứng phụ; chỉ xét nếu thắng chắc cả Multiplier lẫn Affine ở `≥ 4/5` outer folds.
4. **Kiểm định Ghép cặp có Cấu trúc Cụm Trùng (Cluster-Aware Paired Bootstrap):**
   - **Estimand:** Chênh lệch $\Delta F1 = F1_{v2} - F1_{v1}$ tính trên **cùng chính xác thứ tự dòng, nhãn `y` và 5 outer folds** (`assert np.array_equal(y_v1, y_v2)`).
   - **Đơn vị lấy mẫu lại:** Lấy mẫu lại có hoàn lại theo **cụm hồ sơ trùng đặc trưng** `group_id = hash(21 raw features)` (phân tầng theo outer fold, `B = 2,000` lần) để không đánh giá thấp phương sai do 18,501 dòng trùng trong `train.parquet`.
   - **Báo cáo kèm:** Trình bày cả 5 giá trị chênh lệch từng fold $[\Delta_1, \dots, \Delta_5]$, trung bình ± độ lệch chuẩn, effect size, và **nêu rõ giới hạn thống kê**: khoảng tin cậy bootstrap OOF phản ánh bất định cỡ mẫu có điều kiện theo quy trình 5-fold CV (các fold train chồng lấn 80%), KHÔNG phải bằng chứng thống kê hình thức về tổng quát hóa trên quần thể mới (vai trò đó thuộc về Track B2 — BRFSS 2021).
5. **3 Profile Ngưỡng Tham chiếu:** *Balanced Macro-F1* (mặc định v2), *High-Sensitivity Screening* (`Recall_1 ≈ 25–40%`), *Calibrated Probabilities Only*.

---

## 5. Kiến trúc Kỹ thuật Chi tiết — Track B (Mở rộng Dữ liệu & Kiểm định Ngoài)

### 5.1 Track B1 — CDC BRFSS 2015 Đầy đủ (`cdc/behavioral-risk-factor-surveillance-system`)

- **Nguồn dữ liệu đã xác minh:** `2015.csv` (`541,280,489` bytes, ~441k dòng × ~330 cột) và `2015_formats.json` (`80,516` bytes).
- **Split Manifest Độc lập (không dùng chung chỉ mục Track A):** Lưu `reports/v2/track_b1_split_manifest.json` gồm SHA-256 của `2015.csv`, gán `raw_row_id = 0..N-1` trước khi lọc, ghi số dòng bị loại ở từng bước lọc `DIABETE3`, và chia `StratifiedKFold(5, shuffle=True, random_state=42)` trực tiếp trên tập `raw_row_id` hợp lệ (~430k dòng). Mọi tập con (complete-case hay subsampling) đều thừa hưởng đúng mã outer fold của `raw_row_id` để 1 người khảo sát không bao giờ vừa ở train vừa ở val giữa các thí nghiệm, đồng thời **khẳng định rõ KHÔNG có tương đương 1-1 theo dòng với `train_indices.npy` của Track A**.
- **Phân tầng Ngữ nghĩa Allowlist 4 Lớp (tách rõ sẵn có lúc khảo sát vs nguy cơ nhân quả ngược):**
  *(Lưu ý: BRFSS là khảo sát **cắt ngang — cross-sectional**, không phải nghiên cứu theo dõi dọc; phân tầng dưới đây tách biệt rủi ro nhân quả ngược theo kiến thức lâm sàng và cấu trúc bảng hỏi.)*
  - *Biến lõi 21 chiều (đối chiếu Teboul):* `BPHIGH4`, `TOLDHI2`, `BLOODCHO`/`CHOLCHK`, `_BMI5`, `SMOKE100`, `CVDSTRK3`, `CVDCRHD4`/`CVDINFR4`, `EXERANY2`, `_FRTLT1`, `_VEGLT1`, `_RFDRHV5`, `HLTHPLN1`, `MEDCOST`, `GENHLTH`, `MENTHLTH`, `PHYSHLTH`, `DIFFWALK`, `SEX`, `_AGEG5YR`, `EDUCA`, `INCOME2`.
  - **`Tier 1A` (Nhân khẩu học, Nhân trắc & Lối sống — rủi ro nhân quả ngược thấp nhất):** `HTM4` (cm), `WTKG3 / 100` (kg), `_BMI5 / 100`, `SLEPTIM1`, `_RACE`, `MARITAL`, `EMPLOY1`, `RENTHOM1`, `VETERAN3`, `CHILDREN`, `USENOW3`, `STRENGTH`, `_FRUTSUM`, `_VEGESUM`, `_PAINDX1`, `DRNKANY5`.
  - **`Tier 1B` (Chức năng & Sức khỏe Đồng thời — sẵn có lúc sàng lọc nhưng có thể là hệ quả của bệnh tiểu đường, tách riêng để đo nhạy!):** `POORHLTH`, `DECIDE`, `DIFFDRES`, `DIFFALON`.
  - **`Tier 2A` (Bệnh nền đồng mắc chung):** `HAVARTH3`, `ASTHMA3`, `ADDEPEV2`, `CHCCOPD1`, `CHCSCNCR`, `CHCOCNCR`.
  - **`Tier 2B` (Bệnh nền rủi ro nhân quả ngược cao — chỉ chạy độ nhạy tách biệt):** `CHCKIDNY` (bệnh thận, biến chứng điển hình của tiểu đường).
  - *Cấm tuyệt đối trong `X`:* `PREDIAB1`, `PDIABTST`, `INSULIN`, `DIABAGE2`, `BLDSUGAR`, `FEETCHK*`, `DOCTDIAB`, `CHKHEMO3`, `EYEEXAM`, `DIABEYE`, `DIABEDU`, `BLIND`, `VIDFCLT2`, `VIEYEXM2`, `VICTRCT4`, `PNEUVAC3`, `FLUSHOT6`, `CHECKUP1`, `PERSDOC2`, `BPMEDS`, `_STATE`, `SEQNO`, `IDATE`, `_LLCPWT`, `_PSU`, `DISPCODE`, `QSTVER`.
- **Kiểm toán Skip-Pattern 2 Lớp (sửa lỗi tự động xóa mù theo ngưỡng 15 pp):**
  - *Lớp 1 (Bộ lọc chính — Ngữ nghĩa & Routing Codebook):* Đối chiếu `2015_formats.json` và CDC 2015 Codebook, phân loại 6 kiểu giá trị thiếu (`structural_not_asked`, `skip_pattern_routed`, `refused_9`, `dont_know_7`, `invalid_out_of_range`, `ordinary_nan`). Loại bỏ mọi biến được hỏi có điều kiện từ `DIABETE3` hoặc chăm sóc hậu chẩn đoán.
  - *Lớp 2 (Chẩn đoán phụ — KHÔNG xóa mù):* Xuất `reports/v2/track_b1_skip_audit.csv` gắn cờ mọi cột có chênh lệch missingness giữa 3 lớp `> 10 pp`; yêu cầu ghi chú lý do routing rõ ràng trước khi cho phép giữ lại (ví dụ `POORHLTH` bị skip khi `PHYSHLTH=88 & MENTHLTH=88` → mã hóa hợp lệ thành `0` thay vì xóa sai!).
- **Bảng Giải mã Sentinel, Target `DIABETE3` & Kiểm toán Nhân trắc (`src/data_mining/brfss_raw.py`):**

| Biến raw CDC 2015 | Quy tắc giải mã chuẩn & Kiểm toán | Đối chiếu Codebook CDC 2015 |
|---|---|---|
| `DIABETE3` | `1 ("Yes") → 2`; `4 ("No, pre-diabetes/borderline") → 1`; `3 ("No") → 0`; `2 ("Yes, female only during pregnancy") → 0` *(gộp vào 0 để đồng bộ định nghĩa `Diabetes_012` của Teboul — **chạy thêm kiểm tra độ nhạy loại bỏ mã 2** để đo tác động!)*; drop `7` (Don't know), `9` (Refused), `BLANK/NaN` (log đầy đủ số lượng) | Ghi bảng đối chiếu `track_b1_reconciliation.json` so sánh số lượng 3 lớp raw CDC complete-case vs Teboul (`213,703 / 4,631 / 35,346`) |
| `HTM4`, `WTKG3`, `_BMI5` | `height_cm = HTM4` (biên hợp lệ `[91, 244]`), `weight_kg = WTKG3 / 100` (`[23, 295]`), `bmi = _BMI5 / 100` (`[12, 70]` sau audit biên); kiểm tra mã sentinel `9999/99999` từ `2015_formats.json`; giá trị ngoài biên sinh lý → log & đặt `NaN`. **Audit nhất quán:** tính `bmi_derived = weight_kg / (height_cm/100)^2`, assert `|bmi_derived - bmi| < 0.5` trên `≥ 99.5%` dòng đủ cả 3 trường | Tránh hoàn toàn `HEIGHT3` (packed base-12 + `9000`) & `WEIGHT2` (`+9000` kg offset), lưu provenance các ca thiếu 1 trong 3 biến |
| `PHYSHLTH`, `MENTHLTH`, `POORHLTH` | `88 → 0`, `77 / 99 → NaN`, valid `[0, 30]`; `POORHLTH` thiếu do skip khi `PHYSHLTH=0 & MENTHLTH=0` → `0` | `88` là **0 ngày** |
| `SLEPTIM1` | `77 / 99 → NaN`, valid `[1, 24]` | Tránh coi `77/99` là giờ ngủ |
| Nhị phân (`1=Yes, 2=No`) | `1 → 1`, `2 → 0`, `7/9/NaN → NaN`; riêng `BPHIGH4`: `1→1`, `2/3/4→0` theo chuẩn Teboul | Chặn nhầm mã `2` > `1` |
| `_FRUTSUM`, `_VEGESUM`, `STRENGTH`, `DRNKANY5` | Giải mã dựa trực tiếp trên `2015_formats.json` (xử lý `555/888→0`, `777/999→NaN`, chuẩn hóa đơn vị) | Tránh lẫn mã ngày/tuần/tháng |

- **Thiết kế 3 Thí nghiệm Đối chứng Trực giao (sửa lỗi lẫn cỡ mẫu với selection bias & kiểm soát ceteris paribus):**
  - *Kiểm soát cố định (Ceteris Paribus):* Mọi phép so sánh cùng dùng chung họ mô hình (`CatBoost GPU` + `XGBoost GPU` xử lý native `NaN` đồng nhất — không đổi chính sách impute giữa các tập biến!), cùng 5 outer folds, cùng ngân sách HPO và cùng tối ưu ngưỡng lồng.
  - **Thí nghiệm 1 — Hiệu ứng Đặc trưng Thuần túy (trên CÙNG tập ~430k dòng):** So sánh tuần tự 5 bậc: `21 core` → `+Tier 1A` → `+Tier 1B` → `+Tier 2A` → `+Tier 2B (CHCKIDNY)`.
  - **Thí nghiệm 2 — Hiệu ứng Cỡ mẫu Thuần túy (cô lập thành phần quần thể):** Giữ nguyên 5 outer validation folds của tập ~430k; trên mỗi outer train fold, lặp **`R = 3` lần lấy mẫu con phân tầng ngẫu nhiên** để thu nhỏ cỡ train về đúng tương đương `253,680` dòng (`~202,944` train/fold), báo cáo trung bình ± độ lệch chuẩn so với full ~430k.
  - **Thí nghiệm 3 — Kiểm toán Độ lệch Chọn mẫu Complete-Case (`selection bias`):** So sánh tập `complete-case (~253k)` với mẫu con ngẫu nhiên cùng cỡ (`~253k`) ở Thí nghiệm 2 + bảng dịch chuyển phân bố nhân khẩu học & tỷ lệ nhãn giữa ~177k dòng bị loại và ~253k dòng giữ lại.
  - **Phân tích Độ nhạy Trọng số Khảo sát (`_LLCPWT`):** Tuyệt đối **không** đưa `_LLCPWT` vào đặc trưng `X`, nhưng tính thêm **Survey-Weighted Macro-F1 / Recall_1 / Tỷ lệ nền** (`sample_weight = _LLCPWT`) trên tập đánh giá của Track B1 để đối chiếu ước lượng mẫu khảo sát (unweighted) với ước lượng có trọng số quần thể Hoa Kỳ (weighted). *(Ghi nhận trade-off: Track A và B2 không có cột `_LLCPWT` trong CSV phát hành nên chỉ báo cáo unweighted sample estimand và ghi rõ giới hạn này.)*

### 5.2 Track B2 — Kiểm định Chuyển giao Theo Thời gian (Temporal External Validation — BRFSS 2021)

- **Nguồn dữ liệu & Minh bạch Xuất xứ (Provenance):** `julnazz/diabetes-health-indicators-dataset` → `diabetes_012_health_indicators_BRFSS2021.csv` (`16,968,928` bytes, 21 cột + `Diabetes_012`). Ghi đầy đủ `reports/v2/track_b2_provenance.json` (slug, SHA-256, kích thước, số dòng, tỷ lệ trùng, phân bố lớp) và **nêu rõ giới hạn**: đây là tập dữ liệu phái sinh do cộng đồng Kaggle làm sạch từ CDC BRFSS 2021 theo quy ước của Teboul (chứ không phải file gốc CDC `LLCP2021.XPT`), vì vậy thí nghiệm đánh giá **khả năng chuyển giao theo thời gian dưới cùng định nghĩa đặc trưng khảo sát** (Valid trade-off đã ghi nhận).
- **Loại trừ có căn cứ:** `vanthieu/.../cdc_brfss_diabetes_2023.csv` bị loại khỏi Track A zero-shot vì chỉ có 18 cột và target nhị phân `Diabetes_binary`.
- **Kiểm toán Schema 4 Lớp (chống lỗi đảo mã ẩn sau tỷ lệ gộp):**
  1. **Miền giá trị chính xác (Exact Value-Domain Assertions):** Mọi biến nhị phân `⊆ {0, 1}`, `GenHlth ⊆ {1..5}`, `Age ⊆ {1..13}`, `Education ⊆ {1..6}`, kiểm tra miền gốc `Income` (`1..11`) trước khi gộp, `MentHlth`/`PhysHlth ⊆ [0, 30]`, `BMI ∈ [10, 100]`, `Diabetes_012 ⊆ {0, 1, 2}`.
  2. **Bảng tần suất & Kiểm tra Chiều đơn điệu (Polarity/Monotonicity Audit):** Khẳng định chiều rủi ro dịch tễ học của các yếu tố chính với `Diabetes_012 == 2` (`P(y=2|HighBP=1) > P(y=2|HighBP=0)`, `P(y=2|GenHlth=5) > P(y=2|GenHlth=1)`, `P(y=2|Age=13) > P(y=2|Age=1)`, `P(y=2|PhysActivity=1) < P(y=2|PhysActivity=0)`) — bắt ngay lỗi đảo mã `0↔1` mà kiểm tra tỷ lệ gộp bỏ sót!
  3. **Gộp bậc `Income` minh bạch (`{9, 10, 11} → 8`):** Gọi đúng bản chất là **Nominal Bracket Schema Alignment** (khôi phục ngưỡng danh nghĩa `≥ $75,000` của `INCOME2` 2015 từ `INCOME3` 2021), **KHÔNG** tương đương sức mua thực do lạm phát 2015–2021; ghi log tỷ lệ dòng 2021 nằm trong `{9, 10, 11}`. Xử lý float `BMI` qua `np.rint()` chỉ tại bước rời rạc hóa `BMI_Category` / khóa TE.
  4. **Kiểm tra tỷ lệ nền (Prevalence Diagnostics — phụ):** Log `CholCheck`, `HighBP`, `Diabetes_012` và tính **PSI / KS / Standardized Mean Difference (SMD)** cho từng biến để định lượng mức độ dịch chuyển phân phối $P(X)$ giữa 2015 và 2021.
- **Thứ bậc Báo cáo Metric Track B2:**
  1. **Kết quả Chính (Primary — Unadjusted External Evaluation):**
     - *Threshold-free:* `ROC-AUC OvR`, `PR-AUC OvR`, `PR-AUC_1`, `Log-Loss`, `Class-Balanced Log-Loss`, `ECE`.
     - *Frozen 2015 Pipeline:* Áp nguyên mô hình + luật quyết định đông cứng từ 2015 lên 2021 → `Macro-F1`, `F1/Recall/Precision` từng lớp (so trực tiếp v2 vs v1).
  2. **Phân tích Độ nhạy Phụ (Secondary Sensitivity — Saerens et al., 2002 EM Prior Adjustment):**
     - Trình bày rõ ràng là **thử nghiệm độ nhạy dưới giả định label-shift thuần túy chưa được chứng minh** ($P_{2021}(X|Y) \approx P_{2015}(X|Y)$ — có thể bị vi phạm do lạm phát `Income`, thay đổi bối cảnh 2021 và khác biệt $P(X)$ đã đo bằng PSI). Không tuyên bố EM tách biệt hoàn hảo hay chắc chắn cải thiện Macro-F1.

---

## 6. Kiến trúc Phục vụ Local, SHAP Trung thực & Tương thích GlucoLens

### 6.1 Chiến lược Triển khai Một Nguồn Chính thức (Single Authoritative Deployment & Bundle Integrity)

- **Chiến lược phục vụ duy nhất (xóa bỏ mơ hồ giữa Kaggle native files vs local refit):**
  - **Artifact chính thức phục vụ GlucoLens:** `models/final_model_bundle_v2.joblib` được build 100% cục bộ trong Windows `.venv` (Python `3.12.10`, `sklearn 1.9.1`, zero `torch`, zero cross-OS pickle!) bởi `scripts/refit_v2_local.py` đọc từ **`reports/v2/winning_recipe_v2.json`** đầy đủ (gồm: `schema_version`, nhóm đặc trưng thắng cuộc, cấu hình `PreprocessorV2`, siêu tham số từng base model, `T_final` đơn định, loại calibrator, cấu hình blend/stack, loại decision rule).
  - **Quy trình tái tạo đầy đủ bên trong `scripts/refit_v2_local.py` (không chỉ đọc `best_params.json`!):**
    1. Fit `PreprocessorV2` trên `train.parquet` (sinh `K_inner = 5` OOF TE cho huấn luyện + bảng tra cứu TE đông cứng cho suy luận).
    2. Chạy `K_inner = 5` inner cross-fitting cục bộ trên `train.parquet` → tạo mảng inner-OOF sạch `(202,944, 3)` và lấy $T_{\text{final}} = \operatorname{round}(\operatorname{median}_j(\text{best\_iter}_j))$.
    3. Fit Calibrator, Blender/Meta-Stacker và Decision Rule **strictly** trên mảng inner-OOF sạch đó.
    4. Refit base model(s) trên 100% `train.parquet` đúng $T_{\text{final}}$ vòng (1-seed hoặc 3-seed tùy tier thắng cuộc).
  - **Vai trò của Kaggle Native Model Exports (`.cbm`, `.ubj`, `.txt`):** Chỉ giữ dưới `reports/v2/kaggle_native_refs/` làm **tài liệu kiểm toán parity chỉ-đọc (read-only)**. `refit_v2_local.py --check-parity` so sánh xác suất của bản local refit vs bản Kaggle trên bộ fixture cố định `reports/v2/parity_fixture_100.parquet` (`kaggle_ref_proba_100.npy`) và báo cáo `MAE` / `max_abs_diff` (cảnh báo nếu `MAE > 0.005` do khác biệt GPU/CPU hay phiên bản thư viện).
  - *(Nếu Deep Tabular vượt cổng `NN Inclusion Margin` `+0.003` trên `≥ 4/5` folds, tạm dừng hỏi người dùng theo quy tắc "Ask first" Mục 3.4 trước khi xuất ONNX/thêm `onnxruntime`.)*
- **Manifest Toàn vẹn & Fail-Fast Loader (`load_model_bundle_checked`):**
  - Mỗi bundle v2 nhúng `bundle_manifest` (và xuất sidecar `models/final_model_bundle_v2.manifest.json` chứa SHA-256 của file `.joblib`): `schema_version: "2.0.0"`, `model_version: "v2"`, `feature_schema_hash`, `training_data_manifest_sha256`, `library_versions`, `calibration_spec`, `decision_rule_spec`, `shap_mode`, `fairness_artifact_relpath` + SHA-256, `created_utc`.
  - Loader kiểm tra SHA-256, `schema_version`, danh sách cột, thứ tự lớp `[0, 1, 2]` — **fail-fast** ngay khi phát hiện file hỏng/lệch schema, đồng thời giữ đường dẫn adapter tương thích ngược cho bundle v1 gốc chưa có `bundle_manifest`.

### 6.2 Hợp đồng SHAP Trung thực về Mặt Toán học & Giao thức Benchmark Độ trễ

*Loại bỏ hoàn toàn tuyên bố sai về "exact probability margin-to-prob Shapley scaling" trên softmax phi tuyến! Vì `softmax(z)` phi tuyến và `catboost==1.2.10` + `shap==0.54.1` crash trên `TreeExplainer(..., model_output="probability")`, `src/data_mining/explain.py` áp dụng hợp đồng 3 bậc trung thực tuyệt đối:*

- **Bậc A — Exact Probability-Space TreeSHAP (Ưu tiên khi mô hình hỗ trợ trực tiếp):**
  - Áp dụng cho **Binary / Ordinal `LightGBM` hoặc `XGBoost`** (không qua calibrator phi tuyến, và khi $P(y>0) \ge P(y>1)$ không bị kẹp đơn điệu) hoặc tổ hợp tuyến tính thuần $p_{\text{blend}} = \sum_m w_m p_m$ của các model cùng không gian xác suất, cùng không gian đặc trưng và cùng tập nền $X_{\text{bg}}$ (`Identity` calibration): dùng `shap.TreeExplainer(binary_est, data=X_bg, model_output="probability")` (đã kiểm chứng trên v1 sai số `2.49e-08`, `< 20 ms`).
- **Bậc B — End-to-End Model-Agnostic Probability-Space Shapley trên 21 Biến Gốc (Bắt buộc cho `CatBoost`, Pipeline có Calibration phi tuyến hoặc Meta-Stacker):**
  - Bọc toàn bộ chuỗi `f(X_raw_21) = full_pipeline.predict_proba(X_raw_21)` và giải thích bằng **`shap.KernelExplainer` / Permutation Shapley trên đúng không gian 21 biến khảo sát gốc** với tập nền phân tầng `X_bg` (`n_bg = 50`, `nsamples` hiệu chỉnh theo benchmark).
  - *Lợi ích kép:* (1) Giải thích chính xác tuyệt đối xác suất hậu hiệu chuẩn `predict_proba` (bao gồm cả CatBoost, Calibration và Stacking!) mà không bị nhân đôi đóng góp của TE/biến tương tác; (2) Hiển thị đúng 21 yếu tố sức khỏe người dùng nhập vào GlucoLens.
- **Bậc C — Fallback Minh bạch (Nếu Bậc B vượt ngân sách độ trễ `p95 > 500 ms` trên CPU local):**
  - Chuyển sang **Exact Native TreeSHAP trong Không gian Log-Odds / Margin** (`CatBoost.get_feature_importance(Pool, type='ShapValues')`, `< 15 ms`/dòng) và **gắn nhãn công khai `shap_space = "log_odds"` trên biểu đồ UI** (đơn vị `log-odds`, **TUYỆT ĐỐI KHÔNG nhân `100` để hiển thị `%` và KHÔNG gọi là probability-space SHAP!**).
- **Kiểm chứng 6 Bất biến SHAP trên Cả 3 Lớp (`tests/test_v2_explain_app.py`):**
  1. Additivity từng lớp `c ∈ {0, 1, 2}`: `|predict_proba(x)[c] - (expected_value[c] + sum(phi[c]))| < 1e-4` (khi ở `probability` space; tương tự so với raw margin khi ở `log_odds` space).
  2. Baseline: `expected_value` khớp `f(X_bg).mean(axis=0)` trong sai số `1e-3`.
  3. Chuẩn hóa & Bảo toàn lớp: `sum_c predict_proba(x)[c] == 1.0 ± 1e-6`; ở probability space, `sum_c phi[c, i] == 0.0 ± 1e-4` với mọi đặc trưng `i`.
  4. Kiểm tra hướng đơn điệu lâm sàng (tăng `BMI: 22→40` hoặc `HighBP: 0→1` làm đổi dấu/chiều đóng góp Lớp 2 khớp chiều tăng `predict_proba(x')[2] - predict_proba(x)[2]`).
  5. **Đối chiếu độc lập:** Trên fixture 10 dòng, tương quan Pearson/Spearman giữa explainer phục vụ và tham chiếu độc lập `KernelExplainer(nsamples=2000)` đạt `> 0.98`.
  6. Xử lý an toàn đầu vào biên (float BMI, tổ hợp TE chưa từng thấy).
- **Giao thức Benchmark Độ trễ Đầu-cuối (`reports/v2/latency_benchmark.json`):**
  - Ghi rõ cấu hình máy Windows local (CPU, RAM, số thread, kích thước model, số đặc trưng, số model thành phần, `n_bg`, `nsamples`).
  - Đo trọn chuỗi yêu cầu: `validate_input → PreprocessorV2.transform → predict_proba → apply_decision_rule → explain_single_row → assemble_payload` (tách riêng cold `@st.cache_resource` load time và Streamlit UI render time).
  - Chạy `5` lần warm-up + `50` lần đo trên đa dạng hồ sơ 3 lớp, báo cáo **`p50`, `p95`, `max`**. Mục tiêu thực tế: Bậc A `p50 < 50 ms, p95 < 150 ms`; Bậc B `p50 < 250 ms, p95 < 500 ms` *(ghi nhận trade-off: ưu tiên tính đúng toán học thay vì bẻ cong thuật toán chỉ để ép mốc 150 ms!)*.

### 6.3 `ModelContext` Bất biến, `decision_rule` Đa hình & Tương thích GlucoLens

- **Một `ModelContext` bất biến duy nhất (`@dataclass(frozen=True)` trong `app/ui/state.py`):**
  - Được tải nguyên tử 1 lần theo `MODEL_VERSION=v1|v2` qua `@st.cache_resource` (mặc định giữ `"v1"` cho đến khi người dùng chấp thuận promote).
  - Gói chặt cùng nhau: `version_id`, `schema_version`, `bundle_sha256`, `bundle`, `explainer`, `shap_space`, `fairness_df`, `cluster_model`, `feature_labels`, `intended_use_notice`.
  - Mọi trang (`views.py`, `charts.py`, `components.py`) **chỉ đọc từ `ctx: ModelContext`**, cấm mở trực tiếp `models/*.joblib` hay `reports/fairness*.csv` → loại bỏ hoàn toàn rủi ro hiển thị dự đoán v2 bên cạnh bảng fairness v1!
- **Tương thích `decision_rule` đa hình & UI động:**
  - `bundle["decision_rule"]` hỗ trợ cả `{"type": "multiplier", "multipliers": [...]}` (tự động adapter từ `bundle["multipliers"]` của v1) và `{"type": "affine", "alpha": [...], "beta": [...]}` qua helper duy nhất `apply_decision_rule(proba, decision_rule)`.
  - `views.py` & `charts.py` đọc động `len(ctx.bundle["feature_names"])`, `ctx.bundle["cv_label"]`, đơn vị biểu đồ theo `ctx.shap_space` (`percentage points` vs `log-odds`), hiển thị đầy đủ cảnh báo Mục 1.6 phân biệt xác suất mô hình khảo sát với chẩn đoán y khoa, và xử lý graceful state nếu thiếu file fairness.
  - `tests/test_ui_app.py`: bảo toàn 100% assertion với `MODEL_VERSION=v1`; bổ sung `tests/test_v2_compat.py` kiểm thử cả v1 thật và v2 (bao gồm fault injection).

---

## 7. Kiến trúc Thực thi, Checkpoint & Ngân sách Lưu trữ trên Kaggle

```text
kaggle_kernels/
├── common/                          # PreprocessorV2 sync, manifest checksum, atomic checkpoint, thread caps
├── dataset_bundle/                  # Private dataset: train_indices.npy + dataset_manifest_track_a.json + common/
├── kernel_00_smoke_pilot/           # Mini-train thật 5 stack + đo tốc độ fit T4 x2 + verify manifest
├── kernel_01a_track_a_gbdt_gpu/     # CatBoost GPU + XGBoost GPU (2 GPU subprocesses, Nested 5x4)
├── kernel_01b_track_a_gbdt_cpu/     # LightGBM + CatBoost CPU CTR + Spline LR (CPU-only, 0 GPU quota!)
├── kernel_02_track_a_deep/          # Pure PyTorch: ResNet+PLR, TabM, FT-Transformer (2 GPU subprocesses)
├── kernel_03_track_a_stack/         # True Nested Calibration + Blend + Stack + Affine + Bootstrap (CPU-only)
└── kernel_04_track_b_cdc_2021/      # Track B1 (CDC 2015 3-part controlled + _LLCPWT) & Track B2 (BRFSS 2021)
```

**Mẫu `kernel-metadata.json` (chuẩn Kaggle CLI `2.2.4` offline):**
- Kernel GPU (`00`, `01a`, `02`, `04`): `"enable_gpu": true, "enable_internet": false, "machine_shape": "NvidiaTeslaT4"`.
- Kernel CPU (`01b`, `03`): `"enable_gpu": false, "enable_internet": false` *(tiết kiệm hoàn toàn GPU quota!)*.

**Giao thức Checkpoint Nguyên tử, Chống Cắt Phiên 12h & Resume:**
1. **Ngưỡng dừng mềm (`MAX_RUNTIME_SECONDS = 36,000` = 10h / 12h):** Trước khi bắt đầu mỗi `(model_family, outer_fold)`, kiểm tra thời gian đã chạy; nếu quỹ thời gian còn lại < `1.5 × pilot_fold_time`, thoát sạch (`exit code 0`) để Kaggle lưu vĩnh viễn `/kaggle/working` thành một kernel version hoàn chỉnh.
2. **Ghi nguyên tử + Manifest SHA-256:** Mọi file `.npy`/`.json` ghi vào `<path>.tmp` → `fsync()` → `os.replace()`; cập nhật `checkpoint_manifest.json` kèm SHA-256 cho từng đơn vị `(model_family, outer_fold)` đã hoàn tất.
3. **Optuna SQLite & Resume sạch:** Mỗi study lưu vào `optuna_<model>_fold<k>.db` với tên study định danh cố định. Khi cần chạy tiếp phần dở dang, mount output của lần chạy trước qua `kernel_sources` (chỉ đọc), sao chép các checkpoint đã xác thực SHA-256 (bỏ qua file lỗi) vào `/kaggle/working`, và chạy tiếp từ đơn vị chưa xong mà không lặp trial.

**Ngân sách Lưu trữ `/kaggle/working` (trần Kaggle: `20 GB`):**
- `P_in^{(k, m)}` (inner-OOF `float64`, `162,355 × 3 × 8B` × 5 folds): `~19.5 MB` / họ model → ~`200 MB` cho 10 họ.
- `P_out^{(m)}` (outer-OOF `float64`, `202,944 × 3 × 8B`): `~4.9 MB` / họ model → ~`50 MB` tổng.
- Native model parity refs (`.cbm`/`.ubj`/`.txt`): **chỉ lưu bản fold 0 & refit cuối**, tuyệt đối không lưu hàng trăm model trial Optuna → `< 250 MB` / kernel.
- Optuna SQLite DBs + logs + manifests: `< 50 MB`.
- **Tổng dung lượng bền vững mỗi kernel: `< 1.0 GB`** (`< 5%` hạn mức 20 GB).

**Sổ Đăng ký Thí nghiệm Duy nhất (Canonical Experiment Registry):**
- Mọi kernel ghi log thô riêng vào `log.csv` trong thư mục output của nó; sau khi kéo về local, `scripts/merge_experiments_v2.py` kiểm tra schema + deduplicate theo khóa `experiment_id` và hợp nhất vào file duy nhất **`reports/v2/experiments_v2.csv`** (không còn các file trùng lặp tên).

---

## 8. Phân rã Công việc & Checkpoints (`planning-and-task-breakdown`)

> **Tách bạch ước lượng:** Mỗi task ghi rõ riêng **Implementation Scope** (khối lượng viết code + test) và **Compute Runtime** (thời gian chạy Kaggle GPU/CPU). Tổng 15 task gọn, kiểm chứng độc lập, chia thành 5 Phase.

### Phase 1: Nền tảng Kaggle, Hợp đồng Dữ liệu & `PreprocessorV2`

- [ ] **Task 1: Xây dựng `kaggle_kernels/common/`, Track A Manifest & Kernel 00 (Smoke + Pilot Benchmark)**
  - **Mô tả:** Tạo utility chung (kiểm tra đủ 6 bất biến Track A manifest, atomic checkpoint + 10h soft guard, thread governance, Optuna SQLite helper), đóng gói private dataset `<username>/brfss-v2-split-indices`, và chạy **Kernel 00** thực thi mini-training thật (10k dòng) + đo pilot wall-clock cho đủ 5 stack (`CatBoost GPU`, `XGBoost GPU`, `LightGBM`, `PyTorch AMP+GradScaler` trên 2 GPU subprocesses, `Optuna` + `Spline LR`).
  - **Acceptance criteria:** `env_manifest.json` xác nhận 2×T4 (hoặc ghi nhận fallback), 5/5 stack pass mini-fit + `predict_proba` (không `NaN`), 6/6 bất biến Track A manifest khớp 100%, đo xong pilot timings; 0 đọc/in `kaggle.json`.
  - **Verification:** `kaggle kernels status` = `complete`; kiểm tra `env_manifest.json` & `uv run pytest tests/test_v2_data.py -v`.
  - **Dependencies:** None.
  - **Files:** `kaggle_kernels/common/utils.py`, `kaggle_kernels/dataset_bundle/dataset-metadata.json`, `kaggle_kernels/kernel_00_smoke_pilot/` (`kernel-metadata.json`, `smoke_test.py`), `tests/test_v2_data.py`.
  - **Scope / Runtime:** Impl `Medium (5 files)` | Compute `~0.15 GPU-hrs`.

- [ ] **Task 2: Cài đặt `PreprocessorV2` & `CrossFittedTargetEncoderV2` (`src/data_mining/features_v2.py`)**
  - **Mô tả:** Cài đặt `PreprocessorV2` (`schema_version="2.0.0"`, `MODEL_SCHEMAS_V2`, 4 nhóm `G0..G3`, 5-context `CrossFittedTargetEncoderV2`, frozen `_cat` vocab, float BMI integerization, JSON export) và helper `StratifiedGroupKFold(5)`. Không chạm `features.py` v1.
  - **Acceptance criteria:** Bảo toàn đủ 26 cột v1; parity train-vs-serving `atol=1e-12` trên fixture 21 biến; unseen/missing TE fallback chính xác về prior; 22 test v1 + unit test mới pass 100%.
  - **Verification:** `uv run pytest tests/test_v2_features.py tests/test_features.py tests/test_core.py -v` & `uv run ruff check`.
  - **Dependencies:** None *(song song Task 1)*.
  - **Files:** `src/data_mining/features_v2.py`, `tests/test_v2_features.py`.
  - **Scope / Runtime:** Impl `Medium (2 files, logic dày)` | Compute `Local < 1 min`.

- [ ] **Task 3: Bộ Kiểm toán Anti-Leakage (AST + Runtime Canary) & Nested FE Probe Verification**
  - **Mô tả:** Cài đặt `tests/test_v2_leakage.py` (AST check 0 tham chiếu `test.parquet`/`load_test_data` + runtime index-disjoint check + **label-permutation canary test** trên `D_k`) và chạy kiểm chứng tốc độ/độ ổn định cho vòng chọn nhóm đặc trưng `G0..G3` lồng bên trong `D_{-k}` (kèm đối chứng `StratifiedGroupKFold(5)` đo mức độ ghi nhớ dòng trùng).
  - **Acceptance criteria:** Label-permutation canary pass 100%; xuất `reports/v2/nested_fe_selection.json` ghi nhóm được chọn ở từng outer fold `k=1..5` (tuyệt đối không peek outer val!) và chênh lệch `StratifiedKFold` vs `StratifiedGroupKFold`.
  - **Verification:** `uv run pytest tests/test_v2_leakage.py -v`; kiểm tra JSON không có `NaN`.
  - **Dependencies:** Task 2.
  - **Files:** `src/data_mining/fe_nested_v2.py`, `tests/test_v2_leakage.py`, `reports/v2/nested_fe_selection.json`.
  - **Scope / Runtime:** Impl `Medium (3 files)` | Compute `Local/Kaggle ~10–15 min`.

#### 🚩 Checkpoint 1: Foundation, Pilot Timings & Zero-Leakage FE v2
- [ ] Kernel 00 pass đủ 5 stack thật trên T4 × 2; hiệu chỉnh lại ngân sách trial nếu pilot timings lệch dự toán.
- [ ] `PreprocessorV2` & `test_v2_leakage.py` (kể cả canary test) pass 100%; 22 test v1 xanh nguyên vẹn; `ruff` sạch.

---

### Phase 2: Track A — True Nested Cross-Fitting Đa Họ Mô hình

- [ ] **Task 4: Viết & chạy Kernel 01A (`brfss-v2-track-a-gbdt-gpu`) + Aggregator `merge_experiments_v2.py`**
  - **Mô tả:** Triển khai `run_track_a_gbdt_gpu.py` (2 GPU subprocesses: GPU 0 = `CatBoost GPU` Flat & Ordinal; GPU 1 = `XGBoost GPU` Flat, Ordinal & Hierarchical) theo đúng True Nested `5×4` (Mục 4.1), tách rõ `Tier 1 (1-seed)` và `Tier 2 (3-seed)`, atomic checkpointing + 10h soft guard. Tạo `scripts/merge_experiments_v2.py` cho sổ `reports/v2/experiments_v2.csv`.
  - **Acceptance criteria:** Xuất đủ `P_in^{(k)}` `(162k×3)` và `P_out` `(202,944×3)` qua `sanitize_proba`, `best_params_per_fold.json`, parity fixture & native refs (`.cbm`/`.ubj`), và merge vào `reports/v2/experiments_v2.csv`. Dung lượng `/kaggle/working < 1 GB`.
  - **Verification:** `kaggle kernels status` = `complete`; script local xác thực shape, post-invariants `sanitize_proba`, và so sánh `Tier 1` vs `Tier 0 (v1)`.
  - **Dependencies:** Checkpoint 1, Task 7 *(dùng `sanitize_proba` từ `decision_v2.py` hoặc đồng bộ từ `common/`)*.
  - **Files:** `kaggle_kernels/kernel_01a_track_a_gbdt_gpu/` (2 files), `scripts/merge_experiments_v2.py`.
  - **Scope / Runtime:** Impl `Medium-Large (3 files)` | Compute `~2.0 – 3.5 GPU-hrs`.

- [ ] **Task 5: Viết & chạy Kernel 01B (`brfss-v2-track-a-gbdt-cpu` — CPU-only)**
  - **Mô tả:** Triển khai `run_track_a_gbdt_cpu.py` (`enable_gpu: false`, 4 CPU cores) chạy True Nested `5×4` cho `LightGBM GBDT`, `LightGBM ExtraTrees`, `CatBoost CPU Binary Ordinal CTR` (schema `tree_catboost_cat`, tắt TE), và `Spline LogisticRegression` (schema `neural_linear`).
  - **Acceptance criteria:** Xuất đủ `P_in^{(k)}`, `P_out`, native `.txt`/`.cbm` parity refs, merge sạch vào `reports/v2/experiments_v2.csv`; tiêu thụ `0` GPU quota.
  - **Verification:** `kaggle kernels status` = `complete`; xác thực `sanitize_proba` invariants & log đầy đủ `Tier 1` và `Tier 2`.
  - **Dependencies:** Checkpoint 1 *(chạy song song Task 4)*.
  - **Files:** `kaggle_kernels/kernel_01b_track_a_gbdt_cpu/` (2 files).
  - **Scope / Runtime:** Impl `Medium (2 files)` | Compute `~2.0 – 3.5 CPU-hrs (0 GPU-hrs)`.

- [ ] **Task 6: Viết & chạy Kernel 02 (`brfss-v2-track-a-deep` — Pure PyTorch)**
  - **Mô tả:** Triển khai `run_track_a_deep.py` (GPU 0: `FT-Transformer`; GPU 1: `ResNet+PLR` & `TabM`) theo True Nested `5×4`, `fp16` matmul + `fp32` softmax/loss + `GradScaler`, thử `Standard CE`, `Logit-Adjusted CE` (trừ ngược `τ·log(π)` trước khi xuất!), và `Unconstrained Dual-BCE Ordinal`.
  - **Acceptance criteria:** 0 `NaN`/`Inf` gradient; xuất `P_in^{(k)}` & `P_out` đã hiệu chuẩn prior; đạt đầy đủ bộ 4 tiêu chí nghiệm thu DL (Nested CV Macro-F1, `PR-AUC_1 ≥ 0.0336`, `ROC-AUC ≥ 0.780`, `Balanced Log-Loss` & `ECE`); merge vào `reports/v2/experiments_v2.csv`.
  - **Verification:** Kiểm tra tải output đầy đủ, `sanitize_proba` invariants, và kiểm tra calibration của nhánh `Logit-Adjusted CE`.
  - **Dependencies:** Checkpoint 1 *(chạy song song Task 4 & 5 — chạy tuần tự nếu Kaggle giới hạn 1 phiên GPU đồng thời)*.
  - **Files:** `kaggle_kernels/kernel_02_track_a_deep/` (2 files).
  - **Scope / Runtime:** Impl `Medium-Large (2 files)` | Compute `~2.0 – 3.5 GPU-hrs`.

#### 🚩 Checkpoint 2: Hoàn tất Toàn bộ Base Models Track A
- [ ] Toàn bộ `P_in^{(k)}` và `P_out` từ Kernel 01A, 01B, 02 đã tải về `reports/v2/` và qua audit sanity.
- [ ] Sổ `reports/v2/experiments_v2.csv` ghi đủ `Tier 0`, `Tier 1 (1-seed)` và `Tier 2 (3-seed)` của tất cả họ mô hình.

---

### Phase 3: Track A — True Nested Calibration, Stacking & Quyết định Macro-F1

- [ ] **Task 7: Cài đặt `src/data_mining/decision_v2.py` & Bộ Test Lỗi Số học**
  - **Mô tả:** Cài đặt các hàm thuần toán học: `sanitize_proba`, `apply_decision_rule` (hỗ trợ `multiplier` & `affine`, validate thứ tự lớp), `fit_temperature_scaling`, `fit_vector_scaling`, `fit_dirichlet_calibration`, `optimize_affine_macro_f1` (khóa gauge, lịch damping cố định, **guard chặn dao động/phân kỳ trả về `best_theta`**, điều chuẩn $\gamma$), `cluster_aware_paired_bootstrap`, và `saerens_em_prior_adjust`.
  - **Acceptance criteria:** Pass toàn bộ failure-mode tests trong bảng Mục 3.2 (46:1 recovery, non-convergent fallback, `p_1→0` stability, clip→norm post-invariants, class-order rejection).
  - **Verification:** `uv run pytest tests/test_v2_decision.py -v` & `uv run ruff check`.
  - **Dependencies:** None *(có thể hoàn thành sớm ở Phase 1 song song Task 1–2!)*.
  - **Files:** `src/data_mining/decision_v2.py`, `tests/test_v2_decision.py`.
  - **Scope / Runtime:** Impl `Medium (2 files)` | Compute `Local < 1 min`.

- [ ] **Task 8: Chạy Kernel 03 (`brfss-v2-track-a-stack` — CPU-only) & Xuất `winning_recipe_v2.json`**
  - **Mô tả:** Thực thi True Nested Stage 2: với từng outer fold `k=1..5`, fit Calibration, SLSQP Blend, Shallow Meta-Stacker và Decision Rule (`Multiplier` vs `Affine` vs `3×3 Utility`) **duy nhất trên `P_in^{(k)}`**, áp lên `P_out^{(k)}` chưa chạm tới. Chạy Cluster-Aware Paired Bootstrap (`B=2,000`) + báo cáo 5 fold deltas, áp **Lexicographic Selection Hierarchy (Mục 3.3)**, xuất `reports/v2/winning_recipe_v2.json` đầy đủ.
  - **Acceptance criteria:** 0 sử dụng outer-OOF để fit tầng 2; xuất `stacking_results.json`, `decision_profiles.json`, `model_comparison_tiers.md` (`Tier 0 / 1 / 2 / 3`), `winning_recipe_v2.json`, và cập nhật `reports/v2/experiments_v2.csv`.
  - **Verification:** `tests/test_v2_leakage.py` pass; kiểm tra tay ma trận fold-by-fold deltas `[\Delta_1..\Delta_5]`.
  - **Dependencies:** Checkpoint 2, Task 7.
  - **Files:** `kaggle_kernels/kernel_03_track_a_stack/` (2 files), `reports/v2/winning_recipe_v2.json`, `reports/v2/stacking_results.json`.
  - **Scope / Runtime:** Impl `Medium (4 files)` | Compute `~0.3 – 0.5 CPU-hrs (0 GPU-hrs)`.

#### 🚩 Checkpoint 3: Chốt Candidate Track A v2
- [ ] Kiểm tra candidate thắng cuộc theo Lexicographic Hierarchy (Mục 3.3) — nếu không thắng chắc trên `≥ 4/5` folds & CI > 0, báo cáo trung thực và **dừng promote** thay v1!
- [ ] Review kết quả Track A với người dùng trước khi kích hoạt `test_v2_recheck` (nếu được phép) và trước khi thay đổi GlucoLens.

---

### Phase 4: Track B — CDC BRFSS 2015 Đầy đủ & Kiểm định Chuyển giao BRFSS 2021

- [ ] **Task 9: Xây dựng `src/data_mining/brfss_raw.py` (4-Tier Allowlist, Sentinel, Anthropometric Audit & Tests)**
  - **Mô tả:** Viết bộ nạp & giải mã `2015.csv` + `2015_formats.json` theo allowlist 4 tầng (`Tier 1A`, `Tier 1B`, `Tier 2A`, `Tier 2B CHCKIDNY`), giải mã `DIABETE3` (có cờ sensitivity bỏ mã `2`), kiểm toán nhân trắc (`HTM4`/`WTKG3`/`_BMI5` biên sinh lý + đối chiếu `bmi_derived`), phân loại 6 kiểu missingness (codebook routing làm bộ lọc chính, skip gap làm bảng chẩn đoán), và sinh `track_b1_split_manifest.json` độc lập.
  - **Acceptance criteria:** Pass 100% unit tests trong ma trận Mục 3.2 (chặn mọi biến cấm, sentinel edge cases, anthropometric consistency, 6 kiểu missingness).
  - **Verification:** `uv run pytest tests/test_v2_brfss_raw.py -v` & `uv run ruff check`.
  - **Dependencies:** Task 1 *(có thể chạy sớm song song Phase 2)*.
  - **Files:** `src/data_mining/brfss_raw.py`, `tests/test_v2_brfss_raw.py`.
  - **Scope / Runtime:** Impl `Medium (2 files)` | Compute `Local < 1 min`.

- [ ] **Task 10: Chạy Kernel 04A — Track B1 (CDC BRFSS 2015: 3 Thí nghiệm Trực giao + `_LLCPWT` Sensitivity)**
  - **Mô tả:** Trên `2015.csv` với `track_b1_split_manifest.json` độc lập và kiểm soát ceteris paribus (cùng họ CatBoost/XGBoost GPU native `NaN`), thực thi: (1) Hiệu ứng đặc trưng 5 bậc trên ~430k, (2) Hiệu ứng cỡ mẫu thuần túy (`R=3` lặp lấy mẫu con phân tầng `253k` trên train folds), (3) Kiểm toán selection bias complete-case + bảng đối chiếu Teboul `track_b1_reconciliation.json`, (4) Độ nhạy bỏ `DIABETE3==2`, và (5) Đánh giá có trọng số khảo sát `_LLCPWT` (`sample_weight`, ngoài `X`).
  - **Acceptance criteria:** Xuất `track_b1_split_manifest.json`, `track_b1_reconciliation.json`, `track_b1_skip_audit.csv`, `track_b1_results.csv` (có cả unweighted & `_LLCPWT`-weighted metrics), 0 biến rò rỉ trong `X`.
  - **Verification:** `kaggle kernels status` = `complete`; kiểm tra `track_b1_reconciliation.json` & merge vào `reports/v2/experiments_v2.csv`.
  - **Dependencies:** Task 9 *(độc lập với Track A — chạy song song được với Phase 2/3!)*.
  - **Files:** `kaggle_kernels/kernel_04_track_b_cdc_2021/run_track_b1_cdc2015.py`, `kernel-metadata.json`, `reports/v2/track_b1_*.{csv,json}`.
  - **Scope / Runtime:** Impl `Medium (3 files)` | Compute `~1.8 – 3.0 GPU-hrs`.

- [ ] **Task 11: Chạy Kernel 04B — Track B2 (Temporal External Validation — BRFSS 2021)**
  - **Mô tả:** Tải `julnazz/.../BRFSS2021.csv`, chạy kiểm toán 4 lớp (miền giá trị chính xác, tần suất + polarity/monotonicity, provenance manifest, prevalence + PSI/KS/SMD drift 2015→2021), áp nguyên frozen Track A v2 và v1 để xuất **kết quả Unadjusted (chính)** (Threshold-free + Frozen 2015 rule) và **Saerens EM (phân tích độ nhạy phụ dưới giả định label-shift)**.
  - **Acceptance criteria:** Pass 4/4 lớp schema audit; xuất `track_b2_provenance.json`, `track_b2_drift_audit.csv`, `track_b2_external_2021.json`; merge vào `reports/v2/experiments_v2.csv`.
  - **Verification:** Kiểm tra polarity assertions pass 100%, không báo cáo EM như bằng chứng chính.
  - **Dependencies:** Checkpoint 3, Task 7.
  - **Files:** `kaggle_kernels/kernel_04_track_b_cdc_2021/run_track_b2_2021.py`, `reports/v2/track_b2_*.{json,csv}`.
  - **Scope / Runtime:** Impl `Small-Medium (3 files)` | Compute `~0.2 – 0.4 GPU/CPU-hrs`.

#### 🚩 Checkpoint 4: Hoàn tất Track B (B1 + B2)
- [ ] Có đủ bằng chứng định lượng tách bạch đặc trưng / cỡ mẫu / selection bias / `_LLCPWT` (B1) và kiểm định ngoài 2021 không điều chỉnh + PSI (B2).

---

### Phase 5: Refit Local Authoritative, SHAP Trung thực & Tích hợp GlucoLens

- [ ] **Task 12: Viết & chạy `scripts/refit_v2_local.py` (Authoritative Local Build + Parity Audit + Manifest)**
  - **Mô tả:** Đọc `winning_recipe_v2.json`, tái dựng trọn vẹn pipeline cục bộ trong `.venv` Windows (fit `PreprocessorV2` + `K_inner=5` inner cross-fitting cho calibrator/stacker/rule + refit base model tại `T_final`), chạy `--check-parity` so với `kaggle_native_refs/` trên fixture 100 dòng, sinh `bundle_manifest` + sidecar `.manifest.json` + fail-fast loader, sinh `reports/v2/error_analysis_v2.json` & `reports/v2/fairness_analysis_v2.csv`, và (CHỈ khi người dùng duyệt ở Mục 11.2) chạy đúng 1 lần `test_v2_recheck`.
  - **Acceptance criteria:** `load_model_bundle_checked("models/final_model_bundle_v2.joblib")` pass trên `.venv` không cần `torch`; parity `MAE` được ghi nhận minh bạch; checksum mọi file v1 không đổi 1 byte.
  - **Verification:** `uv run python scripts/refit_v2_local.py --verify-only --check-parity`.
  - **Dependencies:** Checkpoint 3.
  - **Files:** `scripts/refit_v2_local.py`, `src/data_mining/bundle_v2.py`, `models/final_model_bundle_v2.joblib`, `models/final_model_bundle_v2.manifest.json`.
  - **Scope / Runtime:** Impl `Medium (4 files)` | Compute `Local ~5–20 min`.

- [ ] **Task 13: Nâng cấp `src/data_mining/explain.py` (SHAP Phân tầng Trung thực + Benchmark Độ trễ)**
  - **Mô tả:** Triển khai hợp đồng SHAP 3 bậc (Mục 6.2): Bậc A exact probability TreeSHAP (khi hỗ trợ), Bậc B end-to-end probability-space `KernelExplainer`/Permutation Shapley trên 21 biến gốc qua `pipeline.predict_proba`, Bậc C fallback Log-Odds gắn nhãn rõ `shap_space="log_odds"` nếu Bậc B vượt `p95 = 500 ms`. Tích hợp `apply_decision_rule` đa hình và script đo `reports/v2/latency_benchmark.json` (`5` warm-up + `50` timed end-to-end calls).
  - **Acceptance criteria:** Pass đủ 6 bất biến SHAP trên cả 3 lớp + tương quan `r > 0.98` với Monte Carlo reference; không bao giờ gán sai đơn vị `%` cho Log-Odds; xuất `latency_benchmark.json` đầy đủ `p50`/`p95`/`max`.
  - **Verification:** `uv run pytest tests/test_v2_explain_app.py -v -k shap`.
  - **Dependencies:** Task 12.
  - **Files:** `src/data_mining/explain.py`, `scripts/benchmark_latency_v2.py`, `reports/v2/latency_benchmark.json`.
  - **Scope / Runtime:** Impl `Medium (3 files)` | Compute `Local ~2 min`.

- [ ] **Task 14: Cập nhật GlucoLens UI (`ModelContext` Bất biến, Ranh giới Sử dụng & Biểu đồ Động)**
  - **Mô tả:** Đưa `ModelContext` bất biến vào `app/ui/state.py` (tải nguyên tử theo `MODEL_VERSION=v1|v2`, mặc định an toàn `"v1"`), bỏ mọi thao tác đọc rời rạc file fairness/model trong `views.py`/`charts.py`. Render động số lượng đặc trưng, nhãn CV, `decision_rule` (`multiplier`/`affine`), đơn vị biểu đồ theo `ctx.shap_space`, plain-language labels cho đặc trưng v2, và hiển thị ranh giới sử dụng khảo sát vs lâm sàng (Mục 1.6).
  - **Acceptance criteria:** Không trộn trạng thái giữa v1 và v2; graceful fallback nếu thiếu file fairness; 100% `tests/test_ui_app.py` v1 vẫn pass không cần nới lỏng assertion.
  - **Verification:** `uv run pytest tests/test_ui_app.py -v` & `uv run ruff check app/`.
  - **Dependencies:** Task 13.
  - **Files:** `app/ui/state.py`, `app/ui/views.py`, `app/ui/charts.py`, `app/ui/content.py`.
  - **Scope / Runtime:** Impl `Medium (4 files)` | Compute `Local < 1 min`.

- [ ] **Task 15: Kiểm thử Tương thích, Fault-Injection, Headless Smoke & Cập nhật `README.md`**
  - **Mô tả:** Hoàn thiện `tests/test_v2_compat.py` (bundle v1 thật + v2 + fault injection: sai checksum, sai schema, thiếu fairness, `NaN` proba, sai thứ tự lớp) và `tests/test_v2_explain_app.py` (AppTest end-to-end với `MODEL_VERSION=v1` và `v2`). Chạy headless Streamlit kiểm tra HTTP `200 ok`. Cập nhật bảng đối chiếu trung thực v1 vs Track A v2 vs Track B1 vs Track B2 trong `README.md`.
  - **Acceptance criteria:** `ruff format --check` = 0; `ruff check` = 0; `uv run pytest -v` pass 100% (22 test v1 + toàn bộ ma trận test v2); Streamlit headless trả `200 ok` ở cả `v1` và `v2`.
  - **Verification:** Chạy đầy đủ các lệnh cổng chất lượng Mục 3.2.
  - **Dependencies:** Task 10, Task 11, Task 14.
  - **Files:** `tests/test_v2_compat.py`, `tests/test_v2_explain_app.py`, `README.md`.
  - **Scope / Runtime:** Impl `Medium (3 files)` | Compute `Local ~2 min`.

#### 🚩 Checkpoint 5: Nghiệm thu Hoàn tất V2
- [ ] 100% Quality Gates & Failure-Mode Test Matrix (Mục 3.2) đạt xanh.
- [ ] Báo cáo đối chiếu đầy đủ `Tier 0 (v1)` vs `Tier 1/2/3 (Track A v2)` vs `Track B1` vs `Track B2 (2021)` hoàn chỉnh trong `reports/v2/experiments_v2.csv`.
- [ ] GlucoLens chạy ổn định trên cả `v1` và `v2` với `ModelContext` bất biến và SHAP trung thực đã kiểm chứng.

### 8.1 Cơ hội chạy song song (Parallelization Opportunities)

- **Song song 1 (Phase 1):** `Task 1` (Kaggle infra + Kernel 00) ∥ `Task 2` (`features_v2.py`) ∥ `Task 7` (`decision_v2.py`) ∥ `Task 9` (`brfss_raw.py`).
- **Song song 2 (sau Checkpoint 1):** `Task 4` (Kernel 01A GPU) ∥ `Task 5` (Kernel 01B CPU-only) ∥ `Task 6` (Kernel 02 Deep GPU — tuần tự sau 01A nếu Kaggle giới hạn 1 phiên GPU đồng thời) ∥ `Task 10` (Kernel 04A Track B1).
- **Song song 3 (sau Checkpoint 3):** `Task 11` (Kernel 04B Track B2) ∥ `Task 12 → 13 → 14` (Local Refit + SHAP + GlucoLens).

---

## 9. Nhật ký Kiểm định Phản biện (`doubt-driven-development` Log)

Kế hoạch này đã trải qua **2 vòng kiểm định phản biện độc lập** (đạt giới hạn an toàn trước khi chốt trình duyệt người dùng):

### 9.1 Vòng 1 — Single-Model Fresh-Context Review (12 nhóm lỗ hổng đã xử lý trong Draft 1)

| Nhóm | Lỗ hổng cốt lõi Vòng 1 phát hiện | Đã xử lý ở |
|---|---|---|
| `C1-1..2` | `shap.TreeExplainer(cb, data=bg, model_output="probability")` crash trên `.venv` (`catboost==1.2.10` + `shap==0.54.1`) & `explain.py` trả log-odds giả dạng `%` | Mục 6.2 *(tiếp tục siết chuẩn toán học ở Vòng 2 #17–19)* |
| `C1-3..5` | Cross-OS pickle + thiếu `torch` local; affine phá vỡ `explain_single_row`/`views.py`; ghi đè `features.py`/bundle v1 làm vỡ 22 test | Mục 3.1, 6.1, 6.3 |
| `C1-6..9` | 10-fold lệch cỡ train v1; `HighBP - HighChol` & `PhysHlth - MentHlth` sập giá trị; K-Means/GMM theo fold bị hoán vị ID; CatBoost GPU `max_ctr_complexity=1` & `Bayesian` bootstrap; Logit-Adjusted CE lệch thang & `fp16` NaN trên T4 | Mục 4.1, 4.2, 4.3 |
| `C1-10..12` | Denylist B1 lọt `CHCKIDNY`/`CHECKUP1`/`BPMEDS` & sentinel `+9000`/`88=0`; `vanthieu/.../2023.csv` chỉ có 18 cột nhị phân; `split_and_save` không nhận `random_state` | Mục 3.2, 5.1, 5.2 |

### 9.2 Vòng 2 — Cross-Model External Adversarial Review (Đối soát đủ 47/47 phát hiện)

Áp dụng đúng thứ tự ưu tiên phân loại của `doubt-driven-development` (`Contract misread` → `Valid + actionable` → `Valid trade-off` → `Noise`), đối chiếu từng phát hiện trực tiếp với văn bản `PLAN_v2.md` (Draft 1) và mã nguồn repo:

| Mã phát hiện | Mức | Phân loại (Reconcile) | Bản chất vấn đề & Cách hóa giải trong Rev 2 | Vị trí sửa |
|---|---|---|---|---|
| **#1** | **P0** | `Valid + actionable` | Rò rỉ tầng 2 khi fit meta-model/calibrator trên outer-OOF (base model của fold 2 từng thấy fold 1) → Thiết kế lại hoàn toàn sang **True Nested Cross-Fitting (`5 outer × 4 inner`)**, mọi học tầng 2 chỉ fit trên `P_in^{(k)}` nội bộ $D_{-k}$ | Mục 3.1, 4.1, 4.4, Task 4–8 |
| **#2** | **P0** | `Valid + actionable` | Tuyên bố quá đà về "Bayes tối ưu" của luật Affine & thiếu đảm bảo hội tụ/dao động → Gọi đúng là **Candidate Batch-Level Plug-in Optimizer**, viết rõ hàm mục tiêu có phạt $\gamma$, lịch damping cố định, guard trả về `best_theta`, kiểm chứng trên outer folds | Mục 1.2, 4.5, Task 7 |
| **#3** | **P0** | `Valid + actionable` | Mâu thuẫn split parity Track A vs Track B1 (`2015.csv`) → Tách hoàn toàn 2 hợp đồng: **Track A Manifest** vs **Track B1 Split Manifest độc lập** theo `raw_row_id`, không tuyên bố tương đương dòng 1-1 | Mục 3.2, 5.1, Task 9–10 |
| **#4** | **P0** | `Valid + actionable` | Chọn nhóm đặc trưng trên đủ 5 outer folds gây rò rỉ chọn lọc → Đưa toàn bộ chọn nhóm đặc trưng `G0..G3`, chọn họ model, calibrator & decision rule vào **bên trong từng $D_{-k}$** + ghi log độ ổn định `nested_fe_selection.json` | Mục 4.1, Task 3 |
| **#5** | **P0** | `Valid + actionable` | Thiếu đặc tả TE cho 5 ngữ cảnh nested & fallback → Hoàn thiện hợp đồng **`CrossFittedTargetEncoderV2`** (công thức m-estimate, nguồn prior, 5 ngữ cảnh, `"__MISSING__"` → prior, JSON serialization, parity `atol=1e-12`) | Mục 4.2.B, Task 2 |
| **#6** | **P1** | `Valid + actionable` | Row-level OOF bootstrap bỏ qua chồng lấn fold train & dòng trùng → Chuyển sang **Cluster-Aware Paired Bootstrap** theo `hash(21 raw features)` (`B=2,000`) + báo cáo đủ 5 fold deltas & nêu rõ giới hạn thống kê (không dùng làm chứng minh tổng quát hóa quần thể) | Mục 3.3, 4.5, Task 8 |
| **#7** | **P1** | `Valid + actionable` | 3-seed bagging lẫn với đối chiếu 1-đổi-1 v1 → Chuẩn hóa 1 cơ chế bagging cố định (`{42, 1042, 2042}` cùng $T_k$) và tách bảng báo cáo 4 tầng **`Tier 0 / 1 / 2 / 3`** | Mục 4.1, Task 4, 8 |
| **#8** | **P1** | `Valid + actionable` | Inner val early stopping & Optuna mơ hồ ("hoặc") → Chốt 1 quy trình đơn định duy nhất: `70% hpo_fit / 10% hpo_es / 20% hpo_val` không chồng lấn, `K_inner=4` (`88/12`), refit tại $T_k = \operatorname{round}(\operatorname{median}(\text{best\_iter}))$ | Mục 4.1 |
| **#9** | **P1** | `Valid + actionable` | Minh họa `0.4873`/`0.5040` giả định 3 lớp độc lập → Gắn nhãn rõ là **minh họa số học khi cố định 2 lớp còn lại**, nhấn mạnh liên kết đánh đổi 3 lớp & hạ mục tiêu thực tế thận trọng hơn | Mục 1.2, 1.3 |
| **#10** | **P1** | `Valid + actionable` | Thiếu hợp đồng feature đơn nguồn giữa train & serving → Chốt **`PreprocessorV2`** (`schema_version="2.0.0"`, JSON spec) dùng chung Kaggle/local/UI/SHAP + test parity `atol=1e-12` | Mục 4.2, Task 2 |
| **#11** | **P1** | `Valid + actionable` | So sánh `430k` vs `253k complete-case` lẫn cỡ mẫu với selection bias → Tách thành **3 thí nghiệm trực giao**: (1) đặc trưng trên cùng ~430k, (2) cỡ mẫu thuần túy qua `R=3` lặp lấy mẫu con `253k` từ cùng quần thể, (3) kiểm toán selection bias complete-case riêng | Mục 5.1, Task 10 |
| **#12, #37** | **P1/P2** | `Valid + actionable` | Quy tắc tự động xóa cột theo missingness gap `> 15 pp` sai về ngữ nghĩa skip-pattern → Đổi sang **kiểm toán 2 lớp**: Codebook routing & 6 loại missingness là bộ lọc chính; missingness gap chỉ xuất bảng chẩn đoán `track_b1_skip_audit.csv` | Mục 5.1, Task 9 |
| **#13** | **P1** | `Valid + actionable` | Saerens EM giả định label-shift chưa chứng minh → Đặt **Unadjusted External Evaluation** làm kết quả chính của Track B2, đo PSI/KS/SMD drift $P(X)$, và hạ Saerens EM thành **phân tích độ nhạy phụ** | Mục 5.2, Task 11 |
| **#14** | **P1** | `Valid + actionable` | Audit BRFSS 2021 chỉ dựa trên dải prevalence dễ bỏ sót lỗi đảo mã → Nâng lên **audit 4 lớp**: miền giá trị chính xác, tần suất + **polarity/monotonicity check**, provenance, và prevalence phụ | Mục 3.2, 5.2, Task 11 |
| **#15** | **P1** | `Valid + actionable` | Xử lý `_cat` của CatBoost chưa nhất quán giữa các model → Tạo **`MODEL_SCHEMAS_V2`** (`tree_numeric` vs `tree_catboost_cat` tắt TE, 7 cột `_cat` cố định với `frozen_vocab`) | Mục 4.2.A |
| **#16** | **P1** | `Valid + actionable` | Ratchet nhiều sàn cứng dễ mâu thuẫn & thiếu luật hòa → Xây dựng **Lexicographic Selection Hierarchy** 4 tầng (sàn không thoái lui vs v1 winner `0.7800/0.0340` → Macro-F1 → biên độ phức tạp trên `≥ 4/5` folds → tie-breaker `PR-AUC_1 > ROC-AUC > Balanced Log-Loss > đơn giản`) | Mục 3.3 |
| **#17** | **P1** | `Valid + actionable` | Tuyên bố "exact probability margin-to-prob Shapley scaling" trên softmax phi tuyến là sai toán học → **Xóa bỏ hoàn toàn**; thay bằng **hợp đồng SHAP 3 bậc trung thực** (Bậc A exact probability TreeSHAP; Bậc B end-to-end probability-space `KernelExplainer` trên 21 biến gốc; Bậc C fallback Log-Odds gắn nhãn rõ `shap_space="log_odds"`, cấm nhân `100`!) | Mục 6.2, Task 13 |
| **#18** | **P1** | `Valid + actionable` | Kiểm tra additivity `< 1e-4` chưa đủ chặn lỗi baseline/thứ tự lớp/phân bổ sai → Nâng lên **6 bất biến SHAP trên cả 3 lớp** + đối chiếu độc lập `r > 0.98` với `KernelExplainer(nsamples=2000)` | Mục 3.2, 6.2, Task 13 |
| **#19** | **P1** | `Valid + actionable` + `Valid trade-off` | Mục tiêu `150 ms` thiếu giao thức benchmark & mâu thuẫn với yêu cầu probability-space SHAP cho CatBoost/ensemble → Định nghĩa đầy đủ giao thức benchmark end-to-end (`5` warm-up + `50` timed, `p50`/`p95`/`max` lưu `latency_benchmark.json`) và ghi nhận trade-off nới ngân sách Bậc B lên `p50 < 250 ms, p95 < 500 ms` (fallback Log-Odds nếu vượt) để giữ tính đúng toán học | Mục 6.2, Task 13 |
| **#20, #21** | **P1** | `Valid + actionable` | Local refit từ `best_params.json` không đủ tái tạo stack/TE/calibration & vai trò native files mơ hồ → Chốt **1 chiến lược duy nhất**: `refit_v2_local.py` build authoritative local bundle từ `winning_recipe_v2.json` đầy đủ (kèm inner cross-fitting cục bộ), còn Kaggle native exports giữ chỉ-đọc trong `kaggle_native_refs/` cho `--check-parity` trên fixture 100 dòng | Mục 6.1, Task 12 |
| **#22** | **P1** | `Valid + actionable` | Biến `MODEL_VERSION` gây nguy cơ split-brain giữa dự đoán v2 và fairness v1 → Gói toàn bộ vào dataclass bất biến **`ModelContext`** duy nhất qua `@st.cache_resource` | Mục 6.3, Task 14 |
| **#23, #45** | **P1/P2** | `Contract misread` (một phần) + `Valid + actionable` | Repo thực tế đã có 22 test v1 phủ nhiều module, nhưng chỉ giữ 22 test v1 hoàn toàn không phủ chế độ lỗi mới của v2 → Bổ sung **Ma trận Kiểm thử Chế độ Lỗi theo Thành phần** & `tests/test_v2_compat.py` (kiểm thử bundle v1 thật + v2 + fault injection) | Mục 3.2, 6.3, Task 15 |
| **#24** | **P1** | `Valid + actionable` | Thiếu hợp đồng toàn vẹn bundle & schema migration → Thêm `bundle_manifest`, sidecar `.manifest.json` (SHA-256), `schema_version`, `feature_schema_hash`, và **fail-fast loader** | Mục 6.1, Task 12 |
| **#25, #30** | **P2** | `Valid + actionable` | Lịch 2-GPU mâu thuẫn giữa 2 phiên kernel vs 2 subprocess & phân bổ CPU thread chưa kín → Làm rõ mỗi kernel nhận 2×T4 độc lập, `CUDA_VISIBLE_DEVICES=0/1` chỉ dùng cho 2 subprocess trong cùng 1 kernel (có fallback 1 GPU), khóa đủ 4 biến env BLAS/OMP + tham số từng thư viện, tách CPU-heavy sang **Kernel 01B CPU-only** | Mục 4.3, 7 |
| **#26** | **P2** | `Valid + actionable` | Dự toán `45–75 phút` phi thực tế cho ma trận thí nghiệm → Lập **Bảng Dự toán Số lần Fit & Thời gian Thực tế** (`~6.2–10.7 GPU-hrs` tổng, tách `01A GPU` / `01B CPU-only` / `03 CPU-only`) hiệu chỉnh bằng **Kernel 00 Pilot Benchmark** | Mục 4.3, Task 1, 4–6 |
| **#27** | **P2** | `Valid + actionable` | Checkpointing chưa chống được cắt phiên 12h & hỏng file → Chuẩn hóa **ngưỡng dừng mềm 10h (`36,000s`)**, ghi nguyên tử `.tmp → fsync → os.replace`, `checkpoint_manifest.json` SHA-256, Optuna SQLite & resume qua `kernel_sources` | Mục 7, Task 1 |
| **#28** | **P2** | `Valid + actionable` | Smoke test chỉ in version không chứng minh khả năng chạy offline cùng nhau → Nâng cấp **Kernel 00** chạy mini-train + `predict_proba` thật trên 10k dòng cho cả 5 stack (`CatBoost GPU`, `XGBoost GPU`, `LGBM`, `PyTorch AMP+GradScaler` trên 2 GPU, `Optuna`) | Mục 4.3, Task 1 |
| **#29** | **P2** | `Valid + actionable` | Thiếu ngân sách lưu trữ `/kaggle/working` (`20 GB`) → Lập **Ngân sách Lưu trữ chi tiết (`< 1.0 GB`/kernel)** & quy tắc không lưu model các trial Optuna | Mục 7 |
| **#31** | **P2** | `Valid + actionable` | `POORHLTH`, `DECIDE`, `DIFFDRES`, `DIFFALON` có thể là hậu quả của bệnh tiểu đường chứ không thuần tiền chẩn đoán → Tách thành **`Tier 1A`** (nhân khẩu/nhân trắc/lối sống) vs **`Tier 1B`** (chức năng đồng thời) và ghi rõ bản chất cắt ngang của BRFSS | Mục 5.1 |
| **#32** | **P2** | `Valid + actionable` | Ánh xạ `DIABETE3` thiếu nguyên văn codebook & lý do gộp thai kỳ (`2→0`) → Trích đủ định nghĩa CDC 2015, bổ sung **kiểm tra độ nhạy bỏ mã 2** và bảng đối chiếu `track_b1_reconciliation.json` vs Teboul | Mục 5.1, Task 9–10 |
| **#33** | **P2** | `Valid + actionable` | Thiếu kiểm toán biên phi sinh lý & nhất quán `HTM4`/`WTKG3`/`_BMI5` → Bổ sung biên sinh lý (`[91,244]` cm, `[23,295]` kg, `[12,70]` BMI), kiểm tra sentinel `9999/99999` và kiểm toán `|bmi_derived - _BMI5/100| < 0.5` | Mục 5.1, Task 9 |
| **#34** | **P2** | `Valid + actionable` | Gộp `Income` `9–11→8` gây hiểu nhầm tương đương kinh tế 2015–2021 → Gọi đúng là **Nominal Bracket Schema Alignment (`≥ $75k`)**, không tương đương sức mua thực, và log tỷ lệ dòng bị ảnh hưởng | Mục 5.2 |
| **#35** | **P2** | `Valid + actionable` + `Valid trade-off` | Xuất xứ & mức độ độc lập của `BRFSS2021.csv` chưa được lập hồ sơ → Ghi `track_b2_provenance.json` đầy đủ & công khai trade-off: dùng bản phái sinh cộng đồng (`julnazz`) nên kiểm chứng chuyển giao theo thời gian dưới cùng định nghĩa đặc trưng, không thay thế kiểm định trên file gốc CDC XPT | Mục 5.2, Task 11 |
| **#36** | **P2** | `Valid + actionable` + `Valid trade-off` | Chưa xét thiết kế khảo sát phức hợp BRFSS (`_LLCPWT`) → Bổ sung **đánh giá độ nhạy có trọng số `_LLCPWT`** trên Track B1; ghi nhận trade-off bắt buộc với Track A & B2 (file CSV gốc không còn `_LLCPWT`) và nêu rõ metric không trọng số là ước lượng trên mẫu khảo sát | Mục 5.1, Task 10 |
| **#38** | **P2** | `Valid + actionable` | Nguy cơ lẫn chính sách xử lý missing giữa các nhóm biến Track B1 → Khóa chặt kiểm soát **ceteris paribus** (cùng họ GBDT GPU native `NaN`, cùng split, cùng HPO budget & decision rule) | Mục 5.1, Task 10 |
| **#39** | **P2** | `Valid + actionable` | Anti-leakage chỉ tìm chuỗi tĩnh dễ bị lọt → Nâng lên **AST check + Runtime index/hash provenance + Label-Permutation Canary Test** trên `D_k` | Mục 3.2, Task 3 |
| **#40** | **P2** | `Valid + actionable` | Chỉ hash `train_indices`/`test_indices` không bảo vệ file CSV & thứ tự dòng → Mở rộng thành **6 bất biến Track A Dataset Manifest** (kể cả CSV SHA-256 `a971809d0786d2d7`, số dòng, schema hash, phân bố nhãn, checksum dòng đầu/cuối) | Mục 3.2, Task 1 |
| **#41** | **P2** | `Valid + actionable` | Mâu thuẫn thứ tự clip `[1e-6, 1]` vs chuẩn hóa tổng hàng `= 1.0` → Định nghĩa đơn định **`sanitize_proba` (clip trước, renorm sau)** kèm post-invariant chính xác `≥ eps / (1 + 3*eps)` | Mục 4.4, Task 7 |
| **#42** | **P2** | `Valid + actionable` | Tiêu chí nghiệm thu Deep Learning (`ROC-AUC > 0.775`) quá yếu so với mục tiêu Macro-F1 → Nâng lên đủ 4 tiêu chí (Nested Macro-F1, `PR-AUC_1 ≥ 0.0336`, `ROC-AUC ≥ 0.780`, `Balanced Log-Loss` & `ECE`, + `NN Inclusion Margin`) | Mục 4.3, Task 6 |
| **#43** | **P2** | `Valid + actionable` | Nhiều tên file CSV log thí nghiệm không nhất quán → Hợp nhất về **1 sổ đăng ký duy nhất `reports/v2/experiments_v2.csv`** qua `scripts/merge_experiments_v2.py` | Mục 3.1, 3.2, 7, Task 4 |
| **#44** | **P2** | `Valid + actionable` | Đánh giá độ lớn task (`Small`) quá thấp so với độ phức tạp → Tách từ 12 thành **15 task** gọn hơn và tách riêng **Implementation Scope** vs **Compute Runtime** | Mục 8 |
| **#46** | **P2** | `Valid + actionable` | Thiếu giới hạn mục đích sử dụng của GlucoLens → Bổ sung **Mục 1.6 (Intended Use & Clinical Boundaries)** phân tách rạch ròi trạng thái tự khai khảo sát vs chẩn đoán y khoa & buộc hiển thị trên UI | Mục 1.6, 6.3, Task 14 |
| **#47** | **P2** | `Valid + actionable` | Cổng phê duyệt chưa tách phê duyệt phương pháp luận khoa học khỏi phê duyệt triển khai → Tách Mục 11 thành **11.1 Phê duyệt Phương pháp luận** và **11.2 Phê duyệt Triển khai & Vận hành** | Mục 11 |

---

## 10. Bảng Rủi ro & Phương án Dự phòng

| Rủi ro | Mức độ | Dấu hiệu nhận biết | Phương án dự phòng |
|---|---|---|---|
| Phiên Kaggle GPU vượt 10h hoặc giới hạn 1 phiên GPU đồng thời | Cao | Pilot time ở Kernel 00 dự báo tổng > 9h | Áp dụng ngưỡng dừng mềm 10h + resume qua `kernel_sources`; chạy tuần tự `01A → 02 → 04` (giữ `01B` & `03` chạy CPU-only `0 GPU-hrs` song song) |
| `Macro-F1` Track A chạm trần ~`0.472–0.478` dù tối ưu đúng chuẩn Nested | Trung bình | `ROC-AUC`/`PR-AUC_1` tăng nhưng `F1_1` vẫn `~0.06–0.08` | Báo cáo trung thực trần Bayes do xung đột nhãn `6.42%` & thiếu xét nghiệm sinh hóa; tuyệt đối không hạ tiêu chuẩn chống rò rỉ hay bẻ cong metric; chuyển trọng tâm phân tích sang kết quả Track B1 & B2 |
| End-to-end probability-space KernelSHAP (Bậc B) vượt `p95 = 500 ms` cho CatBoost/ensemble | Trung bình | `latency_benchmark.json` báo `p95 > 500 ms` | Giảm `n_bg`/`nsamples` nếu vẫn giữ `r > 0.98` với Monte Carlo reference; nếu vẫn vượt ngưỡng, tự động chuyển Bậc C (native CatBoost TreeSHAP **gắn nhãn công khai `log-odds`**, tuyệt đối không giả dạng `%`) |
| Lệch xác suất giữa Kaggle GPU và bản local CPU refit | Trung bình | `--check-parity` báo `MAE > 0.005` trên fixture 100 dòng | Kiểm tra khác biệt phiên bản thư viện / `border_count=254` / CPU-vs-GPU histogram; ghi nhận chênh lệch vào `winning_recipe_v2.json` và chỉ promote theo hiệu năng đo được của bản local refit |
| `test.parquet` bị xem lại nhiều lần gây ô nhiễm đánh giá | Cao | Cám dỗ chỉnh ngưỡng sau khi thấy kết quả `test_v2_recheck` | Khóa cứng `test.parquet` khỏi mọi pipeline phát triển (`test_v2_leakage.py` AST + runtime); dùng **Track B2 (BRFSS 2021)** làm trọng tài độc lập |
| Cột trong `2015.csv` khác tên hoặc khác mã với `2015_formats.json` | Thấp | Unit/schema assert ở Task 9/10 fail | Đọc header 1 dòng đầu + kiểm tra value frequencies từ `2015_formats.json`, sửa mapping trước khi chạy Track B1 |

---

## 11. Cổng Phê duyệt Hai Tầng Trước Khi Triển khai (Approval Gates)

*Theo khuyến nghị phản biện #47, quyết định phê duyệt được tách thành 2 tầng độc lập — tôi sẽ **chưa viết mã hay đẩy kernel** cho tới khi nhận được xác nhận từ bạn:*

### 11.1 Phê duyệt Phương pháp luận Khoa học (Methodological Approval)

1. **Kiến trúc True Nested Cross-Fitting (`5 outer × 4 inner`) & Ngân sách GPU (`~6.2–10.7 GPU-hrs`):** Bạn đồng ý đánh đổi giảm nhẹ số trial Optuna thô mỗi fold để đổi lấy quy trình lồng kín hoàn toàn (chọn đặc trưng, HPO, inner cross-fitting, calibration, stacking, decision rule đều cô lập khỏi outer fold $D_k$, cộng thêm tách Kernel 01B/03 sang CPU-only để tiết kiệm GPU quota)?
2. **Thiết kế Track B1 (`DIABETE3` & `_LLCPWT`):** Bạn đồng ý gộp `DIABETE3 == 2` (tiểu đường thai kỳ) vào Lớp `0` để đồng bộ định nghĩa Teboul *(kèm chạy độ nhạy loại bỏ mã `2`)*, tách 4 tầng đặc trưng (`1A / 1B / 2A / 2B`), và báo cáo thêm độ nhạy có trọng số khảo sát `_LLCPWT`?
3. **Khung Diễn giải Track B2 (BRFSS 2021):** Bạn đồng ý định vị `julnazz/.../BRFSS2021.csv` là kiểm định chuyển giao theo thời gian trên bản phái sinh cộng đồng, lấy kết quả **không điều chỉnh (Unadjusted)** làm chính và coi **Saerens EM** là phân tích độ nhạy phụ?
4. **Quy tắc Quyết định & Hợp đồng SHAP Trung thực:** Bạn đồng ý xem luật Affine là bộ tối ưu ứng viên cấp batch (chỉ giữ nếu vượt Multiplier `+0.0020` ở `≥ 4/5` folds) và chấp nhận hợp đồng SHAP 3 bậc (ưu tiên probability-space SHAP chuẩn toán học với `p95 ≤ 500 ms`, hoặc fallback Log-Odds gắn nhãn rõ đơn vị — tuyệt đối không quy đổi giả sang `%`)?

### 11.2 Phê duyệt Triển khai & Vận hành (Implementation Approval)

1. **Chính sách với `test.parquet`:** Giữ khóa kín vĩnh viễn `test.parquet` (chỉ dùng Nested CV + BRFSS 2021), hay cho phép chạy đúng **1 lần duy nhất `test_v2_recheck`** ở Task 12 để so trực tiếp với `0.4683` của v1 *(ghi chú minh bạch là tái kiểm tra)*?
2. **Mặc định trên GlucoLens:** Giữ `MODEL_VERSION=v1` làm mặc định và chuyển sang `v2` bằng biến môi trường, hay tự động đổi mặc định sang `v2` nếu (và chỉ nếu) vượt qua đầy đủ **Lexicographic Selection Hierarchy (Mục 3.3)**?
3. **Lệnh khởi chạy:** Xác nhận bạn phê duyệt `docs/PLAN_v2.md` (Rev 2) để bắt đầu **Phase 1 (Task 1, 2, 7, 9 song song)** ở lượt tiếp theo.
