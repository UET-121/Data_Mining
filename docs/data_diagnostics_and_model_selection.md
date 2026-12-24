# Phân tích cấu trúc dữ liệu & Định hướng lựa chọn mô hình (V2 Diagnostics)

Tài liệu này tổng hợp các kết quả phân tích định lượng được sinh tái lập trên toàn bộ nguồn dữ liệu hiện có (Track A, Track B1, Track B2, BRFSS Extended 5 năm, **NHANES 2005–2023 (8 chu kỳ + OGTT)**, và **NHIS Sample Adult 2019–2024**), nhằm giải thích trần hiệu năng (~0.66–0.71 Binary Macro-F1 / ~0.79–0.83 ROC-AUC) và đề xuất kiến trúc mô hình phù hợp nhất dựa trên bằng chứng thực nghiệm.

## 1. Cách tái lập

```bash
# 1. Tải & xác minh nguồn mở rộng tiền tiểu đường (kèm manifest SHA-256)
uv run python scripts/download_nhanes.py --write-manifest
uv run python scripts/download_nhis.py --write-manifest

# 2. Chuẩn hóa & kiểm định độc lập NHANES (8 chu kỳ) và NHIS (6 năm, GroupCV theo HHX)
uv run python scripts/run_nhanes_validation.py
uv run python scripts/run_nhis_validation.py

# 3. Phân tích tổng hợp đa nguồn (label, distance, correlation, 8-model probe & biểu đồ)
uv run python scripts/analyze_data_structure_and_models.py
```

### Đầu ra được sinh tự động
- **Báo cáo tổng hợp đa nguồn (`reports/v2/eda/`):**
  - [label_distance_corr_summary.json](../reports/v2/eda/label_distance_corr_summary.json)
  - [label_distribution_audit.csv](../reports/v2/eda/label_distribution_audit.csv)
  - [distance_geometry_audit.csv](../reports/v2/eda/distance_geometry_audit.csv)
  - [feature_correlation_mi_vif.csv](../reports/v2/eda/feature_correlation_mi_vif.csv)
  - [feature_distribution_profile.csv](../reports/v2/eda/feature_distribution_profile.csv)
  - [proportional_odds_audit.csv](../reports/v2/eda/proportional_odds_audit.csv)
  - [model_family_probe.csv](../reports/v2/eda/model_family_probe.csv)
- **Kiểm định NHANES 2005–2023 (`reports/v2/nhanes/`):**
  - [nhanes_validation_summary.json](../reports/v2/nhanes/nhanes_validation_summary.json)
  - [undiagnosed_rates_by_cycle.csv](../reports/v2/nhanes/undiagnosed_rates_by_cycle.csv)
  - [nhanes_signal_ceiling.csv](../reports/v2/nhanes/nhanes_signal_ceiling.csv)
- **Kiểm định NHIS 2019–2024 (`reports/v2/nhis/`):**
  - [nhis_validation_summary.json](../reports/v2/nhis/nhis_validation_summary.json)
  - [nhis_yearly_distribution.csv](../reports/v2/nhis/nhis_yearly_distribution.csv)
  - [nhis_feature_separability.csv](../reports/v2/nhis/nhis_feature_separability.csv)
  - [nhis_model_probe.csv](../reports/v2/nhis/nhis_model_probe.csv)
- **Biểu đồ trực quan (`reports/v2/figures/`):**
  - [data_label_and_noise_audit.png](../reports/v2/figures/data_label_and_noise_audit.png)
  - [data_distance_and_overlap.png](../reports/v2/figures/data_distance_and_overlap.png)
  - [data_correlation_and_structure.png](../reports/v2/figures/data_correlation_and_structure.png)
  - [model_selection_diagnostics.png](../reports/v2/figures/model_selection_diagnostics.png)
  - [nhanes_self_report_vs_lab.png](../reports/v2/figures/nhanes_self_report_vs_lab.png)
  - [nhanes_signal_ceiling.png](../reports/v2/figures/nhanes_signal_ceiling.png)
  - [nhis_overview_and_separability.png](../reports/v2/figures/nhis_overview_and_separability.png)

*(Ghi chú: BRFSS năm chẵn 2012–2024 không được gộp theo khuyến nghị trong [extended_data_sources.md](./extended_data_sources.md) vì thiếu 5/21 biến lõi quan trọng, đặc biệt là `HighBP` và `HighChol`; KNHANES và WHO STEPS cần đăng ký/duyệt ngoài.)*

---

## 2. Tóm tắt bằng chứng định lượng (Đa nguồn)

### 2.1. Nhãn, mất cân bằng & nhiễu nhãn (Label Noise)

| Tập dữ liệu | Loại nhãn | Số dòng ($N$) | Class 0 | Class 1 (Pre) | Class 2 (Diab) | Tỉ lệ `0 : 1 : 2` | $H(Y)$ (bits) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Track A** (BRFSS 2015, 21 feat) | Tự khai | 253,680 | 84.24% | **1.83%** (4,631) | 13.93% | `46.15 : 1 : 7.63` | 0.7100 |
| **Track B1** (CDC 2015, 45 feat) | Tự khai | 440,439 | 85.25% | **1.75%** (7,690) | 13.00% | `48.83 : 1 : 7.45` | 0.6808 |
| **Track B2** (BRFSS 2021, 21 feat) | Tự khai | 236,378 | 83.42% | **2.38%** (5,619) | 14.20% | `35.09 : 1 : 5.97` | 0.7463 |
| **BRFSS Extended** (5 năm) | Tự khai | 2,292,620 | 84.86% | **1.95%** (44,731) | 13.19% | `43.50 : 1 : 6.76` | 0.6972 |
| **NHIS 2019–2024** (`adult19..24`) | Tự khai (`DIBEV_A=2 & PREDIB_A=1`) | 182,548 | 79.91% | **9.25%** (16,886) | 10.84% | `8.64 : 1 : 1.17` | 0.9238 |
| **NHANES Self (2005–2023)** | Tự khai | 53,216 | 78.47% | **8.83%** (4,698) | 12.70% | `8.89 : 1 : 1.44` | 0.9618 |
| **NHANES HbA1c (2005–2023)** | Xét nghiệm ADA | 47,557 | 59.49% | **23.37%** (11,112) | 17.14% | `2.55 : 1 : 0.73` | 1.3720 |

- **Nhiễu xung đột tuyệt đối trên Track A:** `1,834` hồ sơ (`6,120` dòng = `2.41%` toàn tập) có **giống hệt 100% 21 feature** nhưng nhãn khác nhau (sai số Bayes tối thiểu bên trong nhóm xung đột là `31.78%`).
- **Nhiễu tự khai báo qua 18 năm trên NHANES 2005–2023 (8 chu kỳ, `54,133` người lớn):**
  - Tổng hợp (gán trọng số chuẩn hóa theo độ dài chu kỳ NCHS): **81.42% (unweighted) / 80.06% (weighted)** ca tiền tiểu đường theo HbA1c tự khai là `Class 0`; với chuẩn kết hợp **HbA1c + FPG**, tỷ lệ bỏ sót lên tới **86.71% / 87.39%**.
  - Dù nhận thức tiền tiểu đường tăng dần từ **9.68%** (2005–2006) lên **34.62%** (2021–2023), nhãn tự khai `Class 0` vẫn chứa **24.7%** người tiền tiểu đường và **2.2%** tiểu đường thực tế (còn nhãn tự khai `Class 1` có **37.5%** bình thường theo HbA1c).
  - **Nhãn OGTT tách riêng (2005–2016, `18,146` người có đủ HbA1c+FPG+OGTT):** ghi nhận **5,671** ca tiền tiểu đường theo 3 tiêu chí ADA và phát hiện đúng **406** ca *chỉ* bị tiền tiểu đường qua OGTT (`140–199 mg/dL`) dù HbA1c và FPG đều bình thường.
- **Lưu ý rò rỉ theo hộ gia đình trên NHIS:** Phát hiện **14,447 hộ `HHX`** trùng giữa 2019 và 2020 (`14,393` dòng hợp lệ ở năm 2020 là hộ phỏng vấn lại). Toàn bộ đánh giá trên NHIS đều dùng `StratifiedGroupKFold(groups=HHX)`.

### 2.2. Khoảng cách hình học & Trần Bayes (Mahalanobis)

| Không gian đặc trưng | $D_M(0, 1)$ | $D_M(1, 2)$ | $D_M(0, 2)$ | $D_M(0, \{1,2\})$ | Trần AUC $\Phi(D_M/\sqrt{2})$ | Trần Binary Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Track A Raw (21 feat) | 0.929 | 0.497 | 1.297 | 1.249 | 0.8115 | 0.6920 |
| Track A `PreprocessorV2` (`G0+G1+G2`, 35 feat) | 0.948 | 0.571 | 1.366 | 1.312 | 0.8232 | 0.7021 |
| BRFSS Ext Clean excl. Tier2B (41 feat) | 0.948 | 0.575 | 1.351 | 1.293 | 0.8196 | 0.6990 |
| BRFSS Ext Clean incl. Tier2B (42 feat) | 0.948 | 0.611 | 1.370 | 1.307 | 0.8224 | 0.7014 |
| **NHIS 2019–2024** (26 feat, **9.25% C1**) | **1.027** | **0.676** | **1.520** | **1.272** | **0.8158** | **0.6957** |
| NHANES Lab: 5 Survey vars | 0.919 | 0.777 | 1.646 | 1.131 | 0.7881 | 0.6725 |
| NHANES Lab: + `WaistHeightRatio` | 0.933 | 0.833 | 1.708 | 1.158 | 0.7937 | 0.6770 |
| NHANES Lab: **+ `FPG_mgdl`** | **1.048** | **2.021** | **2.880** | **1.552** | **0.8638** | **0.7407** |
| NHANES Lab: **+ `FPG_mgdl` + `OGTT_mgdl`** | **1.260** | **2.897** | **3.931** | **1.651** | **0.8785** | **0.7560** |

### 2.3. Tác động thực tế khi tăng tỷ lệ Lớp 1 từ `1.83%` → `9.25%` → `23.37%`

Đây là phát hiện quan trọng nhất sau khi bổ sung **NHIS 2019–2024** và **NHANES 2005–2023**:

| Chỉ số | BRFSS Track A (`1.83%` C1) | NHIS 2019–2024 (`9.25%` C1) | NHANES HbA1c (`23.37%` C1) | NHANES + `FPG` |
|---|---:|---:|---:|---:|
| **PR-AUC Class 1** *(phụ thuộc prior)* | 0.039 | **0.1979** (×5.1) | **0.3559** (×9.1) | **0.4442** |
| **3-class OvR-AUC** *(khảo sát)* | 0.7893 | 0.8049 | 0.7821 | **0.8573** |
| **Binary ROC-AUC (`0 vs {1,2}`)** | 0.8244 | 0.8263 | — | — |
| **Balanced k-NN 1:1:1 purity của C1** | 35.8% | **36.3%** | — | — |
| **Silhouette C1 (`% âm`)** | -0.0369 (86.8%) | **-0.0366 (79.6%)** | — | — |
| **Proportional-Odds Cosine** | 0.9988 | **0.9677** | — | — |
| **Shallow LGBM vs Deep LGBM** | `d=4` **thắng** `d=6` | `d=4` **thắng** `d=6` | — | — |

> **Kết luận cốt lõi:** Tăng số ca và tỷ lệ Lớp 1 giúp **ổn định phương sai, cải thiện hiệu chỉnh xác suất và tăng mạnh PR-AUC theo prior**, nhưng **không làm thay đổi độ chồng lấn hình học của câu hỏi khảo sát** (k-NN cân bằng của Lớp 1 vẫn quanh ~36% so với ngẫu nhiên 33.3%, và ROC-AUC nhị phân vẫn chặn quanh **~0.82–0.83**). Bước nhảy thực sự về tách lớp (`Macro-F1: 0.5366 → 0.6749`, `OvR-AUC: 0.7750 → 0.8573`, $D_M(1,2): 0.83 → 2.02$, và lên tới `2.90` khi thêm OGTT) **chỉ đến từ chỉ số xét nghiệm máu**.

### 2.4. Tương quan, đa cộng tuyến & phân phối (Track A)
- `GenHlth` mạnh nhất nhưng chỉ đạt `|r| = 0.3026`, `MI = 9.38% H(Y)`, `AUC 0 vs {1,2} = 0.7250` và `AUC 1 vs 2 = 0.5835`. Tổng $R^2$ tuyến tính của cả 21 feature là `17.26%` (Effective Rank PCA = `18.08 / 21`, Max VIF = `1.796`).
- Nhiều biến `PreprocessorV2` (`G0+G1+G2`) đa cộng tuyến cao với biến gốc (`BP_Chol_State–HighBP = 0.924`, `BMI_Category–BMI = 0.917`, `Age_Group–Age = 0.913`, `BMI_x_GenHlth–GenHlth = 0.874`), giải thích lý do `G0` thắng 4/5 fold trong [nested_fe_selection.json](../reports/v2/nested_fe_selection.json).
- `MentHlth` (`69.3%` số 0, skew `+2.73`), `PhysHlth` (`63.2%` số 0, skew `+2.21`), `BMI` (skew `+2.12`, kurtosis `10.99`) → cần `Spline` hoặc `log1p + StandardScaler` cho mô hình tuyến tính/neural.

---

## 3. Phân rã thực nghiệm 8 họ mô hình

### 3.1. Track A (`train → test`, 21 feature gốc)

| Mô hình | OvR-AUC | PR-AUC (C1) | PR-AUC (C2) | LogLoss | Bin-AUC | Bin Macro-F1 (ngưỡng) | Bin Pos-F1 | Brier | ECE | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Linear (Multinomial LR) | 0.7808 | 0.0365 | 0.3989 | 0.4023 | 0.8152 | 0.6782 (0.27) | 0.4789 | 0.1090 | 0.0148 | 0.73 |
| 2. Additive Spline LR | 0.7867 | **0.0398** | 0.4220 | 0.3963 | 0.8207 | 0.6843 (0.30) | 0.4879 | 0.1069 | 0.0090 | 6.40 |
| 3. LGBM Stumps (depth=1) | 0.7857 | 0.0393 | 0.4203 | 0.3969 | 0.8201 | 0.6844 (0.28) | 0.4875 | 0.1070 | 0.0083 | 1.87 |
| 4. LGBM Shallow (depth=4) | 0.7875 | 0.0377 | 0.4325 | 0.3932 | 0.8243 | 0.6870 (0.29) | 0.4925 | **0.1059** | 0.0024 | 3.63 |
| 5. LGBM Deep (depth=6) | 0.7836 | 0.0353 | 0.4302 | 0.3946 | 0.8234 | 0.6872 (0.30) | 0.4917 | 0.1062 | 0.0037 | 3.84 |
| 6. Ordinal LGBM (depth=4) | 0.7715 | 0.0317 | **0.4326** | 0.4033 | 0.8240 | 0.6869 (0.30) | **0.4930** | 0.1060 | **0.0023** | 2.16 |
| 7. MLP (64-32, scaled) | 0.7847 | 0.0358 | 0.4270 | 0.3953 | 0.8225 | 0.6870 (0.31) | 0.4900 | 0.1064 | 0.0056 | 5.98 |
| **8. Diverse Blend (L4+Spl+MLP)** | **0.7893** | 0.0391 | 0.4321 | **0.3930** | **0.8244** | **0.6877 (0.29)** | 0.4926 | **0.1059** | 0.0038 | — |

### 3.2. Kiểm chứng chéo trên NHIS 2019–2024 (`StratifiedGroupKFold`, 5 folds theo `HHX`)

| Mô hình | OvR-AUC | PR-AUC (C1) | PR-AUC (C2) | LogLoss | Bin-AUC | Bin Macro-F1 | Bin Pos-F1 | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Linear (Multinomial LR) | 0.7918 | 0.1840 | 0.3708 | 0.5253 | 0.8129 | 0.6940 | 0.5308 | 0.1268 |
| 2. Additive Spline LR | 0.8004 | 0.1926 | 0.3858 | 0.5166 | 0.8216 | 0.7035 | 0.5429 | 0.1240 |
| **3. LGBM Shallow (depth=4)** | **0.8049** | **0.1979** | **0.3956** | **0.5114** | **0.8263** | 0.7071 | **0.5482** | **0.1225** |
| 4. LGBM Deep (depth=6) | 0.8042 | 0.1954 | 0.3936 | 0.5122 | 0.8259 | 0.7064 | 0.5473 | 0.1227 |
| 5. Blend (LGBM4 + Spline) | 0.8047 | 0.1976 | 0.3941 | 0.5120 | 0.8257 | **0.7072** | 0.5473 | 0.1227 |

Cả hai khảo sát độc lập (BRFSS và NHIS) đều tái lặp chính xác cùng một quy luật: **phi tuyến 1D (Spline) chiếm phần lớn bước nhảy so với tuyến tính**, và **GBDT nông (`depth=4`) luôn đánh bại GBDT sâu (`depth=6`) trên mọi chỉ số xếp hạng và xác suất**.

---

## 4. Kiến trúc mô hình khuyến nghị (Model Selection Blueprint)

| Nhóm | Mô hình / Chiến lược | Cấu hình khuyến nghị | Lý do thực nghiệm |
|---|---|---|---|
| **Tier 1 (Chính)** | **Shallow Regularized GBDT** (LightGBM / CatBoost / XGBoost) | `max_depth=3–5`, `num_leaves=15–31`, `min_child_samples=100–300`, tăng `reg_lambda` | Thắng `depth=6` đồng nhất trên cả BRFSS lẫn NHIS; tránh overfit nhiễu nhãn. |
| **Tier 1 (Chính)** | **Additive Spline / GAM Logistic** (hoặc EBM) | `SplineTransformer(n_knots=4–5, degree=3)` + `StandardScaler` + L2 `LogisticRegression` | Bắt trọn phi tuyến 1D, PR-AUC C1 cao nhất trên BRFSS (`0.0398`), diễn giải trực tiếp. |
| **Tier 2 (Bổ trợ)** | **Compact MLP** | 2 lớp ẩn `(64, 32)`, `early_stopping`, schema `neural_linear` (`log1p` + `StandardScaler`) | Đa dạng kiến trúc, giảm lỗi tương quan khi blend với cây. |
| **Tier 2 (Bổ trợ)** | **Diverse Calibrated Blend** | Tối ưu trọng số xác suất OOF (GBDT nông + Spline GAM + MLP) theo `LogLoss` / `Brier` | Đạt LogLoss thấp nhất (`0.3930`) và OvR-AUC cao nhất (`0.7893`) trên Track A. |
| **Framing** | **Continuous Risk Score + Cost-Sensitive Threshold** | `P(At-Risk) = P(C1) + P(C2)` hoặc Ordinal + Platt/Isotonic | Proportional odds cosine = `0.9988` (BRFSS) / `0.9677` (NHIS). |
| **Loại bỏ** | Deep GBDT (`depth >= 7`), k-NN thuần, Naive SMOTE, Flat 3-class `argmax` | Không dùng | Overfit nhiễu nhãn, Silhouette C1 âm `79.6–86.8%`, `argmax` kéo Recall C1 về `0%`. |

### Vai trò chuẩn của từng nguồn dữ liệu (tuyệt đối không trộn lẫn)
- **Track A (21 feat, benchmark chính):** Giữ nguyên split để so sánh công bằng với v1 (`Diverse Blend: LGBM4 + Spline + MLP`).
- **BRFSS Extended (5 năm, `44,731` ca C1, temporal split):** Dùng hết nguồn 2011/2013/2017 → 2019 → 2023 cho bài toán sàng lọc câu hỏi đầy đủ `40+` biến (kiểm tra riêng có/không `KidneyDisease`).
- **NHIS 2019–2024 (`16,886` ca C1, `9.25%`):** Chỉ dùng làm **kiểm định ngoài (external survey validation)** với `StratifiedGroupKFold(groups=HHX)`.
- **NHANES 2005–2023 (`11,112` ca C1 theo HbA1c, `406` ca chỉ OGTT):** Chỉ dùng làm **đối chứng nhãn sinh hóa (lab ground-truth)**, chứng minh trần thông tin và giá trị của chỉ số lâm sàng (`FPG_mgdl`, `OGTT_mgdl`).

---

## 5. Thử nghiệm Phương án 1: Selective Prediction / Phân luồng từ chối vùng biên

Để kiểm định khả năng tiến tới mục tiêu `3-class Macro-F1 ≈ 0.80` bằng cách **tự động kết luận ca rõ ràng và chuyển vùng biên sang xét nghiệm xác nhận**, toàn bộ thí nghiệm nested out-of-fold (cả hệ số quyết định 2-DOF lẫn ngưỡng từ chối `τ` đều được khớp nghiêm ngặt trên tập `fold != k`) đã được đóng gói trong:

- **Module & Script tái lập:** [selective_triage.py](../src/data_mining/selective_triage.py), [run_selective_triage_experiment.py](../scripts/run_selective_triage_experiment.py)
- **Dữ liệu kết quả (`reports/v2/selective_triage/`):**
  - [selective_triage_summary.json](../reports/v2/selective_triage/selective_triage_summary.json)
  - [risk_coverage_curves.csv](../reports/v2/selective_triage/risk_coverage_curves.csv)
  - [strategy_comparison.csv](../reports/v2/selective_triage/strategy_comparison.csv)
  - [v3_locked_s2_comparison.csv](../reports/v2/selective_triage/v3_locked_s2_comparison.csv)
- **Biểu đồ trực quan (`reports/v2/figures/`):**
  - [selective_triage_risk_coverage.png](../reports/v2/figures/selective_triage_risk_coverage.png)
  - [selective_triage_strategy_comparison.png](../reports/v2/figures/selective_triage_strategy_comparison.png)

### 5.1. Đường cong Risk–Coverage theo `Simplex Margin (S2)` trên 5 cohort cục bộ

| Cohort (Shallow LGBM, nested OOF) | $N$ | Full (`100%`) | `@70%` Cov | `@50%` Cov | `F1_C1 @70%` | `F1_C1 @50%` | `AURC` | `Gap @70%` (tuổi) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **BRFSS Track A** (`train → test`, 21 feat) | 50,736 | 0.4683 | 0.4836 | 0.4479 | 0.012 | 0.000 | 0.5271 | 37.5 pp |
| **NHIS 2019–2024** (`GroupKFold HHX`, 26 feat) | 182,548 | 0.5111 | 0.5350 | 0.4841 | 0.188 | 0.056 | 0.4821 | 42.4 pp |
| **NHANES-C** (Chưa chẩn đoán + `FPG`, 16 feat) | 17,872 | 0.6303 | 0.6968 | 0.7357 | 0.568 | 0.559 | 0.3069 | 40.4 pp |
| **NHANES-C-OGTT** (+ `OGTT`, 17 feat) | 10,554 | 0.6525 | 0.7137 | 0.7441 | 0.583 | 0.584 | 0.2943 | 39.9 pp |
| **NHANES-B2** (Tất cả fasting + `FPG`, 16 feat)* | 23,083 | 0.6791 | **0.7430** | **0.7739** | 0.534 | 0.498 | **0.2642** | **34.2 pp** |

*(*Lưu ý đối chiếu V3: `NHANES-B2` cục bộ chỉ dùng 16 biến cơ bản và **không đưa `self_report_012` hay mỡ máu/thận** vào mô hình. Trên tập holdout V3 đã khóa với đầy đủ biến lâm sàng, `V3-B2 S2` đạt **`0.7914 @ 69.8% coverage`** (tăng từ `0.7242`), `V3-C-OGTT S2` đạt `0.7438 @ 72.1%`, `V3-C S2` đạt `0.7048 @ 71.1%`, và `V3-A (NHIS 2024) S2` chỉ đạt `0.5212 @ 85.6%` — xem [v3_locked_s2_comparison.csv](../reports/v2/selective_triage/v3_locked_s2_comparison.csv).)*

### 5.2. So sánh 5 chính sách từ chối trên `NHANES-B2` (Tại `50%` coverage)

| Chính sách | Macro-F1 `@50%` | Macro-F1 `@45%` | `F1_C1 @50%` | Retention thật `[C0, C1, C2]` | `Gap` tuổi (`@50%`) | `AURC` |
|---|---:|---:|---:|---|---:|---:|
| `max_prob_raw` (Raw Argmax + MSP) | 0.6335 | 0.6385 | **0.0039** | `[0.62, 0.19, 0.52]` | 64.8 pp | 0.3449 |
| `neg_entropy_raw` (Raw Argmax + NegEnt) | 0.6345 | 0.6395 | **0.0019** | `[0.62, 0.19, 0.51]` | 66.8 pp | 0.3533 |
| `simplex_margin` (`2DOF + S2`) | 0.7739 | 0.7749 | 0.4979 | `[0.57, 0.27, 0.60]` | 50.4 pp | 0.2647 |
| `per_class_equal_q` (`2DOF + Equal-q`) | 0.7735 | 0.7798 | **0.6132** | **`[0.52, 0.39, 0.57]`** | **30.3 pp** | 0.2656 |
| **`per_class_tuned` (`2DOF + Tuned`)** | **0.7880** | **0.7976** | 0.5905 | `[0.54, 0.33, 0.60]` | 39.3 pp | **0.2597** |

### 5.3. Kết luận thực nghiệm & khuyến nghị triển khai
1. **Không thể cứu dữ liệu khảo sát thuần túy bằng abstention:** Trên `BRFSS Track A` và `NHIS`, giảm coverage xuống `50%` thậm chí làm **giảm** `Macro-F1` (`0.468 → 0.448`, `0.511 → 0.484`) vì Lớp 1 bị loại bỏ gần hết (`F1_C1 ≈ 0.00–0.06`).
2. **Triage chỉ phát huy giá trị khi có chỉ số sinh hóa (`FPG` / `OGTT`):** `NHANES-B2` (16 biến) tăng `+0.095` đến `+0.119` Macro-F1 (lên **`0.7880 @ 50%`** và **`0.7976 @ 45%`** với `per_class_tuned`). Bản đầy đủ biến lâm sàng `V3-B2` trên holdout đã khóa tiệm cận `0.80` ngay ở `~70%` coverage (**`0.7914 @ 69.8%`**).
3. **Tuyệt đối tránh `Raw MSP` và `Raw NegEntropy`:** Hai baseline này **làm sụp đổ hoàn toàn Lớp 1** (`F1_C1` tụt từ `0.414` xuống `0.002–0.004` tại `50%` coverage) và đẩy chênh lệch từ chối theo nhóm tuổi lên `65–67 pp`.
4. **Cân bằng tối ưu cho tiền tiểu đường:** `per_class_equal_q` giữ `F1_C1` cao nhất (`0.613 @ 50%`, `0.625 @ 45%`), giữ lại `39%` ca tiền tiểu đường thật thay vì `19%`, đồng thời **cắt giảm hơn một nửa độ lệch công bằng giữa các nhóm tuổi** (`64.8 → 30.3 pp`). `per_class_tuned` đạt `AURC` thấp nhất (`0.2597`) và `Macro-F1` cao nhất (`0.7976 @ 45%`).
5. **Cảnh báo công bằng (Fairness Caveat):** Ở mọi cấu hình `S2`, nhóm `60+` bị chuyển xét nghiệm nhiều hơn nhóm `18–39` từ `34–50 pp` (cũng phù hợp lâm sàng vì người lớn tuổi tập trung nhiều ca vùng biên `5.7–6.4% HbA1c`, nhưng cần công bố minh bạch nếu triển khai thực tế).
