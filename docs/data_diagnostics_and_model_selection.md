# Phân tích cấu trúc dữ liệu & Định hướng lựa chọn mô hình (V2 Diagnostics)

Tài liệu này tổng hợp các kết quả phân tích định lượng được sinh tái lập bởi script [`scripts/analyze_data_structure_and_models.py`](file:///home/leduc1009/Data_Mining/scripts/analyze_data_structure_and_models.py), nhằm giải thích trần hiệu năng trên dữ liệu khảo sát BRFSS (~0.66–0.69 Binary Macro-F1 / ~0.79–0.82 ROC-AUC) và đề xuất kiến trúc mô hình phù hợp nhất dựa trên bằng chứng thực nghiệm.

## 1. Cách tái lập

```bash
uv run python scripts/analyze_data_structure_and_models.py
```

Các tùy chọn CLI hỗ trợ: `--output-dir`, `--figures-dir`, `--seed` (mặc định `42`), `--knn-sample` (`30000`), `--ext-sample` (`100000`).

### Đầu ra được sinh tự động
- **Báo cáo tổng hợp (JSON):** [label_distance_corr_summary.json](file:///home/leduc1009/Data_Mining/reports/v2/eda/label_distance_corr_summary.json)
- **Các bảng thống kê (CSV):**
  - [label_distribution_audit.csv](file:///home/leduc1009/Data_Mining/reports/v2/eda/label_distribution_audit.csv)
  - [distance_geometry_audit.csv](file:///home/leduc1009/Data_Mining/reports/v2/eda/distance_geometry_audit.csv)
  - [feature_correlation_mi_vif.csv](file:///home/leduc1009/Data_Mining/reports/v2/eda/feature_correlation_mi_vif.csv)
  - [feature_distribution_profile.csv](file:///home/leduc1009/Data_Mining/reports/v2/eda/feature_distribution_profile.csv)
  - [proportional_odds_audit.csv](file:///home/leduc1009/Data_Mining/reports/v2/eda/proportional_odds_audit.csv)
  - [model_family_probe.csv](file:///home/leduc1009/Data_Mining/reports/v2/eda/model_family_probe.csv)
- **4 biểu đồ trực quan (PNG, 160 dpi):**
  - [data_label_and_noise_audit.png](file:///home/leduc1009/Data_Mining/reports/v2/figures/data_label_and_noise_audit.png)
  - [data_distance_and_overlap.png](file:///home/leduc1009/Data_Mining/reports/v2/figures/data_distance_and_overlap.png)
  - [data_correlation_and_structure.png](file:///home/leduc1009/Data_Mining/reports/v2/figures/data_correlation_and_structure.png)
  - [model_selection_diagnostics.png](file:///home/leduc1009/Data_Mining/reports/v2/figures/model_selection_diagnostics.png)

---

## 2. Tóm tắt bằng chứng định lượng

### 2.1. Nhãn, mất cân bằng & nhiễu nhãn (Label Noise)
- **Mất cân bằng nhất quán trên 4 tập BRFSS:**
  - Track A (2015, 21 feat, $N = 253{,}680$): `84.24% / 1.83% / 13.93%` (`46.15 : 1 : 7.63`, $H(Y) = 0.7100$ bits).
  - Track B1 (CDC 2015, 45 feat, $N = 440{,}439$): `85.25% / 1.75% / 13.00%` (`48.83 : 1 : 7.45`, $H(Y) = 0.6808$ bits).
  - Track B2 (2021, 21 feat, $N = 236{,}378$): `83.42% / 2.38% / 14.20%` (`35.09 : 1 : 5.97`, $H(Y) = 0.7463$ bits).
  - BRFSS Extended (5 năm, $N = 2{,}292{,}620$): `84.86% / 1.95% / 13.19%` (`43.50 : 1 : 6.76`, $H(Y) = 0.6972$ bits).
- **Nhiễu xung đột tuyệt đối trên cùng vector 21 feature (Track A):** `1,834` hồ sơ (`6,120` dòng = `2.41%` toàn tập) có **giống hệt 100% 21 feature** nhưng nhãn khác nhau (sai số Bayes tối thiểu bên trong nhóm xung đột là `31.78%`).
- **Nhiễu tự khai báo so với xét nghiệm lâm sàng (NHANES):**
  - Theo HbA1c ($N = 14{,}850$): `24.6%` người tự khai `0` thực tế là tiền tiểu đường (`1`), và `1.9%` đã tiểu đường (`2`); ngược lại `36.4%` người tự khai `1` thực tế xét nghiệm bình thường.
  - Theo HbA1c + FPG ($N = 8{,}865$): `71–80%` ca tiền tiểu đường thực tế tự khai là `Class 0`.

### 2.2. Khoảng cách hình học & Trần Bayes (Mahalanobis)

| Không gian đặc trưng | $D_M(0, 1)$ | $D_M(1, 2)$ | $D_M(0, 2)$ | $D_M(0, \{1,2\})$ | Trần AUC $\Phi(D_M/\sqrt{2})$ | Trần Binary Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Track A Raw (21 feat) | 0.929 | 0.497 | 1.297 | 1.249 | 0.8115 | 0.6920 |
| Track A `PreprocessorV2` (`G0+G1+G2`, 35 feat) | 0.948 | 0.571 | 1.366 | 1.312 | 0.8232 | 0.7021 |
| BRFSS Ext Clean excl. Tier2B (41 feat) | 0.948 | 0.575 | 1.351 | 1.293 | 0.8196 | 0.6990 |
| BRFSS Ext Clean incl. Tier2B (42 feat) | 0.948 | 0.611 | 1.370 | 1.307 | 0.8224 | 0.7014 |
| NHANES Lab: 5 Survey vars | 0.935 | 0.811 | 1.692 | 1.152 | 0.7924 | 0.6760 |
| NHANES Lab: + Waist Ratios | 0.966 | 0.890 | 1.791 | 1.202 | 0.8023 | 0.6841 |
| NHANES Lab: **+ `FPG_mgdl`** | **1.056** | **2.042** | **2.906** | **1.558** | **0.8646** | **0.7415** |

- **Cấu trúc 1 chiều (Collinearity của Class 1):** Trọng tâm `Class 1` nằm gần như thẳng hàng trên đoạn `0 → 2` (chiếu $t = 0.6927$, góc lệch `11.0°`); LDA `LD1` giải thích `99.38%` phương sai phân tách lớp.
- **Chồng lấn cục bộ:** Trên k-NN cân bằng `1:1:1` ($k=15$), láng giềng của `Class 1` chia gần như đều `28% / 36% / 36%`; Silhouette trên nhãn thật của `Class 1` có **`86.8%` mẫu âm** (trung bình `-0.0369`).

### 2.3. Tương quan, đa cộng tuyến & phân tích phân phối
- **Tín hiệu đơn lẻ yếu:** `GenHlth` mạnh nhất nhưng chỉ đạt `|r| = 0.3026`, `MI = 9.38% H(Y)`, `AUC 0 vs {1,2} = 0.7250` và `AUC 1 vs 2 = 0.5835`. Tổng $R^2$ tuyến tính của cả 21 feature là `17.26%` (Effective Rank PCA = `18.08 / 21`, Max VIF = `1.796`).
- **Đa cộng tuyến của `PreprocessorV2` (`G0+G1+G2`):** Nhiều biến tạo mới tương quan rất cao với biến gốc (`BP_Chol_State–HighBP = 0.924`, `BMI_Category–BMI = 0.917`, `Age_Group–Age = 0.913`, `BMI_x_GenHlth–GenHlth = 0.874`), giải thích lý do `G0` thắng 4/5 fold trong [nested_fe_selection.json](file:///home/leduc1009/Data_Mining/reports/v2/nested_fe_selection.json).
- **Phân phối lệch và nhiều số 0 (Zero-inflation):** `MentHlth` (`69.3%` số 0, skew `+2.73`, `12.4%` ngoại lai `>3 IQR`), `PhysHlth` (`63.2%` số 0, skew `+2.21`, `13.3%` ngoại lai), `BMI` (skew `+2.12`, kurtosis `10.99`). Do đó các mô hình tuyến tính/neural cần `Spline` hoặc `log1p + StandardScaler`.

---

## 3. Chẩn đoán sâu để lựa chọn mô hình

### 3.1. Kiểm định Proportional Odds (Tính thứ tự)
So sánh vector hệ số hồi quy logistic chuẩn hóa cho hai ngưỡng tích lũy $\beta(Y \ge 1)$ và $\beta(Y \ge 2)$ cho kết quả:
- **Cosine similarity = `0.9988`**, **Pearson $r = 0.9985$**.
- Hai ngưỡng chia sẻ gần như **cùng một hướng rủi ro duy nhất**, khớp hoàn toàn với kết quả LDA (`LD1 = 99.38%`). Các chênh lệch nhỏ nhất thuộc về `HighBP` (`+0.0236`), `HvyAlcoholConsump` (`-0.0224`), `GenHlth` (`+0.0207`).

### 3.2. Phân rã thực nghiệm 8 họ mô hình (Track A `train → test`)

| Mô hình | OvR-AUC | PR-AUC (C1) | PR-AUC (C2) | LogLoss | Bin-AUC | Bin Macro-F1 (ngưỡng) | Bin Pos-F1 | Brier | ECE | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Linear (Multinomial LR) | 0.7808 | 0.0365 | 0.3989 | 0.4023 | 0.8152 | 0.6782 (0.27) | 0.4789 | 0.1090 | 0.0148 | 0.59 |
| 2. Additive Spline LR | 0.7867 | **0.0398** | 0.4220 | 0.3963 | 0.8207 | 0.6843 (0.30) | 0.4879 | 0.1069 | 0.0090 | 5.99 |
| 3. LGBM Stumps (depth=1) | 0.7857 | 0.0393 | 0.4203 | 0.3969 | 0.8201 | 0.6844 (0.28) | 0.4875 | 0.1070 | 0.0083 | 1.60 |
| 4. LGBM Shallow (depth=4) | 0.7875 | 0.0377 | 0.4325 | 0.3932 | 0.8243 | 0.6870 (0.29) | 0.4925 | **0.1059** | 0.0024 | 4.35 |
| 5. LGBM Deep (depth=6) | 0.7836 | 0.0353 | 0.4302 | 0.3946 | 0.8234 | 0.6872 (0.30) | 0.4917 | 0.1062 | 0.0037 | 5.44 |
| 6. Ordinal LGBM (depth=4) | 0.7715 | 0.0317 | **0.4326** | 0.4033 | 0.8240 | 0.6869 (0.30) | **0.4930** | 0.1060 | **0.0023** | 3.56 |
| 7. MLP (64-32, scaled) | 0.7847 | 0.0358 | 0.4270 | 0.3953 | 0.8225 | 0.6870 (0.31) | 0.4900 | 0.1064 | 0.0056 | 6.04 |
| **8. Diverse Blend (L4+Spl+MLP)** | **0.7893** | 0.0391 | 0.4321 | **0.3930** | **0.8244** | **0.6877 (0.29)** | 0.4926 | **0.1059** | 0.0038 | — |

**Ba phát hiện then chốt khi chọn model:**
1. **Phi tuyến 1D đóng góp phần lớn mức tăng:** Từ `Linear LR → Additive Spline LR` tăng `+0.0055` Bin-AUC (`+0.0059` OvR-AUC) và giảm `-0.0060` LogLoss (phản ánh `Age` đi ngang/giảm sau nhóm 80+ trong khi `BMI` tăng dốc). Riêng `Spline LR` giữ **PR-AUC Class 1 cao nhất (`0.0398`)** vì không chia nhánh sâu vào nhiễu.
2. **Tương tác bậc cao dễ overfit:** `LGBM Shallow (depth=4, num_leaves=15, min_child_samples=100)` **thắng `LGBM Deep (depth=6)` trên hầu hết mọi chỉ số** (`OvR-AUC: 0.7875 vs 0.7836`, `PR1: 0.0377 vs 0.0353`, `LogLoss: 0.3932 vs 0.3946`, `ECE: 0.0024 vs 0.0037`).
3. **Blend đa họ mô hình hiệu quả nhất:** Kết hợp đơn giản `0.45 Shallow LGBM + 0.35 Spline LR + 0.20 MLP` đạt **OvR-AUC `0.7893`**, **LogLoss `0.3930`**, **Bin-AUC `0.8244`**, **Bin Macro-F1 `0.6877`**, vượt trội so với SoftVoting 3-cây đã tune Optuna trước đây (`OvR-AUC 0.7840`, `PR1 0.0356`) trong [final_test_results.json](file:///home/leduc1009/Data_Mining/reports/final_test_results.json).

---

## 4. Kiến trúc mô hình khuyến nghị (Model Selection Blueprint)

| Nhóm | Mô hình / Chiến lược | Cấu hình khuyến nghị | Lý do thực nghiệm |
|---|---|---|---|
| **Tier 1 (Chính)** | **Shallow Regularized GBDT** (LightGBM / CatBoost / XGBoost) | `max_depth=3–5`, `num_leaves=15–31`, `min_child_samples=100–300`, tăng `reg_lambda` | Học tốt tương tác bậc 2 nhẹ mà không học vẹt `2.4%` xung đột nhãn và nhiễu `Class 1`. |
| **Tier 1 (Chính)** | **Additive Spline / GAM Logistic** (hoặc EBM) | `SplineTransformer(n_knots=5, degree=3)` + `StandardScaler` + L2 `LogisticRegression` | Bắt trọn phi tuyến 1D, PR-AUC Class 1 cao nhất (`0.0398`), diễn giải trực tiếp dạng đường cong rủi ro. |
| **Tier 2 (Bổ trợ)** | **Compact MLP** | 2 lớp ẩn `(64, 32)`, `early_stopping`, schema `neural_linear` (`log1p` + `StandardScaler`) | Tạo đa dạng kiến trúc với ranh giới trơn, giảm lỗi tương quan khi blend cùng cây. |
| **Tier 2 (Bổ trợ)** | **Diverse Calibrated Blend** | Tối ưu trọng số xác suất OOF (GBDT nông + Spline GAM + MLP) theo `LogLoss` / `Brier` | Đạt LogLoss thấp nhất (`0.3930`) và AUC cao nhất (`0.7893` OvR / `0.8244` Binary). |
| **Framing** | **Continuous Risk Score + Cost-Sensitive Threshold** | `P(At-Risk) = P(C1) + P(C2)` hoặc Ordinal `P(Y>=1), P(Y>=2)` + Platt/Isotonic | Proportional odds cosine = `0.9988`; chọn ngưỡng theo bài toán sàng lọc (`t ≈ 0.24–0.30` cho F1, hoặc thấp hơn để tăng Recall). |
| **Loại bỏ** | Deep GBDT (`depth >= 7`) / RF sâu | Không dùng | Overfit nhiễu nhãn, tụt `OvR-AUC` và `PR1` so với `depth=4`. |
| **Loại bỏ** | k-NN / Distance classifiers | Không dùng | k-NN `1:1:1` của `Class 1` gần ngẫu nhiên (`35.8%`). |
| **Loại bỏ** | Naive SMOTE lên `Class 1` | Không dùng | Sinh mẫu nhân tạo giữa vùng chồng lấn (`86.8%` Silhouette âm), phá vỡ calibration. |
| **Loại bỏ** | Flat 3-class `argmax` mặc định | Không dùng | Khiến Recall `Class 1 = 0.0%` do xác suất hậu nghiệm bị `Class 0/2` lấn át. |

### Khuyến nghị theo từng tập dữ liệu
- **Track A (21 feat, benchmark):** Dùng `Diverse Blend (Shallow GBDT + Spline LR + MLP)` trên `G0` (hoặc feature gốc), chuẩn hóa xác suất và báo cáo song song **3-class (`OvR-AUC`, `PR1`, `LogLoss`)** lẫn **Binary At-Risk (`ROC-AUC`, `Brier`, `ECE`, `Macro-F1@t`)**.
- **Track B1 / BRFSS Extended (40+ feat):** Bổ sung các biến có tín hiệu ngoài Core21 (`Employment`, `Arthritis`, `DrinkAny30d`, `PoorHlth`, `DiffAlone`, `COPD`), kiểm tra riêng có/không `KidneyDisease` (`Tier2B`) để kiểm soát rủi ro nhân quả ngược, và dùng temporal split (`2011+2013+2017 → 2019 → 2023`).
- **NHANES (Đối chứng lâm sàng):** Duy trì như nhánh chứng minh trần thông tin sinh học (`FPG_mgdl` nâng $D_M(1,2)$ từ `0.81 → 2.04`, $D_M(0,2)$ từ `1.69 → 2.91`).
