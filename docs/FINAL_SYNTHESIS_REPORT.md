# Báo cáo Tổng hợp Xuyên suốt Dự án: Dự đoán Tiểu đường 3 Lớp (V1 → V2 → V3 → Selective Triage)

> **Tuyên bố y tế:** Toàn bộ mô hình, kết quả phân tích và ứng dụng **GlucoLens** trong kho mã nguồn này chỉ phục vụ mục đích nghiên cứu học thuật và giáo dục, **không thay thế chẩn đoán y khoa chuyên nghiệp**.

Tài liệu này tổng hợp toàn bộ hành trình dữ liệu, kiểm định mô hình, giải thích hình học nguyên nhân trần hiệu năng, thử nghiệm **Phương án 1 (Selective Prediction / Phân luồng từ chối vùng biên)**, đánh giá độ trễ/giải thích SHAP, và chuẩn hóa đa nền tảng (Windows + Linux) của dự án.

- **Tài liệu kỹ thuật liên quan:** [PLAN.md](./PLAN.md) (V1), [PLAN_v2.md](./PLAN_v2.md) (V2), [PLAN_v3.md](./PLAN_v3.md) (V3), [HF_MODEL_CARD_V3_C.md](./HF_MODEL_CARD_V3_C.md) (Model Card V3-C), [data_diagnostics_and_model_selection.md](./data_diagnostics_and_model_selection.md), [extended_data_sources.md](./extended_data_sources.md), [v2_pipeline_guide.md](./v2_pipeline_guide.md).
- **Script sinh biểu đồ tổng hợp cuối:** [generate_final_summary_figures.py](../scripts/generate_final_summary_figures.py) và [generate_v3_evaluation_figures.py](../scripts/generate_v3_evaluation_figures.py) (đọc trực tiếp từ các tệp JSON/CSV đã xác minh).
- **Báo cáo học thuật LaTeX (29 trang, XeLaTeX):** [bao_cao_tieu_duong.tex](./latex/bao_cao_tieu_duong.tex) · [bao_cao_tieu_duong.pdf](./latex/bao_cao_tieu_duong.pdf).

---

## 1. Tóm tắt Điều hành (Executive Summary)

1. **Luận điểm khoa học cốt lõi:** Trên bài toán phân loại 3 lớp (`0 = Bình thường`, `1 = Tiền tiểu đường`, `2 = Tiểu đường`), **nút thắt thực sự nằm ở độ chồng lấn của không gian đặc trưng và nhiễu nhãn tự khai báo — không nằm ở thiếu số dòng hay thuật toán chưa đủ phức tạp**.
   - Tăng quy mô dữ liệu khảo sát lên **gấp 9 lần** (`253,680 → 2,292,620` dòng BRFSS 5 năm) chỉ cải thiện 3-Class Macro-F1 thêm **`+0.0126`** (`0.4656 → 0.4782`).
   - Chuyển sang nhãn sinh hóa ADA (`HbA1c`) kèm xét nghiệm lâm sàng (`FPG` / `OGTT`) tạo ra bước nhảy **`+0.2586`** Macro-F1 (**`0.4656 → 0.7242`** trên holdout `V3-B2`) và đẩy F1 riêng của lớp Tiền tiểu đường (`Class 1`) từ **`0.0524`** lên **`0.5897–0.6179`** (tăng hơn **11 lần**).
2. **Câu trả lời dứt khoát cho mục tiêu `3-Class Macro-F1 = 0.80`:**
   - **Full coverage (`100%`)**: Không khả thi trên dữ liệu khảo sát thuần (`~0.47–0.51`) hoặc xét nghiệm một thời điểm (`V3-B2 = 0.7242`, CI 95% `[0.7068, 0.7408]`).
   - **Selective Triage (chuyển vùng biên đi xét nghiệm xác nhận)**: Đạt tiệm cận `0.80` rõ rệt khi có xét nghiệm sinh hóa nền — **`V3-B2 S2` đạt `0.7914 @ 69.8% coverage`** và **`NHANES-B2 Per-Class Tuned` (chỉ 16 biến cơ bản) đạt `0.7976 @ 45% coverage`** (`0.7880 @ 50%`). Ngược lại, **không cứu được dữ liệu khảo sát thuần** (`BRFSS`/`NHIS`).
3. **Giá trị lâm sàng vượt luật ngưỡng cố định ADA:** Trên 3/4 holdout V3 có xét nghiệm đường huyết, mô hình ML vượt có ý nghĩa thống kê quy tắc **ADA FPG-Only**: `V3-C` **`+0.0853`**, `V3-B2` **`+0.0910`**, và `V3-C-OGTT` **`+0.1663`** (`p < 0.05`, bootstrap ghép cặp).
4. **Trạng thái triển khai:** Bản `V2` đáp ứng độ trễ thời gian thực (`p95 = 101.4 ms` kèm KernelSHAP). Bản `V3-C` đạt sai số cộng tính SHAP tuyệt đối gần bằng 0 (`5.55e-17`) và dự đoán nhanh (`p95 = 10.63 ms`), nhưng độ trễ SHAP toàn phần (`p95 = 895.27 ms`) vượt ngưỡng cổng phục vụ nên được gắn nhãn trung thực là **`RESEARCH_ONLY`**.

---

## 2. Hệ sinh thái Dữ liệu Đa nguồn & Kiểm toán Chất lượng

Toàn bộ nguồn dữ liệu gốc được giữ tách biệt nghiêm ngặt theo vai trò (tuyệt đối không trộn lẫn dữ liệu khảo sát với nhãn xét nghiệm hay tập kiểm định ngoài).

| Tập dữ liệu | Loại nhãn | Số dòng ($N$) | Biến | Class 0 | Class 1 (Pre) | Class 2 (Diab) | Tỉ lệ `0 : 1 : 2` | Vai trò chuẩn |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Track A** (BRFSS 2015) | Tự khai | 253,680 | 21 | 84.24% | **1.83%** (4,631) | 13.93% | `46.15 : 1 : 7.63` | Benchmark V1 & V2 cốt lõi |
| **Track B1** (CDC 2015 full) | Tự khai | 440,439 | 45 | 85.25% | **1.75%** (7,690) | 13.00% | `48.83 : 1 : 7.45` | Kiểm định mở rộng biến CDC |
| **Track B2** (BRFSS 2021) | Tự khai | 236,378 | 21 | 83.42% | **2.38%** (5,619) | 14.20% | `35.09 : 1 : 5.97` | Kiểm định ngoại suy thời gian |
| **BRFSS Extended** (5 năm) | Tự khai | 2,292,620 | 45 | 84.86% | **1.95%** (44,731) | 13.19% | `43.50 : 1 : 6.76` | Pipeline Staging / Spark ETL |
| **NHIS 2019–2024** (`adult19..24`) | Tự khai (`DIBEV_A=2 & PREDIB_A=1`) | 182,548 | 26 | 79.91% | **9.25%** (16,886) | 10.84% | `8.64 : 1 : 1.17` | Kiểm định ngoài (`GroupKFold HHX`) |
| **NHANES Self (2005–2023)** | Tự khai | 53,216 | — | 78.47% | **8.83%** (4,698) | 12.70% | `8.89 : 1 : 1.44` | Đối chiếu nhận thức chẩn đoán |
| **NHANES HbA1c (2005–2023)** | Xét nghiệm ADA | 47,557 | 16–64 | 59.49% | **23.37%** (11,112) | 17.14% | `2.55 : 1 : 0.73` | Nhãn sinh hóa gốc (lab ground-truth) |

### Các phát hiện kiểm toán dữ liệu trọng yếu
- **Trùng lặp & xung đột nhãn trên Track A ([data_validation.json](../reports/data_validation.json)):** Phát hiện `23,899` dòng trùng lặp hoàn toàn (`98.95%` thuộc Class 0) và **`1,834` nhóm hồ sơ giống hệt 100% 21 feature nhưng mang nhãn khác nhau** (`6,120` dòng, `2.41%` toàn tập; sai số Bayes nội tại `31.78%`). Giữ nguyên dòng gốc cho CV cao hơn loại bỏ trùng lặp trước split (`LR: 0.4266 vs 0.4217`; `LGBM: 0.4212 vs 0.4186`).
- **Khoảng trống tự khai báo trên NHANES 8 chu kỳ 2005–2023 ([nhanes_validation_summary.json](../reports/v2/nhanes/nhanes_validation_summary.json)):** Trong `47,002` mẫu người lớn không mang thai có đối chiếu song song, **`81.42%` (unweighted) / `80.06%` (weighted)** ca tiền tiểu đường theo HbA1c tự khai là `Class 0` (chỉ tăng nhận thức từ `9.68%` giai đoạn 2005–2006 lên `34.62%` giai đoạn 2021–2023). Với tiêu chí kết hợp `HbA1c + FPG`, tỷ lệ bỏ sót lên tới `86.71% / 87.39%`. Riêng cohort **OGTT** (2005–2016, `18,146` người) ghi nhận `5,671` ca tiền tiểu đường và **`406` ca chỉ phát hiện qua OGTT** (`140–199 mg/dL`).
- **Rò rỉ tái phỏng vấn theo hộ trên NHIS ([nhis_validation_summary.json](../reports/v2/nhis/nhis_validation_summary.json)):** Xác định chính xác **`14,393` dòng hợp lệ năm 2020** thuộc hộ `HHX` đã phỏng vấn năm 2019; toàn bộ cross-validation trên NHIS bắt buộc dùng `StratifiedGroupKFold(groups=HHX)`.
- **Pipeline Big Data linh hoạt ([spark_etl_summary.json](../reports/v2/spark/spark_etl_summary.json)):** Hợp nhất 5 năm BRFSS (`2011, 2013, 2017, 2019, 2023`) loại `281` bản trùng xuyên năm còn `2,292,620` dòng sạch × `45` biến chuẩn hóa (`59` nhóm xung đột), hỗ trợ chạy cả **PySpark 4.1.1 / Hadoop HDFS** lẫn **Pure Python** (`--backend auto`).
- **Manifest checksum đã xác minh:** [track_a.json](../data/manifests/track_a.json), [track_b1.json](../data/manifests/track_b1.json), [track_b2.json](../data/manifests/track_b2.json), [brfss_years.json](../data/manifests/brfss_years.json), [nhanes.json](../data/manifests/nhanes.json), [nhis.json](../data/manifests/nhis.json).

---

## 3. Tiến trình Mô hình hóa (V1 → V2 → V3)

![Project Synthesis: 3-Class Macro-F1 Progression](../reports/v2/figures/final_synthesis_progression.png)

### 3.1. Bảng kết quả đã xác minh xuyên suốt 3 thế hệ

| Phiên bản / Track | Mô hình chiến thắng | $N$ đánh giá | 3-Class Macro-F1 (95% CI) | F1 (`C0 / C1 / C2`) | OvR ROC-AUC | PR-AUC C1 | S1 Binary F1 | S2 Triage F1 (`Cov`) |
|---|---|---:|---:|---|---:|---:|---:|---:|
| **V1 Track A** ([final_test_results.json](../reports/final_test_results.json)) | Flat SoftVoting (LGBM+XGB+CB) | 50,736 | 0.4656 | `0.885 / 0.052 / 0.459` | 0.7840 | 0.0356 | — | — |
| **V2 Track A** ([experiments_v2.csv](../reports/v2/experiments_v2.csv)) | Blend GBDT + Deep (4-DOF) | CV 5-fold | 0.4680 | `0.889 / 0.053 / 0.461` | 0.7893 | 0.0366 | — | — |
| **V2 Track B1** (CDC 2015, 45 feat) | XGBoost GPU (`+ CHCKIDNY`) | CV 5-fold | 0.4754 | `0.893 / 0.065 / 0.468` | 0.8062 | 0.0400 | — | — |
| **V2 Track B2** ([track_b2_external_2021.json](../reports/v2/track_b2_external_2021.json)) | V2 Candidate (zero-shot 2021) | 236,378 | 0.4641 | `0.886 / 0.058 / 0.448` | 0.7740 | 0.0464 | — | — |
| **V2 BRFSS Ext** (2.29M → 2023) | XGBoost GPU (44 feat) | Temporal | 0.4782 | `0.886 / 0.096 / 0.453` | 0.7932 | 0.0572 | — | — |
| **V3-A** ([holdout_v3_a_results.json](../reports/v3/holdout_v3_a_results.json)) | `pure_gbdt_committee` | 32,282 | 0.5130 `[0.506, 0.520]` | `0.862 / 0.252 / 0.425` | 0.7990 | 0.2341 | 0.6607 | 0.5212 (`85.6%`) |
| **V3-B1a** ([holdout_v3_b1a_results.json](../reports/v3/holdout_v3_b1a_results.json)) | `pure_gbdt_committee` | 5,943 | 0.6156 `[0.602, 0.629]` | `0.763 / 0.530 / 0.554` | 0.8384 | 0.4957 | 0.7589 | 0.6817 (`69.9%`) |
| **V3-B1b** ([holdout_v3_b1b_results.json](../reports/v3/holdout_v3_b1b_results.json)) | `pure_gbdt_committee` | 3,059 | 0.6197 `[0.601, 0.639]` | `0.762 / 0.532 / 0.565` | 0.8337 | 0.4693 | 0.7561 | 0.6749 (`71.0%`) |
| **V3-C** ([holdout_v3_c_results.json](../reports/v3/holdout_v3_c_results.json)) | `pure_gbdt_committee` | 2,159 | 0.6579 `[0.599, 0.707]` | `0.842 / 0.545 / 0.586` | 0.8777 | 0.5113 | 0.7201 | 0.7048 (`71.1%`) |
| **V3-C-OGTT** ([holdout_v3_c_ogtt_results.json](../reports/v3/holdout_v3_c_ogtt_results.json)) | `pure_gbdt_committee` | 1,516 | 0.7045 `[0.650, 0.749]` | `0.816 / 0.618 / 0.679` | 0.8790 | **0.5945** | 0.7290 | 0.7438 (`72.1%`) |
| **V3-B2** ([holdout_v3_b2_results.json](../reports/v3/holdout_v3_b2_results.json)) | `pure_gbdt_committee` | 3,059 | **0.7242** `[0.707, 0.741]` | `0.809 / 0.590 / 0.774` | **0.8884** | 0.5546 | **0.7915** | **0.7914 (`69.8%`)** |

![Why Data Volume Alone Cannot Break the Ceiling](../reports/v2/figures/final_synthesis_data_vs_signal.png)

### 3.2. Kiểm định giá trị lâm sàng so với quy tắc ADA FPG-Only & cấu trúc bundle V3-C
- **`V3-B1b`** (chưa có đường huyết lúc đói): Δ Macro-F1 = `-0.0135` (`[-0.0363, +0.0067]`, tương đương ADA FPG `0.633`).
- **`V3-C`** (chưa từng chẩn đoán + `FPG`): Δ Macro-F1 = **`+0.0853`** (`[+0.0313, +0.1299]`, vượt ADA FPG `0.573`) và vượt **Calibrated FPG-Only** (`0.5826`) thêm **`+0.0753`** (`[+0.0429, +0.1117]`). Theo trọng số khảo sát, **Survey-Weighted Jackknife Macro-F1 = `0.6723`** (`95% CI [0.6061, 0.7385]`, `SE = 0.0311`, `df = 15`).
- **`V3-B2`** (đầy đủ lâm sàng + `FPG`): Δ Macro-F1 = **`+0.0910`** (`[+0.0761, +0.1053]`, vượt ADA FPG `0.633`).
- **`V3-C-OGTT`** (chưa từng chẩn đoán + `FPG + OGTT`): Δ Macro-F1 = **`+0.1663`** (`[+0.1267, +0.2032]`, vượt ADA FPG `0.538`).
- **Cấu trúc bundle phục vụ `GlucoLens V3-C`** ([HF_MODEL_CARD_V3_C.md](./HF_MODEL_CARD_V3_C.md)): `schema_version = "3.0.0"`, thuần CPU (`~90.2 MB`, `110` tệp), kết hợp **48 native booster** từ 6 thành viên hoạt động (`cb_cls_ab0_3s`, `cb_cls_a00_g025`, `lgbm_cls_ab0_hpo_3s`, `xgb_cls_ab0_3s`, `xgb_cls_a025_g00`, `cb_cls_a00_g05`), hiệu chỉnh `CumulativeLogisticPAVCalibrator` 5 fold, `multipliers = [1.0, 1.8012, 1.7328]`, và ngưỡng phân luồng biên S2 `s2_tau_ref_median = 0.5937`.

---

## 4. Giải mã Trần Hiệu năng & Thử nghiệm Phương án 1 (Selective Triage)

### 4.1. Bằng chứng hình học giải thích trần ~0.72 ở full coverage
Chi tiết đầy đủ nằm tại [data_diagnostics_and_model_selection.md](./data_diagnostics_and_model_selection.md). Các chỉ số hội tụ cùng một kết luận:
- **Khảo sát (`BRFSS` & `NHIS`):** Dù tỷ lệ Class 1 tăng 5 lần (`1.83% → 9.25%`), `PR-AUC C1` tăng theo prior (`0.039 → 0.198`), nhưng **độ chồng lấn hình học hầu như không đổi**: độ tinh khiết k-NN cân bằng của Class 1 chỉ đạt `35.8–36.3%` (ngẫu nhiên `33.3%`), Silhouette âm trên `79.6–86.8%` mẫu Class 1, `Binary ROC-AUC` bị chặn quanh `0.82–0.83`, và **GBDT nông (`depth=4`) luôn thắng GBDT sâu (`depth=6`)**.
- **Nhãn sinh hóa (`NHANES`):** Dải tiền tiểu đường theo HbA1c chỉ rộng `0.80%` (`5.7%–6.5%`). Ngay cả khi có `FPG + OGTT + nhân trắc`, sai số phần dư tuyến tính vẫn là `RMSE = 0.383% HbA1c` ($R^2 = 0.5229$). Mô phỏng Bayes oracle cho thấy để Macro-F1 3 lớp full-coverage đạt `0.80`, nhiễu sinh học/đo lường cần nhỏ hơn `σ < 0.24%`.

![Operational Frontier: V3 Modes & Abstention Policy Trade-off](../reports/v2/figures/final_synthesis_triage_frontier.png)

### 4.2. Kết quả thử nghiệm Phương án 1 (Nested OOF Risk–Coverage)
Toàn bộ thử nghiệm được thực hiện qua [selective_triage.py](../src/data_mining/selective_triage.py) và [run_selective_triage_experiment.py](../scripts/run_selective_triage_experiment.py) (dữ liệu tại [selective_triage_summary.json](../reports/v2/selective_triage/selective_triage_summary.json), [risk_coverage_curves.csv](../reports/v2/selective_triage/risk_coverage_curves.csv), [strategy_comparison.csv](../reports/v2/selective_triage/strategy_comparison.csv)).

| Chính sách trên `NHANES-B2` (16 biến cơ bản + `FPG`) | Macro-F1 `@50%` | Macro-F1 `@45%` | `F1_C1 @50%` | Retention `[C0, C1, C2]` | `Gap` tuổi (`@50%`) | `AURC` |
|---|---:|---:|---:|---|---:|---:|
| `max_prob_raw` (`MSP`) | 0.6335 | 0.6385 | **0.0039** | `[0.62, 0.19, 0.52]` | 64.8 pp | 0.3449 |
| `neg_entropy_raw` (`NegEnt`) | 0.6345 | 0.6395 | **0.0019** | `[0.62, 0.19, 0.51]` | 66.8 pp | 0.3533 |
| `simplex_margin` (`2DOF + S2`) | 0.7739 | 0.7749 | 0.4979 | `[0.57, 0.27, 0.60]` | 50.4 pp | 0.2647 |
| **`per_class_equal_q` (`2DOF`)** | 0.7735 | 0.7798 | **0.6132** | **`[0.52, 0.39, 0.57]`** | **30.3 pp** | 0.2656 |
| **`per_class_tuned` (`2DOF`)** | **0.7880** | **0.7976** | 0.5905 | `[0.54, 0.33, 0.60]` | 39.3 pp | **0.2597** |

- **Cảnh báo an toàn lớp thiểu số:** `Raw MSP` và `Raw NegEntropy` **làm sụp đổ hoàn toàn Class 1** (`F1_C1 ≈ 0.002–0.004`) và gây chênh lệch từ chối theo nhóm tuổi cực lớn (`64.8–66.8 pp`).
- **Khuyến nghị triển khai triage:** Dùng **`per_class_equal_q`** khi ưu tiên không bỏ sót tiền tiểu đường và công bằng (cắt hơn nửa độ lệch tuổi xuống `30.3 pp`, giữ `39%` ca Class 1 thật), hoặc **`per_class_tuned`** khi tối ưu Macro-F1 tổng thể (`0.7976 @ 45%`, `AURC = 0.2597`).

---

## 5. Khai phá Không giám sát, Giải thích SHAP, Độ trễ & Ứng dụng GlucoLens

### 5.1. Phân cụm sức khỏe (`k = 6`, không dùng nhãn đích) & Luật kết hợp FP-Growth
Từ [cluster_profiles.csv](../reports/cluster_profiles.csv) (V1 Track A, `n = 202,944` train):
- **Nguy cơ thấp nhất:** *Cluster 2 — Younger Adults Active & Healthy* (`23.46%` mẫu, `2.08%` at-risk, `0.41%` tiền tiểu đường, `1.68%` tiểu đường).
- **Nguy cơ cao nhất:** *Cluster 1 — Poor Physical Health & Mobility Limits* (`7.95%` mẫu, **`32.72%` at-risk**, gấp `2.08×` trung bình toàn tập); kế tiếp là *Cluster 0 — Elevated BMI / Obesity* (`27.00%` at-risk) và *Cluster 4 — High Mental Distress & Poor Physical Health* (`26.23%` at-risk).
- **Kiểm chứng trên 2.29M dòng BRFSS 5 năm** ([spark_etl_summary.json](../reports/v2/spark/spark_etl_summary.json)) tái lặp cùng cấu trúc rủi ro (nhóm trẻ khỏe `2.26%` at-risk).
- **Luật kết hợp nổi bật:** [rules_diabetes_2.csv](../reports/rules_diabetes_2.csv): `GenHlth_Poor & HighBP=1 & HighChol=1 → Diabetes=2` (`confidence = 45.05%`, **`lift = 3.23`**); [rules_diabetes_1.csv](../reports/rules_diabetes_1.csv): `Age_Middle_40_64 & GenHlth_Poor & HighChol=1 → Diabetes=1` (`lift = 2.28`).

### 5.2. Giải thích SHAP, độ trễ & cổng kiểm định phục vụ
| Bản bundle | Không gian SHAP | Cold load | `predict_only` (`p95`) | E2E + SHAP (`p95`) | Additivity error | Trạng thái cổng phục vụ |
|---|---|---:|---:|---:|---:|---|
| **V2** ([latency_benchmark.json](../reports/v2/latency_benchmark.json)) | Probability (`KernelSHAP`, `n_bg=50`) | `40.1 ms` | — | **`101.4 ms`** | — | Sẵn sàng demo tương tác |
| **V3-C** ([latency_shap_benchmark_v3.json](../reports/v3/latency_shap_benchmark_v3.json)) | Probability (`KernelSHAP`, 48 boosters) | `1,315.4 ms` | **`10.6 ms`** | **`895.3 ms`** | **`5.55e-17`** (`< 1e-4` đạt) | `RESEARCH_ONLY` (trễ SHAP > cổng) |

Ứng dụng **GlucoLens** ([streamlit_app.py](../app/streamlit_app.py)) tích hợp đa trang: trang chủ khám phá hồ sơ mẫu, khảo sát nhiều bước kèm kiểm tra hợp lệ, kết quả rủi ro + SHAP cục bộ, phân cụm hồ sơ, luật kết hợp, **tab lâm sàng V3-C** ([v3_clinical.py](../app/ui/v3_clinical.py)) và trang giới thiệu/giới hạn. Tab V3-C hỗ trợ:
- **Quy đổi đơn vị hai chiều Việt Nam / Mỹ:** chuyển đổi chính xác `mg/dL` (chuẩn NHANES) $\leftrightarrow$ `mmol/L` / `µmol/L` cho đường huyết, mỡ máu và creatinine.
- **Tính tự động chỉ số sinh hóa phái sinh:** `WHtR`, `MAP`, `eGFR_CKD_EPI_2021`, `TyG`, `HOMA-IR`, `HOMA-B`, `QUICKI`, `AIP` trước khi suy luận `predict_with_triage` (`~10 ms`) và gọi SHAP chính xác theo yêu cầu (on-demand).
- **Tự động tải & xác minh SHA-256 từ Hugging Face Hub (PR #14):** Khi máy chưa có trọng số cục bộ, ứng dụng tự động tải bundle `V3-C` (`~90.2 MB`, `110` tệp) từ `Dante1802/GlucoLens` kèm kiểm tra checksum fail-fast (điều khiển qua `GLUCOLENS_V3_AUTO_DOWNLOAD=0`, `GLUCOLENS_V3_HF_REPO_ID`, `GLUCOLENS_V3_HF_REVISION`).

---

## 6. Chuẩn hóa Đa nền tảng, Quản trị Tái lập & Hướng phát triển

- **Độc lập hệ điều hành (Windows + Linux):** Module [paths.py](../src/data_mining/paths.py) (`resolve_repo_path`, `to_repo_relative`, `join_relative_posix`) chuẩn hóa toàn bộ đường dẫn JSON/manifest/docs sang **POSIX tương đối**, bảo toàn URI từ xa (`hdfs://`, `https://`), và được bảo vệ tự động bởi [test_paths_portability.py](../tests/test_paths_portability.py).
- **Phân phối mô hình qua Hugging Face Hub (`Dante1802/GlucoLens`):** Trọng số nhị phân không được đẩy vào Git; nhóm chia sẻ tái lập qua [download_models_hf.py](../scripts/download_models_hf.py) (V1/V2, không cần thư viện ngoài) và [hf_v3_bundle.py](../scripts/hf_v3_bundle.py) (V3-C, upload/download kèm Model Card [HF_MODEL_CARD_V3_C.md](./HF_MODEL_CARD_V3_C.md) và xác minh SHA-256).
- **Quản trị tính bất biến:** Toàn bộ artifact V1/V2 đã khóa trong [v1_v2_frozen_checksums.json](../data/manifests/v1_v2_frozen_checksums.json) và 6 holdout V3 (`reports/v3/holdout_v3_*_results.json`) đều **giữ nguyên 100% không chỉnh sửa**.
- **Giới hạn hiện tại được ghi nhận trung thực:**
  - Trên máy Linux cục bộ này có 5 test cũ liên quan đến file bị gitignore/chưa đồng bộ: `models/final_model_bundle.joblib` khác checksum đóng băng trên Windows; thiếu `kaggle_kernels/common/torch_v3.py` và thư mục dữ liệu gitignored `data/processed/nhanes_v3/`.
  - `V3-C` chưa vượt cổng độ trễ SHAP thời gian thực do gọi KernelSHAP qua 48 booster hiệu chỉnh.
  - Ở mọi cấu hình `S2`, nhóm tuổi `60+` bị chuyển xét nghiệm nhiều hơn `18–39` (`34–50 pp`) — cần công bố minh bạch nếu ứng dụng lâm sàng.
- **Hướng phát triển tiếp theo:**
  1. Thu thập dữ liệu **đa thời điểm (longitudinal multi-visit labs)** — yếu tố duy nhất có thể thu hẹp phương sai nội tại `HbA1c` (`σ < 0.24%`) để nâng full-coverage 3-class Macro-F1 lên gần `0.80`.
  2. Tối ưu tốc độ giải thích `V3-C` (chuyển sang exact TreeSHAP / FastSHAP hoặc cache theo cụm đặc trưng) để đưa `e2e_shap_ms p95` về dưới ngưỡng phục vụ.
  3. Kiểm định ngoại suy trên quần thể châu Á (**KNHANES**, **WHO STEPS Việt Nam**) sau khi hoàn tất thủ tục cấp quyền dữ liệu.
  4. Cân nhắc tích hợp tùy chọn **`per_class_equal_q`** vào luồng phân luồng cảnh báo tiền tiểu đường của GlucoLens.

---

## Phụ lục: Các biểu đồ phân tích chi tiết khác

- **Chẩn đoán đa nguồn:** [data_label_and_noise_audit.png](../reports/v2/figures/data_label_and_noise_audit.png), [data_distance_and_overlap.png](../reports/v2/figures/data_distance_and_overlap.png), [data_correlation_and_structure.png](../reports/v2/figures/data_correlation_and_structure.png), [model_selection_diagnostics.png](../reports/v2/figures/model_selection_diagnostics.png).
- **NHANES & NHIS:** [nhanes_self_report_vs_lab.png](../reports/v2/figures/nhanes_self_report_vs_lab.png), [nhanes_signal_ceiling.png](../reports/v2/figures/nhanes_signal_ceiling.png), [nhis_overview_and_separability.png](../reports/v2/figures/nhis_overview_and_separability.png).
- **Selective Triage:** [selective_triage_risk_coverage.png](../reports/v2/figures/selective_triage_risk_coverage.png), [selective_triage_strategy_comparison.png](../reports/v2/figures/selective_triage_strategy_comparison.png).
- **Đánh giá V3 (`reports/v3/figures/`):** [v3_model_family_and_ab_audit.png](../reports/v3/figures/v3_model_family_and_ab_audit.png), [v3_holdout_calibration_and_shift.png](../reports/v3/figures/v3_holdout_calibration_and_shift.png), [v3_fairness_vs_fpg_only.png](../reports/v3/figures/v3_fairness_vs_fpg_only.png), [v3_serving_latency_and_triage_profile.png](../reports/v3/figures/v3_serving_latency_and_triage_profile.png).
- **Parquet EDA:** [parquet_class_separability.png](../reports/v2/figures/parquet_class_separability.png), [parquet_missingness_by_year.png](../reports/v2/figures/parquet_missingness_by_year.png).
