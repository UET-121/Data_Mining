# KẾ HOẠCH CHI TIẾT – DỰ ĐOÁN BỆNH TIỂU ĐƯỜNG (3 LỚP) TRÊN BỘ DỮ LIỆU BRFSS 2015

> **Môn học:** Data Mining – Big Project
> **Nhóm:** 5 thành viên
> **Thời gian dự kiến:** 6 tuần (có thể co giãn, xem mục 12)

---

## 1. Tổng quan đề tài

### 1.1 Đặt vấn đề
Tiểu đường là bệnh mạn tính phổ biến, và nhiều người ở giai đoạn **tiền tiểu đường** không biết mình đang có nguy cơ. Nếu phát hiện sớm từ các chỉ số sức khỏe và thói quen sống, người bệnh có thể thay đổi lối sống và điều trị kịp thời.

### 1.2 Mục tiêu
1. **Phân lớp 3 lớp**: dự đoán một người thuộc nhóm
   - `0` – Không tiểu đường
   - `1` – Tiền tiểu đường
   - `2` – Tiểu đường
2. **Tìm yếu tố nguy cơ** bằng luật kết hợp và giải thích mô hình (SHAP).
3. **Phân nhóm người dùng** theo hồ sơ sức khỏe bằng phân cụm.
4. **Xây dựng demo** (Streamlit) để người dùng nhập thông tin và nhận đánh giá nguy cơ.

### 1.3 Câu hỏi nghiên cứu
- RQ1: Mô hình nào cho kết quả tốt nhất với bài toán 3 lớp bị mất cân bằng nặng?
- RQ2: Có tách được lớp *tiền tiểu đường* khỏi hai lớp còn lại không? Khó ở đâu?
- RQ3: Những yếu tố nào ảnh hưởng mạnh nhất đến nguy cơ tiểu đường?
- RQ4: Có những nhóm người dùng điển hình nào, và tỷ lệ bệnh của từng nhóm ra sao?

---

## 2. Dữ liệu

### 2.1 Nguồn
- **Kaggle – Diabetes Health Indicators Dataset** (Alex Teboul), file
  `diabetes_012_health_indicators_BRFSS2015.csv`
- Gốc: khảo sát **BRFSS 2015** của CDC (Mỹ), đã được làm sạch.

### 2.2 Mô tả
- **253.680 dòng**, **22 cột** (1 nhãn + 21 đặc trưng).
- Nhãn `Diabetes_012` **mất cân bằng nặng**:

| Lớp | Ý nghĩa | Số mẫu (xấp xỉ) | Tỷ lệ |
|---|---|---|---|
| 0 | Không tiểu đường | 213.700 | ~84,2% |
| 1 | Tiền tiểu đường | 4.630 | **~1,8%** |
| 2 | Tiểu đường | 35.350 | ~13,9% |

### 2.3 Từ điển đặc trưng

| Nhóm | Đặc trưng | Kiểu |
|---|---|---|
| Tim mạch | `HighBP`, `HighChol`, `CholCheck`, `Stroke`, `HeartDiseaseorAttack` | Nhị phân |
| Thể trạng | `BMI` | Số |
| Lối sống | `Smoker`, `PhysActivity`, `Fruits`, `Veggies`, `HvyAlcoholConsump` | Nhị phân |
| Y tế | `AnyHealthcare`, `NoDocbcCost` | Nhị phân |
| Sức khỏe tự đánh giá | `GenHlth` (1–5), `MentHlth` (0–30), `PhysHlth` (0–30), `DiffWalk` | Thứ bậc / Số / Nhị phân |
| Nhân khẩu học | `Sex`, `Age` (1–13), `Education` (1–6), `Income` (1–8) | Nhị phân / Thứ bậc |

### 2.4 Những điểm cần lưu ý
- Có **khoảng 24 nghìn dòng trùng** (do phần lớn đặc trưng là nhị phân), cần quyết định giữ hay bỏ và **giải thích lý do** trong báo cáo.
- Dữ liệu là **tự khai báo**, nên có thể có sai lệch.
- Lớp `1` rất ít mẫu, đây là **thách thức chính** của đề tài.

---

## 3. Phân công nhóm

| Thành viên | Vai trò | Trách nhiệm chính |
|---|---|---|
| **TV1** – Trưởng nhóm | Data Engineer & Tích hợp | Quản lý repo/Git, môi trường `uv`, pipeline tiền xử lý dùng chung (`data.py`, `features.py`), chia train/test, tích hợp code, điều phối tiến độ |
| **TV2** | Phân tích & Trực quan hóa | EDA, kiểm định thống kê, biểu đồ cho báo cáo, **phụ trách chính báo cáo + slide** |
| **TV3** | Mô hình cơ sở & Mất cân bằng | Mô hình baseline, thí nghiệm xử lý mất cân bằng (class weight, SMOTE, undersampling…), framework đánh giá (`evaluate.py`) |
| **TV4** | Mô hình nâng cao & Giải thích | XGBoost/LightGBM/CatBoost, tuning (Optuna), mô hình phân tầng, threshold tuning, SHAP |
| **TV5** | Khai phá không giám sát & Demo | Phân cụm, luật kết hợp, **Streamlit app** |

> [!NOTE]
> Mỗi thành viên **tự viết phần báo cáo** cho phần việc của mình. TV2 tổng hợp và thống nhất văn phong.

---

## 4. Kế hoạch theo tuần

### Tuần 1 – Khởi động & EDA
| Việc | Người làm | Sản phẩm |
|---|---|---|
| Tạo cấu trúc repo, thêm thư viện vào `pyproject.toml`, viết quy ước Git | TV1 | Repo chạy được với `uv sync` |
| Tải dữ liệu, viết `load_data()`, kiểm tra kiểu dữ liệu, trùng lặp, missing | TV1 | `src/data_mining/data.py` |
| EDA đơn biến và đa biến, ma trận tương quan, phân phối theo lớp | TV2 | `notebooks/01_eda.ipynb` |
| Kiểm định Chi-square / ANOVA / Kruskal-Wallis giữa đặc trưng và nhãn | TV2 | Bảng kết quả kiểm định |
| Tìm hiểu tài liệu: các bài báo dùng BRFSS và cách họ xử lý mất cân bằng | TV3, TV4 | Tóm tắt 3–5 bài báo |
| Tìm hiểu K-Prototypes, FP-Growth, Streamlit | TV5 | Ghi chú kỹ thuật |
| **Họp cuối tuần:** chốt cách xử lý dòng trùng và chiến lược chia dữ liệu | Cả nhóm | Biên bản họp |

### Tuần 2 – Tiền xử lý & Baseline
| Việc | Người làm | Sản phẩm |
|---|---|---|
| Chia dữ liệu **Stratified 80/20** (train/test), cố định `random_state=42`, lưu chỉ số các dòng | TV1 | `data/processed/train.parquet`, `test.parquet` |
| Feature engineering: nhóm BMI theo WHO, gộp nhóm tuổi, điểm nguy cơ tim mạch (`HighBP + HighChol + HeartDisease + Stroke`), điểm lối sống | TV1 | `features.py` |
| Pipeline `ColumnTransformer` (scale đặc trưng số, giữ nguyên nhị phân) | TV1 | `build_preprocessor()` |
| Framework đánh giá thống nhất (xem mục 6) | TV3 | `evaluate.py` |
| Baseline: Dummy, Logistic Regression, Naive Bayes, Decision Tree, KNN (lấy mẫu con) | TV3 | `notebooks/03_baseline.ipynb` |
| Chọn đặc trưng: Mutual Information, Chi-square, RFE | TV2 | Bảng xếp hạng đặc trưng |
| Rời rạc hóa dữ liệu cho luật kết hợp | TV5 | `rules.py` (phần tiền xử lý) |

### Tuần 3 – Xử lý mất cân bằng & Mô hình nâng cao
| Việc | Người làm | Sản phẩm |
|---|---|---|
| So sánh các chiến lược mất cân bằng (mục 5.2) trên 2–3 mô hình | TV3 | Bảng so sánh |
| Random Forest, XGBoost, LightGBM, CatBoost | TV4 | `models.py` |
| Luật kết hợp: Apriori/FP-Growth với vế phải là `Diabetes=1` và `Diabetes=2` | TV5 | `notebooks/05_association.ipynb` |
| Phân cụm thử: K-Prototypes / K-Means (sau khi mã hóa), chọn k bằng Elbow/Silhouette | TV5 | `notebooks/04_clustering.ipynb` |

### Tuần 4 – Tối ưu & Chiến lược 3 lớp
| Việc | Người làm | Sản phẩm |
|---|---|---|
| Tuning siêu tham số bằng Optuna + Stratified 5-Fold CV | TV4 | Bộ tham số tốt nhất |
| **Mô hình phân tầng** (mục 5.3) | TV4 | So sánh với mô hình phẳng |
| **Threshold / cost-sensitive tuning** cho từng lớp | TV3 | Ngưỡng tối ưu theo macro-F1 |
| Hoàn thiện phân cụm, đặt tên và mô tả hồ sơ từng cụm | TV5 | Bảng mô tả cụm |
| Bắt đầu viết báo cáo: Giới thiệu, Dữ liệu, EDA | TV2 | Bản nháp chương 1–3 |

### Tuần 5 – Giải thích, Demo & Đánh giá cuối
| Việc | Người làm | Sản phẩm |
|---|---|---|
| **Chốt mô hình**, đánh giá **một lần duy nhất** trên tập test | TV3, TV4 | Bảng kết quả cuối |
| SHAP: summary plot, dependence plot, waterfall cho từng ca | TV4 | `explain.py`, hình ảnh |
| Phân tích lỗi: lớp 1 hay bị nhầm thành lớp nào, vì sao | TV3 | Mục phân tích lỗi |
| Fairness: so sánh recall theo `Sex`, `Age`, `Income` | TV2 | Bảng + biểu đồ |
| Streamlit app: form nhập liệu, xác suất 3 lớp, SHAP waterfall, cụm tương ứng | TV5 (TV1 hỗ trợ) | `app/streamlit_app.py` |
| Lưu mô hình và pipeline bằng `joblib` | TV1 | `models/*.joblib` |

### Tuần 6 – Hoàn thiện
| Việc | Người làm | Sản phẩm |
|---|---|---|
| Hoàn thiện báo cáo, mỗi người viết phần của mình | Cả nhóm | Báo cáo PDF |
| Slide thuyết trình, 15–20 slide | TV2 (cả nhóm góp) | Slide |
| Dọn code, README, kiểm tra chạy lại toàn bộ từ đầu | TV1 | Repo hoàn chỉnh |
| Tập thuyết trình + demo, chuẩn bị Q&A | Cả nhóm | Kịch bản thuyết trình |

---

## 5. Chi tiết kỹ thuật

### 5.1 Tiền xử lý
1. Ép kiểu về `int`/`category` cho hợp lý (dữ liệu gốc là `float`).
2. **Dòng trùng:** làm cả 2 phương án (giữ / bỏ) và so sánh. **Bỏ trùng trước khi chia train/test** để tránh rò rỉ dữ liệu.
3. Outlier BMI (> 70): kiểm tra và quyết định cắt (clip) hay giữ.
4. Chuẩn hóa `BMI`, `MentHlth`, `PhysHlth` khi dùng LR/KNN; mô hình cây không cần.
5. Mọi biến đổi đặt trong **`Pipeline`** để không rò rỉ dữ liệu khi cross-validate.

### 5.2 Xử lý mất cân bằng (TV3)
| Chiến lược | Ghi chú |
|---|---|
| Không xử lý | Mốc tham chiếu (sẽ thấy lớp 1 gần như không bao giờ được dự đoán) |
| `class_weight='balanced'` / `sample_weight` | Đơn giản, thường hiệu quả |
| Random Undersampling lớp 0 | Train nhanh, có thể mất thông tin |
| SMOTE / SMOTE-NC / ADASYN | **Chỉ áp dụng trên train**, đặt trong `imblearn.Pipeline` |
| SMOTE + Tomek / SMOTE + ENN | Kết hợp oversample và làm sạch biên |
| Balanced Random Forest / EasyEnsemble | Mô hình ensemble tự cân bằng |
| Threshold tuning sau khi huấn luyện | Điều chỉnh ngưỡng xác suất cho từng lớp |

### 5.3 Chiến lược cho bài toán 3 lớp (TV4)
- **A. Phẳng (flat):** một mô hình multiclass (softmax).
- **B. Phân tầng (hierarchical):**
  - Tầng 1: `Khỏe mạnh (0)` vs `Có nguy cơ (1+2)`
  - Tầng 2: `Tiền tiểu đường (1)` vs `Tiểu đường (2)`
- **C. Thứ bậc (ordinal):** khai thác thứ tự 0 < 1 < 2 (ví dụ phương pháp Frank & Hall: hai mô hình nhị phân `y>0` và `y>1`).
- **D. One-vs-Rest** với ngưỡng riêng cho từng lớp.

→ So sánh A/B/C/D theo **macro-F1** và **recall lớp 1**.

### 5.4 Danh sách mô hình
| Nhóm | Mô hình |
|---|---|
| Baseline | DummyClassifier, Logistic Regression (multinomial), Gaussian/Bernoulli NB, Decision Tree, KNN |
| Ensemble | Random Forest, Extra Trees, Balanced RF |
| Boosting | XGBoost, LightGBM, CatBoost |
| (Tùy chọn) | MLP, Stacking/Voting ensemble |

### 5.5 Phân cụm (TV5)
- Thuật toán: **K-Prototypes** (dữ liệu hỗn hợp), K-Means (sau khi mã hóa), có thể thêm Agglomerative trên một mẫu con.
- Chọn k: Elbow, Silhouette, Davies-Bouldin.
- Trực quan: PCA / UMAP 2D.
- **Không dùng nhãn khi phân cụm**, sau đó mới đối chiếu tỷ lệ lớp 0/1/2 trong từng cụm.
- Đặt tên cụm, ví dụ: *“Trung niên, béo phì, cao huyết áp”* hay *“Trẻ, năng vận động”*.

### 5.6 Luật kết hợp (TV5)
- Rời rạc hóa: BMI → {Gầy, Bình thường, Thừa cân, Béo phì I, II, III}; Age → {Trẻ, Trung niên, Cao tuổi}; GenHlth → {Tốt, Trung bình, Kém}; MentHlth/PhysHlth → {0, 1–13, 14+ ngày}.
- FP-Growth (`mlxtend`), lọc luật có vế phải là `Diabetes=1` hoặc `Diabetes=2`.
- Lớp 1 hiếm nên cần **min_support thấp**, hoặc khai phá riêng trên tập con *có nguy cơ*.
- Xếp hạng luật theo **lift**, **confidence**, **conviction**, và so sánh với kết quả SHAP.

### 5.7 Giải thích mô hình (TV4)
- SHAP `TreeExplainer` cho mô hình boosting, phân tích **riêng từng lớp**.
- Global: summary plot (beeswarm) và bar plot cho từng lớp.
- Local: waterfall plot cho 3 ca tiêu biểu (mỗi lớp 1 ca) và cho các ca bị dự đoán sai.
- Đối chiếu với Permutation Importance.

---

## 6. Quy trình đánh giá (thống nhất cả nhóm)

> [!IMPORTANT]
> **Tập test chỉ được dùng một lần** ở Tuần 5. Mọi việc chọn mô hình, tuning và chọn ngưỡng đều làm bằng **Stratified 5-Fold CV trên tập train**.

| Metric | Vai trò |
|---|---|
| **Macro-F1** | **Metric chính** để chọn mô hình |
| Recall từng lớp (đặc biệt **lớp 1**) | Không bỏ sót người có nguy cơ |
| Balanced Accuracy | Bổ trợ |
| ROC-AUC / PR-AUC (One-vs-Rest, macro) | Đánh giá khả năng xếp hạng xác suất |
| Confusion Matrix (chuẩn hóa theo hàng) | Phân tích lỗi |
| Cohen's Kappa (có trọng số) | Phù hợp với nhãn có thứ bậc |
| Accuracy | Chỉ báo cáo tham khảo, **không dùng để chọn mô hình** |

- Ghi mọi thí nghiệm vào `reports/experiments.csv` (tên mô hình, chiến lược mất cân bằng, tham số, các metric, người chạy, ngày). Có thể dùng **MLflow** nếu nhóm muốn.
- Cố định seed: `RANDOM_STATE = 42` trong `src/data_mining/config.py`.

**Kỳ vọng thực tế:** các công trình trên bộ dữ liệu này cho thấy lớp 1 rất khó phân biệt. Macro-F1 khoảng 0,40–0,50 đã là hợp lý, nên **giải thích kỹ vì sao khó** thay vì cố đẩy accuracy.

---

## 7. Cấu trúc thư mục

```
Data_Mining/
├── data/
│   ├── raw/                     # CSV gốc (không commit, thêm vào .gitignore)
│   └── processed/               # train/test sau xử lý
├── docs/
│   └── PLAN.md                  # file này
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline.ipynb
│   ├── 04_clustering.ipynb
│   ├── 05_association.ipynb
│   ├── 06_advanced_models.ipynb
│   └── 07_explainability.ipynb
├── src/data_mining/
│   ├── __init__.py
│   ├── config.py                # đường dẫn, seed, tên cột
│   ├── data.py                  # load, clean, split
│   ├── features.py              # feature engineering, preprocessor
│   ├── imbalance.py             # các chiến lược resampling
│   ├── models.py                # định nghĩa và huấn luyện mô hình
│   ├── hierarchical.py          # mô hình phân tầng / thứ bậc
│   ├── evaluate.py              # metric, confusion matrix, log thí nghiệm
│   ├── clustering.py
│   ├── rules.py
│   └── explain.py               # SHAP
├── app/
│   └── streamlit_app.py
├── models/                      # *.joblib
├── reports/
│   ├── figures/
│   └── experiments.csv
├── tests/                       # unit test cho data.py, features.py
├── pyproject.toml
└── README.md
```

### Thư viện
```bash
uv add pandas numpy scikit-learn imbalanced-learn xgboost lightgbm catboost \
       optuna mlxtend kmodes shap matplotlib seaborn plotly streamlit joblib pyarrow
uv add --dev jupyter ipykernel pytest ruff
```

---

## 8. Quy ước làm việc nhóm
- **Git:** nhánh `main` (ổn định) ← `dev` ← `feature/<tên>-<việc>` (ví dụ `feature/tv3-smote`). Merge qua Pull Request, cần **1 người review**.
- **Notebook:** chỉ dùng để khám phá; code dùng lại phải chuyển vào `src/`. Xóa output trước khi commit (hoặc dùng `nbstripout`).
- **Code style:** `ruff format` và `ruff check` trước khi commit.
- **Không commit** dữ liệu và mô hình lớn.
- **Họp:** 2 buổi/tuần (1 buổi online 30 phút cập nhật tiến độ, 1 buổi họp cuối tuần để review). Theo dõi task bằng GitHub Projects / Trello / Notion.

---

## 9. Sản phẩm cuối

| Sản phẩm | Người phụ trách | Hạn |
|---|---|---|
| Source code + README hướng dẫn chạy lại | TV1 | Tuần 6 |
| Notebooks đã chạy, có kết quả | Cả nhóm | Tuần 5 |
| Báo cáo (PDF) | TV2 + cả nhóm | Tuần 6 |
| Slide thuyết trình | TV2 | Tuần 6 |
| Demo Streamlit | TV5 | Tuần 5 |
| Mô hình đã huấn luyện (`.joblib`) | TV4 | Tuần 5 |

### Dàn ý báo cáo
1. Giới thiệu (bối cảnh, mục tiêu, câu hỏi nghiên cứu)
2. Tổng quan các công trình liên quan
3. Dữ liệu & EDA
4. Tiền xử lý & Feature engineering
5. Phương pháp: phân lớp, xử lý mất cân bằng, chiến lược 3 lớp, phân cụm, luật kết hợp
6. Thực nghiệm & Kết quả
7. Giải thích mô hình & Thảo luận (bao gồm fairness và hạn chế)
8. Demo ứng dụng
9. Kết luận & Hướng phát triển
10. Tài liệu tham khảo, bảng phân công & mức đóng góp

---

## 10. Rủi ro & Phương án dự phòng

| Rủi ro | Ảnh hưởng | Phương án |
|---|---|---|
| Lớp 1 gần như không dự đoán được | Cao | Mô hình phân tầng/thứ bậc, threshold tuning; nếu vẫn kém thì **báo cáo trung thực**, phân tích nguyên nhân và so sánh thêm với bài toán 2 lớp |
| Rò rỉ dữ liệu (SMOTE/scale trước khi chia) | Cao | Bắt buộc dùng `Pipeline`, TV1 review code |
| Train chậm (250 nghìn dòng, SMOTE, KNN) | Trung bình | Lấy mẫu con khi thử nghiệm, dùng LightGBM, `n_jobs=-1` |
| K-Prototypes chạy chậm | Trung bình | Chạy trên mẫu con 20–50 nghìn dòng |
| Thành viên chậm tiến độ | Trung bình | Họp giữa tuần, TV1 điều phối lại việc, các phần có người backup (TV3 ↔ TV4, TV2 ↔ TV5) |
| Code xung đột khi merge | Thấp | Chia file rõ ràng theo người, PR nhỏ |

---

## 11. Checklist "Định nghĩa hoàn thành"
- [ ] `uv sync` rồi chạy notebook từ đầu đến cuối không lỗi
- [ ] Tất cả kết quả tái lập được (seed cố định)
- [ ] Tập test chỉ dùng một lần
- [ ] Có bảng so sánh ≥ 8 mô hình × ≥ 3 chiến lược mất cân bằng
- [ ] Có so sánh các chiến lược 3 lớp (phẳng / phân tầng / thứ bậc)
- [ ] Có SHAP global + local
- [ ] Có kết quả phân cụm và luật kết hợp đã diễn giải
- [ ] Demo Streamlit chạy được
- [ ] Báo cáo có ghi chú: *“Đây là công cụ tham khảo, không thay thế chẩn đoán y khoa.”*

---

## 12. Điều chỉnh theo thời gian thực tế
- **Còn 4 tuần:** gộp Tuần 1+2, bỏ mô hình thứ bậc (giữ phẳng + phân tầng), bỏ fairness.
- **Còn 8 tuần trở lên:** thêm MLP/Stacking, MLflow, đánh giá chéo trên bộ Pima hoặc BRFSS các năm khác, deploy app lên Streamlit Community Cloud.

---

## 13. Tài liệu tham khảo gợi ý
- Teboul, A. *Diabetes Health Indicators Dataset*, Kaggle.
- CDC – *Behavioral Risk Factor Surveillance System (BRFSS) 2015*.
- Xie, Z. et al. (2019). *Building Risk Prediction Models for Type 2 Diabetes Using Machine Learning Techniques*. Preventing Chronic Disease, CDC.
- Chawla, N. et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique*. JAIR.
- Frank, E. & Hall, M. (2001). *A Simple Approach to Ordinal Classification*. ECML.
- Lundberg, S. & Lee, S. (2017). *A Unified Approach to Interpreting Model Predictions* (SHAP). NeurIPS.
