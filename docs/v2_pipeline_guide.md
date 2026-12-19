# Hướng dẫn Quy trình V2: Tiền xử lý Đa nguồn, Phân tích Dữ liệu & Kiến trúc Mô hình

> **Nguồn chuẩn (Authoritative Spec):** [PLAN_v2.md](../PLAN_v2.md) (**Revision 2** — hậu kiểm định phản biện cross-model).  
> **Kế thừa & bảo toàn v1:** [PLAN.md](PLAN.md) và toàn bộ mã nguồn/artifact v1 (`src/data_mining/features.py`, `models/final_model_bundle.joblib`, `reports/experiments.csv`) được giữ nguyên làm mốc đối chiếu bắt buộc.  
> **Trạng thái:** Tài liệu kỹ thuật hướng dẫn triển khai V2 (*Proposed*).  
> **Tuyên bố y khoa:** *"This application is for educational and research purposes only and does not replace professional medical diagnosis."*

---

## Phần 1 — Hướng dẫn Tiền xử lý Dữ liệu từ Đa nguồn (Multi-Source Preprocessing)

### 1.1 Tổng quan các nguồn dữ liệu V2

| Track | Nguồn Kaggle / Dataset | File dữ liệu chính | Quy mô | Vai trò trong V2 |
|---|---|---|---|---|
| **Track A** | `alexteboul/diabetes-health-indicators-dataset` | `diabetes_012_health_indicators_BRFSS2015.csv` | `253,680 × 22` (`22,738,151` B, `sha256[:16] = a971809d0786d2d7`) | Benchmark chính 21 biến chuẩn (so sánh trực diện 1-đổi-1 với v1) |
| **Track B1** | `cdc/behavioral-risk-factor-surveillance-system` | `2015.csv` + `2015_formats.json` | ~`441k × ~330` (~`541 MB`) | Khai phá đặc trưng mở rộng CDC gốc, tách biệt cỡ mẫu/selection bias & độ nhạy trọng số khảo sát `_LLCPWT` |
| **Track B2** | `julnazz/diabetes-health-indicators-dataset` | `diabetes_012_health_indicators_BRFSS2021.csv` | 21 biến + `Diabetes_012` (`16,968,928` B) | Kiểm định chuyển giao theo thời gian (*temporal external validation*) độc lập ngoài tập 2015 |
| *Loại trừ* | `vanthieu/.../cdc_brfss_diabetes_2023.csv` | `cdc_brfss_diabetes_2023.csv` | 18 cột, target nhị phân | **Loại khỏi Track A zero-shot** (thiếu 3 biến & khác định nghĩa `Diabetes_binary`) |

---

### 1.2 Track A — `PreprocessorV2` & 21 Biến BRFSS 2015 Chuẩn

Mọi môi trường (Kaggle training, local refit, GlucoLens serving, SHAP explainer) dùng chung một lớp **`PreprocessorV2`** (`src/data_mining/features_v2.py`, `schema_version = "2.0.0"`) với `transform_spec` tuần tự hóa ra JSON thuần và kiểm thử parity train-vs-serving ở sai số `atol = 1e-12`.

#### A. Đăng ký schema theo họ mô hình (`MODEL_SCHEMAS_V2`)

| Schema | Áp dụng cho | Đặc trưng đầu vào | Xử lý Categorical & TE |
|---|---|---|---|
| `tree_numeric` | `CatBoost GPU`, `XGBoost GPU`, `LightGBM GBDT/ExtraTrees` | 26 cột v1 (`BMI` clip `[12, 70]`) + `G1` + `G2` + tùy chọn `G3` (`CrossFittedTargetEncoderV2`) | **Không** thêm cột `_cat`; toàn bộ là `float32`/`int32` số học thuần |
| `tree_catboost_cat` | Chỉ thí nghiệm **`CatBoost CPU Binary Ordinal CTR`** (`max_ctr_complexity=3`) | `tree_numeric` (**bắt buộc TẮT `G3` OOF TE** để tránh mã hóa kép) + đúng 7 cột bản sao string cố định: `GenHlth_cat`, `Age_cat`, `Education_cat`, `Income_cat`, `BMI_Category_cat`, `Age_Group_cat`, `BP_Chol_State_cat` | **Không** đưa 14 biến nhị phân `{0, 1}` vào `cat_features`; 7 cột `_cat` đi qua bảng từ vựng đông cứng `frozen_vocab` với `"__MISSING__"` / `"__UNKNOWN__"` |
| `neural_linear` | `ResNet+PLR`, `TabM`, `FT-Transformer`, `Spline LogisticRegression` | 26 cột v1 + `G1` + `G2` + `log1p(PhysHlth)`, `log1p(MentHlth)`, `log1p(TotalUnhealthyDays)` + `StandardScaler` / `QuantileTransformer` (fit trong fold) | `SplineTransformer` **chỉ** áp lên 7 biến liên tục/thứ bậc (`BMI`, `PhysHlth`, `MentHlth`, `Age`, `GenHlth`, `Education`, `Income`), tuyệt đối không áp lên 14 biến nhị phân |

#### B. Bốn nhóm đặc trưng đăng ký trước (`G0..G3`)

- **`G0` (26 cột v1):** 21 biến gốc (`BMI` clip `[12, 70]`) + 5 biến v1 (`BMI_Category`, `Age_Group`, `CardioRiskScore`, `LifestyleScore`, `TotalUnhealthyDays`).
- **`G1` (Trạng thái & tỷ trọng):**
  - `BP_Chol_State = 2 * HighBP + HighChol` (4 trạng thái `{0, 1, 2, 3}`).
  - `PhysShareOfUnhealthy = PhysHlth / (PhysHlth + MentHlth + 1)`.
- **`G2` (7 tương tác lâm sàng):** `BMI_x_Age`, `BMI_x_GenHlth`, `CardioRisk_x_Age`, `GenHlth_per_Lifestyle = GenHlth / (LifestyleScore + 1)`, `CholCheck_x_Age`, `HasUnmetNeed = NoDocbcCost * (1 - AnyHealthcare)`, `NoDocbcCost_x_LowIncome = NoDocbcCost * (Income <= 3)`.
- **`G3` (Out-of-Fold m-Smoothed Target Encoding — `CrossFittedTargetEncoderV2`):**
  - 6 cặp 2 chiều mật độ cao: `(Age_Group, BMI_Category)`, `(GenHlth, BMI_Category)`, `(BP_Chol_State, Age_Group)`, `(BP_Chol_State, DiffWalk)`, `(Income, GenHlth)`, `(Age, GenHlth)`.
  - Với BMI dạng float (khi áp dụng chéo), **luôn dùng `np.rint(BMI)`** trước khi rời rạc hóa `BMI_Category` / tạo khóa TE.
  - Công thức m-estimate riêng cho lớp c ∈ {1, 2} trên tập huấn luyện S (`m = 100` mặc định, hoặc chọn trong `{50, 100, 200}` hoàn toàn bên trong D₋ₖ):

$$\text{TE}_c^{(S)}(g) = \frac{\sum_{i \in S,\; g_i = g} \mathbb{I}(y_i = c) + m \cdot \pi_c^{(S)}}{|i \in S : g_i = g| + m}, \qquad \pi_c^{(S)} = \frac{1}{|S|} \sum_{i \in S} \mathbb{I}(y_i = c)$$

  - **Quy tắc chống self-target leakage ở 5 ngữ cảnh:**
    1. *Inner-train (`D_{-k,-j}`):* mã hóa bằng sub-OOF nội bộ (`K_te = 4` phân tầng).
    2. *Inner-val (`D_{-k,j}`):* tra cứu bảng TE fit trên 100% `D_{-k,-j}`.
    3. *Outer-train (`D_{-k}`) / Outer-val (`D_k`):* `D_{-k}` dùng `K_te = 4` sub-OOF; `D_k` tra cứu bảng TE fit trên 100% `D_{-k}`.
    4. *Refit cuối trên toàn bộ `train.parquet`:* dòng train dùng `K_te = 5` sub-OOF; bảng tra cứu đông cứng khi serving fit trên 100% `train.parquet` (`π₁ = 0.018256`, `π₂ = 0.139334`).
    5. *Khóa chưa thấy / thiếu khi serving:* chuẩn hóa thành chuỗi (`"__MISSING__"` nếu `NaN`), khóa `f"{a}__{b}"` chưa xuất hiện trả về đúng prior đông cứng πc⁽ˢ⁾.

#### C. Xử lý bản ghi trùng & xung đột nhãn
- Giữ nguyên toàn bộ `253,680` dòng ở Track A (gồm `23,899` trùng hoàn toàn và `1,834` nhóm trùng đặc trưng xung đột nhãn — `6,120` dòng) để bảo toàn phân bố nền quần thể.
- Chạy song song quy trình kiểm toán **`StratifiedGroupKFold(5)`** gom nhóm theo `hash(21 raw features)` để đo chênh lệch `Log-Loss` / `PR-AUC_1`, phát hiện sớm hiện tượng cây quá sâu hoặc TE học thuộc dòng trùng.

---

### 1.3 Track B1 — CDC BRFSS 2015 Đầy đủ (`src/data_mining/brfss_raw.py`)

- **Split Manifest độc lập:** Lưu `reports/v2/track_b1_split_manifest.json` gồm SHA-256 của `2015.csv`, gán `raw_row_id = 0..N-1` **trước** khi lọc `DIABETE3`, log số dòng loại ở từng bước, rồi chia `StratifiedKFold(5, shuffle=True, random_state=42)` trên tập hợp lệ (~`430k` dòng). **Không** có tương đương 1-1 theo dòng với `train_indices.npy` của Track A.
- **Giải mã target `DIABETE3`:**
  - `1 ("Yes") → 2`, `4 ("No, pre-diabetes/borderline") → 1`, `3 ("No") → 0`, `2 ("Yes, female only during pregnancy") → 0` *(đồng bộ quy ước Teboul; chạy thêm kiểm tra độ nhạy loại mã `2`)*; drop `7`, `9`, `BLANK/NaN`.
  - Xuất bảng đối chiếu `reports/v2/track_b1_reconciliation.json` so sánh số lượng 3 lớp complete-case với Teboul (`213,703 / 4,631 / 35,346`).

#### Bảng giải mã Sentinel & kiểm toán nhân trắc

| Biến raw CDC 2015 | Quy tắc giải mã chuẩn & kiểm toán | Lưu ý Codebook |
|---|---|---|
| `HTM4`, `WTKG3`, `_BMI5` | `height_cm = HTM4` (`[91, 244]`), `weight_kg = WTKG3 / 100` (`[23, 295]`), `bmi = _BMI5 / 100` (`[12, 70]`); lọc sentinel `9999/99999` từ `2015_formats.json`; assert `\|bmi_derived - bmi\| < 0.5` trên ≥ 99.5% dòng đủ 3 trường | Tránh `HEIGHT3` (base-12 + `9000`) & `WEIGHT2` (`+9000` offset) |
| `PHYSHLTH`, `MENTHLTH`, `POORHLTH` | `88 → 0`, `77 / 99 → NaN`, hợp lệ `[0, 30]`; `POORHLTH` bị skip khi `PHYSHLTH=0 & MENTHLTH=0` → `0` | Mã `88` nghĩa là **0 ngày** |
| `SLEPTIM1` | `77 / 99 → NaN`, hợp lệ `[1, 24]` | Không để `77/99` lọt thành giờ ngủ |
| Biến nhị phân (`1=Yes, 2=No`) | `1 → 1`, `2 → 0`, `7/9/NaN → NaN`; riêng `BPHIGH4`: `1 → 1`, `2/3/4 → 0` theo chuẩn Teboul | Chặn nhầm mã `2 > 1` |
| `_FRUTSUM`, `_VEGESUM`, `STRENGTH`, `DRNKANY5` | Giải mã trực tiếp qua `2015_formats.json` (`555/888 → 0`, `777/999 → NaN`, chuẩn hóa đơn vị) | Tránh lẫn đơn vị ngày/tuần/tháng |

#### Phân tầng Allowlist 4 lớp & Denylist chống nhân quả ngược

- **21 biến lõi (đối chiếu Teboul):** `BPHIGH4`, `TOLDHI2`, `BLOODCHO`/`CHOLCHK`, `_BMI5`, `SMOKE100`, `CVDSTRK3`, `CVDCRHD4`/`CVDINFR4`, `EXERANY2`, `_FRTLT1`, `_VEGLT1`, `_RFDRHV5`, `HLTHPLN1`, `MEDCOST`, `GENHLTH`, `MENTHLTH`, `PHYSHLTH`, `DIFFWALK`, `SEX`, `_AGEG5YR`, `EDUCA`, `INCOME2`.
- **`Tier 1A` (rủi ro nhân quả ngược thấp nhất):** `HTM4`, `WTKG3 / 100`, `_BMI5 / 100`, `SLEPTIM1`, `_RACE`, `MARITAL`, `EMPLOY1`, `RENTHOM1`, `VETERAN3`, `CHILDREN`, `USENOW3`, `STRENGTH`, `_FRUTSUM`, `_VEGESUM`, `_PAINDX1`, `DRNKANY5`.
- **`Tier 1B` (chức năng đồng thời — tách riêng đo độ nhạy):** `POORHLTH`, `DECIDE`, `DIFFDRES`, `DIFFALON`.
- **`Tier 2A` (bệnh nền đồng mắc chung):** `HAVARTH3`, `ASTHMA3`, `ADDEPEV2`, `CHCCOPD1`, `CHCSCNCR`, `CHCOCNCR`.
- **`Tier 2B` (rủi ro nhân quả ngược cao — chỉ chạy sensitivity):** `CHCKIDNY`.
- **Denylist (CẤM tuyệt đối trong `X`):** `PREDIAB1`, `PDIABTST`, `INSULIN`, `DIABAGE2`, `BLDSUGAR`, `FEETCHK*`, `DOCTDIAB`, `CHKHEMO3`, `EYEEXAM`, `DIABEYE`, `DIABEDU`, `BLIND`, `VIDFCLT2`, `VIEYEXM2`, `VICTRCT4`, `PNEUVAC3`, `FLUSHOT6`, `CHECKUP1`, `PERSDOC2`, `BPMEDS`, `_STATE`, `SEQNO`, `IDATE`, `_LLCPWT`, `_PSU`, `DISPCODE`, `QSTVER`.

#### Kiểm toán Skip-Pattern 2 lớp & Trọng số khảo sát `_LLCPWT`
- *Lớp 1 (Ngữ nghĩa Codebook):* Phân loại 6 kiểu giá trị thiếu (`structural_not_asked`, `skip_pattern_routed`, `refused_9`, `dont_know_7`, `invalid_out_of_range`, `ordinary_nan`); loại biến hỏi có điều kiện từ `DIABETE3` hoặc chăm sóc hậu chẩn đoán.
- *Lớp 2 (Chẩn đoán phụ, không xóa mù):* Xuất `reports/v2/track_b1_skip_audit.csv` gắn cờ mọi cột có chênh lệch missingness giữa 3 lớp `> 10 pp`; phải giải trình routing trước khi giữ lại.
- *Trọng số `_LLCPWT`:* **Không** đưa vào `X`; chỉ dùng ở bước **đánh giá độ nhạy** (`sample_weight = _LLCPWT`) để đối chiếu ước lượng mẫu khảo sát (*unweighted*) với ước lượng quần thể Hoa Kỳ (*weighted*).

---

### 1.4 Track B2 — BRFSS 2021 (Kiểm định chuyển giao theo thời gian)

- **Provenance:** Lưu `reports/v2/track_b2_provenance.json` (slug Kaggle, SHA-256, số dòng, tỷ lệ trùng, phân bố lớp). Ghi rõ giới hạn: đây là tập dữ liệu phái sinh cộng đồng theo quy ước Teboul (không phải file gốc CDC `LLCP2021.XPT`).
- **Kiểm toán Schema 4 lớp:**
  1. **Exact Value-Domain Assertions:** Kiểm tra miền giá trị cả 22 cột (`Income` kiểm tra miền gốc `1..11` **trước** khi gộp).
  2. **Polarity / Monotonicity Check:** Xác nhận chiều rủi ro dịch tễ học so với `Diabetes_012 == 2` (`P(y=2|HighBP=1) > P(y=2|HighBP=0)`, `GenHlth=5 > 1`, `Age=13 > 1`, `PhysActivity=1 < 0`) nhằm bắt lỗi đảo mã `0 ↔ 1`.
  3. **Nominal Bracket Schema Alignment:** Gộp `Income {9, 10, 11} → 8` để khôi phục ngưỡng danh nghĩa `>= $75,000` của `INCOME2` 2015 (*lưu ý: không tương đương sức mua thực do lạm phát 2015–2021*); ghi log tỷ lệ dòng thuộc `{9, 10, 11}` và dùng `np.rint(BMI)` khi rời rạc hóa `BMI_Category` / khóa TE.
  4. **Prevalence & Shift Diagnostics:** Tính **PSI**, **KS**, và **SMD** từng biến để định lượng mức dịch chuyển P(X) giữa 2015 và 2021.

---

## Phần 2 — Quy trình Phân tích Dữ liệu & Thực nghiệm Chuẩn V2

```mermaid
flowchart TD
    A["Track A: train.parquet (202,944 rows)"] --> B["Outer Split: 5 Stratified Folds (D1..D5)"]
    B --> C["Isolate D_k; Work strictly inside D_-k"]
    C --> D["1. Nested Feature-Group Selection (G0..G3)"]
    D --> E["2. Deterministic Optuna HPO (70/10/20 split)"]
    E --> F["3. Inner 4-Fold Cross-Fitting (88/12) -> clean P_in^(k)"]
    F --> G["4. Outer Refit on 100% D_-k (T_k = median best_iter) -> P_out^(k)"]
    F --> H["5. Level-2 Learning inside D_-k: Calibrator + Blend/Stack + Decision Rule"]
    G --> I["Evaluate frozen fold-k pipeline on untouched D_k"]
    H --> I
    I --> J["Aggregate 5 Outer Folds & Cluster-Aware Paired Bootstrap (B=2,000)"]
    J --> K["External Temporal Validation: Track B2 (BRFSS 2021)"]
    J --> L["Authoritative Local Refit + Honest SHAP + ModelContext Serving"]
```

### 2.1 Kiến trúc True Nested Cross-Fitting (`5 Outer × 4 Inner`)

Mục tiêu là loại bỏ hoàn toàn rò rỉ chọn đặc trưng, HPO và rò rỉ tầng 2 (khi fit calibrator/stacker trên outer-OOF đã thấy fold đích):

1. **Outer Isolation Boundary:** Chia `train.parquet` thành 5 outer folds bằng `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`. Với mỗi fold k ∈ {1..5}, tập `D_k` (~`40,589` dòng) bị cô lập tuyệt đối khỏi mọi bước học trên `D_{-k}` (~`162,355` dòng).
2. **Nested Feature-Group Selection:** Đánh giá 4 nhóm `G0..G3` bằng inner 4-fold CV chỉ trong `D_{-k}` (log độ ổn định lựa chọn vào `reports/v2/nested_fe_selection.json`).
3. **Deterministic Nested Optuna (`70 / 10 / 20`):** Tách `D_{-k}` phân tầng thành `hpo_fit` / `hpo_es` / `hpo_val` (~`113.6k / 16.2k / 32.5k` dòng). Train trên `hpo_fit`, early-stop chỉ trên `hpo_es`, tối ưu `Class-Balanced MultiClass Log-Loss` (log kèm `PR-AUC_1`) chỉ trên `hpo_val`.
4. **Inner Cross-Fitting (`K_inner = 4`):** Tách mỗi `D_{-k,-j}` thành `88% fit / 12% es`, ghi nhận `best_iter_{k,j}`, dự đoán trên `D_{-k,j}` để tạo mảng **Inner-OOF sạch `P_in^{(k, m)}`** kích thước `(|D_{-k}|, 3)`.
5. **Outer-Fold Refit đơn định:** Cố định `T_k = max(50, round(median_j(best_iter_{k,j})))`, refit trên 100% `D_{-k}` đúng `T_k` vòng (không early-stop trên `D_k`) → xuất `P_out^{(k, m)}`.
6. **Học Tầng 2 trong `D_{-k}`:** Toàn bộ Calibrator, SLSQP Blender, Meta-Stacker, và Decision Rule của fold `k` chỉ học trên `(P_in^{(k, :)}, y_{-k})`, sau đó áp nguyên trạng lên `P_out^{(k, :)}` của `D_k`.

### 2.2 Các tầng so sánh & Thí nghiệm đối chứng trực giao

- **4 tầng so sánh công bằng trên Track A:**
  - `Tier 0`: Baseline v1 (`Ordinal LGBM`, 1-seed, CV `0.4672`).
  - `Tier 1`: Đơn mô hình v2, 1-seed (`seed=42`) — đối chiếu trực diện 1-đổi-1 với v1.
  - `Tier 2`: Đơn mô hình v2, 3-seed bagging (`{42, 1042, 2042}`) — cô lập lợi ích bagging hạt giống.
  - `Tier 3`: Tổ hợp đa họ đã hiệu chuẩn / Meta-Stacker — cô lập lợi ích ensembling.
- **3 thí nghiệm đối chứng trực giao trên Track B1 (`2015.csv`, kiểm soát ceteris paribus với `CatBoost GPU` + `XGBoost GPU` native `NaN`):**
  1. *Hiệu ứng đặc trưng thuần túy:* Trên cùng tập ~`430k` dòng, so tuần tự `21 core → +Tier 1A → +Tier 1B → +Tier 2A → +Tier 2B (CHCKIDNY)`.
  2. *Hiệu ứng cỡ mẫu thuần túy:* Giữ nguyên 5 outer validation folds của ~`430k` dòng; lặp `R = 3` lần lấy mẫu con phân tầng ở mỗi outer train fold về đúng cỡ `253,680` dòng (`~202,944` train/fold).
  3. *Kiểm toán selection bias complete-case:* So tập complete-case (~`253k`) với mẫu con ngẫu nhiên cùng cỡ ở thí nghiệm 2 + bảng dịch chuyển phân bố giữa ~`177k` dòng bị loại và ~`253k` dòng giữ lại; kèm đánh giá độ nhạy trọng số `_LLCPWT`.

### 2.3 Đánh giá, chọn mô hình & chống Winner's Curse

- **Chuẩn hóa xác suất bắt buộc:** `sanitize_proba(P, eps=1e-6)` kiểm tra hữu hạn & không âm, `clip(P, eps, 1.0)` trước rồi chuẩn hóa tổng hàng về `1.0 ± 1e-12` sau.
- **Thứ bậc chọn mô hình (Lexicographic Hierarchy):**
  1. *Eligibility Floor:* Không rò rỉ (`test_v2_leakage.py` pass) + không thoái lui xếp hạng xác suất so với v1 winner (`ROC-AUC OvR >= 0.7800`, `PR-AUC_1 >= 0.0340`).
  2. *Primary Metric:* Cao nhất về **Outer Nested 5-Fold CV Macro-F1**.
  3. *Parsimony & Fold Consistency Gate:*
     - Promote v2 thay v1: `Δ Macro-F1 > 0` trên `>= 4/5` outer folds **và** `95% CI` của **Cluster-Aware Paired Bootstrap** (`B = 2,000`, resampling theo cụm `hash(21 raw features)`) nằm trên `0`.
     - Biên độ tối thiểu khi tăng độ phức tạp (trên `>= 4/5` folds): `3-seed` vs `1-seed` `>= +0.0015`; `Affine` vs `Multiplier` `>= +0.0020`; `GBDT Blend/Stack` vs `Single` `>= +0.0020`; `GBDT + Deep Tabular` vs `Pure-GBDT` `>= +0.0030`.
  4. *Tie-Breaker (`|Δ Macro-F1| < 0.0010`):* `PR-AUC_1` > `ROC-AUC OvR` > `Class-Balanced Log-Loss` > kiến trúc đơn giản hơn.
- **Thứ bậc báo cáo Track B2 (BRFSS 2021):**
  - *Chính (Unadjusted External Evaluation):* Metric threshold-free (`ROC-AUC OvR`, `PR-AUC OvR`, `PR-AUC_1`, `Log-Loss`, `Class-Balanced Log-Loss`, `ECE`) và frozen 2015 pipeline (`Macro-F1`, `F1/Recall/Precision` từng lớp).
  - *Phụ (Sensitivity):* Saerens et al. (2002) EM prior adjustment (ghi rõ giới hạn giả định label-shift thuần túy).

### 2.4 Giải thích (SHAP 3 bậc trung thực), Phân tích lỗi & Công bằng

- **Hợp đồng SHAP 3 bậc** *(cấm quy đổi heuristic log-odds rồi gọi là exact probability-space Shapley)*:
  - **Bậc A — Exact Probability-Space TreeSHAP:** Dùng cho Binary/Ordinal `LightGBM` hoặc `XGBoost` (hoặc blend tuyến tính thuần `Identity` calibration) qua `shap.TreeExplainer(..., data=X_bg, model_output="probability")`.
  - **Bậc B — End-to-End Probability-Space Shapley trên 21 biến gốc:** Bọc `full_pipeline.predict_proba(X_raw_21)` bằng `shap.KernelExplainer` / Permutation Shapley (`n_bg = 50`) — bắt buộc cho `CatBoost`, pipeline có calibration phi tuyến hoặc meta-stacker.
  - **Bậc C — Fallback Log-Odds minh bạch:** Khi Bậc B vượt ngân sách `p95 > 500 ms` trên CPU local, dùng native `CatBoost.get_feature_importance(Pool, type="ShapValues")` và **gắn nhãn công khai `shap_space = "log_odds"`** (tuyệt đối không nhân `100` để hiển thị `%`).
- **6 bất biến SHAP kiểm thử tự động:** additivity `< 1e-4` trên cả 3 lớp, baseline khớp `E[f(X_bg)]`, chuẩn hóa & tổng bằng 0 qua 3 lớp (probability space), tính đơn điệu lâm sàng, tương quan `> 0.98` với `KernelExplainer(nsamples=2000)`, an toàn đầu vào biên.
- **Error, Fairness & Serving:** Theo dõi phân bố nhầm lẫn Class 1 (`True1_Pred0` / `True1_Pred2`), kiểm toán fairness theo `Sex`, `Age_Group`, `Income_Group`, và đóng gói phục vụ qua một `ModelContext` bất biến (`@dataclass(frozen=True)`) tải nguyên tử theo `MODEL_VERSION=v1|v2`.

### 2.5 Thực thi Kaggle & Tái lập Local

- **Tách kernel theo phần cứng (offline, `enable_internet: false`):**
  - `kernel_00_smoke_pilot` (`2×T4 GPU`): mini-train thật 10k dòng cả 5 stack + đo pilot wall-clock.
  - `kernel_01a_track_a_gbdt_gpu` (`2×T4 GPU`): GPU 0 `CatBoost`, GPU 1 `XGBoost` (`subprocess.Popen`, cấm `fork()` sau khởi tạo CUDA; khóa `OMP_NUM_THREADS=2`).
  - `kernel_01b_track_a_gbdt_cpu` (`CPU-only`, 0 GPU quota): `LightGBM GBDT/ET`, `CatBoost CPU CTR`, `Spline LR`.
  - `kernel_02_track_a_deep` (`2×T4 GPU`): `ResNet+PLR`, `TabM`, `FT-Transformer` (pure PyTorch).
  - `kernel_03_track_a_stack` (`CPU-only`): Nested Calibration + Blend + Stack + Decision Rule + Paired Bootstrap.
  - `kernel_04_track_b_cdc_2021` (`2×T4 GPU`): Track B1 (`2015.csv`) & Track B2 (`BRFSS2021.csv`).
- **An toàn checkpoint & artifact:** Ngưỡng dừng mềm `10h / 12h`, ghi nguyên tử `.tmp → fsync → os.replace`, Optuna SQLite resume, hợp nhất log duy nhất vào `reports/v2/experiments_v2.csv`, và build bundle phục vụ chính thức cục bộ qua `scripts/refit_v2_local.py` (kèm `--check-parity` đối chiếu Kaggle native refs).

---

## Phần 3 — Danh mục Mô hình Thích hợp & Chiến lược Lựa chọn

### 3.1 Ma trận mô hình khuyến nghị (Level-1 Base Models)

| Họ mô hình | Biến thể & Cấu hình V2 | Schema tương thích | Phần cứng | Ưu điểm / Vai trò trên BRFSS |
|---|---|---|---|---|
| **CatBoost** | GPU Flat (`25` trials, `border_count=254`, `Bernoulli`), GPU Ordinal (`20` trials × 2 heads, clip vs PAV); **CPU Binary Ordinal CTR** (`max_ctr_complexity=3`) | `tree_numeric` (GPU) / `tree_catboost_cat` (CPU CTR) | `GPU 0` / `CPU-only` | Xếp hạng xác suất mạnh nhất ở v1 (`ROC-AUC 0.788`, `PR-AUC_1 0.0364`); xử lý native `NaN` (Track B1) & tương tác bậc cao |
| **XGBoost** | GPU Flat (`30` trials), Ordinal (`20` × 2), Hierarchical (`20` × 2); regularization chặt (`depth=3..7`, `min_child_weight=15..150`, `reg_lambda=0.5..50`) | `tree_numeric` | `GPU 1` | Kiểm soát overfit tốt hơn v1; đa dạng hóa lỗi với CatBoost; hỗ trợ native `NaN` & Exact TreeSHAP |
| **LightGBM** | CPU GBDT (`20` trials) & ExtraTrees (`15` trials) | `tree_numeric` | `CPU-only` (0 GPU quota) | Huấn luyện nhanh, tạo cây leaf-wise bổ sung đa dạng; ExtraTrees giảm phương sai ở vùng Class 1 thưa |
| **Deep Tabular (Pure PyTorch)** | `ResNet+PLR`, `TabM (k=16..32)`, `FT-Transformer (d=64..128, L=2..3)`; loss: `Standard CE`, `Logit-Adjusted CE` *(trừ ngược `τ·log(π)` trước khi xuất xác suất)*, `Unconstrained Dual-BCE Ordinal` (`fp16` matmul, `fp32` softmax/loss) | `neural_linear` | `2×T4 GPU` | Bắt biểu diễn mượt khác họ cây; chỉ đưa vào tổ hợp nếu đạt `PR-AUC_1 >= 0.0336` và vượt **`NN Inclusion Margin` (`Δ Macro-F1 >= +0.0030` trên `>= 4/5` folds)** |
| **Spline Linear** | `Spline LogisticRegression` (grid `10` mức `C`) | `neural_linear` | `CPU-only` | Baseline mượt, xác suất ổn định cao, dễ hiệu chuẩn, làm đa dạng hóa tầng blending |

### 3.2 Chiến lược phân rã 3 lớp

| Chiến lược | Cơ chế | Khi nào ưu tiên |
|---|---|---|
| **Flat Multiclass** | Dự đoán đồng thời 3 lớp qua softmax | Tận dụng trực tiếp `ROC-AUC` & stacking xác suất chung (`SoftVoting` / `SLSQP`) |
| **Ordinal (Frank & Hall)** | 2 đầu nhị phân `P(y > 0)` & `P(y > 1)` (kiểm chứng clip vs PAV + `sanitize_proba`) | Tôn trọng thứ tự lâm sàng `0 < 1 < 2`; tương thích tốt nhất với **Bậc A Exact TreeSHAP** (LGBM/XGB) |
| **Hierarchical 2-Stage** | Tầng 1: `0` vs `{1, 2}`; Tầng 2: `1` vs `2` | Chuyên biệt hóa ranh giới khó giữa tiền tiểu đường và tiểu đường |
| **One-vs-Rest (OvR)** | 3 bộ nhị phân độc lập | Giữ làm mốc đối chứng phụ (không ưu tiên nếu xác suất lệch thang) |

### 3.3 Tầng 2: Hiệu chuẩn, Tổ hợp & Luật quyết định (Level-2)

- **Calibration** *(so sánh trên inner-CV trong `D_{-k}`)*: `Identity`, `Temperature Scaling` (1 tham số), `Vector Scaling` (6 tham số), `Dirichlet Calibration` (L2-regularized), và `Platt` cho nhánh nhị phân.
- **Blending & Meta-Stacking:**
  - *Non-negative `SLSQP` Blend* tối ưu `MultiClass Log-Loss` & `Class-Balanced Log-Loss`.
  - *Shallow Meta-Stacker:* `LogisticRegression` (L2 mạnh) hoặc `LGBM` nông (`max_depth=2, min_child_samples=500`) trên `log(sanitize_proba(P_in))` + tập nhỏ biến ngữ cảnh sạch (`Age`, `GenHlth`, `BMI`, `CardioRiskScore`, `CholCheck`; không dùng cluster ID).
- **Luật quyết định tối ưu `Macro-F1` (`src/data_mining/decision_v2.py`):**
  1. **Multiplier Rule (2-DOF — baseline):** `argmax_c (w_c * p_c)` với `w_0 = 1.0`.
  2. **Batch-Level Plug-in Affine Rule (4-DOF — ứng viên):** `argmax_c (alpha_c * p_c - beta_c)` (khóa gauge `alpha_0 = 1, beta_0 = 0`), tối ưu bằng damped fixed-point (`lambda = 0.5`, lưu liên tục `best_theta` chống dao động) + Powell/Nelder-Mead; chỉ thay Multiplier nếu thắng `>= +0.0020` trên `>= 4/5` outer folds.
  3. **Full 3×3 Utility Matrix (5-DOF):** Tùy chọn đối chứng phụ.
  - Xuất 3 profile ngưỡng tham chiếu: *Balanced Macro-F1*, *High-Sensitivity Screening* (`Recall_1 ≈ 25–40%`), và *Calibrated Probabilities Only*.

### 3.4 Mô hình không giám sát bổ trợ (Kế thừa v1)

- **`HealthProfileClusterer` (`K-Means`, `k = 6`, kiểm chứng đối chiếu `K-Prototypes` & Ward Agglomerative):** Fit nghiêm ngặt không chứa `Diabetes_012`, dùng để phân tầng hồ sơ nguy cơ trực quan trên GlucoLens (`2.08%` đến `32.72%` at-risk).
- **`FP-Growth` (kế thừa đối chiếu `Apriori`):** Khai phá luật kết hợp hỗ trợ thấp (*low-support*) chuyên biệt cho lớp hiếm `Diabetes=1` và luật bệnh lý `Diabetes=2`.
