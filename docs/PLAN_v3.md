# KẾ HOẠCH V3 (REV 4) – THIẾT KẾ THỰC CHỨNG, KHÓA ĐỊNH NGHĨA NGHIÊN CỨU, CHỐNG THIÊN LỆCH & ĐÁNH GIÁ `3-Class Macro-F1` TRUNG THỰC

> **Tài liệu:** Spec Delta & Kế hoạch Triển khai Chi tiết (`PLAN_v3`, **Revision 4 — Đã đóng toàn bộ 37 điểm rà soát thuộc 5 nhóm ưu tiên sau 3 vòng `doubt-driven-development` + cross-model audit**) — *Trạng thái: **Ready for Final User Approval (Chưa triển khai code)***  
> **Kế thừa từ:** [PLAN.md](PLAN.md) (v1), [PLAN_v2.md](PLAN_v2.md) (v2 hoàn tất, 80 thí nghiệm trong `reports/v2/experiments_v2.csv`)  
> **Hạ tầng:** Kaggle **GPU Tesla T4 × 2** (`NvidiaTeslaT4`, `4 CPU cores`, `~29 GB RAM`, `12h/phiên`, `30h/tuần`, `enable_internet: false`) + Windows `.venv` Python `3.12.10` (**không cài `torch` / `onnxruntime` / `cleanlab` local**)  
> **Phạm vi:** Chỉ tài liệu kế hoạch (chưa viết/sửa code), bỏ qua hoàn toàn Tuần 6 (báo cáo PDF cuối kỳ, slide 15–20 trang).

---

## 1. Mục tiêu Hợp đồng, Đối chiếu Artifact & Khóa Định nghĩa Nghiên cứu

### 1.1 Mốc đối chiếu chính thức & Phân loại Trung thực Trạng thái Holdout

| Nguồn dữ liệu | Nguồn artifact đã commit | Quy mô & tỉ lệ `0 : 1 : 2` | 3-Class Macro-F1 | Binary Macro-F1 | OvR-AUC / Bin-AUC |
|---|---|---|---:|---:|---:|
| **BRFSS Track A (v1)** | `reports/final_test_results.json` (`SoftVoting`) | `202,944` train / `50,736` test (`84.24 / 1.83 / 13.93%`) | **`0.4683`** CV / **`0.4656`** Test | — | **`0.7847`** CV / **`0.7840`** Test |
| **BRFSS Track A (v2, 16 model True Nested `5×4`)** | `reports/v2/kernel_03_out/stacking_results.json` | `202,944` train (`46.14 : 1 : 7.63`) | `0.4676` (`single_catboost`) / `0.4680` (`blend_all`) | `0.6877` *(docs diagnostic)* | `0.7882–0.7893` / `0.8244` |
| **BRFSS Track B1 (`2015.csv`, `04A`)** | `reports/v2/kernel_04a_out/track_b1_results.csv` & `docs/data_diagnostics_and_model_selection.md` | `440,658` valid raw / `440,439` dedup (`85.25 / 1.75 / 13.00%`) | `0.4675` (`core_21`) → `0.4754` (`+all`, `_LLCPWT`: `0.4856`) | — | `0.7975 → 0.8062` / — |
| **BRFSS Extended (`2011–2019 → 2023`, `04C`)** | `reports/v2/kernel_04c_out/log.csv` | `1,860,651` train → `431,969` test `2023` | `0.4782` (`_LLCPWT`: `0.4908`, `F1_1 = 0.0955`) | — | `0.7932` / — |
| **BRFSS Track B2 (`BRFSS 2021`, zero-shot)** | `reports/v2/track_b2_external_2021.json` & `kernel_04c_out/log.csv` | `236,378` (`83.42 / 2.38 / 14.20%`) | v1 `0.4616` → v2 `0.4641` → ext `0.4670` *(EM: v1 `0.4560`, v2 `0.4454`, `04C ext_xgb` `0.4670→0.1145`)* | — | `0.7660 → 0.7740 → 0.7760` |
| **NHIS `2019–2024` (baseline v2 trong repo)** | `src/data_mining/nhis.py`, `reports/v2/nhis/nhis_model_probe.csv` | `182,548` (`79.91 / 9.25 / 10.84%`, **26 biến**) | *(chưa lưu 3C trong CSV)* | `0.7071` (`LGBM d=4`) | `0.8049` / `0.8263` |
| **NHANES `2005–2023` (non-glucose)** | `reports/v2/nhanes/nhanes_signal_ceiling.csv` | `47,495` (`59.50 / 23.35 / 17.15%`, *nhãn lai `lab_hba1c_012`*) | `0.5535` (10 feat) → `0.5570` (16 feat) | — | `0.7821 → 0.7870` / — |
| **NHANES `2005–2023` (+ `FPG`)** | `reports/v2/nhanes/nhanes_signal_ceiling.csv` | `23,049` (17 feat, *nhãn lai `lab_hba1c_012`*) | `0.6749` (`acc = 0.7137`, `rec1 = 0.5362`) | — | `0.8573` / — |

*(Lưu ý nguồn gốc `0.4672`: chỉ là hằng số `v1_baseline_nested_cv_macro_f1` lưu trong `stacking_results.json`; số chính xác trong `reports/final_test_results.json` là `0.4683` CV / `0.4656` Test / `0.7847` AUC CV / `0.7840` AUC Test. Mọi con số dự báo chưa kiểm chứng bị loại bỏ hoàn toàn.)*

**Phân loại trung thực trạng thái các tập holdout (Rev 4 #5):**
- **`NHANES 2021–2023` (`_L`)**, **`NHANES OGTT 2015–2016` (`_I`)**, và **`NHIS 2024`** được phân loại chính thức là **Semi-Blind Locked Holdouts (Locked from Rev 1 onward)** — **KHÔNG** tuyên bố là holdout nguyên bản chưa từng được chạm tới (*pristine untouched holdouts*), vì các thống kê tổng hợp (số dòng, tỉ lệ lớp, `RIDEXPRG`/`DIQ050`/`DIQ070`, phân bố PSU/strata) và các probe khám phá trước khi lập `PLAN_v3` đã từng quan sát tổng hợp các năm này.
- Kể từ Rev 1 trở đi, toàn bộ model selection, hyperparameter tuning, calibration, blending, và thresholding đều bị khóa nghiêm ngặt trên Dev Pool và được bảo vệ bằng **One-Shot Holdout Chain-of-Custody Ledger** (§6).

### 1.2 Headline Primary Benchmark, Định nghĩa Cohort `V3-C` & Tiêu chí Thành công 3 Bậc

- **Chưa có bằng chứng thực nghiệm** cho thấy dữ liệu khảo sát tự khai thuần túy (`BRFSS`/`NHIS`) đạt được `3-Class Macro-F1 ≥ 0.80` (chúng tôi **không** khẳng định *"bất khả thi về mặt lý thuyết thông tin"*).
- **Phạm vi mục tiêu (Rev 4 #7):** **`Track V3-C`** trên NHANES là **benchmark chính duy nhất (sole Headline Primary benchmark)** của V3. Kết quả của `V3-C` (nhánh có xét nghiệm nhịn ăn `FPG`, `INS`, `TRIGLY`, `BIOPRO`, `CBC`) **TUYỆT ĐỐI KHÔNG** được dùng để đại diện hay ngoại suy cho quần thể khảo sát tự khai thuần túy như **`BRFSS`** hoặc **`NHIS`**.
- **Định danh & chính sách khóa cứng cho `V3-C` (Rev 4 #1, #2, #3):**
  - **Đổi tên chính thức:** Đổi tên cohort từ cách gọi cũ (ngụ ý *"chưa chẩn đoán và chưa điều trị"*) → **`Fasting Never-Clinician-Told Adults`** (vì phạm vi NHANES hiện tại **không** bao gồm dữ liệu kiểm chứng đơn thuốc/dược độc lập như `RXQ_RX`, nên không thể chứng minh tuyệt đối người tham gia không dùng thuốc hạ đường huyết).
  - **Khóa chính sách `DIQ160` theo Lựa chọn A:**
    - **Primary `V3-C`:** `DIQ010 == 2 AND DIQ160 == 2` (chưa từng được bác sĩ chẩn đoán ĐTĐ **và** chưa từng được báo tiền ĐTĐ).
    - **Auxiliary Slice 1 (`V3-C-Aux-ToldPre`):** `DIQ010 == 2 AND DIQ160 == 1` (chưa chẩn đoán ĐTĐ nhưng từng được báo tiền ĐTĐ).
    - **Auxiliary Slice 2 (`V3-C-Aux-Borderline`):** `DIQ010 == 3` (bác sĩ từng báo borderline).
  - **Chính sách trung thực với skip-pattern `DIQ050` / `DIQ070` (`DID070` ở `2005–2008`):** **TUYỆT ĐỐI KHÔNG** suy luận "không dùng thuốc / untreated" từ giá trị `NaN` do CDC skip-pattern. Kiểm tra thực tế trực tiếp trên file XPT gốc trong nhóm `DIQ010 == 2 & DIQ160 == 2`:
    - `DIQ070/DID070`: **`100% NaN`** (`15,450 / 15,450` ở Dev `2005–2020`; `2,315 / 2,315` ở Holdout `2021–2023`).
    - `DIQ050`: ở Dev `2005–2020` có `{2.0: 12,531, NaN: 2,916, 1.0: 3}` (tức `NaN` ở toàn bộ `2017–2020`); ở Holdout `2021–2023` là **`100% NaN`** (`2,315 / 2,315`).
    - **Quy tắc lọc duy nhất:** chỉ loại bỏ bản ghi tự khai dùng thuốc rõ ràng hoặc Refused/Don't know (**`DIQ050 ∈ {1, 7, 9}`** hoặc **`DIQ070/DID070 ∈ {1, 7, 9}`** — loại đúng `3` dòng ở Dev); mọi giá trị `NaN` do skip-pattern được gắn nhãn trung thực là *"unasked via CDC skip pattern — NOT independently verified untreated"*.
- **Thước đo Headline & Tiêu chí Thành công 3 Bậc (Rev 4 #37):**
  - **Con số chốt duy nhất:** **`V3-C` Unweighted `3-Class Macro-F1` tại `100% coverage`** trên Semi-Blind Locked Holdout `2021–2023`, trình bày bắt buộc cùng: (a) **Stratified Non-Parametric Bootstrap `95% CI`** (§4.3), (b) **NCHS `WTSAF`-weighted `3C Macro-F1` + Delete-1 PSU Jackknife `95% CI`** (§4.3), và (c) chênh lệch ghép cặp so với **2 comparator `FPG`-only** (`ADA Rule: <100 / 100–<126 / ≥126` & `FPG-only Calibrated ML` dùng đúng cùng quy trình calibration/thresholding).
  - Do Holdout `2021–2023` của `V3-C` chỉ có **`41` ca Class 2 (`1.77%`, `24/30` PSUs, `14/15` strata)** trước lọc `FASTQX_L` (ước lượng `~37–40` ca sau `PHAFSTHR ≥ 8h`), phân biệt rõ **point estimate** với **bằng chứng thống kê khái quát hóa**:
    1. **`Tier 1 — Statistically Confirmed ≥ 0.80`:** `point ≥ 0.80` **VÀ** `95% CI lower bound ≥ 0.80` (đồng thời vượt `FPG-only ML` với paired `ci_low(Δ) > 0`).
    2. **`Tier 2 — Point ≥ 0.80 / Underpowered Generalization Evidence`:** `point ≥ 0.80` **NHƯNG** `95% CI lower bound < 0.80` — công bố trung thực rằng mục tiêu `≥ 0.80` **chưa** được xác nhận đủ chính xác về mặt thống kê do cỡ mẫu Class 2 nhỏ (`n_2 ≈ 41`).
    3. **`Tier 3 — Below 0.80 (Failure Branch Triggered Unconditionally)`:** `point < 0.80` — kích hoạt ngay Nhánh Thất bại **bất kể** `V3-B2`, `S1 Binary`, hay `S2 Selective Referral` có đạt `≥ 0.80` hay không; báo cáo trung thực điểm thực đo, khoảng cách tới `0.80` và delta thực so với `FPG-only ML`, tuyệt đối không chạm tập test hay hạ cổng kiểm tra.
- **Phân tích phụ (KHÔNG thay thế metric chính):** **S1** (`Binary 0 vs {1,2}` `100% cov`), **S2** (`Selective Referral`, xem §5.3).
- **Ranh giới lâm sàng:** Mô hình V3 là nghiên cứu ước lượng trạng thái `HbA1c` hỗ trợ sàng lọc nguy cơ — **KHÔNG** thay thế xét nghiệm máu `HbA1c` lâm sàng (`INS` không phải xét nghiệm sàng lọc thường quy; khi đã lấy máu tĩnh mạch nhịn ăn, xét nghiệm `HbA1c` trực tiếp có chi phí biên thấp).

### 1.3 Bảng Track Độc lập & Số liệu Thực đo Trên Đĩa Gốc (Rev 4 #4, #13)

*Tất cả số lượng dưới đây được tính trực tiếp từ file XPT/CSV gốc trên đĩa cục bộ (NHANES `2005–2023` với `RIDAGEYR ≥ 18`, loại nghiêm ngặt `RIDEXPRG ∈ {1, 3}` và nữ `20–44` có `RIDEXPRG = NaN`; NHIS `2019, 2021–2024` loại đúng `SEX_A/AGEP_A` ngoài phạm vi và `PREGNOW_A`). Số liệu sau lọc `PHAFSTHR ≥ 8h` cho `2015–2023` (`FASTQX_I/P/L`) sẽ được khóa tự động trong `reports/v3/nhanes_clinical_audit.json` ở Task 1.*

| Track | Quần thể (Target Population) & Lọc chuẩn | Dev Pool (`CV 5×4`) — Exact Count, `0/1/2` & Class-2 Support | Locked Holdout (Semi-Blind, 1-shot!) — Exact Count, `0/1/2` & Class-2 Support |
|---|---|---|---|
| **`V3-C` (HEADLINE PRIMARY)** | **Fasting Never-Clinician-Told Adults**: `DIQ010=2 & DIQ160=2`, excl explicit med `{1,7,9}`, `RIDAGEYR≥18`, `RIDEXPRG∉{1,3}`, `WTSAF>0`, `LBXGH & LBXGLU notna`, `PHAFSTHR≥8h` *(nhãn `pure_hba1c_012`)* | `2005–2020` *(pre-`FASTQX` `15–20`)*: **`n = 15,447`** (`11,150 [72.18%] / 3,942 [25.52%] / 355 [2.30%]`) · **`109/114` strata**, **`172/233` PSUs** có C2 *(riêng `2005–2014`: lọc `PHAFSTHR≥8h` giảm `10,673 → 9,913 [-7.1%]`, C2 `254 → 227 [2.29%]`)* | `2021–2023` *(pre-`FASTQX_L`)*: **`n = 2,315`** (`1,773 [76.59%] / 501 [21.64%] / 41 [1.77%]`) · **`14/15` strata** *(1 stratum có 0 ca C2!)*, **`24/30` PSUs** có C2 — **severely underpowered** |
| **`V3-C-Aux-ToldPre`** *(Aux Slice 1)* | `DIQ010=2 & DIQ160=1`, excl explicit med `{1,7,9}`, fasting | `2005–2020`: **`n = 1,094`** (`494 / 502 / 98 [8.96%]`) · `64/114` strata, `85/224` PSUs | `2021–2023`: **`n = 366`** (`148 / 194 / 24 [6.56%]`) · `12/15` strata, `16/30` PSUs |
| **`V3-C-Aux-Borderline`** *(Aux Slice 2)* | `DIQ010=3` (borderline), excl explicit med `{1,7,9}`, fasting | `2005–2020`: **`n = 368`** (`107 / 202 / 59 [16.03%]`) · `45/103` strata, `53/169` PSUs | `2021–2023`: **`n = 103`** (`35 / 52 / 16 [15.53%]`) · `9/15` strata, `11/29` PSUs |
| **`V3-C-OGTT`** *(Isolated Secondary)* | `DIQ010=2 & DIQ160=2`, `WTSOG2YR>0`, `LBXGLT.notna()`, `PHAFSTHR≥8h` (**không** kế thừa bất kỳ cấu hình nào từ `V3-C` có chứa `2015–2016`!) | `2005–2014` *(sau `PHAFSTHR≥8h`)*: **`n = 8,983`** (`6,600 / 2,192 / 191 [2.13%]`) · `69/75` strata, `104/154` PSUs | `2015–2016` *(pre-`FASTQX_I`)*: **`n = 1,516`** (`1,076 / 410 / 30 [1.98%]`) · `13/15` strata, `16/30` PSUs — **severely underpowered** |
| **`V3-B2`** *(Secondary + `V3-B2-NoMed`)* | **All Fasting Adults** (`DIQ010∈{1,2,3}`, `WTSAF>0`, `pure_hba1c_012`; **cấm** mask `INS` theo `DIQ050`; `V3-B2-NoMed` loại explicit med `{1,7,9}` đồng đều cho cả nhánh có/không `INS`) | `2005–2020` *(pre-`FASTQX` `15–20`)*: **`n = 19,664`** (`11,976 / 5,369 / 2,319 [11.79%]`) · `114/114` strata, `233/233` PSUs | `2021–2023` *(pre-`FASTQX_L`)*: **`n = 3,290`** (`2,004 / 878 / 408 [12.40%]`) · `15/15` strata, `30/30` PSUs |
| **`V3-B1a`** *(Secondary, Non-Glycemic Full)* | `DIQ010∈{1,2,3}`, `WTMEC2YR`/`WTMECPRP`/`WTPH2YR>0` *(`WTPH2YR` nằm trong `GHB_L.xpt`!)*, NO `TRIGLY/INS/FPG/TG_HDL/AIP`, `±CBC` | `2005–2020`: **`n = 40,602`** (`24,923 / 10,968 / 4,711 [11.60%]`) · `114/114` strata, `233/233` PSUs | `2021–2023`: **`n = 5,943`** (`3,639 / 1,584 / 720 [12.12%]`) · `15/15` strata, `30/30` PSUs |
| **`V3-B1b`** *(Secondary, Fasting Non-Glycemic)* | Cùng cohort với `V3-B2` (`19,664` Dev / `3,290` Holdout pre-`FASTQX`), NO `FPG/TyG/HOMA/QUICKI`, có `TRIGLY/INS`, `±CBC` *(tách `V3-B1b-NeverTold` nếu đánh giá trên cohort `V3-C`)* | Như `V3-B2` (`19,664`) | Như `V3-B2` (`3,290`) |
| **`V3-A`** *(Secondary, NHIS)* | **NHIS Sample Adult** `{2019, 2021–2023}` (**loại `2020`**), lọc `SEX_A/AGEP_A/PREGNOW_A` đúng universe, `Diabetes_012` tự khai | `118,652` raw → `118,343` age/sex → `117,505` non-preg (`811` preg + `27` ref/DK/NA) → **`117,317`** valid target (`94,037 [80.16%] / 10,575 [9.01%] / 12,705 [10.83%]`; **`8.89 : 1 : 1.20`**, `K=4` bag **`2.22 : 1 : 1.20`**) · `208/208` strata, `2,415/2,536` C1 PSUs, `2,468/2,536` C2 PSUs | `2024`: `32,629` raw → `32,572` age/sex → `32,329` non-preg (`238` preg + `5` ref/DK/NA) → **`32,282`** valid target (`24,988 [77.41%] / 3,598 [11.15%] / 3,696 [11.45%]`; `6.94 : 1 : 1.03`) · `52/52` strata, `647/662` C1 PSUs, `650/662` C2 PSUs |

### 1.4 Lằn ranh đỏ ("Not Doing")

- **KHÔNG** dùng `lab_hba1c_012` ở bất kỳ track V3 chính thức nào.
- **KHÔNG** dùng `DIQ050 == 1` hoặc `DIQ070 == 1` để gán `NaN` có điều kiện cho `INS/HOMA/QUICKI`, và **KHÔNG** suy luận "untreated" từ skip-routed `NaN`.
- **KHÔNG** trộn raw rows hay target labels giữa `BRFSS`, `NHIS`, và `NHANES` *(ngoại lệ duy nhất: frozen transfer teacher huấn luyện trên `BRFSS 2011, 2013, 2017` trên 12 biến chuẩn hóa ngữ nghĩa, §3.2)*.
- **KHÔNG** dùng `LBXSGL`, `LBDSGLSI`, `LBXSOSSI` trong bất kỳ recipe mặc định nào.
- **KHÔNG** đưa các biến crosswalk `Partial` (ví dụ `URBRRL → URBRRL23`) vào feature set chính `V3-A`.
- **KHÔNG** mở, đọc, hoặc tính SHA-256 trên `data/processed/test*.parquet` hay `test_indices*.npy` của BRFSS Track A trong V3.
- **KHÔNG** mở holdout (`NHANES 2021–2023`, `OGTT 2015–2016`, `NHIS 2024`) trước khi `K03` khóa checksum `winning_recipe_v3_<track>.json` (chạy Job 3 qua Chain-of-Custody Ledger).
- **KHÔNG** cài `torch`, `onnxruntime`, `cleanlab` vào `.venv` Windows local nếu chưa được người dùng phê duyệt.
- **KHÔNG** dùng mô hình surrogate để né GlucoLens serving gate (`additivity < 1e-4` và `end-to-end p95 < 150 ms/row`).

### 1.5 Đề xuất Tu chỉnh Hợp đồng (Giữ nguyên 7 Quyết định Cốt lõi Rev 3)

1. **BRFSS read-only:** Giữ BRFSS (`2015/2011–2023`) làm baseline chỉ đọc; ngoại lệ duy nhất là teacher đóng băng huấn luyện trên **`BRFSS 2011, 2013, 2017`** (`12` biến khớp ngữ nghĩa tại §3.2; loại `2015`, `2019`, `2023`).
2. **Anti-Bias chỉ trong training folds & cấm trên continuous regressors:** Đồng bộ 1 bảng tham số duy nhất tại §4.1 & §5.1 (`AB-0`, `AB-1a α ∈ {0.25, 0.50}`, `AB-1b τ ∈ {0.5, 1.0}` PyTorch only, `AB-2 K=4` NHIS only; Northcutt `C_{ỹ,y*}` audit-only trên inner-inner OOF NHIS). Tuyệt đối cấm áp `AB-1a/1b/2` lên `HbA1c_pct` continuous distributional regressors.
3. **Hard GlucoLens Serving Gate (KHÔNG waiver):** Đo **end-to-end trên toàn bộ pipeline & ensemble cuối cùng** (preprocessing + 5-fold committee aggregation + blending + calibration) — bắt buộc **`SHAP additivity < 1e-4`** VÀ **`p95 < 150 ms/row`** (`10` warm-up + `200` timed single-row calls trên Windows CPU). Nếu recipe thắng cuộc chứa `.pt` hoặc không đạt 2 cổng này → giữ **Research-Only**.

---

## 2. Bản đồ Năng lực & Kiến trúc 3 Job Tách biệt (Zero-Leakage Execution Flow)

| Module ID | Trách nhiệm chính | Đầu ra / File sở hữu | Phụ thuộc |
|---|---|---|---|
| `v3-freeze` | Đóng băng SHA-256 gắn **`git_commit_sha` + `working_tree_status`** cho models/reports/configs V1/V2 + xuất manifest **79 pytest node IDs** | `scripts/freeze_v1_v2_checksums.py`, `data/manifests/v1_v2_frozen_checksums.json`, `tests/v1_v2_baseline_nodeids.txt`, `tests/test_v3_compat.py` | — |
| `v3-nhanes-clinical-etl` | Tải XPT bổ sung, xác thực CDC bridging equations vào JSON, áp strict allowlists, kiểm `RIDEXPRG` 4 nhánh, attrition theo class/demographics, composite overlap check, tách vật lý Dev vs Holdout | `scripts/download_nhanes_clinical_v3.py`, `data/manifests/{nhanes_clinical_v3,nhanes_assay_equations_v3}.json`, `src/data_mining/nhanes_clinical_v3.py`, `data/processed/nhanes_v3/*.parquet`, `reports/v3/nhanes_clinical_audit.json` | `v3-freeze` |
| `v3-nhis-expanded-etl` | Strict allowlist loại `Partial` khỏi core, `PREGNOW_A` universe, `f"{year}_{HHX}"`, loại `2020`, attrition & composite overlap, teacher `BRFSS 2011/2013/2017` (`12` biến semantic mapping) | `src/data_mining/nhis_v3.py`, `scripts/build_nhis_v3.py`, `scripts/train_brfss_nhis_teacher.py`, `reports/v3/{nhis_semantic_crosswalk.csv,nhis_schema_audit.json}` | `v3-freeze` |
| `v3-antibias-engine` | Thuần `numpy/pandas/sklearn` (**0 `torch`/`cleanlab`**): `AB` variants, geometric-mean 3-pair `w_fair`, 3-level ESS skip-and-log, 4-state fairness gate, Northcutt audit, domain-preserving jackknife + Taylor cross-check + stratified bootstrap CI | `src/data_mining/antibias_v3.py`, `tests/test_v3_antibias.py` | — |
| `v3-distributional-hba1c` | CatBoost `RMSEWithUncertainty` (`RawFormulaVal` `log σ` / default `σ²`), LogNormal CDF, LGBM **`13`-quantile** tie-safe CDF inversion + shifted-normal tail `ε=0.05 / ε_log=0.008` + tail calibration audit, PAV cumulative calibration, S2 Simplex Margin | `src/data_mining/distributional_v3.py`, `kaggle_kernels/common/torch_v3.py` *(PyTorch-only)*, `tests/test_v3_distributional.py` | `v3-antibias-engine` |
| `v3-training-pipeline` | **3 Job tách biệt:** (1) Kaggle `kernel_v3_01_nhis` & `kernel_v3_02_nhanes` (**không mount holdout**), (2) Local `run_v3_stack_triage.py` (`K03`, calibration parity + khóa `winning_recipe_v3_<track>.json`), (3) Isolated **`--final-locked-holdout`** ghi append-only `holdout_custody_ledger.json` | `kaggle_kernels/kernel_v3_{01_nhis,02_nhanes}/`, `scripts/run_v3_stack_triage.py`, `scripts/run_v3_locked_holdout.py`, `scripts/merge_experiments_v3.py`, `reports/v3/holdout_custody_ledger.json` | all ETL/engine |
| `v3-app-integration` | `bundle_v3.py` (`schema_version="3.0.0"`, pure-GBDT Windows only), Artifact Parity native files, decoupling `content/explain/views/state.py`, **end-to-end ensemble** SHAP & latency benchmark (`N=200`) | `src/data_mining/bundle_v3.py`, `src/data_mining/explain.py`, `app/ui/{state,views,content}.py`, `scripts/{refit_v3_local,benchmark_latency_v3}.py` | `v3-training-pipeline` |

```mermaid
flowchart LR
    ETL["ETL: NHANES & NHIS (Dev & Holdout split files)"] -->|"DEV ONLY (no holdout mounted!)"| K01["Job 1A: kernel_v3_01_nhis (Kaggle GPU)"]
    ETL -->|"DEV ONLY (no holdout mounted!)"| K02["Job 1B-1/1B-2: kernel_v3_02_nhanes (Kaggle GPU)"]
    K01 -->|"SHA-256 native artifacts + Dev OOF"| K03["Job 2: run_v3_stack_triage.py (Local K03 + Calibration Parity)"]
    K02 -->|"SHA-256 native artifacts + Dev OOF"| K03
    K03 -->|"Frozen winning_recipe_v3.json + SHA-256"| HOLD["Job 3: --final-locked-holdout (1-shot + Custody Ledger!)"]
    ETL -.->|"Holdout mounted ONLY here"| HOLD
    HOLD --> APP["Optional GlucoLens V3 (pure-GBDT, E2E <1e-4 & <150ms)"]
```

---

## 3. Hợp đồng Dữ liệu, Assay Bridging CDC, Feature Allowlists & Crosswalk

### 3.1 NHANES `2005–2023` — `RIDEXPRG`, Attrition, Assay Bridging & Estimands

**Phân biệt `RIDEXPRG` Structural Missing vs Untested/Cannot-Ascertain (Rev 4 #29 — kiểm thực tế trên `54,133` người lớn `≥ 18`):**
- **Giữ — Structural out-of-universe `NaN` (`42,219`):** Nam (`25,993`, `0` non-`NaN`) + Nữ `18–19` hoặc `> 44` có `RIDEXPRG = NaN` (`16,226`).
- **Giữ — Confirmed Not Pregnant `RIDEXPRG == 2` (`9,998`):** Nữ `20–44` (`9,252`) + Nữ `18–19` / `> 44` (`746`).
- **Loại — Pregnant `RIDEXPRG == 1` (`810`):** Nữ `20–44` (`781`) + Nữ `18–19` / `> 44` (`29`).
- **Loại — Cannot Ascertain / Untested in Eligible Universe (`1,106`):** `RIDEXPRG == 3` (`1,065` nữ `20–44` + `41` nữ `18–19/>44`) + quy tắc chặn nữ `20–44` có `RIDEXPRG = NaN` (thực tế `0` ca trên đĩa, nhưng code vẫn assert loại bỏ!).

**Audit Complete-Case & Filter Attrition (Rev 4 #8):**
- Task 1 bắt buộc xuất bảng attrition đa tầng (`Raw Adults ≥18 → Valid RIDEXPRG → Subsample Weight > 0 → Valid LBXGH/LBXGLU → PHAFSTHR ≥ 8h → Cohort DIQ010/160/med → Complete-case non-missing lab`) phân rã theo **từng lớp (`0/1/2`)** VÀ **nhóm nhân khẩu học (`Sex`, `Age_Group`, `PIR_Tier`, `Race/Ethnicity`)**, kèm chênh lệch **SMD** & tỷ lệ missing giữa nhóm giữ lại vs nhóm bị loại trong `reports/v3/nhanes_clinical_audit.json`.

**Tên biến & quy tắc xử lý đã kiểm thực tế:**
- **`DIQ`:** ánh xạ tường minh **`DID070 → DIQ070`** ở `2005–2008` kèm assertion tồn tại cột mọi chu kỳ trước bước lọc cohort.
- **`CBC` (`CBC_D..L`):** `LBXWBCSI`, `LBXRBCSI`, `LBXHGB`, `LBXHCT`, `LBXMCVSI`, `LBXMCHSI` (**MCH [pg]**), **`LBXMC` (MCHC [g/dL])**, `LBXRDW`, `LBXPLTSI`; `NLR = LBDNENO / max(LBDLYMNO, 0.05)` (`nlr_source` giữ ngoài `X`).
- **`BPX`/`BPXO`:** bỏ lần đo 1 (fallback lần 1 nếu chỉ có 1 lần đo; `bp_mean_n_readings` giữ ngoài `X`); **quy tắc `DBP == 0` CDC:** chỉ bỏ lần đo `0` khi trộn với lần đo `> 0`, giữ `0` nếu *mọi* lần đo đều `0` (kèm sensitivity bỏ `DBP == 0`).
- **`TRIGLY`:** `2005–2020` `LBXTR` → `2021–2023` **`LBXTLG`** (`mg/dL`); tính lại `LBDTRSI = 0.01129 × TG_bridged`, `TyG`, `TG_HDL_ratio`, `AIP` **từ giá trị đã bridge**.
- **`INS`:** `2005–2012` tái dùng `LBXIN`/`LBDINSI` từ `GLU_D..G`; `2013–2023` tải `INS_H/I/P/L`.
- **`FASTQX`:** `GLU_I`, `P_GLU`, `GLU_L`, `OGTT_I` đều phải join `FASTQX_I/P/L`; `GLU_H` **drop bản trùng `PHAFSTHR/PHAFSTMN` trước khi merge `FASTQX_H`**.
- **`BPQ`:** `BPQ020` (tăng HA), `BPQ080` (cholesterol cao). **Loại khỏi core 8 chu kỳ:** `BMXHIP`, `PAQ_L`, `MCQ300C` *(ablation riêng trên Dev `2005–2020`)*.
- **Dẫn xuất an toàn:** `HOMA_B` đặt **`NaN` + `homa_b_invalid_fpg_le63`** khi `FPG ≤ 63` (cấm clamp `1.0`).

**Bảng Đầy đủ Assay Bridging CDC (Rev 4 #6, #30 — khóa vào `data/manifests/nhanes_assay_equations_v3.json` ở Task 1):**

| Biến | Chu kỳ & Máy đo / Phương pháp | Đơn vị chuẩn hóa | Phương trình / Hướng bridge (`old → target`) | Hành động / Giới hạn so sánh |
|---|---|---|---|---|
| **`LBXGH` (Target `HbA1c`)** | `2005–2006` Tosoh G7/2.2+; `2007–2008` *(dịch phải không rõ nguyên nhân)*; `2009–2020` Tosoh G8; **`2021–2023` (`GHB_L`) Tosoh G8 → Bio-Rad D-100** giữa kỳ | `%` (làm tròn `0.1%`) | **Không hiệu chỉnh nhãn gốc** *(CDC không cung cấp equation; Tosoh cao hơn Bio-Rad **`+2.3%`**, `r=0.999`, tương đương `≈ 0.13%` tại `5.7%` và `≈ 0.15%` tại `6.5%`, không có cờ máy đo theo dòng!)* | **Giới hạn comparability:** dịch chuyển holdout = *population shift + analyzer shift*. Bắt buộc chạy **3-part HbA1c sensitivity** trên `2021–2023`: (1) đối xứng `±0.1%` (`5.6/6.4`, `5.8/6.6`), (2) bất đối xứng mô phỏng Bio-Rad (`-0.13% / -0.15%`), (3) **Boundary-Band Stability Audit** tách riêng dải `[5.6, 5.8]` & `[6.4, 6.6]` vs ngoài dải |
| **`LBXGLU` (`FPG`)** | `2005–2006` Hitachi 911 → `2007–2012` Modular P → `2013–2014` Cobas c501 *(đổi lab/method)* → `2015–2023` Cobas c311/c503 | `mg/dL` | `2005–06 → 2007–12`: `+1.148 mg/dL` *(đối chiếu `GLU_E.htm`)*; **`2013–14`: KHÔNG có CDC eq.**; `2013–14 → 2015–16`: `Y_311 = 1.023·X_501 − 0.5108` *(đối chiếu `GLU_I.htm`)* | Không áp `c501→c311` lên toàn bộ `2005–2012`. **Bắt buộc** chạy sensitivity era đồng nhất **`2015–2020 → 2021–2023`** |
| **`LBXIN` (`Insulin`)** | `2005–2009` Mercodia ELISA (`2010` chỉnh về `2009`) → `2011–2012` Roche Elecsys 2010 → `2013–2023` Tosoh AIA-900 | `µU/mL` | **Forward `Mercodia → Roche`:** `Y_Roche = 0.8868·X + 0.0011·X² − 0.0744` *(KHÔNG dùng phương trình ngược `Roche → Mercodia`!)*; sau đó `Roche → Tosoh` log10 Deming *(xác thực trong `INS_H.htm`/`GLU_F.htm`/`GLU_G.htm` Task 1)* | **Bắt buộc** chạy sensitivity era đồng nhất **`2013–2020 → 2021–2023` (Tosoh-only)** |
| **`TRIGLY` (`LBXTR/LBXTLG`)** | `2005–2020` glycerol-blanked (Cobas 6000) → `2021–2023` non-glycerol-blanked (Cobas 8000) | `mg/dL` *(xác minh `mg/dL` vs `mg/L` trực tiếp trong `TRIGLY_L.htm` ở Task 1!)* | `old → new`: `LBXTLG = 12.45 + 1.022 × LBXTR` *(ngược: `LBXTR = −12.19 + 0.9785 × LBXTLG`)* | Báo cáo song song **raw vs bridged**; tính lại `LBDTRSI`, `TyG`, `TG_HDL_ratio`, `AIP` từ `TG_bridged` |
| **`BIOPRO` (`LBXSCR`, `AST`, `ALT`)** | `2005–06` Jaffe LX20 → `2007–16` DxC → `2017–20` Cobas 6000 *(`AST ~18%`, `ALT ~15%`, `SCR` có eq. riêng)* → `2021–23` Cobas 8000 | `mg/dL` (`SCR`), `U/L` (`AST/ALT`) | Trích xuất exact Deming/linear equations từ `BIOPRO_D.htm`, `P_BIOPRO.htm`, `BIOPRO_L.htm` ở Task 1 → chuẩn hóa toàn bộ về **target scale `Cobas 6000/8000`** | Tính `eGFR_CKD_EPI_2021` và `AST_ALT_ratio` sau khi bridge; nếu chu kỳ nào không có eq. chính thức → ghi `no_cdc_eq` + era sensitivity |
| **`OGTT` (`LBXGLT`)** | `2005–2016` only (`OGTT_D..I`) | `mg/dL` | Áp Deming CDC từ `OGTT_E.htm` (`2005–06 → 2007–08`) và `OGTT_I.htm` (`2015–16`) | Chỉ dùng trong track cô lập **`V3-C-OGTT`** (`2005–2014 → 2015–2016`) |
| **`BPX` / `BPXO`** | `2005–2016` mercury sphygmomanometer → `2017–2023` oscillometric (`Omron`) | `mmHg` | Không có công thức chuyển đổi tuyến tính bắt buộc; bỏ lần đo 1 nhất quán *(không triệt tiêu hoàn toàn chênh lệch thiết bị!)* | Ghi nhận residual device shift; chạy sensitivity `2017–2020 → 2021–2023` khi đủ cỡ mẫu |

**Target Population Estimands chính xác cho từng Trọng số Khảo sát (Rev 4 #9):**
- Công thức gộp chu kỳ: $w_{\text{pooled}} = w_{\text{cycle}} \times \frac{d_{\text{cycle}}}{\sum d_j}$ ($d = 2.0$ cho chu kỳ 2 năm; $d = 3.2$ cho `2017–2020`).
- **`V3-B1a` (`WTMEC2YR / WTMECPRP / WTPH2YR`):** đại diện cho người trưởng thành Hoa Kỳ không ở viện dưỡng lão (`≥18`), không mang thai (`RIDEXPRG ∉ {1,3}`), thuộc mẫu khám/lấy máu (`WT > 0`), có `LBXGH` hợp lệ và `DIQ010 ∈ {1,2,3}`. *(Lưu ý `WTPH2YR` lấy từ `GHB_L.xpt` ở `2021–2023`!)*
- **`V3-B1b` & `V3-B2` (`WTSAF2YR / WTSAFPRP`):** đại diện cho **fasting morning subsample** người trưởng thành (`≥18`), không mang thai, `PHAFSTHR ≥ 8h`, có đủ `LBXGH` & `LBXGLU`, `DIQ010 ∈ {1,2,3}`.
- **`V3-C` (`WTSAF2YR / WTSAFPRP`):** **chỉ đại diện cho phân quần thể con** fasting adults `≥18` chưa từng được bác sĩ báo ĐTĐ hay tiền ĐTĐ (`DIQ010 = 2 & DIQ160 = 2`) và không tự khai thuốc (`DIQ050/070 ∉ {1,7,9}`) — **KHÔNG** đại diện cho toàn bộ người lớn Hoa Kỳ!
- **`V3-C-OGTT` (`WTSOG2YR`):** đại diện cho phân quần thể OGTT morning subsample (`2005–2016`), `DIQ010 = 2 & DIQ160 = 2`, `PHAFSTHR ≥ 8h`.

### 3.2 NHIS `2019–2024` — Attrition, Loại Biến `Partial` & Crosswalk Ngữ nghĩa `BRFSS → NHIS`

1. **Khóa hộ & tách năm `2020`:** `record_group_id = f"{survey_year}_{HHX}"` (0 trùng nội năm); **Dev Pool = `{2019, 2021–2023}`**, **Holdout = `2024`**; loại `2020` khỏi CV chính (`10,415` ca `adultlong` từ `2019` không có `HHX_2019`). Độc lập hộ xuyên năm dựa trên thiết kế lấy mẫu của NCHS.
2. **`PREGNOW_A` universe + Attrition (Rev 4 #8):** Giữ nam (`SEX_A == 1`), nữ **`(AGEP_A >= 50) & (AGEP_A <= 85)`** (chặn `97/99`!), và nữ `18–49` có `PREGNOW_A == 2`. Báo cáo attrition chi tiết theo class `0/1/2` và nhóm nhân khẩu học (`Sex, Age, IncomePIR, RaceHisp`) trong `reports/v3/nhis_schema_audit.json` (`118,652 → 117,317` Dev; `32,629 → 32,282` Holdout `2024`).
3. **Nhãn & Trọng số Estimand (Rev 4 #9):** `DIBEV_A==1 → 2`; `DIBEV_A==2 & PREDIB_A==1 → 1`; `DIBEV_A==2 & PREDIB_A==2 → 0`; `is_gestational_only = (GESDIB_A==1 & DIBEV_A==2 & PREDIB_A==2)`. **Pooled Weight `w_pooled = WTFA_A / 4.0`** đại diện cho **trung bình hằng năm** dân số trưởng thành không ở viện dưỡng lão Hoa Kỳ giai đoạn `2019, 2021–2023` (sau lọc mang thai & target hợp lệ); `2024` dùng `WTFA_A` gốc. Pooled Design CI stratify trên **`f"{survey_year}_{PSTRAT}"`**.
4. **Loại biến `Partial` khỏi Primary Core (Rev 4 #28):** Mọi biến được đánh dấu **`Partial`** trong `nhis_semantic_crosswalk.csv` (bao gồm **`URBRRL → URBRRL23`**, các biến thay đổi câu chữ giữa kỳ, và biến chẵn năm `DRK*/PA18*/MOD*/VIG*`) **BỊ LOẠI khỏi allowlist chính `V3-A`**, chỉ được phép đánh giá riêng trong sensitivity ablation **`V3-A-PartialSens`**.
5. **Bảng Crosswalk Ngữ nghĩa Đầy đủ cho Teacher `BRFSS 2011/2013/2017 → NHIS` (Rev 4 #27 — 12 biến chuẩn hóa):**
   - *Huấn luyện trên **`BRFSS 2011, 2013, 2017`** (`504,256 + 490,872 + 448,571` dòng staging; loại `2015`, `2019`, `2023` để tránh trùng năm với `NHIS Dev`). **Chủ động loại `DiffWalk`** (`100%` missing ở `BRFSS 2011`) và **loại `Income / POVRATTC_A`** (khung thu nhập USD danh nghĩa ≠ tỉ lệ chuẩn nghèo theo quy mô hộ).*

| Biến đích chung | Nguồn BRFSS (`brfss_staging`) | Nguồn NHIS (`adult*.csv`) | Phép biến đổi đồng nhất hóa | Khác biệt ngữ nghĩa còn lại (Residual Caveat) |
|---|---|---|---|---|
| `Age_BRFSS_1_13` | `Age` (`1..13`, nhóm 5 tuổi) | `AGEP_A` (`18..85`) | `map_age_to_brfss(AGEP_A)` (`18–24→1, ..., 80+→13`) | Top-code `85+` khớp nhóm `13` (`80+`) |
| `Sex` | `Sex` (`0=F, 1=M`) | `SEX_A` (`2=F, 1=M`) | `1→1 (M), 2→0 (F)` | Khớp hoàn toàn |
| `BMI` | `BMI` (`12.0–70.0`) | `HEIGHTTC_A, WEIGHTLBTC_A` | `(weight_lb*703)/(height_in^2)`, clip `[12, 70]` | NHIS top/bottom-coded chiều cao `[59,76]`, cân nặng `[100,299]` |
| `HighBP` | `HighBP` (`0/1`) | `HYPEV_A` (`1=Y, 2=N`) | `1→1, 2→0`, `{7,8,9}→NaN` | Khớp khái niệm "ever told" |
| `HighChol` | `HighChol` (`0/1`) | `CHLEV_A` (`1=Y, 2=N`) | `1→1, 2→0`, `{7,8,9}→NaN` | BRFSS có điều kiện từng xét nghiệm (`7–15% NaN`) |
| `GenHlth` | `GenHlth` (`1..5`) | `PHSTAT_A` (`1..5`) | Giữ thang `1=Excellent..5=Poor`, `{7,8,9}→NaN` | Khớp hoàn toàn |
| `HeartDiseaseorAttack` | `HeartDiseaseorAttack` (`0/1`) | `CHDEV_A, MIEV_A, ANGEV_A` | `1` nếu có ≥1 `Yes`; `0` nếu cả 3 `No`; else `NaN` | NHIS gộp 3 câu riêng; BRFSS 2 câu CHD/MI |
| `Stroke` | `Stroke` (`0/1`) | `STREV_A` (`1=Y, 2=N`) | `1→1, 2→0`, `{7,8,9}→NaN` | Khớp hoàn toàn |
| `Smoker` | `Smoker` (`0/1`, ≥100 điếu) | `SMKEV_A` (`1=Y, 2=N`) | `1→1, 2→0`, `{7,8,9}→NaN` | Khớp định nghĩa CDC ≥100 điếu |
| `Education_4lvl` | `Education` (`1..6`) | `EDUC_A` (`2019`), `EDUCP_A` (`2021–24`) | Map chung 4 bậc: `1=<HS`, `2=HS/GED`, `3=SomeCollege/Assoc`, `4=Bachelor+` | Giảm từ 6 bậc về 4 bậc để loại khác biệt "never/grades 1–11" |
| `AnyHealthcare` | `AnyHealthcare` (`0/1`) | `NOTCOV_A` (`1=Unins, 2=Ins`) | `2→1, 1→0`, `{7,8,9}→NaN` | Khớp ngược dấu |
| `NoDocbcCost` | `NoDocbcCost` (`0/1`) | `MEDNG12M_A` (`1=Y, 2=N`) | `1→1, 2→0`, `{7,8,9}→NaN` | Khớp hoàn toàn 12 tháng qua |

### 3.3 Strict Per-Track Feature Allowlists, Metadata Ban & Composite Overlap Check (Rev 4 #14, #15, #17)

- **Nguyên tắc bảo vệ chính = STRICT ALLOWLIST (`ALLOWED_FEATURES_<TRACK>` — Rev 4 #14)**; denylist case-insensitive (`.lower()`) chỉ là lớp phòng thủ chiều sâu (defense-in-depth):
  - **`ALLOWED_FEATURES_V3_B1A`:** `RIDAGEYR, RIAGENDR, RIDRETH1, DMDEDUC2, INDFMPIR, BMXBMI, BMXWAIST, BMXHT, BMXWT, WHtR, SBP_mean, DBP_mean, Pulse_Pressure, MAP, BPQ020, BPQ080, SMQ020, SMQ040, SLQ_sleep_hrs, LBXSCR, eGFR_CKD_EPI_2021, LBXSATSI, LBXSASSI, AST_ALT_ratio, LBXSGB, LBXSGTSI, LBXSUA, LBXSTB, LBXSAL, LBXSBU, LBXSTP, LBXSC3SI, LBXSKSI, LBXSNASI, LBXSCLSI, LBXSPH, LBXSCA, LBXTC, LBDHDD, Non_HDL` + (`±CBC`: `LBXWBCSI, LBXRBCSI, LBXHGB, LBXHCT, LBXMCVSI, LBXMCHSI, LBXMC, LBXRDW, LBXPLTSI, NLR, RDW_HGB_ratio`).
  - **`ALLOWED_FEATURES_V3_B1B`:** `ALLOWED_FEATURES_V3_B1A` + `TG_bridged, LBDTRSI, TG_HDL_ratio, AIP, INS_bridged`.
  - **`ALLOWED_FEATURES_V3_B2` & `ALLOWED_FEATURES_V3_C`:** `ALLOWED_FEATURES_V3_B1B` + `FPG_bridged, TyG, TyG_BMI, TyG_WHtR, HOMA_IR, HOMA_B, homa_b_invalid_fpg_le63, QUICKI`.
  - **`ALLOWED_FEATURES_V3_C_OGTT`:** `ALLOWED_FEATURES_V3_C` + `OGTT_bridged`.
  - **`ALLOWED_FEATURES_V3_A` (NHIS Core, 0 biến `Partial`):** `Age, Age_BRFSS_1_13, Sex, BMI, Height_cm, Weight_kg, HighBP, HighChol, GenHlth, HeartDiseaseorAttack, Stroke, Smoker, DiffWalk, DiffWalk_level, Education_4lvl, IncomePIR, AnyHealthcare, NoDocbcCost, Arthritis, Asthma, COPD, Depression, Anxiety, Cancer, Marital, RaceHisp, HYP12M_A, CHL12M_A, HYPDIF_A, RXDG12M_A` *(+ optional frozen BRFSS teacher `teacher_p0/p1/p2` trong nhánh ablation riêng)*.
- **Cấm tuyệt đối Metadata/Time/ID khỏi `X` (Rev 4 #15):** `PHAFSTHR`, `PHAFSTMN`, `SDDSRVYR`, `RIDEXMON`, `SRVY_YR`, `survey_year`, `INTV_MON`, `INTV_QRT`, `cycle`, `assay_period`, `SEQN`, `HHX`, `record_group_id`, `WT*`, `SDMVSTRA`, `SDMVPSU`, `PSTRAT`, `PPSU`, `bp_device*`, `bp_mean_n_readings`, `nlr_source`, `is_pregnant`, `RIDEXPRG`, `is_gestational_only`.
- **Global Case-Insensitive Defense-in-Depth Denylist:**
  - NHANES prefixes/regex: `lbxgh`, `hba1c`, `pure_hba1c`, `lab_hba1c`, `lab_ada`, `diq`, `did`, `dib`, `diab`, `predib`, `gesdib`, `mcq365`, `mcq366`, `mcq370`, `mcq371`, `self_report_012`, `lbxsgl`, `lbdsglsi`, `lbxsossi`, `ogtt.*(na|null|miss|has)`, `has_ogtt`, `fasting.*(na|null|miss)`, `is_undiagnosed.*`.
  - NHIS prefixes/regex: `dib`, `diab` (`Diabetes_012`, `DIABLAST_A`), `predib`, `gesdib`, `ins(skip|less|dly).*`, `pregnow_a`.
- **Kiểm tra Trùng lặp Đối tượng Composite giữa Dev & Holdout (Rev 4 #17):** Assert **`SEQN` disjoint = `0`** (đã kiểm thực tế = **`0`** trên NHANES!) và **`record_group_id` disjoint = `0`** trên NHIS, **cộng thêm** audit tỉ lệ va chạm quasi-identifier composite (`(RIAGENDR, birth_year_est, RIDRETH1, round(BMXHT,1))` trên NHANES; `(SEX_A, birth_year_est, HISPALLP_A, HEIGHTTC_A, WEIGHTLBTC_A)` trên NHIS) để phát hiện nguy cơ nhân bản dòng giữa các file.

---

## 4. Động cơ Chống Thiên lệch, Fairness & Thống kê Thiết kế Khảo sát

### 4.1 Chiều 1 — Pruned Anti-Bias Grid (Đồng bộ Duy nhất với §1.5 & §5.1 — Rev 4 #22)

- **`AB-0`:** Phân bố tự nhiên, unweighted loss *(bắt buộc cho baseline classifier VÀ **100% continuous distributional `HbA1c` regressors**)*.
- **`AB-1a` (Power-Dampened Class Weights — CHỈ classification objectives):** $w_c = \pi_c^{-\alpha}$ chuẩn hóa $\sum_c \pi_c w_c = 1$, **`α ∈ {0.25, 0.50}`** *(thay cho `Effective-Number β=0.99/0.999` bão hòa ở `N > 10k`)*. Post-fit recalibration dùng learned Vector/Logistic ở Layer 3A.
- **`AB-1b` (True Menon Logit-Adjusted CE — CHỈ PyTorch classifiers):** **`τ ∈ {0.5, 1.0}`** cộng vào logits lúc train (`base_margin = 0` lúc inference).
- **`AB-2` (Exact `K=4` Disjoint Bagging — CHỈ NHIS classification):** chia Lớp 0 của train fold NHIS Dev (`117,317` rows → **`2.22 : 1 : 1.20`** mỗi túi). **KHÔNG** undersample Lớp 0 trên `V3-C` (nơi Class 2 mới là lớp hiếm `1.77–2.30%`).

### 4.2 Chiều 2 — Công thức Ghép `w_fair`, Multi-Level ESS & Cổng Fairness 4 Trạng thái (Rev 4 #24, #25, #26)

- **Công thức ghép 3 cặp 2 chiều thành một `w_fair` duy nhất (Rev 4 #24):**
  - Ba cặp đăng ký trước: $P = \{\text{Age\_Group}\times\text{Sex},\; \text{Age\_Group}\times\text{PIR\_Tier},\; \text{Race}\times\text{Sex}\}$ (bucket `"Missing"` tường minh cho `NaN`).
  - Smooth support ramp cho từng cặp $p \in P$ ($\gamma \in \{0.0, 0.25, 0.50\}$):
    $$w_{i,p}^{(\text{fair})} = 1 + \frac{n_{c,g_p}}{n_{c,g_p} + 30}\left[\left(\frac{\bar{n}_{c,p} + 50}{n_{c,g_p} + 50}\right)^\gamma - 1\right]$$
  - **Kết hợp bằng Geometric Mean:** $w_i^{(\text{fair,raw})} = \left(\prod_{p \in P} w_{i,p}^{(\text{fair})}\right)^{1/3}$, sau đó chuẩn hóa để trung bình **`= 1.0` trong từng lớp `c`**.
  - **Trọng số tổng hợp cuối:** $w_i^{(\text{total})} = \text{clip}\!\left(w_{y_i}^{(\text{class})} \cdot w_i^{(\text{fair})},\; 0.20,\; 5.00\right)$, rồi chuẩn hóa lại để trung bình toàn cục `= 1.0`.
- **Kiểm tra Kish `ESS/n` 3 tầng (Rev 4 #25 — skip-and-log, không hard-assert crash):**
  1. **Toàn cục:** `ESS_global / n < 0.70` → `status = "skipped_low_ess_global"`.
  2. **Theo từng lớp (`c ∈ {0, 1, 2}`):** `ESS_c / n_c < 0.50` → `status = "skipped_low_ess_class"`.
  3. **Theo từng nhóm nhân khẩu học (`n_g ≥ 50`):** `ESS_g / n_g < 0.40` → `status = "skipped_low_ess_subgroup"` (`[0.40, 0.50)` → ghi cảnh báo `ess_warn`).
- **Cổng Fairness 4 Trạng thái (Rev 4 #26 — tách bạch hoàn toàn khỏi `Pass`!):** So sánh ứng viên với baseline `AB-0` (`γ = 0`) trên **cùng nhóm đủ support** (`n_c ≥ 50`, cho `c=1` ở NHIS và **cả `c=1, 2`** ở `V3-C`, kèm audit intersectional 3/4 chiều):
  1. **`Improved`:** không nhóm nào suy giảm **VÀ** `ci_high(ΔMaxGap_c) < 0`.
  2. **`Non-Degrading (Neutral Pass)`:** `ci_low(ΔRecall_c) ≥ -0.03` trên mọi nhóm `n_c ≥ 50` nhưng không giảm gap có ý nghĩa thống kê.
  3. **`Degraded (Fail)`:** có ≥ 1 nhóm `n_c ≥ 50` có `ci_low(ΔRecall_c) < -0.03`.
  4. **`Insufficient Support / Undefined`:** `n_c < 50` hoặc mẫu số `0` — báo cáo riêng biệt, **TUYỆT ĐỐI KHÔNG** gộp vào `Pass` / `Improved`.
- **Northcutt (2021) Confident Joint Noise Audit (NHIS sensitivity):** thuần NumPy, dùng xác suất **OOF inner-inner**, chế độ **audit-only** theo lớp & nhóm nhân khẩu học.

### 4.3 Độ Tin cậy Thống kê — Bootstrap CI, Taylor Linearization, Domain Preservation & PSU Support (Rev 4 #10, #11, #12, #13)

- **Unweighted Headline `95% CI` (Rev 4 #10):** **Stratified Non-Parametric Bootstrap** (`B = 2,000`, `seed = 42`, phân tầng theo `cycle × class` trên Dev và `class` trên Holdout `2021–2023`, báo cáo cả Percentile & BCa `95% CI`). Dùng cùng bootstrap indices cho **Paired Bootstrap `95% CI`** của $\Delta\text{Macro-F1}$ so với `FPG-only ML`.
- **Kiểm chứng chéo Jackknife vs Taylor Series Linearization (Rev 4 #11):** Đối chiếu SE của Unequal-PSU Delete-1 Jackknife với **Taylor Series Linearization** đóng kín trên các ước lượng domain tuyến tính/tỉ số (weighted class prevalence, weighted per-class recall, weighted per-class precision) trong `tests/test_v3_antibias.py` và Task 3/8B (ngưỡng chấp nhận chênh lệch tương đối `< 10%`).
- **Bảo toàn Thiết kế Khảo sát bằng Domain Indicator (Rev 4 #12):** Mọi ước lượng subgroup/domain dùng biến chỉ thị **$I_{\text{domain}}(i) \in \{0, 1\}$** trên **toàn bộ thiết kế khảo sát đầy đủ** (`15` strata / `30` PSUs ở `2021–2023`, `114` / `233` ở Dev NHANES, `208` / `2,536` và `52` / `662` `year×PSTRAT` ở NHIS) — **TUYỆT ĐỐI KHÔNG** subset hay xóa strata/PSUs rỗng!
- **Báo cáo Class-2 PSU Support & Replicate Suy biến (Rev 4 #13):** Công thức jackknife tổng quát cho $n_h \ge 2$ PSU/stratum:
  $$\widehat{\text{Var}}(\hat{\theta}) = \sum_{h} \frac{n_h - 1}{n_h} \sum_{j=1}^{n_h} \left(\hat{\theta}_{(h,j)} - \bar{\theta}_h\right)^2$$
  ghi rõ `n_psu_with_c2 / total_psu`, `n_strata_with_c2 / total_strata` (như §1.3) và số lượng replicate suy biến (`F1_2` không xác định do mất tử/mẫu số); nếu **`> 5%` replicates suy biến HOẶC `n_psu_with_c2 < 10`** → gắn cờ `CI_Status = "Unstable / Insufficient PSU Support"`.

---

## 5. True Nested CV, Model Aggregation, Distributional `HbA1c` (`13` Quantiles) & Ngân sách Tính toán Khóa cứng

### 5.1 Ma trận Thực nghiệm Đồng bộ, 3-Job Flow, Aggregation & Calibration Parity (Rev 4 #19, #20, #22)

**Ma trận thực nghiệm chuẩn (khớp 100% với §1.5 & §4.1 — không có Dev-Pool screening trước `D_{-k}`!):**

| Job / Phiên | Track | Model Family | Anti-Bias (`AB`) & Fairness (`γ`) | Ghi chú |
|---|---|---|---|---|
| **Job 1A (`kernel_v3_01_nhis`)** | `V3-A` *(+ `V3-A-PartialSens` & `+BRFSS Teacher`)* | `CatBoost`, `XGBoost`, `LightGBM` | `AB-0`, `AB-1a (α=0.25, 0.50)`, `AB-2 (K=4)` × `γ ∈ {0.0, 0.25, 0.50}` *(ESS skip-log)* | `3`-seed cho top 2 non-bag finalists |
| **Job 1A (`kernel_v3_01_nhis`)** | `V3-A` | `PyTorch TabM` | `AB-0`, `AB-1b (τ=0.5, 1.0)` × `γ ∈ {0.0, 0.25}` | `.pt` research-only trên Windows |
| **Job 1B-1 (`kernel_v3_02_nhanes`, Session A)** | **`V3-C` Headline** + `V3-C-OGTT` + `FPG-only ML` | `CatBoost-Dist`, `LGBM-Quantile-13`, `PyTorch Student-t` | **`AB-0` ONLY** *(cấm `AB` trên regressor!)* | `15` Optuna trials/family trên inner CV cho `V3-C` top-3; `3` seeds |
| **Job 1B-1 (`kernel_v3_02_nhanes`, Session A)** | **`V3-C` Headline** + `V3-C-OGTT` | `CatBoost`, `XGBoost`, `LightGBM` | `AB-0`, `AB-1a (α=0.25, 0.50)` × `γ ∈ {0.0, 0.25, 0.50}` *(ESS skip-log)* | `3` seeds cho finalists |
| **Job 1B-2 (`kernel_v3_02_nhanes`, Session B)** | `V3-B2`, `V3-B1a (±CBC)`, `V3-B1b (±CBC)` + era `2013–20`, `2015–20` | `CatBoost-Dist`, `LGBM-Quantile-13`, `CatBoost`, `XGBoost`, `LightGBM` | `AB-0` *(regressor)*; `AB-0, AB-1a (α=0.25)` *(classifier)*, `γ=0.0` | `1` seed, fixed regularized grid (`0` Optuna) |

**3-Job Flow & Quy tắc Kết hợp Cuối cùng (`Final Model Aggregation` — Rev 4 #19):**
- **Job 1 (Kaggle GPU, Dev Pool ONLY — Holdout KHÔNG mount):** Chạy 4 inner folds bên trong từng $D_{-k}$ (`k=0..4`), lưu native artifacts (`.cbm/.ubj/.txt/.pt` + JSON) và OOF provenance.
- **Job 2 (`scripts/run_v3_stack_triage.py`, Local `K03`, Dev OOF ONLY):** Bên trong mỗi $D_{-k}$, fit 3-fold cross-fit cho `Layer 2` (SLSQP blend weights $w^{(k)}$), `Layer 3A` (cumulative Logistic/Vector calibrator $\text{cal}^{(k)}$), và `Layer 3B` (2-DOF multipliers $\lambda^{(k)}$ tối ưu `Unweighted Macro-F1` + ngưỡng `S2` $\tau_{\text{ref}}^{(k)}$).
- **Quy tắc Aggregation cố định cho Job 3 (0% refit, 0% double-dip):**
  - Với mỗi fold $k \in \{0..4\}$: $p_{\text{blend}}^{(k)}(x) = \sum_m w_m^{(k)} p_m^{(k)}(x)$; $p_{\text{cal}}^{(k)}(x) = \text{cal}^{(k)}(p_{\text{blend}}^{(k)}(x))$.
  - Xác suất cuối (**5-Fold Calibrated Committee**): $\bar{p}_{\text{cal}}(x) = \frac{1}{5}\sum_{k=0}^4 p_{\text{cal}}^{(k)}(x)$.
  - Multiplier cuối (**Geometric Mean**): $\bar{\lambda}_c = \exp\!\left(\frac{1}{5}\sum_{k=0}^4 \log \lambda_c^{(k)}\right)$ ($c \in \{1, 2\}$, $\bar{\lambda}_0 = 1$); nhãn $\hat{y}(x) = \arg\max_c(\bar{\lambda}_c \bar{p}_{\text{cal}, c}(x))$; S2 cutoff $\bar{\tau}_{\text{ref}} = \text{median}_k(\tau_{\text{ref}}^{(k)})$.
- **Calibration Parity Audit (Rev 4 #20):** Trước khi khóa `winning_recipe_v3_<track>.json`, xuất `reports/v3/calibration_parity_<track>.json` so sánh `LogLoss`, `Multiclass Brier`, `Adaptive Equal-Mass ECE (10 bins)`, và calibration slope/intercept từng lớp giữa **(a) Inner OOF**, **(b) Outer Val `D_k`**, và **(c) độ phân tán giữa 5 folds** `std_k(w^(k), log λ^(k))` *(cảnh báo nếu `|Outer_LogLoss - Inner_LogLoss| > 0.02` hoặc `std(log λ_c) > 0.35`)*; trong Job 3 đối chiếu thêm calibration của 5-Fold Committee trên holdout vs Outer Val.
- **Job 3 (`--final-locked-holdout` — 1-shot!):** Chạy local `scripts/run_v3_locked_holdout.py` nếu không có `.pt`, hoặc Kaggle `kernel_v3_03_locked_holdout` nếu có `.pt`. **0% training**, ghi append-only `reports/v3/holdout_custody_ledger.json` (§6).

### 5.2 Distributional `HbA1c_pct` Regression (`13` Quantiles Unified — Rev 4 #21, #23)

- **CatBoost `RMSEWithUncertainty` (`posterior_sampling=False`, đã verify live trên `catboost 1.2.10`):**
  - `predict(X, prediction_type="RawFormulaVal")`: `col 0 = μ̂`, **`col 1 = log σ̂`** (`σ̂ = exp(col 1)`).
  - `predict(X)` mặc định: `col 0 = μ̂`, **`col 1 = σ̂²`** (`σ̂ = sqrt(max(col 1, 1e-12))`).
  - Nhánh `log(HbA1c_pct)` dùng **LogNormal CDF** tại `log(cutpoint)`.
- **Cutpoint continuity correction:** chọn giữa **`5.65 / 6.45`** vs **`5.70 / 6.50`** trên Dev inner-OOF LogLoss & Brier.
- **LightGBM Quantile `13`-knot Grid (thống nhất `13` nút trên TOÀN tài liệu — Rev 4 #21):**
  `q ∈ {0.05, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.97, 0.98}`.
  Sau `np.maximum.accumulate` → $\tilde{q}_1 \le \dots \le \tilde{q}_{13}$, nội suy **tie-safe right-continuous piecewise-linear CDF inversion** (loại bỏ `PchipInterpolator`).
- **Ngoại suy Đuôi & Tail Calibration Audit (Rev 4 #23):**
  - Đuôi trên ($t > \tilde{q}_{13}$): $F(t) = \Phi\!\left(\Phi^{-1}(0.98) + \frac{t - \tilde{q}_{13}}{\sigma_{\text{upper}}}\right)$ với $\sigma_{\text{upper}} = \max\!\left(\frac{\tilde{q}_{13} - \tilde{q}_{11}}{\Phi^{-1}(0.98) - \Phi^{-1}(0.95)},\; \varepsilon\right)$.
  - Đuôi dưới ($t < \tilde{q}_1$): đối xứng qua $(\tilde{q}_1, \tilde{q}_2)$ tại $(0.05, 0.10)$ cùng sàn $\varepsilon$.
  - Hằng số sàn khóa cứng: **`ε = 0.05 %HbA1c`** (thang tuyến tính) hoặc **`ε_log = 0.008`** (thang `log(HbA1c)`).
  - **Tail Calibration Audit bắt buộc:** so sánh tỉ lệ quan sát vs xác suất dự đoán TB cho **`HbA1c ≥ 6.5%`** và **`HbA1c ≥ 7.0%`**, Class-2 Tail Brier Score, Pinball Loss & empirical coverage tại `q ∈ {0.95, 0.97, 0.98}`.
- **Cumulative-Space Calibration:** clip `[1e-6, 1 − 1e-6]`, 2 mô hình Logistic/Vector đơn điệu cho `P(Y ≤ 0)` & `P(Y ≤ 1)` + **PAV projection** cưỡng chế `0 ≤ P(Y ≤ 0) ≤ P(Y ≤ 1) ≤ 1`.

### 5.3 Secondary S2 & Khóa Ngân sách Tính toán (Rev 4 #31)

- **S2 (`Selective Referral`):** $s(x) = \log(\tilde{p}_{(1)}(x) / \tilde{p}_{(2)}(x))$ với $\tilde{p}_c = \bar{\lambda}_c \bar{p}_{\text{cal},c} / \sum_j \bar{\lambda}_j \bar{p}_{\text{cal},j}$, `min_coverage ≥ 75%` (`max_refer_rate ≤ 25%`). Báo cáo đủ `Full-Cohort 3C Macro-F1 (100% cov)`, `Auto-Only 3C Macro-F1`, `Coverage`, `Refer_Rate`, `Retention_0/1/2`, `Recall_1/2_auto`, `FNR_1/2_auto`, `Subgroup Refer-Rate Gap`.
- **Tham số workload khóa cứng TRƯỚC khi ước lượng runtime (Rev 4 #31):**

| Tham số workload | Giá trị khóa cứng |
|---|---|
| **Optuna HPO** | `15` TPE trials/family trên inner CV **CHỈ** cho top-3 families của `V3-C` Headline; `0` trials (fixed regularized grid) cho mọi track phụ |
| **GBDT (`CatBoost/XGB/LGBM`)** | `max_iterations = 1,500`, `learning_rate = 0.03`, `early_stopping_rounds = 100` |
| **PyTorch (`TabM` / `Student-t`)** | `max_epochs = 60`, `early_stopping_patience = 10`, `batch_size = 512`, `AdamW(lr=1e-3, wd=1e-4)`, `CosineAnnealingLR` |
| **Seeds** | `1` seed (`42`) cho baseline matrix; `3` seeds (`42, 142, 242`) **CHỈ** cho `V3-C` Headline finalists & top-2 non-bag `V3-A` finalists |
| **Ước lượng Phiên Kaggle (`2×T4`)** | `Job 1A` (`V3-A`): ~`350` fits/seed + `100` bag fits ≈ **`60–90 phút`**; `Job 1B-1` (`V3-C + OGTT + FPG-only`): ~`220` fits + `325` quantile boosters ≈ **`45–75 phút`**; `Job 1B-2` (`B2/B1a/B1b + era sens`): ~`280` fits + `260` quantile boosters ≈ **`50–80 phút`**. Trần cứng `< 3h/phiên`, tổng **`< 5 GPU-giờ` / `30h` hạn mức tuần**. |

*(Đọc `KAGGLE_USERNAME` từ biến môi trường; chạy Pilot Preflight xác nhận version lockfile & `posterior_sampling=False` trước khi đẩy batch đầy đủ.)*

---

## 6. Ràng buộc, Chain-of-Custody, Bảo vệ Regression & Hợp đồng GlucoLens V3

| Hạng mục | Quy tắc chính xác (Rev 4) | Cơ chế / Lệnh | Thời điểm |
|---|---|---|---|
| **Lint & Format** | 0 lỗi trên cả 5 thư mục | `uv run ruff format --check src app tests scripts kaggle_kernels; uv run ruff check src app tests scripts kaggle_kernels` | Mọi checkpoint |
| **Bảo vệ Identity 79 Tests (Rev 4 #34)** | Lưu danh sách **chính xác 79 node IDs gốc**; kiểm tra `baseline_nodeids.issubset(passed_nodeids)` (không chỉ đếm `len >= 79`!) | `tests/v1_v2_baseline_nodeids.txt` + `uv run pytest -q` | Từ Task 0, mọi checkpoint |
| **Git-Bound Freeze Manifest (Rev 4 #35)** | Gắn **`git_commit_sha`**, `git_branch`, `working_tree_status`, `created_at_utc`, `excluded_paths` (`test*.parquet`, `test_indices*.npy`, `explain.py`, `app/ui/*`), và SHA-256 + `size_bytes` của models/reports/configs V1/V2 | `data/manifests/v1_v2_frozen_checksums.json` + `tests/test_v3_compat.py` | Từ Task 0 |
| **4-Layer Anti-Leakage + Proxy Alert (Rev 4 #16)** | (1) **Strict Allowlist + Metadata Ban** (bảo vệ chính); (2) AST + defense-in-depth denylist + negative-control injection (`ValueError`); (3) **Value-based Proxy Diagnostic** (`max single-feature OvR-AUC ≤ 0.96` — **chỉ là tín hiệu điều tra, KHÔNG phải bằng chứng không leakage!**); (4) fold-isolation canary + shuffled-train canary (`0.50 ± 3·SE`) | `tests/test_v3_leakage.py` | Checkpoint 2 |
| **One-Shot Holdout Custody Ledger (Rev 4 #18, #36)** | File append-only lưu `recipe_sha256`, `git_commit_sha` *(từ chối nếu dirty tree!)*, `dev_data_sha256`, `holdout_data_sha256`, `native_artifacts_manifest_sha256`, `env_manifest_sha256`, `output_report_sha256`, `timestamp_utc`, `execution_count`, `prev_entry_sha256`. **Từ chối chạy lại** cùng `(track, holdout_data_sha256)` trừ khi có cờ tường minh `--override-audit-trail --reason "..."` (ghi `contaminated_rerun: true`) | `reports/v3/holdout_custody_ledger.json` | Job 3 (`Task 8B`) |
| **Registry Schema** | `REQUIRED_COLUMNS_V3` riêng (khác hằng số v2 `scripts/merge_experiments_v2.py:REQUIRED_COLUMNS`), hỗ trợ `NA + support` ở subgroup rỗng | `scripts/merge_experiments_v3.py --validate` | Checkpoint 3 |
| **PyTorch Serving Policy (Rev 4 #32)** | Local Windows `.venv` **KHÔNG** có `torch`/`onnxruntime`. Bất kỳ recipe nào chứa `.pt` đều là **Research-Only** (đánh giá qua `kernel_v3_03_locked_holdout` trên Kaggle GPU, không tích hợp vào GlucoLens trừ khi người dùng duyệt cài runtime mới hoặc duyệt serving recipe pure-GBDT/Distributional-GBDT) | `bundle_v3.py` kiểm `has_torch_artifacts` | Checkpoint 4 |
| **End-to-End Ensemble SHAP & Latency Gate (Rev 4 #33)** | Đo additivity $\max_c \|f_{\text{final}}(x)_c - (\mathbb{E}[f_{\text{final}}(X)]_c + \sum_j \phi_{j,c}(x))\| < 10^{-4}$ VÀ latency **`p95 < 150 ms/row`** (`10` warm-up + `200` timed single-row calls Windows CPU) trên **TOÀN BỘ pipeline cuối cùng** (preprocessing + 5-fold committee aggregation + blend + calibration — **KHÔNG** chỉ base model!). Không đạt = research-only! | `scripts/benchmark_latency_v3.py` | Checkpoint 4 |

**Các điểm decoupling code thực tế bắt buộc cho Task 10 (nếu pure-GBDT đạt Serving Gate):**
- `src/data_mining/bundle_v2.py:32, 244` (định tuyến `"v3"` sang `bundle_v3.py`, bảo toàn `SUPPORTED_V2_SCHEMA = "2.0.0"`).
- `app/ui/content.py:233, 372–415, 540` (nhánh động cho `RAW_FEATURE_COLS` / `FEATURE_NAMES` / `format_feature_value`).
- `src/data_mining/explain.py:224, 226, 235, 248, 746, 751, 758, 822` (dùng `raw_cols` động, bỏ hardcode `== "v2"` & `DiabetesFeatureEngineer` fallback).
- `app/ui/views.py:61, 211, 218, 234, 241, 318, 324, 399, 422, 487, 527, 543, 787, 794, 880, 895, 933, 954, 958, 964, 980, 988`.
- `app/ui/state.py:55–58, 67, 70, 75, 76, 151, 203, 215, 222, 300, 313, 319, 320, 337, 345`.
- **Safety Input Contract:** yêu cầu xác nhận `fasting ≥ 8h` & đơn vị trước khi hiện cảnh báo `FPG ≥ 126 / 100–125 mg/dL`; nhúng version + checksum transformation schema trong `bundle_v3.py`; disclaimer quần thể khảo sát Hoa Kỳ & mục đích giáo dục/nghiên cứu.

---

## 7. Phân rã Tác vụ S/M & Checkpoints

- **Task 0 (`XS`):** `freeze_v1_v2_checksums.py` → `data/manifests/v1_v2_frozen_checksums.json` (gắn `git_commit_sha`, `working_tree_status`, SHA-256) + **`tests/v1_v2_baseline_nodeids.txt`** (79 node IDs gốc) + `tests/test_v3_compat.py`.
- **Task 1 (`M`):** `download_nhanes_clinical_v3.py` + `nhanes_clinical_v3.py` (trích xuất exact equations vào `nhanes_assay_equations_v3.json`, `ALLOWED_FEATURES_<TRACK>`, `RIDEXPRG` 4 nhánh, `DIQ010=2 & DIQ160=2` khóa Option A, attrition theo class/demographics, composite overlap check, `HbA1c` 3-part sensitivity flags, tách Dev vs Holdout vật lý & `V3-C-OGTT`).
- **Task 2 (`M`):** `nhis_v3.py` + `build_nhis_v3.py` + `train_brfss_nhis_teacher.py` (core allowlist loại `Partial` sang `V3-A-PartialSens`, `PREGNOW_A` universe, `f"{year}_{HHX}"`, loại `2020`, `WTFA_A/4`, `year_PSTRAT`, attrition & composite overlap, teacher `BRFSS 2011/2013/2017` trên `12` biến semantic crosswalk).
- **Task 3 (`M`):** `antibias_v3.py` (0 `torch`/`cleanlab`: `AB-0/AB-1a/AB-2 K=4 NHIS`, geometric-mean 3-pair `w_fair`, 3-level ESS skip-and-log, 4-state fairness gate, Northcutt audit, domain-preserving unequal-PSU jackknife + **Taylor linearization cross-check** + stratified bootstrap CI).
- **Checkpoint 1:** `ruff format --check` + `ruff check` (5 thư mục) + `pytest -q` (đủ 79 node IDs gốc + test mới) + kiểm audit JSON/CSV.
- **Task 4 (`M`):** `distributional_v3.py` (`RawFormulaVal` `log σ` / default `σ²`, LogNormal CDF, **`13`-quantile** tie-safe CDF inversion, shifted-normal tail `ε=0.05 / ε_log=0.008`, tail calibration audit, PAV cumulative calibration, S2 Simplex Margin) + `kaggle_kernels/common/torch_v3.py`.
- **Task 5 (`S`):** `prepare_kaggle_v3_bundle.py` (Dev-only vs Holdout bundles, native serialization, env lockfile, `KAGGLE_USERNAME` env var) + `tests/test_v3_leakage.py` (allowlist + metadata ban + proxy diagnostic alert).
- **Checkpoint 2:** Preflight Kaggle offline + `test_v3_leakage.py` pass 100%.
- **Task 6 (`M`):** `Job 1A` (`kernel_v3_01_nhis`, Dev `{2019, 2021–2023}` ONLY).
- **Task 7 (`M`):** `Job 1B-1` & `Job 1B-2` (`kernel_v3_02_nhanes`, Dev `2005–2020` / `OGTT 2005–2014` ONLY, đúng bảng compute §5.3).
- **Task 8A (`M`):** Local `scripts/run_v3_stack_triage.py` (`K03`: Layers 2–3A–3B cross-fit, 5-Fold Committee aggregation spec, **`reports/v3/calibration_parity_<track>.json`**, khóa SHA-256 `winning_recipe_v3_<track>.json`) + `scripts/merge_experiments_v3.py`.
- **Task 8B (`S`):** Isolated **Job 3 (`--final-locked-holdout`)** ghi append-only **`reports/v3/holdout_custody_ledger.json`**, đánh giá **Tier 1 / Tier 2 / Tier 3** trên `V3-C`, 3-part `HbA1c` shift audit, raw/bridged `TRIGLY_L`, `FPG-only` comparators.
- **Checkpoint 3:** Đối chiếu kết quả Holdout `V3-C` (Tier 1/2/3 + Bootstrap CI + Jackknife CI) với người dùng.
- **Task 9 (`M`):** `bundle_v3.py`, `refit_v3_local.py` (Artifact Parity vs Local Refit), `benchmark_latency_v3.py` (End-to-End Ensemble SHAP additivity `< 1e-4` & `p95 < 150 ms/row`; pure-GBDT Windows only).
- **Task 10 (`S`, tùy chọn nếu đạt Serving Gate + user duyệt):** Decoupling `content/explain/views/state.py` cho `V3ClinicalContext`.
- **Checkpoint 4:** Toàn bộ `ruff` + 79 baseline node IDs + V3 tests + freeze manifest xanh.

---

## 8. Bảng Rủi ro & Biện pháp Giảm thiểu (Rev 4)

| Rủi ro | Mức độ | Biện pháp |
|---|---|---|
| **Không đạt `V3-C` `3C Macro-F1 ≥ 0.80` (hoặc CI rộng dưới `0.80`)** | **Nghiêm trọng (Primary Goal)** | Áp dụng **3-Tier Verdict** (`Tier 1/2/3`); Failure Branch kích hoạt vô điều kiện nếu `point < 0.80` |
| **Holdout `V3-C` rất nhỏ (`41` ca C2, `24/30` PSUs, `14/15` strata) & `OGTT` (`30` ca C2, `16/30` PSUs)** | **Nghiêm trọng (Precision)** | Bảo toàn toàn bộ strata qua domain indicator, báo cáo Bootstrap + Jackknife CI, gắn cờ `Unstable` nếu `> 5%` replicate suy biến |
| **Biến thiên máy đo target `LBXGH` (`GHB_L` Tosoh→Bio-Rad `+2.3%`, `2007–08` shift)** | **Cao** | Giữ nhãn gốc, công bố giới hạn comparability, chạy **3-part HbA1c sensitivity** (`±0.1%`, `-0.13/-0.15%`, boundary-band `[5.6,5.8]/[6.4,6.6]`) |
| **Skip-pattern `DIQ050/DIQ070` không chứng minh không dùng thuốc** | **Cao** | Đổi tên `Never-Clinician-Told Adults`, không suy luận untreated từ `NaN`, chỉ loại explicit `{1,7,9}` |
| **Sai khác `LBXGLU`, `LBXIN`, `TRIGLY_L`, `BIOPRO` giữa các era** | **Cao** | Khóa exact CDC equations trong `nhanes_assay_equations_v3.json` + era sensitivities (`2013+`, `2015+`) |
| **Recipe thắng cuộc có `.pt` hoặc không đạt End-to-End SHAP `<1e-4` & `<150ms`** | **Trung bình–Cao** | Giữ **Research-Only**, tuyệt đối không cài `torch` local hoặc dùng surrogate né cổng |
| **Non-determinism GPU & lệch phiên bản Kaggle vs Windows** | **Trung bình** | Native serialization, env manifest SHA-256 gắn Custody Ledger, log mọi skew |

---

## 9. Ma trận Đóng 37 Điểm Rà soát (Rev 3 → Rev 4) & Cổng Phê duyệt Cuối

*(Lịch sử Cycles 1–3: toàn bộ phát hiện nền từ Single-Model R1/R2/R3 + GPT R1/R2 + Claude R1/R2 đã được tích hợp từ Rev 0–Rev 3; bảng dưới đây ánh xạ đầy đủ 37 điểm rà soát Rev 3 → Rev 4.)*

| Nhóm | # | Nội dung điểm rà soát | Mục đóng trong Rev 4 |
|---|---:|---|---|
| **1. P0 Data & Cohort** | 1 | Đổi tên `V3-C` → `Never-Clinician-Told Adults` | §1.2, §1.3 |
| | 2 | Khóa Option A: `DIQ010=2 & DIQ160=2`, 2 aux slices riêng | §1.2, §1.3, §7 (Task 1) |
| | 3 | Không suy luận untreated từ skip-pattern `DIQ050/DIQ070` | §1.2, §1.4, §8 |
| | 4 | Tính lại sample/class counts thực đo sau mọi bộ lọc | §1.3 *(exact XPT/CSV counts)* |
| | 5 | Gắn nhãn holdout **Semi-Blind Locked (from Rev 1)** | §1.1, §1.3 |
| | 6 | Mở rộng audit `HbA1c` Tosoh vs Bio-Rad (3-part + boundary band) | §3.1, §8 |
| | 7 | Khẳng định `V3-C` headline không đại diện cho `BRFSS`/`NHIS` | §1.2 |
| **2. P1 Survey & Uncertainty** | 8 | Attrition/missingness theo class `0/1/2` & nhân khẩu học | §3.1, §3.2, §7 |
| | 9 | Nêu rõ target population thực sự của mọi weighted metric | §3.1, §3.2 |
| | 10 | Đặc tả `95% CI` cho Unweighted Headline (`B=2,000` Stratified Bootstrap) | §1.2, §4.3 |
| | 11 | Cross-check Jackknife vs Taylor Series Linearization | §4.3, §7 (Task 3) |
| | 12 | Bảo toàn toàn bộ strata/PSU qua domain indicator $I_{\text{domain}}$ | §4.3, §8 |
| | 13 | Báo cáo Class-2 PSU/strata support & ngưỡng `>5%` replicate suy biến | §1.3, §4.3, §8 |
| **3. P1 Anti-Leakage & CV** | 14 | Chuyển sang **Strict Feature Allowlist** theo từng track | §3.3, §6, §7 |
| | 15 | Cấm `PHAFSTHR/MN`, cycle/date/quarter & survey IDs khỏi `X` | §3.3 |
| | 16 | `OvR-AUC ≤ 0.96` chỉ là investigative alert, không phải bằng chứng | §6 |
| | 17 | Kiểm `SEQN`/`record_group_id` + composite quasi-ID overlap | §3.3, §7 |
| | 18 | One-shot holdout custody ledger chống chạy lại | §2, §5.1, §6, §7 (Task 8B) |
| | 19 | Đặc tả chính xác 5-Fold Calibrated Committee + geometric-mean $\bar{\lambda}$ | §5.1 |
| | 20 | `calibration_parity_<track>.json` (Inner OOF vs Outer Val vs dispersion) | §5.1, §7 (Task 8A) |
| **4. P1 Modeling, Fairness & Transfer** | 21 | Thống nhất **`13` quantiles** toàn tài liệu (0 còn `"11"`) | §2, §5.1, §5.2, §7 |
| | 22 | Đồng bộ bảng `AB` giữa §1.5, §4.1 và ma trận Job 1 (§5.1) | §1.5, §4.1, §5.1 |
| | 23 | Định nghĩa chính xác `ε = 0.05` / `ε_log = 0.008` + Tail Calibration Audit | §5.2 |
| | 24 | Geometric Mean 3 cặp 2 chiều → một `w_fair` duy nhất | §4.2 |
| | 25 | Kish `ESS/n` 3 tầng (Global, Class, Subgroup) | §4.2 |
| | 26 | Cổng Fairness 4 trạng thái (`Improved / Neutral / Fail / Insufficient`) | §4.2 |
| | 27 | Bảng semantic mapping 12 biến `BRFSS 2011/2013/2017 → NHIS` | §3.2 |
| | 28 | Loại biến `Partial` khỏi NHIS core (tách `V3-A-PartialSens`) | §1.4, §3.2, §5.1 |
| **5. P1/P2 Engineering & Serving** | 29 | Phân biệt `RIDEXPRG` structural `NaN` vs untested/`3` | §3.1 |
| | 30 | Hoàn thiện bảng phương trình assay bridging, đơn vị & era sensitivities | §3.1 |
| | 31 | Khóa Optuna trials, iterations, epochs, seeds trước khi ước lượng runtime | §5.3 |
| | 32 | Chính sách `.pt` Research-Only trên Windows | §1.5, §6, §8 |
| | 33 | Đo SHAP additivity & latency **End-to-End toàn ensemble/pipeline** | §1.5, §6, §7 (Task 9) |
| | 34 | Bảo vệ exact identity của **79 pytest node IDs** | §2, §6, §7 (Task 0) |
| | 35 | Freeze manifest gắn `git_commit_sha`, `working_tree_status`, checksums | §2, §6, §7 (Task 0) |
| | 36 | Custody ledger gắn `recipe/code/data/env/artifacts` SHA-256 | §6, §7 (Task 8B) |
| | 37 | Phân biệt point `≥0.80` vs bằng chứng CI (**3-Tier Verdict**) | §1.2, §8 |

### Cổng Phê duyệt Cuối Chuyển sang Phase 1 (`Tasks 0–3`)
1. Xác nhận **toàn bộ 7 quyết định cốt lõi Rev 3** được giữ nguyên (BRFSS read-only + teacher `2011/2013/2017`; Anti-bias chỉ trong training folds và cấm trên regressors; không đọc `test.parquet`; hard GlucoLens gate không surrogate; 3 Job tách biệt; bảo toàn 79 pytest tests & V1/V2 artifacts).
2. Xác nhận chấp nhận thực tế cỡ mẫu `V3-C` Holdout `2021–2023` sau khi khóa `DIQ160 == 2` (`n = 2,315`, **`41` ca Class 2 [`1.77%`]**, `24/30` PSUs, `14/15` strata trước `FASTQX_L`) và **3-Tier Success Criteria**.
3. Trả lời **"Proceed"** để bắt đầu triển khai **Phase 1 (`Tasks 0–3`)**.
