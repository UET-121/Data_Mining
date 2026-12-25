# Bảng mô tả nguồn dữ liệu mở rộng (5–10 GB)

> **Dự án:** Three-Class Diabetes Prediction Using BRFSS Dataset  
> **Phạm vi:** Nguồn dữ liệu bổ sung cho Track B của `PLAN_v2.md`, **không trùng** với Track A/B1/B2 đã có trong repo (BRFSS 2011, 2013, 2017, 2019, 2023; NHANES; NHIS)  
> **Cập nhật:** 2026-12-23 (thêm mục nguồn cho lớp tiền tiểu đường); 2026-12-19 — số liệu lấy từ trang dữ liệu chính thức của CDC (xem mục Nguồn tham khảo)

> **Cập nhật trạng thái tích hợp trên `main` (2026-12-26):** Các nguồn ưu tiên gồm **BRFSS 2011, 2013, 2017, 2019, 2023** (`2,292,620` dòng sạch), **NHANES 2005–2023** (mở rộng đầy đủ 8 chu kỳ + `OGTT_D..I`, `54,133` người lớn, `11,112` ca Class-1 theo HbA1c, `406` ca chỉ OGTT) và **NHIS Sample Adult 2019–2024** (`182,548` dòng hợp lệ, `16,886` ca Class-1, đã gắn cờ `14,393` dòng hộ `HHX` phỏng vấn lại năm 2020) **đều đã được tải, xác minh SHA-256 manifest và tích hợp kiểm định đầy đủ**. Xem kết quả chi tiết tại [data_diagnostics_and_model_selection.md](./data_diagnostics_and_model_selection.md) và [FINAL_SYNTHESIS_REPORT.md](./FINAL_SYNTHESIS_REPORT.md). Bảng khảo sát ban đầu bên dưới được giữ nguyên làm tài liệu đối chiếu lịch sử.

---

## Tóm tắt

Gói đề xuất là **file gốc CDC BRFSS của 5 năm chưa có trong repo: 2011, 2013, 2017, 2019, 2023**. Gói này nặng khoảng **5,5–6 GB** sau khi giải nén, gồm khoảng **2,30 triệu người trả lời**, gấp khoảng 9 lần bộ Kaggle 253.680 dòng đang dùng. Năm 2015 (đã có ở Track A và B1) và năm 2021 (trùng người trả lời với Track B2) được loại ra để không trùng dữ liệu. Cả 5 năm đều có câu hỏi tiểu đường với mã “tiền tiểu đường/borderline”, nên dựng lại được nhãn `Diabetes_012`.

Nên thêm **NHANES**: bộ nhỏ (vài trăm MB) nhưng là nguồn duy nhất có **xét nghiệm máu thật** (HbA1c, glucose lúc đói). Bộ này dùng để kiểm tra nhãn tự khai và lớp tiền tiểu đường. **NHIS** là lựa chọn phụ để kiểm định ngoài.

Nếu mục tiêu là tăng số ca **tiền tiểu đường**, xem mục [Bổ sung dữ liệu cho lớp tiền tiểu đường](#bổ-sung-dữ-liệu-cho-lớp-tiền-tiểu-đường-lớp-1).

Lưu ý về dung lượng: mỗi file XPT nặng khoảng 0,9–1,1 GB khi giải nén nhưng file zip tải về chỉ 64–128 MB, vì định dạng XPT chứa nhiều khoảng trống. Chuyển sang Parquet thì mỗi năm còn khoảng vài trăm MB. Phần thật sự tăng thêm là **số dòng và số biến**, không phải số GB.

## Bảng tổng hợp các nguồn

| Nguồn | Đơn vị phát hành | Nội dung | Quy mô | Dung lượng (giải nén) | Nhãn 3 lớp | Đã có trong repo? | Vai trò trong dự án | Mức ưu tiên |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [BRFSS LLCP 2011, 2013, 2017, 2019, 2023](https://www.cdc.gov/brfss/annual_data/annual_data.htm) | CDC | Khảo sát qua điện thoại người trưởng thành Mỹ: lối sống, bệnh mạn tính, tiếp cận y tế | ~2,30 triệu người, 342–450 biến/năm | ~5,5–6 GB (5 file XPT) | Có: `DIABETE3`/`DIABETE4` mã 4 = tiền tiểu đường | Chưa | Tăng cỡ mẫu và số biến; kiểm định theo thời gian nhiều năm | Chính |
| [BRFSS LLCP các năm chẵn 2012–2024](https://www.cdc.gov/brfss/annual_data/annual_data.htm) | CDC | Như trên | ~400–480 nghìn người/năm | ~0,9–1,1 GB/năm | Có | Chưa | Dự phòng nếu cần đủ 10 GB; thiếu một số biến chỉ hỏi năm lẻ | Phụ |
| [NHANES 2017–3/2020 và 8/2021–8/2023](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/releasenotes.aspx?Cycle=2021-2023) | CDC / NCHS | Phỏng vấn + khám sức khỏe + xét nghiệm máu (HbA1c, glucose lúc đói) | Khoảng 10–15 nghìn người/chu kỳ | Vài trăm MB | Có, theo xét nghiệm thật | Chưa | Nhãn chuẩn sinh hóa: đo bao nhiêu ca tiền tiểu đường bị nhãn tự khai bỏ sót | Nên có |
| [NHIS Sample Adult 2019–2024](https://ftp.cdc.gov/Pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2023/Adult-summary.pdf) | CDC / NCHS | Phỏng vấn trực tiếp hộ gia đình, 600+ biến | ~29,5 nghìn người lớn (2023) | Vài chục MB/năm | Có: `DIBEV_A` + `PREDIB_A` | Chưa | Kiểm định ngoài trên một khảo sát khác BRFSS | Tùy chọn |
| [BRFSS 2015](https://cdc.gov/brfss/annual_data/annual_2015.html) | CDC | Như dòng đầu | 441.456 người | — | Có | **Có**: Track A (bộ Teboul) và Track B1 (`2015.csv` từ Kaggle `cdc/behavioral-risk-factor-surveillance-system`) | Không tải lại | Đã có |
| [BRFSS 2021](https://cdc.gov/brfss/annual_data/annual_2021.html) | CDC | Như dòng đầu | 438.693 người | — | Có | **Có**: Track B2 (`julnazz/...BRFSS2021.csv`, cùng người trả lời với file gốc) | Không tải lại, không trộn vào train, để giữ Track B2 là kiểm định ngoài sạch | Đã có |

BRFSS và NHIS chỉ có chẩn đoán *tự khai* (“bác sĩ từng nói bạn bị…”). Chỉ NHANES có xét nghiệm máu.

## Chi tiết BRFSS theo năm (gói chính)

Năm năm mới cộng lại được 2.299.847 bản ghi, chiếm khoảng 5,5–6 GB ở định dạng XPT sau khi giải nén. Hai năm 2015 và 2021 không nằm trong gói vì repo đã có (Track A/B1 và Track B2).

| Năm | Số bản ghi | Số biến | File zip XPT | XPT giải nén | Biến tiểu đường |
| --- | --- | --- | --- | --- | --- |
| [2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html) | 433.323 | 345 | 64,3 MB | 1,1 GB | `DIABETE4` |
| [2019](https://www.cdc.gov/brfss/annual_data/annual_2019.html) | 418.268 | 342 | 101 MB | 1,1 GB | `DIABETE4` |
| [2017](https://www.cdc.gov/brfss/annual_data/annual_2017.html) | 450.016 | 358 | 101 MB | 917 MB | `DIABETE3` |
| [2013](https://www.cdc.gov/brfss/annual_data/annual_2013.html) | 491.773 | 359 | 124 MB | ~1,2 GB (ước tính) | `DIABETE3` |
| [2011](https://www.cdc.gov/brfss/annual_data/annual_2011.htm) | 506.467 | 450 | 128 MB | ~1,3–1,5 GB (ước tính) | `DIABETE3` |

Nhãn dựng lại theo quy ước Teboul mà repo đã ghi trong `PLAN_v2.md`: 1 (Có) → 2; 4 (Không, tiền tiểu đường/borderline) → 1; 3 (Không) và 2 (chỉ khi mang thai) → 0; bỏ 7 và 9. Các mức có số đo (917 MB, 1,1 GB) lấy từ danh sách file của các bản mirror; các mức “ước tính” suy từ số dòng × số biến, cần kiểm lại khi tải.

## Lưu ý tương thích và rủi ro

- **Vì sao chọn năm lẻ:** BRFSS có phần câu hỏi xoay vòng, chỉ hỏi năm chẵn hoặc chỉ hỏi năm lẻ ([CDC, hướng dẫn cấu trúc bảng hỏi](https://www.health.pa.gov/topics/HealthStatistics/BehavioralStatistics/BehavioralRiskPAAdults/Documents/Data_Collection_Guide_2022.pdf)). Các câu về cholesterol và rau quả, tức `HighChol` và `Fruits`/`Veggies` trong 21 biến, nằm ở nhóm năm lẻ. Cần mở codebook từng năm để xác nhận, nhất là 2023, vì CDC đang thiết kế lại lịch hỏi của phần cốt lõi.
- **Đổi tên biến giữa các năm:** `DIABETE3` đổi thành `DIABETE4` (từ 2019), `INCOME2` đổi thành `INCOME3` (thang thu nhập mới), và các biến tính sẵn như `_RFDRHV*` đổi số hậu tố theo năm. Cần một bảng ánh xạ biến theo năm trước khi gộp.
- **Thang thu nhập không khớp:** từ 2021 có thêm các mức 9–11. Gom về thang 2015 theo cách `PLAN_v2.md` đã làm cho Track B2, và ghi rõ là thu nhập danh nghĩa, chưa tính lạm phát.
- **Rò rỉ nhãn:** module tiền tiểu đường (`PREDIAB1`, `PDIABTST`) và module tiểu đường (`INSULIN`, `CHKHEMO3`…) có mặt ở nhiều năm. Toàn bộ denylist của Track B1 phải áp dụng cho mọi năm.
- **Phương pháp qua các năm:** từ 2011, CDC đổi cách gán trọng số (raking) và thêm mẫu điện thoại di động, nên dữ liệu trước 2011 không so trực tiếp được ([CDC, BRFSS 2015](https://cdc.gov/brfss/annual_data/annual_2015.html)). Vì vậy gói này dừng ở 2011. File 2024 loại Tennessee và có chỉnh sửa theo sắc lệnh hành pháp ([CDC, BRFSS 2024](https://cdc.gov/brfss/annual_data/annual_2024.html)).
- **Rò rỉ giữa các track:** bộ Kaggle của Teboul được làm từ BRFSS 2015, nên dữ liệu 2015 gốc trùng người với Track A. Không được dùng dữ liệu 2015 gốc để test mô hình Track A. Năm 2021 cũng trùng người trả lời với Track B2. Vì vậy gói này không tải lại 2015 và 2021; khi cần thì dùng file sẵn có của Track A/B1/B2.
- **NHANES:** dữ liệu chia thành nhiều file nhỏ, phải nối theo mã người `SEQN`. Chu kỳ 2021–2023 đổi máy xét nghiệm HbA1c giữa kỳ ([NHANES GHB_L](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/GHB_L.htm)). Glucose lúc đói chỉ đo trên một phần mẫu, có trọng số riêng.

## Cách tải và bước tiếp theo

1. **Tải file:** vào trang [BRFSS Annual Survey Data](https://www.cdc.gov/brfss/annual_data/annual_data.htm), mở từng năm và tải file “Data (SAS Transport Format)” dạng zip cùng codebook. Không cần tài khoản. Tổng dung lượng tải về cho 5 năm khoảng 0,5 GB.
2. **Giải nén vào** `data/raw/brfss/<năm>/`. File này không commit lên Git, theo `.gitignore` của repo.
3. **Viết script** `scripts/download_brfss_years.py` theo quy cách trong README: có `--years`, `--dest-dir`, `--force`, tải vào file `.tmp`, kiểm SHA-256, rồi ghi manifest vào `data/manifests/brfss_years.json`.
4. **Đọc và chuyển định dạng:** đọc bằng `pandas.read_sas(..., format="xport")`, chỉ giữ các cột trong allowlist, rồi lưu Parquet theo năm.
5. **Ánh xạ biến:** lập bảng tên biến theo năm × 21 biến lõi, dùng chung bộ giải mã của `brfss_raw.py` (Task 9 trong `PLAN_v2.md`).
6. **NHANES:** tải các file `DEMO`, `DIQ`, `GHB`, `GLU`, `BMX`, `BPQ` của hai chu kỳ, rồi nối theo `SEQN`.

## Bổ sung dữ liệu cho lớp tiền tiểu đường (Lớp 1)

> Khảo sát ngày 2026-12-23. Số đếm **không có trọng số khảo sát**. Số BRFSS lấy từ codebook CDC; số NHANES và NHIS đếm trực tiếp từ file công khai. Chưa có file nào được thêm vào `data/` hay vào manifest.

**Khuyến nghị:** thêm **NHANES 2005–2016** trước, vì nhãn dựa trên xét nghiệm và repo đã có sẵn khung xử lý NHANES. Tiếp theo là **NHIS 2019–2024** để kiểm định ngoài. **BRFSS năm chẵn** có nhiều ca Lớp 1 nhất nhưng thiếu 5 trong 21 biến lõi, nên chỉ dùng cho thí nghiệm riêng.

Mốc so sánh: Track A có 4.631 ca Lớp 1 (1,83%). Năm năm BRFSS mở rộng (2011, 2013, 2017, 2019, 2023) đã có 44.731 ca, theo `reports/v2/spark/yearly_class_distribution.csv`. Vì vậy, **trước khi tải thêm, nên dùng hết 44.731 ca này**.

### Bảng so sánh

| Ưu tiên | Nguồn | Số ca Lớp 1 thêm được | Loại nhãn | Truy cập | Vai trò phù hợp |
| --- | --- | --- | --- | --- | --- |
| 1 | [NHANES 2005–2016](https://wwwn.cdc.gov/nchs/nhanes/) (6 chu kỳ) | 7.534 theo HbA1c; 6.656 theo HbA1c + glucose lúc đói | Xét nghiệm | Tải tự do | Mở rộng nhánh NHANES, nghiên cứu Lớp 1 theo xét nghiệm |
| 2 | [NHIS Sample Adult 2019–2024](https://www.cdc.gov/nchs/nhis/) | 16.886 | Tự khai | Tải tự do | Kiểm định ngoài |
| 3 | [BRFSS năm chẵn 2012–2024](https://www.cdc.gov/brfss/annual_data/annual_data.htm) | 62.772 | Tự khai | Tải tự do | Thí nghiệm riêng với 16 biến (15 biến ở năm 2012) |
| 4 | [KNHANES (Hàn Quốc)](https://knhanes.kdca.go.kr) | Chưa đếm | Xét nghiệm | Qua trang KDCA; cần xác nhận bước đăng ký | Kiểm định trên quần thể châu Á |
| 5 | [WHO STEPS Việt Nam 2015](https://extranet.who.int/ncdsmicrodata/index.php/catalog/590) | Chưa đếm (3.758 người tham gia) | Glucose lúc đói (`b5`) | Cần đăng nhập và chấp nhận điều kiện | Minh họa bối cảnh Việt Nam |

### 1. NHANES 2005–2016

Người từ 18 tuổi, không mang thai, có câu trả lời `DIQ010` hợp lệ. Nhãn theo đúng quy tắc trong `src/data_mining/nhanes.py`.

| Chu kỳ | Hậu tố file | Lớp 1 tự khai | Lớp 1 theo HbA1c | Lớp 1 theo HbA1c + glucose lúc đói |
| --- | --- | --- | --- | --- |
| 2005–2006 | `_D` | 248 | 749 | 843 |
| 2007–2008 | `_E` | 322 | 1.297 | 1.255 |
| 2009–2010 | `_F` | 378 | 1.554 | 1.242 |
| 2011–2012 | `_G` | 352 | 1.313 | 1.041 |
| 2013–2014 | `_H` | 443 | 1.264 | 1.097 |
| 2015–2016 | `_I` | 620 | 1.357 | 1.178 |
| **Tổng** | | **2.363** | **7.534** | **6.656** |

Hai cột xét nghiệm **không được cộng với nhau**: phần lớn là cùng một người, và cột cuối chỉ tính nhóm nhỏ có đo glucose lúc đói. Hai chu kỳ đã có trong repo cho khoảng 3.570 ca Lớp 1 theo HbA1c, nên thêm sáu chu kỳ này sẽ nâng tổng lên khoảng 11.100 ca.

- **File cần tải mỗi chu kỳ:** `DEMO`, `DIQ`, `GHB`, `GLU`, `BMX`, `BPQ`, giống danh sách hiện tại. Mẫu link: `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<năm đầu>/DataFiles/<FILE>_<hậu tố>.xpt`, ví dụ [`GHB_I.xpt`](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/GHB_I.xpt). Tất cả link đã được kiểm tra là truy cập được.
- **Lợi thế riêng:** cả sáu chu kỳ có thêm nghiệm pháp dung nạp glucose (`OGTT`, biến `LBXGLT`). Dùng ngưỡng 140–199 mg/dL phát hiện thêm 406 người mà HbA1c và glucose lúc đói đều bình thường. Nếu dùng, phải ghi là **định nghĩa nhãn khác** với nhãn hiện tại và dùng trọng số `WTSOG2YR`.
- **Cần làm trong code:** thêm chu kỳ vào `NHANES_CYCLES` (`download.py`) và `NHANES_CYCLE_SPECS` (`nhanes.py`), kiểm tra tên biến trọng số từng chu kỳ, rồi cập nhật `data/manifests/nhanes.json` bằng `--write-manifest`.
- **Khi gộp chu kỳ:** phải tính lại trọng số khảo sát. Đọc ghi chú HbA1c của CDC cho giai đoạn 2005–2010 ([GHB_D](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/GHB_D.htm)).

### 2. NHIS 2019–2024

Lớp 1 phải là `PREDIB_A = 1` **và** `DIBEV_A = 2`. Câu hỏi `PREDIB_A` là "đã từng" được báo tiền tiểu đường, nên gồm cả người hiện đã mắc tiểu đường. Chỉ dùng `PREDIB_A = 1` sẽ ra 29.841 ca, trong đó khoảng 43% không thuộc Lớp 1.

| Năm | Số người | `PREDIB_A = 1` | Lớp 1 đúng | Tỷ lệ Lớp 1 |
| --- | --- | --- | --- | --- |
| [2019](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2019/adult19csv.zip) | 31.997 | 4.581 | 2.360 | 7,4% |
| [2020](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2020/adult20csv.zip) | 31.568 | 4.742 | 2.637 | 8,4% |
| [2021](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2021/adult21csv.zip) | 29.482 | 4.587 | 2.564 | 8,7% |
| [2022](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2022/adult22csv.zip) | 27.651 | 4.620 | 2.679 | 9,7% |
| [2023](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2023/adult23csv.zip) | 29.522 | 5.241 | 3.031 | 10,3% |
| [2024](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2024/adult24csv.zip) | 32.629 | 6.070 | 3.615 | 11,1% |
| **Tổng** | **182.849** | **29.841** | **16.886** | **9,2%** |

- Tỷ lệ Lớp 1 cao hơn BRFSS nhiều, một phần có thể do NHIS hỏi tiền tiểu đường bằng câu riêng. Không gộp thẳng hai nguồn, vì mô hình có thể học cách phân biệt khảo sát thay vì nguy cơ bệnh.
- Chưa đối chiếu NHIS với 21 biến lõi. Cần lập bảng ánh xạ từng năm trước khi dùng.
- Cần kiểm tra trong tài liệu NHIS 2020 xem có người được phỏng vấn lại từ năm 2019 không. Nếu có, không để cùng một người nằm ở cả train và test.

### 3. BRFSS năm chẵn

| Năm | Số bản ghi | Lớp 1 (`DIABETE3`/`DIABETE4` = 4) |
| --- | --- | --- |
| [2012](https://www.cdc.gov/brfss/annual_data/annual_2012.html) | 475.687 | 7.735 |
| [2014](https://www.cdc.gov/brfss/annual_data/annual_2014.html) | 464.664 | 7.668 |
| [2016](https://www.cdc.gov/brfss/annual_data/annual_2016.html) | 486.303 | 8.858 |
| [2018](https://www.cdc.gov/brfss/annual_data/annual_2018.html) | 437.436 | 8.263 |
| [2020](https://www.cdc.gov/brfss/annual_data/annual_2020.html) | 401.958 | 8.612 |
| [2022](https://www.cdc.gov/brfss/annual_data/annual_2022.html) | 445.132 | 10.329 |
| [2024](https://www.cdc.gov/brfss/annual_data/annual_2024.html) | 457.670 | 11.307 |
| **Tổng** | **3.168.850** | **62.772** |

**Hạn chế lớn:** codebook của cả bảy năm không có biến nguồn cho `HighBP`, `HighChol`, `CholCheck`, `Fruits` và `Veggies`. Năm 2012 còn thiếu `DiffWalk`. `HighBP` là một trong các biến phân biệt Lớp 1 với Lớp 0 và Lớp 2 rõ nhất, nên không điền giá trị thay thế rồi trộn các năm này vào bộ 21 biến.

### 4. Nguồn cần đăng ký hoặc chỉ để tham khảo

- **KNHANES:** có HbA1c và glucose lúc đói. Năm 2016, 25,3% người trưởng thành Hàn Quốc có rối loạn glucose lúc đói ([Diabetes Metab J](https://synapse.koreamed.org/articles/1142384)). Chưa xác nhận được điều khoản phân phối lại, nên không chia sẻ file gốc trong nhóm trước khi đọc điều khoản.
- **WHO STEPS Việt Nam 2015:** chỉ dùng phi thương mại cho y tế công cộng, phải báo WHO trước khi công bố và đề nghị đồng tác giả với điều phối viên khảo sát. Cỡ mẫu nhỏ.
- **UK Biobank:** một nghiên cứu ghi nhận 46.911 người tiền tiểu đường trong 336.709 người ([PubMed 34015477](https://pubmed.ncbi.nlm.nih.gov/34015477/)). Phải nộp hồ sơ xin truy cập, khó phù hợp thời gian của dự án.
- **Mendeley (CC BY 4.0, phải tải bằng trình duyệt vì trang chặn tải tự động):**
  - [Prediabetes and Health](https://data.mendeley.com/datasets/7xb9dhvbcn): trích từ KNHANES, chưa kiểm tra nội dung file. Không dùng chung với KNHANES gốc vì có thể trùng người.
  - [Biomarker Dataset for Prediabetes](https://data.mendeley.com/datasets/x8z62gkhhw): 604 người, chỉ có nhóm chứng và tiền tiểu đường, thiên về chỉ dấu sinh học.

**Không khuyến nghị:** [Multiclass Diabetes Dataset](https://data.mendeley.com/datasets/jpp8bsjgrm) chỉ có 40 ca Lớp 1 sau khi bỏ trùng. Cũng không dùng các bộ Kaggle không rõ nguồn gốc hoặc là dữ liệu tổng hợp.

### Quy tắc bắt buộc khi dùng

- **Không trộn nhãn tự khai với nhãn xét nghiệm.** Giữ riêng hai định nghĩa Lớp 1 và báo cáo riêng.
- **Không đưa biến dùng để tạo nhãn vào `X`:** `LBXGH`, `LBXGLU`, `LBXGLT`, `DIQ*`, `PREDIB_A`, `DIBEV_A`, `PREDIAB1`/`PREDIAB2`. Denylist của Track B1 vẫn áp dụng.
- **Giữ nguyên các tập đánh giá:** không thêm dữ liệu mới vào `test.parquet`, không dùng Track B2 (2021) để train. Nếu thêm dữ liệu vào train, chỉ thêm vào phần train của mỗi fold.
- **Báo cáo trên phân bố gốc.** Thêm ca Lớp 1 làm thay đổi tỷ lệ lớp, nên phải đánh giá trên tập giữ nguyên tỷ lệ và xem lại hiệu chuẩn xác suất.
- **Không commit dữ liệu.** Chỉ commit script tải và manifest, theo README. Dữ liệu NCHS chỉ dùng cho thống kê và cấm tìm cách nhận diện cá nhân ([điều khoản NCHS](https://www.cdc.gov/nchs/policy/data-user-agreement.html)).

**Kỳ vọng thực tế:** thêm mẫu giúp ước lượng Lớp 1 ổn định hơn nhưng có thể không tăng mạnh Macro-F1. Các biến khảo sát tách Lớp 1 kém, và 70–80% người tiền tiểu đường theo xét nghiệm tự khai là không mắc (`reports/v2/nhanes/`).

## Nguồn tham khảo

- [CDC – BRFSS Annual Survey Data (danh sách các năm)](https://www.cdc.gov/brfss/annual_data/annual_data.htm)
- CDC – trang dữ liệu từng năm: [2011](https://www.cdc.gov/brfss/annual_data/annual_2011.htm), [2013](https://www.cdc.gov/brfss/annual_data/annual_2013.html), [2015](https://cdc.gov/brfss/annual_data/annual_2015.html), [2017](https://www.cdc.gov/brfss/annual_data/annual_2017.html), [2019](https://www.cdc.gov/brfss/annual_data/annual_2019.html), [2021](https://cdc.gov/brfss/annual_data/annual_2021.html), [2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html), [2024](https://cdc.gov/brfss/annual_data/annual_2024.html)
- Dung lượng XPT giải nén: [mirror DePaul (2017–2019)](https://bigblue.depaul.edu/jlee141/econdata/health_data/BRFSS), [mirror Univ. of Montana (2023)](https://topofire.dbs.umt.edu/public_data/federal_public_datasets/CDC%20Behavioral%20Risk%20Factor%20Surveillance%20System%20/2023%20Annual%20Survey%20Data/Data%20Files)
- [Pennsylvania DOH – BRFSS Data Collection Guide 2022 (câu hỏi xoay vòng)](https://www.health.pa.gov/topics/HealthStatistics/BehavioralStatistics/BehavioralRiskPAAdults/Documents/Data_Collection_Guide_2022.pdf)
- [NHANES 8/2021–8/2023 Release Notes](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/releasenotes.aspx?Cycle=2021-2023), [NHANES DIQ_L](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DIQ_L.htm), [NHANES GHB_L](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/GHB_L.htm), [NHANES P_DIQ (2017–3/2020)](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DIQ.htm)
- NHANES 2005–2016, codebook `DIQ`: [2005](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles/DIQ_D.htm), [2015](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/DIQ_I.htm); codebook [OGTT 2015](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles/OGTT_I.htm)
- [NHIS 2024 – Adult codebook](https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2024/adult-codebook.pdf)
- [NHIS 2023 – Sample Adult summary](https://ftp.cdc.gov/Pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2023/Adult-summary.pdf), [NHIS 2023 – Adult codebook](https://ftp.cdc.gov/Pub/Health_Statistics/Nchs/Dataset_Documentation/NHIS/2023/Adult-codebook.pdf), [IPUMS NHIS – biến DIAPRE](https://nhis.ipums.org/nhis-action/variables/DIAPRE)
