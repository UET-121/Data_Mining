# Bảng mô tả nguồn dữ liệu mở rộng (5–10 GB)

> **Dự án:** Three-Class Diabetes Prediction Using BRFSS Dataset  
> **Phạm vi:** Nguồn dữ liệu bổ sung cho Track B của `PLAN_v2.md`, **không trùng** với Track A/B1/B2 đã có trong repo (BRFSS 2011, 2013, 2017, 2019, 2023; NHANES; NHIS)  
> **Cập nhật:** 2026-12-19 — số liệu lấy từ trang dữ liệu chính thức của CDC (xem mục Nguồn tham khảo)

---

## Tóm tắt

Gói đề xuất là **file gốc CDC BRFSS của 5 năm chưa có trong repo: 2011, 2013, 2017, 2019, 2023**. Gói này nặng khoảng **5,5–6 GB** sau khi giải nén, gồm khoảng **2,30 triệu người trả lời**, gấp khoảng 9 lần bộ Kaggle 253.680 dòng đang dùng. Năm 2015 (đã có ở Track A và B1) và năm 2021 (trùng người trả lời với Track B2) được loại ra để không trùng dữ liệu. Cả 5 năm đều có câu hỏi tiểu đường với mã “tiền tiểu đường/borderline”, nên dựng lại được nhãn `Diabetes_012`.

Nên thêm **NHANES**: bộ nhỏ (vài trăm MB) nhưng là nguồn duy nhất có **xét nghiệm máu thật** (HbA1c, glucose lúc đói). Bộ này dùng để kiểm tra nhãn tự khai và lớp tiền tiểu đường. **NHIS** là lựa chọn phụ để kiểm định ngoài.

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

Câu hỏi cần nhóm chốt: dùng dữ liệu nhiều năm để *train* (trộn các năm) hay chỉ để *kiểm định theo thời gian* (train trên năm cũ, test trên năm mới)?

## Nguồn tham khảo

- [CDC – BRFSS Annual Survey Data (danh sách các năm)](https://www.cdc.gov/brfss/annual_data/annual_data.htm)
- CDC – trang dữ liệu từng năm: [2011](https://www.cdc.gov/brfss/annual_data/annual_2011.htm), [2013](https://www.cdc.gov/brfss/annual_data/annual_2013.html), [2015](https://cdc.gov/brfss/annual_data/annual_2015.html), [2017](https://www.cdc.gov/brfss/annual_data/annual_2017.html), [2019](https://www.cdc.gov/brfss/annual_data/annual_2019.html), [2021](https://cdc.gov/brfss/annual_data/annual_2021.html), [2023](https://www.cdc.gov/brfss/annual_data/annual_2023.html), [2024](https://cdc.gov/brfss/annual_data/annual_2024.html)
- Dung lượng XPT giải nén: [mirror DePaul (2017–2019)](https://bigblue.depaul.edu/jlee141/econdata/health_data/BRFSS), [mirror Univ. of Montana (2023)](https://topofire.dbs.umt.edu/public_data/federal_public_datasets/CDC%20Behavioral%20Risk%20Factor%20Surveillance%20System%20/2023%20Annual%20Survey%20Data/Data%20Files)
- [Pennsylvania DOH – BRFSS Data Collection Guide 2022 (câu hỏi xoay vòng)](https://www.health.pa.gov/topics/HealthStatistics/BehavioralStatistics/BehavioralRiskPAAdults/Documents/Data_Collection_Guide_2022.pdf)
- [NHANES 8/2021–8/2023 Release Notes](https://wwwn.cdc.gov/nchs/nhanes/continuousnhanes/releasenotes.aspx?Cycle=2021-2023), [NHANES DIQ_L](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/DIQ_L.htm), [NHANES GHB_L](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles/GHB_L.htm), [NHANES P_DIQ (2017–3/2020)](https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/P_DIQ.htm)
- [NHIS 2023 – Sample Adult summary](https://ftp.cdc.gov/Pub/Health_Statistics/NCHS/Dataset_Documentation/NHIS/2023/Adult-summary.pdf), [NHIS 2023 – Adult codebook](https://ftp.cdc.gov/Pub/Health_Statistics/Nchs/Dataset_Documentation/NHIS/2023/Adult-codebook.pdf), [IPUMS NHIS – biến DIAPRE](https://nhis.ipums.org/nhis-action/variables/DIAPRE)
