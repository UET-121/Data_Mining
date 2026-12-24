"""Mô hình nội dung tiếng Việt cho GlucoLens (IAI · UET–VNU).

Toàn bộ nhãn, câu hỏi, thông báo hướng dẫn, mô tả nhóm kết quả và hồ sơ sức khỏe
đều dùng tiếng Việt tự nhiên, dễ hiểu. Mã đặc trưng gốc BRFSS 2015 và quy ước mã hóa
số nguyên được giữ nguyên 100% để tương thích hoàn toàn với mô hình đã đóng băng.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from data_mining.config import RAW_FEATURE_COLS

APP_NAME = "GlucoLens"
APP_TAGLINE = "Khám phá Nguy cơ Tiểu đường"
DISCLAIMER = (
    "Ứng dụng này chỉ phục vụ mục đích giáo dục và nghiên cứu. "
    "Kết quả không thay thế chẩn đoán y khoa chuyên nghiệp."
)

BMI_MIN = 12.0
BMI_MAX = 98.0
BMI_MODEL_CAP = 70.0

YES_NO = {1: "Có", 0: "Không"}
SEX_LABELS = {0: "Nữ", 1: "Nam"}
GENHLTH_PLAIN = {
    1: "Xuất sắc",
    2: "Rất tốt",
    3: "Tốt",
    4: "Trung bình",
    5: "Kém",
}
AGE_PLAIN = {
    1: "18–24 tuổi",
    2: "25–29 tuổi",
    3: "30–34 tuổi",
    4: "35–39 tuổi",
    5: "40–44 tuổi",
    6: "45–49 tuổi",
    7: "50–54 tuổi",
    8: "55–59 tuổi",
    9: "60–64 tuổi",
    10: "65–69 tuổi",
    11: "70–74 tuổi",
    12: "75–79 tuổi",
    13: "80 tuổi trở lên",
}
EDUCATION_PLAIN = {
    1: "Chưa từng đi học / Mẫu giáo",
    2: "Tiểu học / THCS (lớp 1–8)",
    3: "Chưa tốt nghiệp THPT (lớp 9–11)",
    4: "Tốt nghiệp THPT",
    5: "Cao đẳng / Đại học chưa tốt nghiệp",
    6: "Tốt nghiệp Đại học trở lên",
}
INCOME_PLAIN = {
    1: "Dưới $10.000 / năm",
    2: "$10.000 – dưới $15.000",
    3: "$15.000 – dưới $20.000",
    4: "$20.000 – dưới $25.000",
    5: "$25.000 – dưới $35.000",
    6: "$35.000 – dưới $50.000",
    7: "$50.000 – dưới $75.000",
    8: "Từ $75.000 trở lên",
}
BMI_CATEGORY_PLAIN = {
    0: "Thiếu cân",
    1: "Bình thường",
    2: "Thừa cân",
    3: "Béo phì độ I",
    4: "Béo phì độ II",
    5: "Béo phì độ III",
}
AGE_GROUP_PLAIN = {
    0: "18–39 tuổi",
    1: "40–64 tuổi",
    2: "65 tuổi trở lên",
}


@dataclass(frozen=True)
class Question:
    """Một câu hỏi đánh giá tương ứng với một biến đầu vào gốc BRFSS."""

    col: str
    label: str
    short: str
    kind: str  # "yesno" | "choice" | "select" | "bmi" | "days"
    help: str | None = None
    options: dict[int, str] = field(default_factory=dict)


QUESTIONS: dict[str, Question] = {
    "Age": Question(
        "Age",
        "Bạn thuộc nhóm tuổi nào?",
        "Nhóm tuổi",
        "select",
        "Khảo sát CDC ghi nhận độ tuổi theo từng khoảng 5 năm.",
        AGE_PLAIN,
    ),
    "Sex": Question(
        "Sex",
        "Giới tính của bạn?",
        "Giới tính",
        "choice",
        "Ghi nhận theo phân loại Nữ hoặc Nam trong khảo sát CDC gốc.",
        SEX_LABELS,
    ),
    "Education": Question(
        "Education",
        "Trình độ học vấn cao nhất đã hoàn thành?",
        "Học vấn",
        "select",
        None,
        EDUCATION_PLAIN,
    ),
    "Income": Question(
        "Income",
        "Thu nhập hộ gia đình hàng năm?",
        "Thu nhập hộ gia đình",
        "select",
        "Tổng thu nhập năm của hộ gia đình theo thang USD của khảo sát CDC BRFSS 2015.",
        INCOME_PLAIN,
    ),
    "BMI": Question(
        "BMI",
        "Chỉ số khối cơ thể (BMI)",
        "BMI",
        "bmi",
        "BMI đo mức cân nặng tương ứng với chiều cao (kg/m²). "
        "Nếu chưa nhớ, bạn có thể tính nhanh từ chiều cao và cân nặng ở khung bên cạnh.",
    ),
    "HighBP": Question(
        "HighBP",
        "Bạn đã từng được bác sĩ chẩn đoán tăng huyết áp chưa?",
        "Tăng huyết áp",
        "yesno",
        "Còn gọi là huyết áp cao.",
        YES_NO,
    ),
    "HighChol": Question(
        "HighChol",
        "Bạn đã từng được chẩn đoán cholesterol máu cao chưa?",
        "Cholesterol cao",
        "yesno",
        "Cholesterol là chất béo trong máu được phát hiện qua xét nghiệm máu.",
        YES_NO,
    ),
    "CholCheck": Question(
        "CholCheck",
        "Bạn có kiểm tra cholesterol trong 5 năm gần đây không?",
        "Kiểm tra cholesterol (5 năm)",
        "yesno",
        "Xét nghiệm máu định kỳ đo nồng độ cholesterol và mỡ máu.",
        YES_NO,
    ),
    "Stroke": Question(
        "Stroke",
        "Bạn đã từng được chẩn đoán đột quỵ (tai biến mạch máu não) chưa?",
        "Tiền sử đột quỵ",
        "yesno",
        None,
        YES_NO,
    ),
    "HeartDiseaseorAttack": Question(
        "HeartDiseaseorAttack",
        "Bạn đã từng mắc bệnh mạch vành hoặc nhồi máu cơ tim chưa?",
        "Bệnh tim / nhồi máu cơ tim",
        "yesno",
        "Bệnh mạch vành là tình trạng hẹp hoặc tắc mạch máu nuôi tim.",
        YES_NO,
    ),
    "Smoker": Question(
        "Smoker",
        "Bạn đã từng hút ít nhất 100 điếu thuốc lá trong đời chưa?",
        "Đã hút ≥ 100 điếu thuốc",
        "yesno",
        "100 điếu tương đương khoảng 5 bao thuốc lá.",
        YES_NO,
    ),
    "PhysActivity": Question(
        "PhysActivity",
        "Trong 30 ngày qua, bạn có tập thể dục hoặc vận động ngoài công việc không?",
        "Vận động thể chất (30 ngày)",
        "yesno",
        "Ví dụ: đi bộ, chạy bộ, đạp xe, làm vườn hoặc chơi thể thao.",
        YES_NO,
    ),
    "Fruits": Question(
        "Fruits",
        "Bạn có thường ăn trái cây ít nhất 1 lần mỗi ngày không?",
        "Ăn trái cây hằng ngày",
        "yesno",
        None,
        YES_NO,
    ),
    "Veggies": Question(
        "Veggies",
        "Bạn có thường ăn rau xanh ít nhất 1 lần mỗi ngày không?",
        "Ăn rau hằng ngày",
        "yesno",
        None,
        YES_NO,
    ),
    "HvyAlcoholConsump": Question(
        "HvyAlcoholConsump",
        "Bạn có sử dụng rượu bia ở mức nặng không?",
        "Uống rượu bia mức nặng",
        "yesno",
        "Mức nặng theo chuẩn CDC: hơn 14 ly/tuần đối với nam hoặc hơn 7 ly/tuần đối với nữ.",
        YES_NO,
    ),
    "GenHlth": Question(
        "GenHlth",
        "Nhìn chung, bạn tự đánh giá sức khỏe của mình ở mức nào?",
        "Sức khỏe tổng quát",
        "choice",
        "Cảm nhận chung của bản thân về tình trạng sức khỏe hằng ngày, từ Xuất sắc đến Kém.",
        GENHLTH_PLAIN,
    ),
    "MentHlth": Question(
        "MentHlth",
        "Trong 30 ngày qua, có bao nhiêu ngày sức khỏe tinh thần không tốt?",
        "Số ngày tinh thần kém",
        "days",
        "Bao gồm căng thẳng, trầm cảm hoặc vấn đề cảm xúc. Nhập 0 nếu không có.",
    ),
    "PhysHlth": Question(
        "PhysHlth",
        "Trong 30 ngày qua, có bao nhiêu ngày sức khỏe thể chất không tốt?",
        "Số ngày thể chất kém",
        "days",
        "Bao gồm ốm đau hoặc chấn thương thể chất. Nhập 0 nếu không có.",
    ),
    "DiffWalk": Question(
        "DiffWalk",
        "Bạn có gặp khó khăn nghiêm trọng khi đi bộ hoặc leo cầu thang không?",
        "Khó khăn khi đi lại",
        "yesno",
        "Hạn chế vận động thường ảnh hưởng tới hoạt động thể chất và sức khỏe chuyển hóa.",
        YES_NO,
    ),
    "AnyHealthcare": Question(
        "AnyHealthcare",
        "Bạn có bảo hiểm y tế hoặc gói chăm sóc sức khỏe nào không?",
        "Bảo hiểm y tế",
        "yesno",
        "Bao gồm bảo hiểm y tế nhà nước, bảo hiểm tư nhân hoặc các gói chăm sóc trả trước.",
        YES_NO,
    ),
    "NoDocbcCost": Question(
        "NoDocbcCost",
        "Trong 12 tháng qua, có lúc nào bạn cần đi khám nhưng không thể vì chi phí không?",
        "Bỏ khám vì chi phí",
        "yesno",
        "Phản ánh rào cản tài chính khi tiếp cận tầm soát và chăm sóc y tế định kỳ.",
        YES_NO,
    ),
}

assert set(QUESTIONS) == set(RAW_FEATURE_COLS), "Mỗi đặc trưng mô hình cần đúng một câu hỏi."


@dataclass(frozen=True)
class Step:
    """Một nhóm câu hỏi liên quan trong biểu mẫu nhiều bước."""

    key: str
    title: str
    description: str
    icon: str
    cols: tuple[str, ...]


STEPS: tuple[Step, ...] = (
    Step(
        "personal",
        "Thông tin cá nhân",
        "Một vài thông tin nền. Dữ liệu khảo sát cho thấy các yếu tố này liên quan tới tỷ lệ mắc tiểu đường.",
        ":material/person:",
        ("Age", "Sex", "Education", "Income"),
    ),
    Step(
        "body",
        "Chỉ số cơ thể",
        "Nhập trực tiếp chỉ số BMI hoặc dùng công cụ tính nhanh bên cạnh.",
        ":material/straighten:",
        ("BMI",),
    ),
    Step(
        "medical",
        "Tiền sử y tế",
        "Các tình trạng bạn đã từng được bác sĩ hoặc nhân viên y tế thông báo.",
        ":material/medical_information:",
        ("HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack"),
    ),
    Step(
        "lifestyle",
        "Lối sống",
        "Những thói quen sinh hoạt thường ngày của bạn.",
        ":material/directions_walk:",
        ("Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump"),
    ),
    Step(
        "general",
        "Sức khỏe tổng quát",
        "Cảm nhận về thể chất và tinh thần của bạn trong 30 ngày gần nhất.",
        ":material/favorite:",
        ("GenHlth", "MentHlth", "PhysHlth", "DiffWalk"),
    ),
    Step(
        "access",
        "Tiếp cận y tế",
        "Khả năng chi trả và mức độ tiếp cận dịch vụ y tế khi cần.",
        ":material/local_hospital:",
        ("AnyHealthcare", "NoDocbcCost"),
    ),
)

REVIEW_STEP_INDEX = len(STEPS)
STEP_TITLES: tuple[str, ...] = (*(s.title for s in STEPS), "Xem lại & Gửi")
STEP_SHORT_TITLES: tuple[str, ...] = (
    "Cá nhân",
    "Chỉ số BMI",
    "Tiền sử",
    "Lối sống",
    "Tổng quát",
    "Y tế",
    "Xem lại",
)


@dataclass(frozen=True)
class ClassMeta:
    """Siêu dữ liệu hiển thị cho một trong ba nhóm kết quả của mô hình."""

    label: str
    tone: str  # success | warning | danger
    color: str
    soft: str
    icon: str
    summary: str
    meaning: str
    next_steps: tuple[str, ...]


CLASS_META: dict[int, ClassMeta] = {
    0: ClassMeta(
        "Không mắc tiểu đường",
        "success",
        "#16A34A",
        "#DCFCE7",
        ":material/check_circle:",
        "Câu trả lời của bạn tương đồng nhất với nhóm không báo cáo mắc tiểu đường trong khảo sát.",
        "Những người thuộc nhóm này không ghi nhận tiền tiểu đường hay tiểu đường tại thời điểm khảo sát.",
        (
            "Duy trì khám sức khỏe định kỳ; chỉ xét nghiệm máu mới cho biết chính xác mức đường huyết.",
            "Nếu gia đình có người mắc tiểu đường hoặc có yếu tố nguy cơ, hãy trao đổi với bác sĩ về lịch tầm soát phù hợp.",
            "Giữ thói quen vận động đều đặn và chế độ ăn cân bằng để bảo vệ sức khỏe chuyển hóa lâu dài.",
        ),
    ),
    1: ClassMeta(
        "Tiền tiểu đường",
        "warning",
        "#F59E0B",
        "#FEF3C7",
        ":material/error:",
        "Hồ sơ của bạn có nhiều điểm tương đồng với nhóm tiền tiểu đường trong khảo sát CDC.",
        "Tiền tiểu đường là giai đoạn đường huyết cao hơn bình thường nhưng chưa đạt ngưỡng chẩn đoán tiểu đường và thường có thể cải thiện.",
        (
            "Cân nhắc hỏi bác sĩ về việc thực hiện xét nghiệm đường huyết như HbA1c hoặc glucose máu lúc đói.",
            "Đây là nhóm khó phân tách nhất trên dữ liệu khảo sát tự khai; hãy xem kết quả như gợi ý trao đổi y khoa, không phải kết luận.",
            "Tăng cường vận động thể chất, ăn uống hợp lý và kiểm soát cân nặng thường hỗ trợ cải thiện tốt ở giai đoạn này.",
        ),
    ),
    2: ClassMeta(
        "Tiểu đường",
        "danger",
        "#DC2626",
        "#FEE2E2",
        ":material/warning:",
        "Hồ sơ của bạn chia sẻ nhiều đặc điểm với nhóm từng báo cáo mắc tiểu đường trong khảo sát.",
        "Tiểu đường là bệnh mạn tính ảnh hưởng đến cách cơ thể sử dụng đường huyết và chỉ được xác nhận bằng xét nghiệm y khoa.",
        (
            "Nên đặt lịch gặp bác sĩ hoặc cơ sở y tế để trao đổi về xét nghiệm tầm soát đường huyết chuyên sâu.",
            "Nếu bạn đã được chẩn đoán trước đó, hãy tiếp tục tuân thủ phác đồ theo dõi của bác sĩ điều trị.",
            "Kết quả này phản ánh độ giống với mẫu khảo sát, không phải chỉ số đường huyết thực tế của bạn.",
        ),
    ),
}

# Tên tiếng Việt dễ hiểu cho 26 đặc trưng mô hình (21 biến gốc + 5 biến kỹ thuật).
FEATURE_NAMES: dict[str, str] = {
    "BMI": "Chỉ số BMI",
    "MentHlth": "Số ngày tinh thần kém",
    "PhysHlth": "Số ngày thể chất kém",
    "GenHlth": "Sức khỏe tổng quát",
    "Age": "Nhóm tuổi",
    "Education": "Trình độ học vấn",
    "Income": "Thu nhập hộ gia đình",
    "BMI_Category": "Phân loại BMI",
    "Age_Group": "Giai đoạn tuổi",
    "CardioRiskScore": "Điểm nguy cơ tim mạch",
    "LifestyleScore": "Điểm lối sống lành mạnh",
    "TotalUnhealthyDays": "Tổng số ngày sức khỏe kém",
    "HighBP": "Tăng huyết áp",
    "HighChol": "Cholesterol cao",
    "CholCheck": "Kiểm tra cholesterol (5 năm)",
    "Smoker": "Tiền sử hút thuốc",
    "Stroke": "Tiền sử đột quỵ",
    "HeartDiseaseorAttack": "Bệnh tim / nhồi máu cơ tim",
    "PhysActivity": "Vận động thể chất",
    "Fruits": "Ăn trái cây hằng ngày",
    "Veggies": "Ăn rau hằng ngày",
    "HvyAlcoholConsump": "Uống rượu bia mức nặng",
    "AnyHealthcare": "Bảo hiểm y tế",
    "NoDocbcCost": "Bỏ khám vì chi phí",
    "DiffWalk": "Khó khăn khi đi lại",
    "Sex": "Giới tính",
}

FEATURE_HELP: dict[str, str] = {
    "CardioRiskScore": "Tổng số yếu tố: tăng huyết áp, cholesterol cao, bệnh tim và đột quỵ.",
    "LifestyleScore": "Tổng số thói quen tốt: vận động, ăn trái cây, ăn rau, không hút thuốc, không uống rượu nặng.",
    "TotalUnhealthyDays": "Tổng số ngày sức khỏe thể chất và tinh thần kém trong 30 ngày qua.",
    "BMI_Category": "Phân loại chỉ số BMI theo ngưỡng của Tổ chức Y tế Thế giới (WHO).",
    "Age_Group": "Độ tuổi được gộp thành ba giai đoạn.",
}


def format_feature_value(col: str, value: float | None) -> str:
    """Hiển thị giá trị một đặc trưng bằng tiếng Việt dễ đọc."""
    if value is None:
        return "Chưa trả lời"
    v = float(value)
    iv = round(v)
    if col in QUESTIONS and QUESTIONS[col].kind == "yesno":
        return YES_NO.get(iv, str(iv))
    if col == "Sex":
        return SEX_LABELS.get(iv, str(iv))
    if col == "Age":
        return AGE_PLAIN.get(iv, str(iv))
    if col == "GenHlth":
        return GENHLTH_PLAIN.get(iv, str(iv))
    if col == "Education":
        return EDUCATION_PLAIN.get(iv, str(iv))
    if col == "Income":
        return INCOME_PLAIN.get(iv, str(iv))
    if col == "BMI":
        return f"{v:.1f}"
    if col in ("MentHlth", "PhysHlth", "TotalUnhealthyDays"):
        return f"{iv} ngày"
    if col == "BMI_Category":
        return BMI_CATEGORY_PLAIN.get(iv, str(iv))
    if col == "Age_Group":
        return AGE_GROUP_PLAIN.get(iv, str(iv))
    if col == "CardioRiskScore":
        return f"{iv} / 4"
    if col == "LifestyleScore":
        return f"{iv} / 5"
    return f"{v:g}"


def bmi_category(bmi: float) -> str:
    """Phân loại BMI người trưởng thành theo WHO (khớp ngưỡng trong pipeline mô hình)."""
    if bmi < 18.5:
        return "Thiếu cân"
    if bmi < 25:
        return "Bình thường"
    if bmi < 30:
        return "Thừa cân"
    if bmi < 35:
        return "Béo phì độ I"
    if bmi < 40:
        return "Béo phì độ II"
    return "Béo phì độ III"


# Bản dịch tiếng Việt cho 6 cụm sức khỏe K-Means đã đóng băng (không sửa artifact gốc).
CLUSTER_NAMES_VI: dict[int, str] = {
    0: "Trung niên: BMI cao / Béo phì và gánh nặng tim mạch chuyển hóa",
    1: "Trung niên – cao tuổi: Thể chất kém, khó đi lại và bệnh tim cao",
    2: "Người trẻ: Năng động, ít yếu tố tim mạch và thu nhập cao",
    3: "Người lớn tuổi: Thu nhập khá và sức khỏe nền tốt",
    4: "Trung niên: Căng thẳng tinh thần cao, thể chất yếu và hạn chế đi lại",
    5: "Người lớn tuổi: Điều kiện kinh tế thấp hơn và nhiều yếu tố tim mạch",
}

RISK_TIER_VI: dict[str, str] = {
    "Low Risk": "Mức nền thấp",
    "Moderate Risk": "Mức nền trung bình",
    "Elevated Risk": "Mức nền tăng cao",
    "Very High Risk": "Mức nền rất cao",
}


def localize_cluster_profile(cluster_profile: dict[str, Any]) -> dict[str, Any]:
    """Trả về tên cụm, mức nền và đoạn mô tả tiếng Việt từ kết quả cluster_model."""
    cid = int(cluster_profile.get("cluster_id", 0))
    raw_tier = str(cluster_profile.get("risk_tier", ""))
    tier_vi = RISK_TIER_VI.get(raw_tier, raw_tier or "Chưa phân loại")
    name_vi = CLUSTER_NAMES_VI.get(
        cid, str(cluster_profile.get("cluster_name", f"Nhóm sức khỏe {cid}"))
    )
    summary = cluster_profile.get("profile_summary") or {}
    rates = cluster_profile.get("diabetes_rates") or {}

    if summary:
        size = int(summary.get("size", 0))
        pct_total = float(summary.get("pct_total", 0.0))
        mean_bmi = float(summary.get("mean_BMI", 0.0))
        mean_gen = float(summary.get("mean_GenHlth", 0.0))
        mean_phys = float(summary.get("mean_PhysHlth", 0.0))
        mean_ment = float(summary.get("mean_MentHlth", 0.0))
        pct_bp = float(summary.get("pct_HighBP", 0.0))
        pct_chol = float(summary.get("pct_HighChol", 0.0))
        pct_act = float(summary.get("pct_PhysActivity", 0.0))
        pct_walk = float(summary.get("pct_DiffWalk", 0.0))
        pct_diab = float(rates.get("diabetes_pct", 0.0))
        pct_pre = float(rates.get("prediabetes_pct", 0.0))
        pct_at_risk = float(rates.get("at_risk_pct", 0.0))
        desc_vi = (
            f"Chiếm {pct_total:.1f}% tập khảo sát huấn luyện (n = {size:,}). "
            f"Đặc trưng trung bình: BMI {mean_bmi:.1f}, sức khỏe chung {mean_gen:.2f}/5, "
            f"{mean_phys:.1f} ngày thể chất kém và {mean_ment:.1f} ngày tinh thần kém mỗi tháng. "
            f"Tỷ lệ trong nhóm: tăng huyết áp {pct_bp:.1f}%, cholesterol cao {pct_chol:.1f}%, "
            f"vận động {pct_act:.1f}%, khó đi lại {pct_walk:.1f}%. "
            f"Tỷ lệ ghi nhận sau phân cụm: {pct_diab:.2f}% tiểu đường, {pct_pre:.2f}% tiền tiểu đường "
            f"(tổng {pct_at_risk:.2f}%)."
        )
    else:
        desc_vi = str(cluster_profile.get("description", ""))

    return {
        "cluster_id": cid,
        "cluster_name": name_vi,
        "risk_tier": tier_vi,
        "raw_risk_tier": raw_tier,
        "description": desc_vi,
        "diabetes_rates": rates,
    }


# 3 hồ sơ mẫu hư cấu giúp người dùng trải nghiệm nhanh kết quả chỉ với 1 chạm.
EXAMPLE_PROFILES: dict[str, dict[str, int | float]] = {
    "Người trẻ năng động": {
        "HighBP": 0,
        "HighChol": 0,
        "CholCheck": 1,
        "BMI": 23.0,
        "Smoker": 0,
        "Stroke": 0,
        "HeartDiseaseorAttack": 0,
        "PhysActivity": 1,
        "Fruits": 1,
        "Veggies": 1,
        "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1,
        "NoDocbcCost": 0,
        "GenHlth": 2,
        "MentHlth": 1,
        "PhysHlth": 0,
        "DiffWalk": 0,
        "Sex": 0,
        "Age": 4,
        "Education": 6,
        "Income": 8,
    },
    "Trung niên, có vài yếu tố nguy cơ": {
        "HighBP": 0,
        "HighChol": 1,
        "CholCheck": 1,
        "BMI": 33.0,
        "Smoker": 0,
        "Stroke": 0,
        "HeartDiseaseorAttack": 0,
        "PhysActivity": 1,
        "Fruits": 1,
        "Veggies": 1,
        "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1,
        "NoDocbcCost": 1,
        "GenHlth": 4,
        "MentHlth": 12,
        "PhysHlth": 10,
        "DiffWalk": 1,
        "Sex": 0,
        "Age": 8,
        "Education": 4,
        "Income": 4,
    },
    "Người lớn tuổi, nhiều bệnh nền": {
        "HighBP": 1,
        "HighChol": 1,
        "CholCheck": 1,
        "BMI": 36.0,
        "Smoker": 1,
        "Stroke": 0,
        "HeartDiseaseorAttack": 1,
        "PhysActivity": 0,
        "Fruits": 0,
        "Veggies": 1,
        "HvyAlcoholConsump": 0,
        "AnyHealthcare": 1,
        "NoDocbcCost": 0,
        "GenHlth": 4,
        "MentHlth": 5,
        "PhysHlth": 15,
        "DiffWalk": 1,
        "Sex": 1,
        "Age": 10,
        "Education": 4,
        "Income": 4,
    },
}

EXAMPLE_PROFILE_DESCRIPTIONS: dict[str, str] = {
    "Người trẻ năng động": "BMI bình thường, vận động đều, không tăng huyết áp hay cholesterol cao.",
    "Trung niên, có vài yếu tố nguy cơ": "BMI cao, cholesterol cao và có nhiều ngày sức khỏe kém gần đây.",
    "Người lớn tuổi, nhiều bệnh nền": "Tăng huyết áp, cholesterol cao, hạn chế vận động và tiền sử tim mạch.",
}

for _name, _profile in EXAMPLE_PROFILES.items():
    assert set(_profile) == set(RAW_FEATURE_COLS), f"Hồ sơ mẫu '{_name}' chưa đủ 21 biến."
