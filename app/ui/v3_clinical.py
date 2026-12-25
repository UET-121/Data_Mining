"""Mô-đun lâm sàng NHANES cho Model V3-C (48 bộ tăng cường GBDT, 64 đặc trưng).

Tích hợp bundle tự chứa ``models/v3/v3_c_bundle/`` (schema 3.0.0, thuần CPU) ở chế độ
nghiên cứu không dùng surrogate:
- Chuyển đổi hai chiều giữa ``mg/dL`` (chuẩn NHANES / Mỹ) và ``mmol/L`` / ``µmol/L`` (phổ biến tại VN).
- Tính chính xác toàn bộ chỉ số sinh hóa phái sinh qua ``compute_clinical_derived_features``.
- Suy luận ``predict_with_triage`` (~10 ms) kèm phân luồng biên S2 (``simplex_margin`` vs ``tau_ref``).
- Tính giải thích SHAP chính xác theo yêu cầu (on-demand, ``additivity_error < 1e-4``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
import streamlit as st

from data_mining.bundle_v3 import (
    V3_BUNDLE_DIR,
    ensure_v3_bundle_local,
    explain_v3_end_to_end,
    get_v3_hf_repo_id,
    is_v3_auto_download_enabled,
    is_v3_bundle_complete,
    load_v3_bundle_checked,
)
from data_mining.config import CLASS_IDS, REPORTS_DIR
from data_mining.nhanes_clinical_v3 import (
    ALLOWED_FEATURES_V3_C,
    compute_clinical_derived_features,
)
from data_mining.paths import join_relative_posix

V3_UNIT_MGDL = "mg/dL (chuẩn NHANES / Mỹ)"
V3_UNIT_MMOLL = "mmol/L (phổ biến tại Việt Nam)"

# Hệ số quy đổi chính xác sang đơn vị gốc NHANES (mg/dL cho glucose/lipid/creatinine).
_MMOL_TO_MGDL: dict[str, float] = {
    "FPG_bridged": 18.0182,
    "TG_bridged": 88.57,
    "LBXTC": 38.67,
    "LBDHDD": 38.67,
}
_UMOL_TO_MGDL_CREAT = 88.4

V3_REQUIRED_FIELDS: tuple[str, ...] = (
    "RIDAGEYR",
    "RIAGENDR",
    "BMXHT",
    "BMXWT",
    "FPG_bridged",
)

V3_SEX_LABELS: dict[int, str] = {1: "Nam", 2: "Nữ"}
V3_YES_NO: dict[int, str] = {1: "Có", 0: "Không"}
V3_EDUCATION_LABELS: dict[int, str] = {
    1: "Dưới lớp 9",
    2: "Lớp 9 – 11",
    3: "Tốt nghiệp THPT / tương đương",
    4: "Cao đẳng / đang học Đại học",
    5: "Tốt nghiệp Đại học trở lên",
}
V3_ETHNICITY_LABELS: dict[int, str] = {
    1: "Gốc Mexico (khảo sát Hoa Kỳ)",
    2: "Gốc Tây Ban Nha khác",
    3: "Da trắng không gốc Tây Ban Nha",
    4: "Da đen không gốc Tây Ban Nha",
    5: "Chủng tộc khác / đa chủng tộc (gồm gốc Á)",
}
V3_SMOKE_FREQ_LABELS: dict[int, str] = {
    1: "Hút hằng ngày",
    2: "Hút thỉnh thoảng",
    3: "Hiện không hút",
}

V3_FEATURE_NAMES: dict[str, str] = {
    "RIDAGEYR": "Tuổi",
    "RIAGENDR": "Giới tính sinh học",
    "RIDRETH1": "Nhóm chủng tộc (NHANES)",
    "DMDEDUC2": "Trình độ học vấn",
    "INDFMPIR": "Chỉ số thu nhập / nghèo đói (PIR)",
    "BMXBMI": "Chỉ số BMI",
    "BMXWAIST": "Vòng eo",
    "BMXHT": "Chiều cao",
    "BMXWT": "Cân nặng",
    "WHtR": "Tỷ số vòng eo / chiều cao (WHtR)",
    "SBP_mean": "Huyết áp tâm thu",
    "DBP_mean": "Huyết áp tâm trương",
    "Pulse_Pressure": "Hiệu áp (Pulse Pressure)",
    "MAP": "Huyết áp trung bình (MAP)",
    "BPQ020": "Tiền sử tăng huyết áp",
    "BPQ080": "Tiền sử cholesterol cao",
    "SMQ020": "Đã hút ≥ 100 điếu thuốc",
    "SMQ040": "Tần suất hút thuốc hiện tại",
    "SLQ_sleep_hrs": "Số giờ ngủ mỗi đêm",
    "LBXSCR": "Creatinine huyết thanh",
    "eGFR_CKD_EPI_2021": "Độ lọc cầu thận eGFR (CKD-EPI 2021)",
    "LBXSATSI": "Men gan ALT",
    "LBXSASSI": "Men gan AST",
    "AST_ALT_ratio": "Tỷ số AST / ALT",
    "LBXSGB": "Globulin huyết thanh",
    "LBXSGTSI": "Men gan GGT",
    "LBXSUA": "Axit uric máu",
    "LBXSTB": "Bilirubin toàn phần",
    "LBXSAL": "Albumin huyết thanh",
    "LBXSBU": "Urê máu (BUN)",
    "LBXSTP": "Protein toàn phần",
    "LBXSC3SI": "Bicarbonate (HCO₃⁻)",
    "LBXSKSI": "Kali máu (K⁺)",
    "LBXSNASI": "Natri máu (Na⁺)",
    "LBXSCLSI": "Clo máu (Cl⁻)",
    "LBXSPH": "Phốt pho máu",
    "LBXSCA": "Canxi toàn phần",
    "LBXTC": "Cholesterol toàn phần",
    "LBDHDD": "HDL-Cholesterol (mỡ tốt)",
    "Non_HDL": "Non-HDL Cholesterol",
    "LBXWBCSI": "Bạch cầu (WBC)",
    "LBXRBCSI": "Hồng cầu (RBC)",
    "LBXHGB": "Hemoglobin (HGB)",
    "LBXHCT": "Hematocrit (HCT)",
    "LBXMCVSI": "Thể tích hồng cầu trung bình (MCV)",
    "LBXMCHSI": "Lượng HGB TB hồng cầu (MCH)",
    "LBXMC": "Nồng độ HGB TB hồng cầu (MCHC)",
    "LBXRDW": "Độ phân bố kích thước hồng cầu (RDW)",
    "LBXPLTSI": "Tiểu cầu (PLT)",
    "NLR": "Tỷ số bạch cầu trung tính / lympho (NLR)",
    "RDW_HGB_ratio": "Tỷ số RDW / HGB",
    "TG_bridged": "Triglyceride lúc đói",
    "LBDTRSI": "Triglyceride (mmol/L)",
    "TG_HDL_ratio": "Tỷ số TG / HDL",
    "AIP": "Chỉ số xơ vữa huyết tương (AIP)",
    "INS_bridged": "Insulin lúc đói",
    "FPG_bridged": "Đường huyết đói (FPG)",
    "TyG": "Chỉ số TyG",
    "TyG_BMI": "Chỉ số TyG × BMI",
    "TyG_WHtR": "Chỉ số TyG × WHtR",
    "HOMA_IR": "Chỉ số kháng insulin (HOMA-IR)",
    "HOMA_B": "Chức năng tế bào beta (HOMA-B)",
    "homa_b_invalid_fpg_le63": "Cờ HOMA-B không xác định (FPG ≤ 63)",
    "QUICKI": "Chỉ số nhạy insulin (QUICKI)",
}

assert set(V3_FEATURE_NAMES) == set(ALLOWED_FEATURES_V3_C), (
    "V3_FEATURE_NAMES phải khớp chính xác 64 đặc trưng của ALLOWED_FEATURES_V3_C."
)

V3_FEATURE_UNITS: dict[str, str] = {
    "RIDAGEYR": "tuổi",
    "BMXBMI": "kg/m²",
    "BMXWAIST": "cm",
    "BMXHT": "cm",
    "BMXWT": "kg",
    "SBP_mean": "mmHg",
    "DBP_mean": "mmHg",
    "Pulse_Pressure": "mmHg",
    "MAP": "mmHg",
    "SLQ_sleep_hrs": "giờ",
    "LBXSCR": "mg/dL",
    "eGFR_CKD_EPI_2021": "mL/min/1.73m²",
    "LBXSATSI": "U/L",
    "LBXSASSI": "U/L",
    "LBXSGB": "g/dL",
    "LBXSGTSI": "U/L",
    "LBXSUA": "mg/dL",
    "LBXSTB": "mg/dL",
    "LBXSAL": "g/dL",
    "LBXSBU": "mg/dL",
    "LBXSTP": "g/dL",
    "LBXSC3SI": "mmol/L",
    "LBXSKSI": "mmol/L",
    "LBXSNASI": "mmol/L",
    "LBXSCLSI": "mmol/L",
    "LBXSPH": "mg/dL",
    "LBXSCA": "mg/dL",
    "LBXTC": "mg/dL",
    "LBDHDD": "mg/dL",
    "Non_HDL": "mg/dL",
    "LBXWBCSI": "10³/µL",
    "LBXRBCSI": "10⁶/µL",
    "LBXHGB": "g/dL",
    "LBXHCT": "%",
    "LBXMCVSI": "fL",
    "LBXMCHSI": "pg",
    "LBXMC": "g/dL",
    "LBXRDW": "%",
    "LBXPLTSI": "10³/µL",
    "TG_bridged": "mg/dL",
    "LBDTRSI": "mmol/L",
    "INS_bridged": "µU/mL",
    "FPG_bridged": "mg/dL",
}

V3_DERIVED_COLS: tuple[str, ...] = (
    "BMXBMI",
    "WHtR",
    "Pulse_Pressure",
    "MAP",
    "Non_HDL",
    "eGFR_CKD_EPI_2021",
    "AST_ALT_ratio",
    "RDW_HGB_ratio",
    "LBDTRSI",
    "TG_HDL_ratio",
    "AIP",
    "TyG",
    "TyG_BMI",
    "TyG_WHtR",
    "HOMA_IR",
    "HOMA_B",
    "homa_b_invalid_fpg_le63",
    "QUICKI",
)

# Khoảng hợp lý kiểm tra đầu vào cho các biến lâm sàng chính (theo đơn vị NHANES chuẩn).
V3_NUMERIC_BOUNDS: dict[str, tuple[float, float, str]] = {
    "RIDAGEYR": (18.0, 85.0, "Tuổi phải từ 18 đến 85."),
    "BMXHT": (120.0, 230.0, "Chiều cao phải từ 120 đến 230 cm."),
    "BMXWT": (30.0, 250.0, "Cân nặng phải từ 30 đến 250 kg."),
    "BMXWAIST": (45.0, 200.0, "Vòng eo phải từ 45 đến 200 cm."),
    "FPG_bridged": (40.0, 500.0, "Đường huyết đói (FPG) phải trong khoảng 40–500 mg/dL."),
    "TG_bridged": (15.0, 2000.0, "Triglyceride phải trong khoảng 15–2000 mg/dL."),
    "LBDHDD": (10.0, 200.0, "HDL-Cholesterol phải trong khoảng 10–200 mg/dL."),
    "LBXTC": (60.0, 600.0, "Cholesterol toàn phần phải trong khoảng 60–600 mg/dL."),
    "INS_bridged": (0.5, 400.0, "Insulin lúc đói phải trong khoảng 0.5–400 µU/mL."),
    "SBP_mean": (60.0, 260.0, "Huyết áp tâm thu phải trong khoảng 60–260 mmHg."),
    "DBP_mean": (30.0, 160.0, "Huyết áp tâm trương phải trong khoảng 30–160 mmHg."),
    "SLQ_sleep_hrs": (2.0, 14.0, "Số giờ ngủ phải trong khoảng 2–14 giờ."),
    "LBXSCR": (0.2, 15.0, "Creatinine phải trong khoảng 0.2–15 mg/dL."),
    "INDFMPIR": (0.0, 5.0, "Chỉ số PIR phải trong khoảng 0.0–5.0."),
    "LBXSATSI": (1.0, 1000.0, "ALT phải trong khoảng 1–1000 U/L."),
    "LBXSASSI": (1.0, 1000.0, "AST phải trong khoảng 1–1000 U/L."),
    "LBXSGTSI": (1.0, 1500.0, "GGT phải trong khoảng 1–1500 U/L."),
    "LBXSUA": (0.5, 20.0, "Axit uric phải trong khoảng 0.5–20 mg/dL."),
    "LBXSAL": (1.0, 7.0, "Albumin phải trong khoảng 1–7 g/dL."),
    "LBXSTB": (0.0, 30.0, "Bilirubin phải trong khoảng 0–30 mg/dL."),
    "LBXSBU": (1.0, 150.0, "BUN phải trong khoảng 1–150 mg/dL."),
    "LBXSGB": (0.5, 10.0, "Globulin phải trong khoảng 0.5–10 g/dL."),
    "LBXSTP": (2.0, 14.0, "Protein toàn phần phải trong khoảng 2–14 g/dL."),
    "LBXSC3SI": (5.0, 50.0, "Bicarbonate phải trong khoảng 5–50 mmol/L."),
    "LBXSKSI": (1.5, 9.0, "Kali máu phải trong khoảng 1.5–9 mmol/L."),
    "LBXSNASI": (100.0, 170.0, "Natri máu phải trong khoảng 100–170 mmol/L."),
    "LBXSCLSI": (70.0, 130.0, "Clo máu phải trong khoảng 70–130 mmol/L."),
    "LBXSPH": (0.5, 12.0, "Phốt pho phải trong khoảng 0.5–12 mg/dL."),
    "LBXSCA": (4.0, 16.0, "Canxi phải trong khoảng 4–16 mg/dL."),
    "LBXWBCSI": (0.5, 100.0, "WBC phải trong khoảng 0.5–100 (10³/µL)."),
    "LBXRBCSI": (1.0, 10.0, "RBC phải trong khoảng 1–10 (10⁶/µL)."),
    "LBXHGB": (4.0, 24.0, "HGB phải trong khoảng 4–24 g/dL."),
    "LBXHCT": (15.0, 70.0, "HCT phải trong khoảng 15–70%."),
    "LBXMCVSI": (45.0, 135.0, "MCV phải trong khoảng 45–135 fL."),
    "LBXMCHSI": (12.0, 50.0, "MCH phải trong khoảng 12–50 pg."),
    "LBXMC": (20.0, 42.0, "MCHC phải trong khoảng 20–42 g/dL."),
    "LBXRDW": (8.0, 35.0, "RDW phải trong khoảng 8–35%."),
    "LBXPLTSI": (10.0, 1200.0, "PLT phải trong khoảng 10–1200 (10³/µL)."),
    "NLR": (0.05, 50.0, "NLR phải trong khoảng 0.05–50."),
}

# 3 hồ sơ lâm sàng mẫu đã kiểm chứng thực tế trên Model V3-C (khớp lớp 0 / 1 / 2).
V3_EXAMPLE_PROFILES: dict[str, dict[str, float]] = {
    "Lâm sàng: Đường huyết bình thường": {
        "RIDAGEYR": 30.0,
        "RIAGENDR": 2.0,
        "RIDRETH1": 3.0,
        "DMDEDUC2": 5.0,
        "INDFMPIR": 3.5,
        "BMXHT": 162.0,
        "BMXWT": 56.0,
        "BMXWAIST": 74.0,
        "SBP_mean": 112.0,
        "DBP_mean": 70.0,
        "BPQ020": 0.0,
        "BPQ080": 0.0,
        "SMQ020": 0.0,
        "SLQ_sleep_hrs": 7.5,
        "FPG_bridged": 88.0,
        "TG_bridged": 78.0,
        "LBDHDD": 64.0,
        "LBXTC": 172.0,
        "INS_bridged": 5.5,
        "LBXSCR": 0.72,
        "LBXSATSI": 16.0,
        "LBXSASSI": 18.0,
        "LBXHGB": 13.4,
        "LBXRDW": 12.6,
    },
    "Lâm sàng: Nguy cơ tiền tiểu đường": {
        "RIDAGEYR": 52.0,
        "RIAGENDR": 1.0,
        "RIDRETH1": 3.0,
        "DMDEDUC2": 4.0,
        "INDFMPIR": 2.4,
        "BMXHT": 170.0,
        "BMXWT": 86.0,
        "BMXWAIST": 102.0,
        "SBP_mean": 136.0,
        "DBP_mean": 84.0,
        "BPQ020": 1.0,
        "BPQ080": 1.0,
        "SMQ020": 1.0,
        "SLQ_sleep_hrs": 6.0,
        "FPG_bridged": 112.0,
        "TG_bridged": 175.0,
        "LBDHDD": 42.0,
        "LBXTC": 218.0,
        "INS_bridged": 15.0,
        "LBXSCR": 0.96,
        "LBXSATSI": 34.0,
        "LBXSASSI": 28.0,
        "LBXHGB": 15.1,
        "LBXRDW": 13.4,
    },
    "Lâm sàng: Nguy cơ tiểu đường ẩn": {
        "RIDAGEYR": 63.0,
        "RIAGENDR": 1.0,
        "RIDRETH1": 4.0,
        "DMDEDUC2": 3.0,
        "INDFMPIR": 1.6,
        "BMXHT": 171.0,
        "BMXWT": 102.0,
        "BMXWAIST": 116.0,
        "SBP_mean": 152.0,
        "DBP_mean": 90.0,
        "BPQ020": 1.0,
        "BPQ080": 1.0,
        "SMQ020": 1.0,
        "SLQ_sleep_hrs": 5.5,
        "FPG_bridged": 152.0,
        "TG_bridged": 265.0,
        "LBDHDD": 35.0,
        "LBXTC": 238.0,
        "INS_bridged": 24.0,
        "LBXSCR": 1.12,
        "LBXSATSI": 48.0,
        "LBXSASSI": 38.0,
        "LBXHGB": 14.8,
        "LBXRDW": 14.2,
    },
}

V3_EXAMPLE_DESCRIPTIONS: dict[str, str] = {
    "Lâm sàng: Đường huyết bình thường": "FPG 88 mg/dL, TG 78, HDL 64, BMI 21.3, huyết áp 112/70.",
    "Lâm sàng: Nguy cơ tiền tiểu đường": "FPG 112 mg/dL, TG 175, HDL 42, BMI 29.8, eo 102 cm.",
    "Lâm sàng: Nguy cơ tiểu đường ẩn": "FPG 152 mg/dL, TG 265, HDL 35, BMI 34.9, eo 116 cm.",
}


def get_display_unit(col: str, unit_mode: str) -> str:
    """Trả về nhãn đơn vị hiển thị tương ứng chế độ mg/dL hay mmol/L."""
    if unit_mode == V3_UNIT_MMOLL:
        if col in _MMOL_TO_MGDL:
            return "mmol/L"
        if col == "LBXSCR":
            return "µmol/L"
    return V3_FEATURE_UNITS.get(col, "")


def convert_display_to_nhanes(col: str, val: float | None, unit_mode: str) -> float | None:
    """Chuyển giá trị từ đơn vị hiển thị về đơn vị gốc NHANES (mg/dL)."""
    if val is None or not np.isfinite(float(val)):
        return None
    f = float(val)
    if unit_mode == V3_UNIT_MMOLL:
        if col in _MMOL_TO_MGDL:
            return f * _MMOL_TO_MGDL[col]
        if col == "LBXSCR":
            return f / _UMOL_TO_MGDL_CREAT
    return f


def convert_nhanes_to_display(col: str, val: float | None, unit_mode: str) -> float | None:
    """Chuyển giá trị từ đơn vị gốc NHANES sang đơn vị hiển thị."""
    if val is None or not np.isfinite(float(val)):
        return None
    f = float(val)
    if unit_mode == V3_UNIT_MMOLL:
        if col in _MMOL_TO_MGDL:
            return round(f / _MMOL_TO_MGDL[col], 2)
        if col == "LBXSCR":
            return round(f * _UMOL_TO_MGDL_CREAT, 1)
    return round(f, 2)


def build_v3_feature_dataframe(raw_nhanes_answers: dict[str, Any]) -> pd.DataFrame:
    """Xây dựng DataFrame 1 dòng gồm đủ 64 đặc trưng V3-C khớp thứ tự chuẩn."""
    row: dict[str, float] = dict.fromkeys(ALLOWED_FEATURES_V3_C, np.nan)
    for col in ALLOWED_FEATURES_V3_C:
        val = raw_nhanes_answers.get(col)
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fval):
            row[col] = fval

    # Tự tính BMI khi người dùng nhập chiều cao (cm) & cân nặng (kg)
    ht = row["BMXHT"]
    wt = row["BMXWT"]
    if np.isnan(row["BMXBMI"]) and np.isfinite(ht) and np.isfinite(wt) and ht > 0:
        row["BMXBMI"] = wt / ((ht / 100.0) ** 2)

    # Tự tính hiệu áp & huyết áp trung bình MAP
    sbp = row["SBP_mean"]
    dbp = row["DBP_mean"]
    if np.isfinite(sbp) and np.isfinite(dbp):
        row["Pulse_Pressure"] = sbp - dbp
        row["MAP"] = dbp + row["Pulse_Pressure"] / 3.0

    # Lưu tạm NLR nhập trực tiếp (do compute_clinical_derived_features tính từ LBDNENO/LBDLYMNO).
    user_nlr = row["NLR"]
    df = pd.DataFrame([row], dtype=np.float64)
    df = compute_clinical_derived_features(df)
    if np.isfinite(user_nlr) and (
        "NLR" not in df.columns or not np.isfinite(float(df["NLR"].iloc[0]))
    ):
        df["NLR"] = float(user_nlr)

    return df[list(ALLOWED_FEATURES_V3_C)]


def validate_v3_inputs(
    raw_nhanes_answers: dict[str, Any],
) -> tuple[bool, dict[str, str], pd.DataFrame | None]:
    """Kiểm tra 5 trường bắt buộc và miền giá trị hợp lý cho các chỉ số xét nghiệm tùy chọn."""
    errors: dict[str, str] = {}

    for req in V3_REQUIRED_FIELDS:
        val = raw_nhanes_answers.get(req)
        if val is None or (isinstance(val, float) and not np.isfinite(val)):
            errors[req] = f"Vui lòng nhập {V3_FEATURE_NAMES[req]}."

    sex_val = raw_nhanes_answers.get("RIAGENDR")
    if "RIAGENDR" not in errors and sex_val is not None and float(sex_val) not in (1.0, 2.0):
        errors["RIAGENDR"] = "Vui lòng chọn Nam hoặc Nữ."

    for col, (lo, hi, msg) in V3_NUMERIC_BOUNDS.items():
        if col in errors:
            continue
        val = raw_nhanes_answers.get(col)
        if val is None:
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            errors[col] = f"Giá trị không hợp lệ cho {V3_FEATURE_NAMES[col]}."
            continue
        if not np.isfinite(fval) or not (lo <= fval <= hi):
            errors[col] = msg

    sbp = raw_nhanes_answers.get("SBP_mean")
    dbp = raw_nhanes_answers.get("DBP_mean")
    if (
        sbp is not None
        and dbp is not None
        and "SBP_mean" not in errors
        and "DBP_mean" not in errors
        and float(sbp) <= float(dbp)
    ):
        errors["SBP_mean"] = "Huyết áp tâm thu phải lớn hơn huyết áp tâm trương."

    if errors:
        return False, errors, None

    return True, {}, build_v3_feature_dataframe(raw_nhanes_answers)


def format_v3_feature_value(col: str, value: float | None) -> str:
    """Định dạng giá trị đặc trưng V3-C sang chuỗi tiếng Việt có đơn vị."""
    if value is None:
        return "Chưa nhập"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "Chưa nhập"
    if not np.isfinite(v):
        return "Chưa nhập"
    iv = round(v)
    if col == "RIAGENDR":
        return V3_SEX_LABELS.get(iv, str(iv))
    if col in ("BPQ020", "BPQ080", "SMQ020", "homa_b_invalid_fpg_le63"):
        return V3_YES_NO.get(iv, str(iv))
    if col == "DMDEDUC2":
        return V3_EDUCATION_LABELS.get(iv, str(iv))
    if col == "RIDRETH1":
        return V3_ETHNICITY_LABELS.get(iv, str(iv))
    if col == "SMQ040":
        return V3_SMOKE_FREQ_LABELS.get(iv, str(iv))
    if col == "RIDAGEYR":
        return f"{iv} tuổi"
    unit = V3_FEATURE_UNITS.get(col, "")
    formatted = f"{v:.2f}" if abs(v) < 10 else f"{v:.1f}"
    return f"{formatted} {unit}".strip()


def is_v3_bundle_local() -> bool:
    """Kiểm tra toàn bộ tệp trong manifest của bundle V3-C đã có sẵn trên đĩa."""
    return is_v3_bundle_complete(V3_BUNDLE_DIR)


def is_v3_bundle_available() -> bool:
    """Kiểm tra manifest và toàn bộ tệp trọng số/nền của bundle V3-C có sẵn trên đĩa."""
    manifest_path = V3_BUNDLE_DIR / V3_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return False
    if not (V3_BUNDLE_DIR / "shap_background.parquet").is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    files = manifest.get("files", {})
    if not isinstance(files, dict) or not files:
        return False
    return all(join_relative_posix(V3_BUNDLE_DIR, rel_path).is_file() for rel_path in files)

def get_v3_bundle_repo_id() -> str:
    """Trả về repo ID Hugging Face dùng để tự động tải bundle V3-C."""
    return get_v3_hf_repo_id()


@st.cache_resource(
    show_spinner=(
        "Đang tải Model V3-C (48 mô hình GBDT chuẩn NHANES; "
        "tự động tải từ Hugging Face nếu chưa có trên máy)..."
    )
)
def load_v3_bundle() -> dict[str, Any]:
    """Nạp lười (lazy-load) bundle V3-C thuần CPU; tự động tải từ Hugging Face nếu thiếu."""
    ensure_v3_bundle_local(V3_BUNDLE_DIR)
    return load_v3_bundle_checked(V3_BUNDLE_DIR, verify_checksums=True)


def _v3_cache_key(v3_df: pd.DataFrame) -> tuple[tuple[str, float | None], ...]:
    row = v3_df.iloc[0]
    items: list[tuple[str, float | None]] = []
    for col in ALLOWED_FEATURES_V3_C:
        val = float(row[col])
        items.append((col, None if not np.isfinite(val) else round(val, 4)))
    return tuple(items)


def run_v3_prediction(v3_df: pd.DataFrame) -> dict[str, Any]:
    """Chạy suy luận V3-C (~10 ms) kèm phân luồng biên S2 và lưu cache theo dòng."""
    key = _v3_cache_key(v3_df)
    if (
        st.session_state.get("v3_cached_pred_key") == key
        and st.session_state.get("v3_cached_pred") is not None
    ):
        return st.session_state["v3_cached_pred"]

    bundle = load_v3_bundle()
    res = bundle["pipeline"].predict_with_triage(v3_df)
    n_entered = int(np.sum(np.isfinite(v3_df.iloc[0].to_numpy(dtype=np.float64))))
    payload: dict[str, Any] = {
        "probabilities": [float(p) for p in res["probabilities"][0]],
        "predicted_class": int(res["predicted_class"][0]),
        "simplex_margin": float(res["simplex_margin"][0]),
        "refer_flag": bool(res["refer_flag"][0]),
        "tau_ref": float(res["tau_ref"]),
        "multipliers": [float(m) for m in bundle["pipeline"].multipliers],
        "decision_rule": bundle["decision_rule"],
        "safety_contract": bundle["safety_contract"],
        "n_active_boosters": int(bundle["pipeline"].n_active_boosters),
        "n_entered_features": n_entered,
        "v3_df": v3_df,
    }
    st.session_state["v3_cached_pred_key"] = key
    st.session_state["v3_cached_pred"] = payload
    return payload


def run_v3_shap_explanation(v3_df: pd.DataFrame) -> dict[str, Any]:
    """Tính giải thích SHAP chính xác trên toàn bộ 48 boosters khi người dùng nhấn yêu cầu."""
    key = _v3_cache_key(v3_df)
    if (
        st.session_state.get("v3_cached_shap_key") == key
        and st.session_state.get("v3_cached_shap") is not None
    ):
        return st.session_state["v3_cached_shap"]

    bundle = load_v3_bundle()
    res = explain_v3_end_to_end(bundle, v3_df, bg_n=25, nsamples=140)
    sv = np.asarray(res["shap_values"], dtype=np.float64)
    data_row = v3_df[list(res["feature_names"])].iloc[0].to_numpy(dtype=np.float64)
    ev = res["expected_values"]
    explanations = {
        c: shap.Explanation(
            values=sv[:, c],
            base_values=float(ev[c]),
            data=data_row,
            feature_names=list(res["feature_names"]),
        )
        for c in CLASS_IDS
    }
    payload = {
        **res,
        "explanations": explanations,
    }
    st.session_state["v3_cached_shap_key"] = key
    st.session_state["v3_cached_shap"] = payload
    return payload


def load_v3_benchmark_summary() -> dict[str, Any]:
    """Đọc số liệu kiểm định Holdout & Benchmark độ trễ V3-C nếu tệp báo cáo có trên đĩa."""
    out: dict[str, Any] = {}
    holdout_fp: Path = REPORTS_DIR / "v3" / "holdout_v3_c_results.json"
    bench_fp: Path = REPORTS_DIR / "v3" / "latency_shap_benchmark_v3.json"
    if holdout_fp.is_file():
        out["holdout"] = json.loads(holdout_fp.read_text(encoding="utf-8"))
    if bench_fp.is_file():
        out["benchmark"] = json.loads(bench_fp.read_text(encoding="utf-8"))
    return out
