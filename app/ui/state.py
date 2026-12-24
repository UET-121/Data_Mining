"""Quản lý trạng thái phiên, kiểm tra dữ liệu đầu vào, nạp mô hình và dự đoán."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from app.ui.content import (
    BMI_MAX,
    BMI_MIN,
    EXAMPLE_PROFILES,
    QUESTIONS,
    REVIEW_STEP_INDEX,
    STEPS,
)
from data_mining.bundle_v2 import V1_BUNDLE_PATH, V2_BUNDLE_PATH, load_model_bundle_checked
from data_mining.config import BINARY_COLS, MODELS_DIR, PROJECT_ROOT, RAW_FEATURE_COLS, REPORTS_DIR
from data_mining.explain import explain_single_row, warm_shap_explainer

BUNDLE_PATH: Path = V1_BUNDLE_PATH
CLUSTER_PATH: Path = MODELS_DIR / "cluster_model.joblib"
FAIRNESS_PATH: Path = REPORTS_DIR / "fairness_analysis.csv"

BRFSS_BMI_MIN: float = BMI_MIN
BRFSS_BMI_MAX: float = BMI_MAX

ORDINAL_CONSTRAINTS: dict[str, tuple[int, int]] = {
    "GenHlth": (1, 5),
    "Age": (1, 13),
    "Education": (1, 6),
    "Income": (1, 8),
}


@dataclass(frozen=True)
class ModelContext:
    """Ngữ cảnh mô hình bất biến gắn kết bundle, bảng fairness và phiên bản."""

    version_id: str
    schema_version: str
    bundle_path: Path
    bundle: dict[str, Any]
    cluster_model: Any
    fairness_df: pd.DataFrame | None
    shap_space: str


def resolve_model_version() -> str:
    """Đọc biến môi trường MODEL_VERSION ('v1' mặc định hoặc 'v2')."""
    val = os.environ.get("MODEL_VERSION", "v1").strip().lower()
    return "v2" if val == "v2" else "v1"


@st.cache_resource(
    show_spinner="Đang tải mô hình dự đoán, bộ giải thích SHAP và mô hình phân cụm hồ sơ..."
)
def load_model_context(version: str | None = None) -> ModelContext:
    """Tải nguyên tử ModelContext để giao diện không bao giờ trộn lẫn bảng fairness v1 với v2."""
    ver = version or resolve_model_version()
    bundle_path = V2_BUNDLE_PATH if ver == "v2" else BUNDLE_PATH
    if not bundle_path.exists():
        raise FileNotFoundError(f"Không tìm thấy tệp mô hình cho '{ver}' tại '{bundle_path}'.")
    if not CLUSTER_PATH.exists():
        raise FileNotFoundError(
            f"Không tìm thấy mô hình phân cụm tại '{CLUSTER_PATH}'. "
            "Hãy chạy notebooks/04_clustering.ipynb để tạo lại."
        )
    bundle = load_model_bundle_checked(bundle_path, expected_version=ver if ver == "v2" else None)
    cluster_model = joblib.load(CLUSTER_PATH)
    warm_shap_explainer(bundle)

    fairness_rel = bundle.get("fairness_path")
    if fairness_rel:
        fp = Path(fairness_rel)
        if not fp.is_absolute():
            fp = PROJECT_ROOT / fp
    else:
        fp = FAIRNESS_PATH
    fairness_df = pd.read_csv(fp) if fp.is_file() else None

    return ModelContext(
        version_id=str(bundle.get("model_version", ver)),
        schema_version=str(bundle.get("schema_version", "1.0.0")),
        bundle_path=bundle_path,
        bundle=bundle,
        cluster_model=cluster_model,
        fairness_df=fairness_df,
        shap_space=str(bundle.get("shap_space", "probability")),
    )


@st.cache_resource(
    show_spinner="Đang tải mô hình dự đoán, bộ giải thích TreeSHAP và phân cụm hồ sơ..."
)
def load_artifacts() -> tuple[dict[str, Any], Any]:
    """Hàm tương thích ngược trả về (bundle, cluster_model) từ ModelContext."""
    ctx = load_model_context()
    return ctx.bundle, ctx.cluster_model


@st.cache_data
def load_fairness_table() -> pd.DataFrame | None:
    """Hàm tương thích ngược trả về bảng fairness gắn với ModelContext hiện hành."""
    return load_model_context().fairness_df


def compute_cohort_cluster_baselines(cluster_model: Any) -> dict[str, float]:
    """Tính tỷ lệ nền có trọng số theo kích thước từng cụm từ hồ sơ huấn luyện."""
    profiles_df = getattr(cluster_model, "profiles_df_", None)
    if profiles_df is None or profiles_df.empty:
        return {}
    weights = profiles_df["size"].to_numpy(dtype=np.float64)
    total_w = float(weights.sum())
    if total_w <= 0.0:
        return {}
    baselines: dict[str, float] = {"total_n": total_w}
    for col in ("pct_no_diabetes", "pct_prediabetes", "pct_diabetes", "pct_at_risk"):
        if col in profiles_df.columns:
            baselines[col] = float(
                np.sum(profiles_df[col].to_numpy(dtype=np.float64) * weights) / total_w
            )
    return baselines


def coerce_feature_value(col: str, val: Any) -> int | float | None:
    """Ép kiểu giá trị widget về float (BMI) hoặc int (phân loại / số ngày)."""
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if col == "BMI":
        return float(val)
    return round(float(val))


def widget_key(col: str) -> str:
    """Khóa widget chuẩn cho từng biến đầu vào gốc BRFSS."""
    return f"w_{col}"


def _detect_initial_theme() -> str:
    """Phát hiện giao diện sáng/tối ban đầu từ trình duyệt nếu Streamlit hỗ trợ."""
    try:
        theme_type = getattr(getattr(st.context, "theme", None), "type", None)
        if str(theme_type).lower() == "dark":
            return "dark"
    except (AttributeError, RuntimeError):
        return "light"
    return "light"


def init_state() -> None:
    """Khởi tạo session state đầy đủ mà không tự ý gán mặc định cho thông tin y tế."""
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = _detect_initial_theme()
    if "answers" not in st.session_state:
        st.session_state["answers"] = {col: None for col in RAW_FEATURE_COLS}
    if "current_step" not in st.session_state:
        st.session_state["current_step"] = 0
    if "form_mode" not in st.session_state:
        st.session_state["form_mode"] = "Theo từng bước"
    if "show_step_errors" not in st.session_state:
        st.session_state["show_step_errors"] = False
    if "active_sample_name" not in st.session_state:
        st.session_state["active_sample_name"] = None
    if "submitted_answers" not in st.session_state:
        st.session_state["submitted_answers"] = None
    if "cached_prediction_key" not in st.session_state:
        st.session_state["cached_prediction_key"] = None
    if "cached_prediction_result" not in st.session_state:
        st.session_state["cached_prediction_result"] = None
    if "bmi_unit" not in st.session_state:
        st.session_state["bmi_unit"] = "Hệ mét (cm, kg)"
    if "calc_height_cm" not in st.session_state:
        st.session_state["calc_height_cm"] = 170.0
    if "calc_weight_kg" not in st.session_state:
        st.session_state["calc_weight_kg"] = 70.0
    if "calc_height_ft" not in st.session_state:
        st.session_state["calc_height_ft"] = 5
    if "calc_height_in" not in st.session_state:
        st.session_state["calc_height_in"] = 7
    if "calc_weight_lb" not in st.session_state:
        st.session_state["calc_weight_lb"] = 154.0
    # Trạng thái riêng cho Model V3-C (NHANES xét nghiệm lâm sàng).
    if "active_result_model" not in st.session_state:
        st.session_state["active_result_model"] = "brfss"
    if "v3_answers" not in st.session_state:
        st.session_state["v3_answers"] = {}
    if "v3_submitted_answers" not in st.session_state:
        st.session_state["v3_submitted_answers"] = None
    if "v3_active_sample_name" not in st.session_state:
        st.session_state["v3_active_sample_name"] = None
    if "v3_lab_unit" not in st.session_state:
        st.session_state["v3_lab_unit"] = "mg/dL (chuẩn NHANES / Mỹ)"
    if "v3_show_errors" not in st.session_state:
        st.session_state["v3_show_errors"] = False
    if "v3_cached_pred_key" not in st.session_state:
        st.session_state["v3_cached_pred_key"] = None
    if "v3_cached_pred" not in st.session_state:
        st.session_state["v3_cached_pred"] = None
    if "v3_cached_shap_key" not in st.session_state:
        st.session_state["v3_cached_shap_key"] = None
    if "v3_cached_shap" not in st.session_state:
        st.session_state["v3_cached_shap"] = None


def toggle_theme_mode() -> None:
    """Chuyển đổi chế độ Sáng ↔ Tối chỉ bằng 1 lần nhấn."""
    curr = str(st.session_state.get("theme_mode", "light")).lower()
    st.session_state["theme_mode"] = "light" if curr == "dark" else "dark"


def seed_widget_key(col: str) -> None:
    """Đồng bộ giá trị widget từ dict answers ngay trước khi render."""
    st.session_state[widget_key(col)] = st.session_state["answers"].get(col)


def sync_widget_to_answer(col: str) -> None:
    """Lưu dữ liệu người dùng nhập từ widget vào bộ lưu trữ chuẩn."""
    val = st.session_state.get(widget_key(col))
    st.session_state["answers"][col] = coerce_feature_value(col, val)
    st.session_state["active_sample_name"] = None


def set_answer(col: str, value: float | None) -> None:
    """Cập nhật có kiểm soát một câu trả lời và khóa widget liên kết."""
    coerced = coerce_feature_value(col, value)
    st.session_state["answers"][col] = coerced
    st.session_state[widget_key(col)] = coerced
    st.session_state["active_sample_name"] = None


def apply_section_shortcut(updates: dict[str, int | float]) -> None:
    """Áp dụng nút điền nhanh rõ ràng cho một mục mà không ảnh hưởng các mục khác."""
    for col, val in updates.items():
        if col in RAW_FEATURE_COLS:
            set_answer(col, val)


def load_sample_profile(name: str) -> None:
    """Nạp hồ sơ mẫu vào state và đánh dấu sẵn sàng xem kết quả."""
    profile = EXAMPLE_PROFILES[name]
    filled = {col: coerce_feature_value(col, profile[col]) for col in RAW_FEATURE_COLS}
    st.session_state["answers"] = dict(filled)
    st.session_state["submitted_answers"] = dict(filled)
    st.session_state["active_sample_name"] = name
    st.session_state["active_result_model"] = "brfss"
    st.session_state["current_step"] = REVIEW_STEP_INDEX
    st.session_state["show_step_errors"] = False
    for col, val in filled.items():
        st.session_state[widget_key(col)] = val


def reset_assessment() -> None:
    """Xóa toàn bộ câu trả lời, kết quả đã lưu và tiến độ các bước."""
    st.session_state["answers"] = {col: None for col in RAW_FEATURE_COLS}
    st.session_state["submitted_answers"] = None
    st.session_state["cached_prediction_key"] = None
    st.session_state["cached_prediction_result"] = None
    st.session_state["current_step"] = 0
    st.session_state["active_sample_name"] = None
    st.session_state["show_step_errors"] = False
    for col in RAW_FEATURE_COLS:
        st.session_state[widget_key(col)] = None


def reset_v3_assessment() -> None:
    """Xóa toàn bộ thông số xét nghiệm V3-C, kết quả dự đoán và cache SHAP V3."""
    st.session_state["v3_answers"] = {}
    st.session_state["v3_submitted_answers"] = None
    st.session_state["v3_active_sample_name"] = None
    st.session_state["v3_show_errors"] = False
    st.session_state["v3_cached_pred_key"] = None
    st.session_state["v3_cached_pred"] = None
    st.session_state["v3_cached_shap_key"] = None
    st.session_state["v3_cached_shap"] = None
    for k in list(st.session_state.keys()):
        if str(k).startswith("v3w_"):
            st.session_state[k] = None
    if st.session_state.get("submitted_answers") is not None:
        st.session_state["active_result_model"] = "brfss"


def load_v3_sample_profile(name: str, profile: dict[str, float]) -> None:
    """Nạp hồ sơ xét nghiệm lâm sàng mẫu vào biểu mẫu V3-C (lưu chuẩn NHANES mg/dL)."""
    st.session_state["v3_answers"] = {k: float(v) for k, v in profile.items()}
    st.session_state["v3_active_sample_name"] = name
    st.session_state["v3_show_errors"] = False
    st.session_state["v3_cached_shap_key"] = None
    st.session_state["v3_cached_shap"] = None
    for k in list(st.session_state.keys()):
        if str(k).startswith("v3w_"):
            del st.session_state[k]


def has_any_progress() -> bool:
    """Trả về True nếu người dùng đã nhập ít nhất một câu hoặc đã gửi kết quả."""
    answers = st.session_state.get("answers", {})
    return any(v is not None for v in answers.values()) or (
        st.session_state.get("submitted_answers") is not None
    )


def validate_field(col: str, val: Any) -> str | None:
    """Kiểm tra tính hợp lệ của một trường BRFSS và trả về thông báo tiếng Việt."""
    q = QUESTIONS[col]
    if val is None:
        return f"Vui lòng trả lời: {q.short}."

    if isinstance(val, bool):
        val = int(val)

    if col in BINARY_COLS:
        try:
            num = float(val)
            if not np.isfinite(num) or num not in (0.0, 1.0):
                return f"{q.short} chỉ nhận giá trị Có hoặc Không."
        except (TypeError, ValueError):
            return f"{q.short} chỉ nhận giá trị Có hoặc Không."
        return None

    if col == "BMI":
        try:
            bmi_val = float(val)
            if not np.isfinite(bmi_val) or not (BRFSS_BMI_MIN <= bmi_val <= BRFSS_BMI_MAX):
                return (
                    f"Chỉ số BMI phải nằm trong khoảng "
                    f"{BRFSS_BMI_MIN:.0f} đến {BRFSS_BMI_MAX:.0f} kg/m²."
                )
        except (TypeError, ValueError):
            return "Vui lòng nhập một số hợp lệ cho chỉ số BMI."
        return None

    if col in ("MentHlth", "PhysHlth"):
        try:
            days = float(val)
            if not np.isfinite(days) or days != int(days) or not (0 <= int(days) <= 30):
                return f"{q.short} phải là số ngày nguyên từ 0 đến 30."
        except (TypeError, ValueError):
            return f"{q.short} phải là số nguyên từ 0 đến 30."
        return None

    if col in ORDINAL_CONSTRAINTS:
        lo, hi = ORDINAL_CONSTRAINTS[col]
        try:
            code = float(val)
            if not np.isfinite(code) or code != int(code) or not (lo <= int(code) <= hi):
                return f"Vui lòng chọn một mục hợp lệ cho {q.short}."
        except (TypeError, ValueError):
            return f"Vui lòng chọn một mục hợp lệ cho {q.short}."
        return None

    return f"Trường không xác định: {col}."


def validate_step(step_idx: int, answers: dict[str, Any]) -> dict[str, str]:
    """Trả về {cột: thông_báo_lỗi} cho các trường thiếu hoặc sai trong một bước."""
    if step_idx < 0 or step_idx >= len(STEPS):
        return {}
    errors: dict[str, str] = {}
    for col in STEPS[step_idx].cols:
        err = validate_field(col, answers.get(col))
        if err:
            errors[col] = err
    return errors


def validate_raw_inputs(raw_inputs: dict[str, Any]) -> tuple[bool, list[str], pd.DataFrame | None]:
    """Kiểm tra kiểu và miền giá trị của đủ 21 biến BRFSS trước khi suy luận."""
    errors: list[str] = []
    cleaned: dict[str, int | float] = {}

    for col in RAW_FEATURE_COLS:
        val = raw_inputs.get(col)
        err = validate_field(col, val)
        if err is not None:
            errors.append(err)
        else:
            coerced = coerce_feature_value(col, val)
            assert coerced is not None
            cleaned[col] = coerced

    if errors:
        return False, errors, None

    df = pd.DataFrame([cleaned])[RAW_FEATURE_COLS]
    return True, [], df


def completion_counts(answers: dict[str, Any]) -> tuple[int, int]:
    """Trả về (số_câu_đã_hợp_lệ, tổng_21_câu)."""
    answered = sum(1 for col in RAW_FEATURE_COLS if validate_field(col, answers.get(col)) is None)
    return answered, len(RAW_FEATURE_COLS)


def step_completion_counts(step_idx: int, answers: dict[str, Any]) -> tuple[int, int]:
    """Trả về (số_câu_hợp_lệ, tổng_số_câu) trong một bước đánh giá."""
    cols = STEPS[step_idx].cols
    answered = sum(1 for col in cols if validate_field(col, answers.get(col)) is None)
    return answered, len(cols)


def run_prediction(
    bundle: dict[str, Any],
    cluster_model: Any,
    validated_df: pd.DataFrame,
) -> dict[str, Any]:
    """Chạy dự đoán, giải thích SHAP cục bộ và gán cụm, có cache theo dòng đầu vào."""
    row_dict = validated_df.iloc[0].to_dict()
    cache_key = tuple((col, row_dict[col]) for col in RAW_FEATURE_COLS)
    if (
        st.session_state.get("cached_prediction_key") == cache_key
        and st.session_state.get("cached_prediction_result") is not None
    ):
        return st.session_state["cached_prediction_result"]

    explain_res = explain_single_row(bundle, validated_df)
    cluster_profile = cluster_model.predict_profile(validated_df)
    multipliers = [float(m) for m in bundle.get("multipliers", [1.0, 1.0, 1.0])]

    payload = {
        "explain": explain_res,
        "cluster_profile": cluster_profile,
        "multipliers": multipliers,
        "raw_row": validated_df.iloc[0],
        "validated_df": validated_df,
    }
    st.session_state["cached_prediction_key"] = cache_key
    st.session_state["cached_prediction_result"] = payload
    return payload
