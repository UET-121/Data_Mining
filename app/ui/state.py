"""Session state, input validation, artifact loading, and backend prediction bridge."""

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
    """Immutable single-source runtime context binding model, fairness table, and version."""

    version_id: str
    schema_version: str
    bundle_path: Path
    bundle: dict[str, Any]
    cluster_model: Any
    fairness_df: pd.DataFrame | None
    shap_space: str


def resolve_model_version() -> str:
    """Read MODEL_VERSION environment variable ('v1' default, or 'v2')."""
    val = os.environ.get("MODEL_VERSION", "v1").strip().lower()
    return "v2" if val == "v2" else "v1"


@st.cache_resource(
    show_spinner="Loading predictive model, SHAP explainers, and health-profile clusterer..."
)
def load_model_context(version: str | None = None) -> ModelContext:
    """Load an immutable ModelContext atomically so UI never mixes v1 fairness with v2 predictions."""
    ver = version or resolve_model_version()
    bundle_path = V2_BUNDLE_PATH if ver == "v2" else BUNDLE_PATH
    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle for '{ver}' not found at '{bundle_path}'.")
    if not CLUSTER_PATH.exists():
        raise FileNotFoundError(
            f"Cluster model not found at '{CLUSTER_PATH}'. "
            "Run notebooks/04_clustering.ipynb to generate it."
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
    show_spinner="Loading predictive model, TreeSHAP explainers, and health-profile clusterer..."
)
def load_artifacts() -> tuple[dict[str, Any], Any]:
    """Backward-compatible wrapper returning (bundle, cluster_model) from immutable ModelContext."""
    ctx = load_model_context()
    return ctx.bundle, ctx.cluster_model


@st.cache_data
def load_fairness_table() -> pd.DataFrame | None:
    """Backward-compatible helper returning the fairness table bound to the active ModelContext."""
    return load_model_context().fairness_df


def compute_cohort_cluster_baselines(cluster_model: Any) -> dict[str, float]:
    """Compute size-weighted training cohort baseline percentages from cluster profiles."""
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
    """Coerce a non-None widget value into float (BMI) or int (categorical/count)."""
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if col == "BMI":
        return float(val)
    return round(float(val))


def widget_key(col: str) -> str:
    """Canonical Streamlit widget key for a raw BRFSS feature column."""
    return f"w_{col}"


def init_state() -> None:
    """Initialize lossless multi-step session state without assuming missing medical answers."""
    if "answers" not in st.session_state:
        st.session_state["answers"] = {col: None for col in RAW_FEATURE_COLS}
    if "current_step" not in st.session_state:
        st.session_state["current_step"] = 0
    if "form_mode" not in st.session_state:
        st.session_state["form_mode"] = "Guided steps"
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
        st.session_state["bmi_unit"] = "Metric (cm, kg)"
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


def seed_widget_key(col: str) -> None:
    """Synchronize widget key from canonical answers right before rendering the widget."""
    st.session_state[widget_key(col)] = st.session_state["answers"].get(col)


def sync_widget_to_answer(col: str) -> None:
    """Persist user widget input into canonical answers storage."""
    val = st.session_state.get(widget_key(col))
    st.session_state["answers"][col] = coerce_feature_value(col, val)
    st.session_state["active_sample_name"] = None


def set_answer(col: str, value: float | None) -> None:
    """Programmatically update one answer and its bound widget key."""
    coerced = coerce_feature_value(col, value)
    st.session_state["answers"][col] = coerced
    st.session_state[widget_key(col)] = coerced
    st.session_state["active_sample_name"] = None


def load_sample_profile(name: str) -> None:
    """Load an example profile into canonical answers and mark it ready for results."""
    profile = EXAMPLE_PROFILES[name]
    filled = {col: coerce_feature_value(col, profile[col]) for col in RAW_FEATURE_COLS}
    st.session_state["answers"] = dict(filled)
    st.session_state["submitted_answers"] = dict(filled)
    st.session_state["active_sample_name"] = name
    st.session_state["current_step"] = REVIEW_STEP_INDEX
    st.session_state["show_step_errors"] = False
    for col, val in filled.items():
        st.session_state[widget_key(col)] = val


def reset_assessment() -> None:
    """Clear all user inputs, cached results, and step progress."""
    st.session_state["answers"] = {col: None for col in RAW_FEATURE_COLS}
    st.session_state["submitted_answers"] = None
    st.session_state["cached_prediction_key"] = None
    st.session_state["cached_prediction_result"] = None
    st.session_state["current_step"] = 0
    st.session_state["active_sample_name"] = None
    st.session_state["show_step_errors"] = False
    for col in RAW_FEATURE_COLS:
        st.session_state[widget_key(col)] = None


def has_any_progress() -> bool:
    """Return True if any answer has been entered or a result has been submitted."""
    answers = st.session_state.get("answers", {})
    return any(v is not None for v in answers.values()) or (
        st.session_state.get("submitted_answers") is not None
    )


def validate_field(col: str, val: Any) -> str | None:
    """Validate a single BRFSS feature and return a friendly plain-language error if invalid."""
    q = QUESTIONS[col]
    if val is None:
        return f"Please answer: {q.short}."

    if isinstance(val, bool):
        val = int(val)

    if col in BINARY_COLS:
        try:
            num = float(val)
            if not np.isfinite(num) or num not in (0.0, 1.0):
                return f"{q.short} must be Yes or No."
        except (TypeError, ValueError):
            return f"{q.short} must be Yes or No."
        return None

    if col == "BMI":
        try:
            bmi_val = float(val)
            if not np.isfinite(bmi_val) or not (BRFSS_BMI_MIN <= bmi_val <= BRFSS_BMI_MAX):
                return f"BMI must be between {BRFSS_BMI_MIN:.0f} and {BRFSS_BMI_MAX:.0f} kg/m²."
        except (TypeError, ValueError):
            return "Please enter a valid number for BMI."
        return None

    if col in ("MentHlth", "PhysHlth"):
        try:
            days = float(val)
            if not np.isfinite(days) or days != int(days) or not (0 <= int(days) <= 30):
                return f"{q.short} must be a whole number of days between 0 and 30."
        except (TypeError, ValueError):
            return f"{q.short} must be a whole number between 0 and 30."
        return None

    if col in ORDINAL_CONSTRAINTS:
        lo, hi = ORDINAL_CONSTRAINTS[col]
        try:
            code = float(val)
            if not np.isfinite(code) or code != int(code) or not (lo <= int(code) <= hi):
                return f"Please select a valid option for {q.short}."
        except (TypeError, ValueError):
            return f"Please select a valid option for {q.short}."
        return None

    return f"Unrecognized field: {col}."


def validate_step(step_idx: int, answers: dict[str, Any]) -> dict[str, str]:
    """Return {col: error_message} for any missing or invalid fields in one step."""
    if step_idx < 0 or step_idx >= len(STEPS):
        return {}
    errors: dict[str, str] = {}
    for col in STEPS[step_idx].cols:
        err = validate_field(col, answers.get(col))
        if err:
            errors[col] = err
    return errors


def validate_raw_inputs(raw_inputs: dict[str, Any]) -> tuple[bool, list[str], pd.DataFrame | None]:
    """Validate ranges and types for all 21 BRFSS raw features before model inference."""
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
    """Return (answered_count, total_count) across all 21 required fields."""
    answered = sum(1 for col in RAW_FEATURE_COLS if validate_field(col, answers.get(col)) is None)
    return answered, len(RAW_FEATURE_COLS)


def step_completion_counts(step_idx: int, answers: dict[str, Any]) -> tuple[int, int]:
    """Return (answered_count, total_count) for a single assessment step."""
    cols = STEPS[step_idx].cols
    answered = sum(1 for col in cols if validate_field(col, answers.get(col)) is None)
    return answered, len(cols)


def run_prediction(
    bundle: dict[str, Any],
    cluster_model: Any,
    validated_df: pd.DataFrame,
) -> dict[str, Any]:
    """Run local TreeSHAP prediction and cluster assignment, caching by row values."""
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
