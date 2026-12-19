"""Tests for GlucoLens redesigned Streamlit UI, state management, validation, and user flows."""

from __future__ import annotations

import numpy as np
from streamlit.testing.v1 import AppTest

from app.ui.content import (
    DISCLAIMER,
    EXAMPLE_PROFILES,
    QUESTIONS,
    REVIEW_STEP_INDEX,
    STEPS,
    bmi_category,
    format_feature_value,
)
from app.ui.state import (
    completion_counts,
    validate_raw_inputs,
    validate_step,
)
from data_mining.config import PROJECT_ROOT, RAW_FEATURE_COLS

APP_PATH = str(PROJECT_ROOT / "app" / "streamlit_app.py")


def test_content_contracts_and_formatting() -> None:
    assert set(QUESTIONS) == set(RAW_FEATURE_COLS)
    assert len(STEPS) == 6
    assert sum(len(s.cols) for s in STEPS) == len(RAW_FEATURE_COLS)
    assert "educational and research purposes only" in DISCLAIMER.lower()

    assert bmi_category(17.5) == "Underweight"
    assert bmi_category(22.0) == "Normal weight"
    assert bmi_category(27.0) == "Overweight"
    assert bmi_category(32.0) == "Obesity class I"
    assert bmi_category(37.0) == "Obesity class II"
    assert bmi_category(42.0) == "Obesity class III"

    assert format_feature_value("HighBP", 1) == "Yes"
    assert format_feature_value("HighBP", 0) == "No"
    assert format_feature_value("Sex", 0) == "Female"
    assert format_feature_value("BMI", 24.5) == "24.5"
    assert format_feature_value("BMI", None) == "Not answered"


def test_step_and_full_validation() -> None:
    empty_answers = {col: None for col in RAW_FEATURE_COLS}
    assert completion_counts(empty_answers) == (0, 21)

    step0_errs = validate_step(0, empty_answers)
    assert set(step0_errs) == {"Age", "Sex", "Education", "Income"}

    ok_empty, errs_empty, df_empty = validate_raw_inputs(empty_answers)
    assert not ok_empty
    assert len(errs_empty) == 21
    assert df_empty is None

    bad = dict(EXAMPLE_PROFILES["Active younger adult"])
    bad["BMI"] = 140.0
    bad["HighBP"] = 3
    bad["PhysHlth"] = 45
    ok_bad, errs_bad, df_bad = validate_raw_inputs(bad)
    assert not ok_bad
    assert len(errs_bad) == 3
    assert df_bad is None

    good = dict(EXAMPLE_PROFILES["Active younger adult"])
    ok_good, errs_good, df_good = validate_raw_inputs(good)
    assert ok_good
    assert errs_good == []
    assert df_good is not None
    assert list(df_good.columns) == RAW_FEATURE_COLS


def test_apptest_home_starts_empty_and_explores_all_samples() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert all(v is None for v in at.session_state["answers"].values())
    assert at.session_state["submitted_answers"] is None

    expected_classes = [0, 1, 2]
    for idx, expected_cls in enumerate(expected_classes):
        at_s = AppTest.from_file(APP_PATH, default_timeout=30).run()
        explore_btns = [b for b in at_s.button if b.label == "Explore this profile"]
        assert len(explore_btns) == 3
        explore_btns[idx].click().run()
        assert not at_s.exception

        res = at_s.session_state["cached_prediction_result"]
        assert res is not None
        probs = res["explain"]["probabilities"]
        assert len(probs) == 3
        assert np.isclose(sum(probs), 1.0, atol=1e-6)
        assert int(res["explain"]["predicted_class"]) == expected_cls
        assert "cluster_id" in res["cluster_profile"]


def test_apptest_multistep_validation_bmi_and_back_preserves_state() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception

    start_btn = next(b for b in at.button if b.label == "Start Health Assessment")
    start_btn.click().run()
    assert not at.exception
    assert at.session_state["current_step"] == 0

    # Advancing without answering Step 0 must block and display validation errors
    next_btn = next(b for b in at.button if b.label.startswith("Next:"))
    next_btn.click().run()
    assert not at.exception
    assert at.session_state["current_step"] == 0
    assert at.session_state["show_step_errors"] is True

    # Fill Step 0 Personal Information
    at.selectbox[0].set_value(5).run()  # Age: 40-44
    at.radio[0].set_value(0).run()  # Sex: Female
    at.selectbox[1].set_value(6).run()  # Education: College graduate
    at.selectbox[2].set_value(7).run()  # Income: $50k-<$75k

    next_btn = next(b for b in at.button if b.label.startswith("Next:"))
    next_btn.click().run()
    assert not at.exception
    assert at.session_state["current_step"] == 1
    assert at.session_state["answers"]["Age"] == 5
    assert at.session_state["answers"]["Sex"] == 0

    # Step 1: use BMI calculator
    use_bmi_btn = next(b for b in at.button if b.label == "Use this BMI")
    use_bmi_btn.click().run()
    assert not at.exception
    saved_bmi = at.session_state["answers"]["BMI"]
    assert saved_bmi is not None and 20.0 <= float(saved_bmi) <= 30.0

    # Advance to Step 2, then navigate Back to Step 1 and Step 0 — verify zero data loss
    next_btn = next(b for b in at.button if b.label.startswith("Next:"))
    next_btn.click().run()
    assert at.session_state["current_step"] == 2

    prev_btn = next(b for b in at.button if b.label == "Previous step")
    prev_btn.click().run()
    assert at.session_state["current_step"] == 1
    assert at.session_state["answers"]["BMI"] == saved_bmi

    # Jump to Step 0 and toggle All sections mode — verify answers preserved
    step0_btn = next(b for b in at.button if b.label == "1. Personal")
    step0_btn.click().run()
    assert not at.exception
    assert at.session_state["current_step"] == 0
    assert at.session_state["answers"]["Age"] == 5
    assert at.session_state["answers"]["BMI"] == saved_bmi

    # Switch to All sections mode and back, verifying answers preserved
    at.segmented_control[0].set_value("All sections").run()
    assert not at.exception
    assert at.session_state["answers"]["Age"] == 5
    assert at.session_state["answers"]["BMI"] == saved_bmi

    # Load sample inside Assessment, switch back to Guided steps -> Review & Submit, and submit
    sample_btn = next(b for b in at.button if b.label == "Active younger adult")
    sample_btn.click().run()
    assert not at.exception

    at.segmented_control[0].set_value("Guided steps").run()
    assert not at.exception

    rev_btn = next(b for b in at.button if b.label.startswith("7."))
    rev_btn.click().run()
    assert at.session_state["current_step"] == REVIEW_STEP_INDEX

    submit_btn = next(b for b in at.button if b.label == "View Prediction Results")
    submit_btn.click().run()
    assert not at.exception
    assert at.session_state["cached_prediction_result"] is not None


def test_apptest_empty_results_and_about_page() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    about_btn = next(b for b in at.button if b.label == "About & Limitations")
    about_btn.click().run()
    assert not at.exception

    # Explore a profile to reach Results, then trigger New Assessment confirmation modal -> Empty State
    at_res = AppTest.from_file(APP_PATH, default_timeout=30).run()
    next(b for b in at_res.button if b.label == "Explore this profile").click().run()
    assert not at_res.exception

    new_btn = next(b for b in at_res.button if b.label == "New Assessment")
    new_btn.click().run()
    assert not at_res.exception

    confirm_btn = next(b for b in at_res.button if b.label == "Yes, clear answers")
    confirm_btn.click().run()
    assert not at_res.exception
    assert at_res.session_state["submitted_answers"] is None
    assert any(b.label == "Start Health Assessment" for b in at_res.button)
