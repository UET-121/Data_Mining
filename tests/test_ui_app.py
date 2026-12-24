"""Kiểm thử giao diện tiếng Việt GlucoLens, tương phản WCAG 2.2, Dark mode và luồng thao tác."""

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
    localize_cluster_profile,
)
from app.ui.state import (
    completion_counts,
    validate_raw_inputs,
    validate_step,
)
from app.ui.theme import DARK_TOKENS, LIGHT_TOKENS, build_css
from data_mining.config import PROJECT_ROOT, RAW_FEATURE_COLS

APP_PATH = str(PROJECT_ROOT / "app" / "streamlit_app.py")


def _relative_luminance(hex_color: str) -> float:
    h = hex_color.lstrip("#")
    rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def _contrast_ratio(fg: str, bg: str) -> float:
    la, lb = _relative_luminance(fg), _relative_luminance(bg)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def test_content_contracts_and_formatting() -> None:
    assert set(QUESTIONS) == set(RAW_FEATURE_COLS)
    assert len(STEPS) == 6
    assert sum(len(s.cols) for s in STEPS) == len(RAW_FEATURE_COLS)
    assert "chỉ phục vụ mục đích giáo dục và nghiên cứu" in DISCLAIMER.lower()

    assert bmi_category(17.5) == "Thiếu cân"
    assert bmi_category(22.0) == "Bình thường"
    assert bmi_category(27.0) == "Thừa cân"
    assert bmi_category(32.0) == "Béo phì độ I"
    assert bmi_category(37.0) == "Béo phì độ II"
    assert bmi_category(42.0) == "Béo phì độ III"

    assert format_feature_value("HighBP", 1) == "Có"
    assert format_feature_value("HighBP", 0) == "Không"
    assert format_feature_value("Sex", 0) == "Nữ"
    assert format_feature_value("BMI", 24.5) == "24.5"
    assert format_feature_value("BMI", None) == "Chưa trả lời"
    assert format_feature_value("MentHlth", 3) == "3 ngày"

    loc = localize_cluster_profile(
        {
            "cluster_id": 2,
            "risk_tier": "Low Risk",
            "profile_summary": {
                "size": 100,
                "pct_total": 10.0,
                "mean_BMI": 24.0,
                "mean_GenHlth": 1.8,
                "mean_PhysHlth": 1.0,
                "mean_MentHlth": 1.0,
                "pct_HighBP": 10.0,
                "pct_HighChol": 12.0,
                "pct_PhysActivity": 88.0,
                "pct_DiffWalk": 1.0,
            },
            "diabetes_rates": {
                "diabetes_pct": 1.7,
                "prediabetes_pct": 0.4,
                "at_risk_pct": 2.1,
            },
        }
    )
    assert loc["risk_tier"] == "Mức nền thấp"
    assert "Người trẻ" in loc["cluster_name"]
    assert "10.0%" in loc["description"]


def test_step_and_full_validation() -> None:
    empty_answers = {col: None for col in RAW_FEATURE_COLS}
    assert completion_counts(empty_answers) == (0, 21)

    step0_errs = validate_step(0, empty_answers)
    assert set(step0_errs) == {"Age", "Sex", "Education", "Income"}

    ok_empty, errs_empty, df_empty = validate_raw_inputs(empty_answers)
    assert not ok_empty
    assert len(errs_empty) == 21
    assert df_empty is None

    bad = dict(EXAMPLE_PROFILES["Người trẻ năng động"])
    bad["BMI"] = 140.0
    bad["HighBP"] = 3
    bad["PhysHlth"] = 45
    ok_bad, errs_bad, df_bad = validate_raw_inputs(bad)
    assert not ok_bad
    assert len(errs_bad) == 3
    assert df_bad is None

    good = dict(EXAMPLE_PROFILES["Người trẻ năng động"])
    ok_good, errs_good, df_good = validate_raw_inputs(good)
    assert ok_good
    assert errs_good == []
    assert df_good is not None
    assert list(df_good.columns) == RAW_FEATURE_COLS


def test_theme_tokens_meet_wcag_aa_contrast() -> None:
    light_pairs = [
        (LIGHT_TOKENS["text"], LIGHT_TOKENS["bg"], 7.0),
        (LIGHT_TOKENS["text"], LIGHT_TOKENS["surface"], 7.0),
        (LIGHT_TOKENS["text-muted"], LIGHT_TOKENS["surface"], 4.5),
        (LIGHT_TOKENS["text-muted"], LIGHT_TOKENS["surface-muted"], 4.5),
        (LIGHT_TOKENS["on-primary"], LIGHT_TOKENS["primary"], 7.0),
        (LIGHT_TOKENS["primary"], LIGHT_TOKENS["primary-soft"], 7.0),
        (LIGHT_TOKENS["brand-lime-text"], LIGHT_TOKENS["brand-lime-soft"], 4.5),
        (LIGHT_TOKENS["brand-lime-text"], LIGHT_TOKENS["surface"], 4.5),
        (LIGHT_TOKENS["success-text"], LIGHT_TOKENS["success-soft"], 4.5),
        (LIGHT_TOKENS["warning-text"], LIGHT_TOKENS["warning-soft"], 4.5),
        (LIGHT_TOKENS["danger-text"], LIGHT_TOKENS["danger-soft"], 4.5),
        (LIGHT_TOKENS["info-text"], LIGHT_TOKENS["info-soft"], 4.5),
        (LIGHT_TOKENS["on-success"], LIGHT_TOKENS["success"], 4.5),
        (LIGHT_TOKENS["on-warning"], LIGHT_TOKENS["warning"], 4.5),
        (LIGHT_TOKENS["on-danger"], LIGHT_TOKENS["danger"], 4.5),
        (LIGHT_TOKENS["border-control"], LIGHT_TOKENS["surface"], 3.0),
    ]
    dark_pairs = [
        (DARK_TOKENS["text"], DARK_TOKENS["bg"], 7.0),
        (DARK_TOKENS["text"], DARK_TOKENS["surface"], 7.0),
        (DARK_TOKENS["text"], DARK_TOKENS["surface-muted"], 7.0),
        (DARK_TOKENS["text-muted"], DARK_TOKENS["surface"], 4.5),
        (DARK_TOKENS["text-muted"], DARK_TOKENS["surface-muted"], 4.5),
        (DARK_TOKENS["on-primary"], DARK_TOKENS["primary"], 7.0),
        (DARK_TOKENS["primary-strong"], DARK_TOKENS["primary-soft"], 4.5),
        (DARK_TOKENS["brand-lime-text"], DARK_TOKENS["brand-lime-soft"], 4.5),
        (DARK_TOKENS["brand-lime-ui"], DARK_TOKENS["surface"], 4.5),
        (DARK_TOKENS["success-text"], DARK_TOKENS["success-soft"], 4.5),
        (DARK_TOKENS["warning-text"], DARK_TOKENS["warning-soft"], 4.5),
        (DARK_TOKENS["danger-text"], DARK_TOKENS["danger-soft"], 4.5),
        (DARK_TOKENS["info-text"], DARK_TOKENS["info-soft"], 4.5),
        (DARK_TOKENS["on-success"], DARK_TOKENS["success"], 4.5),
        (DARK_TOKENS["on-warning"], DARK_TOKENS["warning"], 4.5),
        (DARK_TOKENS["on-danger"], DARK_TOKENS["danger"], 4.5),
        (DARK_TOKENS["border-control"], DARK_TOKENS["surface"], 3.0),
    ]
    for mode_name, pairs in (("light", light_pairs), ("dark", dark_pairs)):
        for fg, bg, req in pairs:
            ratio = _contrast_ratio(fg, bg)
            assert ratio >= req, f"{mode_name}: {fg} on {bg} contrast {ratio:.2f} < {req}"

    light_css = build_css("light")
    dark_css = build_css("dark")
    assert '[data-testid="stTooltipContent"]' in light_css
    assert "color: #FFFFFF !important;" in light_css
    assert '[data-testid="stTooltipContent"]' in dark_css
    assert "color: #F4F8FC !important;" in dark_css


def test_apptest_home_starts_empty_and_explores_all_samples() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert all(v is None for v in at.session_state["answers"].values())
    assert at.session_state["submitted_answers"] is None

    expected_classes = [0, 1, 2]
    for idx, expected_cls in enumerate(expected_classes):
        at_s = AppTest.from_file(APP_PATH, default_timeout=30).run()
        explore_btns = [b for b in at_s.button if b.label == "Xem thử hồ sơ này"]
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

    start_btn = next(b for b in at.button if b.label == "Bắt đầu đánh giá sức khỏe")
    start_btn.click().run()
    assert not at.exception
    assert at.session_state["current_step"] == 0

    # Không cho qua bước 0 khi chưa trả lời đủ
    next_btn = next(b for b in at.button if b.label.startswith("Tiếp:"))
    next_btn.click().run()
    assert not at.exception
    assert at.session_state["current_step"] == 0
    assert at.session_state["show_step_errors"] is True

    # Điền Bước 0 Thông tin cá nhân
    at.selectbox[0].set_value(5).run()  # Nhóm tuổi: 40–44
    at.radio[0].set_value(0).run()  # Giới tính: Nữ
    at.selectbox[1].set_value(6).run()  # Học vấn: Tốt nghiệp ĐH
    at.selectbox[2].set_value(7).run()  # Thu nhập: $50k–<$75k

    next_btn = next(b for b in at.button if b.label.startswith("Tiếp:"))
    next_btn.click().run()
    assert not at.exception
    assert at.session_state["current_step"] == 1
    assert at.session_state["answers"]["Age"] == 5
    assert at.session_state["answers"]["Sex"] == 0

    # Bước 1: dùng bộ tính BMI
    use_bmi_btn = next(b for b in at.button if b.label == "Áp dụng chỉ số BMI này")
    use_bmi_btn.click().run()
    assert not at.exception
    saved_bmi = at.session_state["answers"]["BMI"]
    assert saved_bmi is not None and 20.0 <= float(saved_bmi) <= 30.0

    # Sang Bước 2 rồi quay lại Bước 1 — bảo toàn trạng thái
    next_btn = next(b for b in at.button if b.label.startswith("Tiếp:"))
    next_btn.click().run()
    assert at.session_state["current_step"] == 2

    prev_btn = next(b for b in at.button if b.label == "Bước trước")
    prev_btn.click().run()
    assert at.session_state["current_step"] == 1
    assert at.session_state["answers"]["BMI"] == saved_bmi

    # Nhảy về Bước 0 và đổi sang chế độ Tất cả các mục — không mất câu trả lời
    step0_btn = next(b for b in at.button if b.label == "1. Cá nhân")
    step0_btn.click().run()
    assert not at.exception
    assert at.session_state["current_step"] == 0
    assert at.session_state["answers"]["Age"] == 5
    assert at.session_state["answers"]["BMI"] == saved_bmi

    at.segmented_control[0].set_value("Tất cả các mục").run()
    assert not at.exception
    assert at.session_state["answers"]["Age"] == 5
    assert at.session_state["answers"]["BMI"] == saved_bmi

    # Tải hồ sơ mẫu bên trong trang Đánh giá, quay lại Theo từng bước -> Xem lại & Gửi
    sample_btn = next(b for b in at.button if b.label == "Người trẻ năng động")
    sample_btn.click().run()
    assert not at.exception

    at.segmented_control[0].set_value("Theo từng bước").run()
    assert not at.exception

    rev_btn = next(b for b in at.button if b.label.startswith("7."))
    rev_btn.click().run()
    assert at.session_state["current_step"] == REVIEW_STEP_INDEX

    submit_btn = next(b for b in at.button if b.label == "Xem kết quả dự đoán")
    submit_btn.click().run()
    assert not at.exception
    assert at.session_state["cached_prediction_result"] is not None


def test_apptest_dark_mode_toggle_and_section_shortcuts() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"

    # Chuyển Sáng -> Tối -> Sáng bằng nút hình vuông bo góc (biểu tượng mặt trời / mặt trăng)
    toggle_dark = at.button(key="global_theme_toggle_btn")
    assert toggle_dark.label == ""
    assert toggle_dark.icon == ":material/light_mode:"
    toggle_dark.click().run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "dark"
    assert at.button(key="global_theme_toggle_btn").icon == ":material/dark_mode:"

    # Mở trang Đánh giá ở Dark mode và dùng nút điền nhanh mục Tiền sử y tế
    start_btn = next(b for b in at.button if b.label == "Bắt đầu đánh giá sức khỏe")
    start_btn.click().run()
    assert not at.exception

    jump_med = next(b for b in at.button if b.label == "3. Tiền sử")
    jump_med.click().run()
    assert not at.exception

    shortcut_med = next(
        b for b in at.button if b.label == "Chưa mắc bệnh nền & đã kiểm tra cholesterol"
    )
    shortcut_med.click().run()
    assert not at.exception
    assert at.session_state["answers"]["HighBP"] == 0
    assert at.session_state["answers"]["HighChol"] == 0
    assert at.session_state["answers"]["CholCheck"] == 1
    assert at.session_state["answers"]["Stroke"] == 0
    assert at.session_state["answers"]["HeartDiseaseorAttack"] == 0
    assert at.session_state["answers"]["Age"] is None  # Không ghi đè mục khác

    # Tải mẫu và xem Kết quả ở Dark mode (kích hoạt toàn bộ biểu đồ Dark mode)
    sample_btn = next(b for b in at.button if b.label == "Trung niên, có vài yếu tố nguy cơ")
    sample_btn.click().run()
    assert not at.exception
    rev_btn = next(b for b in at.button if b.label.startswith("7."))
    rev_btn.click().run()
    assert not at.exception
    submit_btn = next(b for b in at.button if b.label == "Xem kết quả dự đoán")
    submit_btn.click().run()
    assert not at.exception
    assert at.session_state["cached_prediction_result"] is not None

    # Chuyển về Chế độ sáng
    toggle_light = at.button(key="global_theme_toggle_btn")
    assert toggle_light.icon == ":material/dark_mode:"
    toggle_light.click().run()
    assert not at.exception
    assert at.session_state["theme_mode"] == "light"
    assert at.button(key="global_theme_toggle_btn").icon == ":material/light_mode:"


def test_apptest_empty_results_and_about_page() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert not at.exception
    about_btn = next(b for b in at.button if b.label == "Giới thiệu & Giới hạn")
    about_btn.click().run()
    assert not at.exception

    at_res = AppTest.from_file(APP_PATH, default_timeout=30).run()
    next(b for b in at_res.button if b.label == "Xem thử hồ sơ này").click().run()
    assert not at_res.exception

    new_btn = next(b for b in at_res.button if b.label == "Đánh giá mới")
    new_btn.click().run()
    assert not at_res.exception

    confirm_btn = next(b for b in at_res.button if b.label == "Có, xóa câu trả lời")
    confirm_btn.click().run()
    assert not at_res.exception
    assert at_res.session_state["submitted_answers"] is None
    assert any(b.label == "Bắt đầu đánh giá sức khỏe" for b in at_res.button)


def test_v3_clinical_feature_derivation_and_unit_conversion() -> None:
    from app.ui.v3_clinical import (
        V3_UNIT_MGDL,
        V3_UNIT_MMOLL,
        build_v3_feature_dataframe,
        convert_display_to_nhanes,
        convert_nhanes_to_display,
        format_v3_feature_value,
        validate_v3_inputs,
    )
    from data_mining.nhanes_clinical_v3 import ALLOWED_FEATURES_V3_C

    # Kiểm tra quy đổi mmol/L <-> mg/dL & Creatinine µmol/L <-> mg/dL
    fpg_mg = convert_display_to_nhanes("FPG_bridged", 5.55, V3_UNIT_MMOLL)
    assert fpg_mg is not None and np.isclose(fpg_mg, 100.0, atol=0.1)
    assert np.isclose(
        convert_nhanes_to_display("FPG_bridged", fpg_mg, V3_UNIT_MMOLL), 5.55, atol=0.01
    )
    assert convert_display_to_nhanes("FPG_bridged", 100.0, V3_UNIT_MGDL) == 100.0

    creat_mg = convert_display_to_nhanes("LBXSCR", 88.4, V3_UNIT_MMOLL)
    assert creat_mg is not None and np.isclose(creat_mg, 1.0, atol=1e-4)
    assert np.isclose(convert_nhanes_to_display("LBXSCR", 1.0, V3_UNIT_MMOLL), 88.4, atol=0.1)

    # Thiếu 5 trường bắt buộc & huyết áp tâm thu <= tâm trương phải báo lỗi rõ ràng
    ok_empty, errs_empty, df_empty = validate_v3_inputs({})
    assert not ok_empty
    assert df_empty is None
    assert set(errs_empty) == {"RIDAGEYR", "RIAGENDR", "BMXHT", "BMXWT", "FPG_bridged"}

    ok_bp, errs_bp, _ = validate_v3_inputs(
        {
            "RIDAGEYR": 45,
            "RIAGENDR": 1,
            "BMXHT": 170,
            "BMXWT": 70,
            "FPG_bridged": 95,
            "SBP_mean": 80,
            "DBP_mean": 90,
        }
    )
    assert not ok_bp and "SBP_mean" in errs_bp

    # Kiểm tra các chỉ số phái sinh (gồm trường hợp biên FPG <= 63 -> HOMA_B = NaN) & bảo toàn NLR
    df = build_v3_feature_dataframe(
        {
            "RIDAGEYR": 40,
            "RIAGENDR": 1,
            "BMXHT": 175.0,
            "BMXWT": 77.0,
            "BMXWAIST": 90.0,
            "SBP_mean": 120.0,
            "DBP_mean": 80.0,
            "FPG_bridged": 100.0,
            "TG_bridged": 150.0,
            "LBDHDD": 45.0,
            "LBXTC": 200.0,
            "INS_bridged": 10.0,
            "LBXSCR": 1.0,
            "NLR": 2.4,
        }
    )
    assert list(df.columns) == list(ALLOWED_FEATURES_V3_C)
    r = df.iloc[0]
    assert np.isclose(r["BMXBMI"], 77.0 / (1.75**2), atol=1e-3)
    assert np.isclose(r["WHtR"], 90.0 / 175.0, atol=1e-3)
    assert np.isclose(r["MAP"], 80.0 + 40.0 / 3.0, atol=1e-3)
    assert np.isfinite(r["eGFR_CKD_EPI_2021"])
    assert np.isfinite(r["TyG"])
    assert np.isclose(r["HOMA_IR"], 100.0 * 10.0 / 405.0, atol=1e-3)
    assert np.isfinite(r["HOMA_B"]) and int(r["homa_b_invalid_fpg_le63"]) == 0
    assert np.isclose(r["NLR"], 2.4, atol=1e-6)
    assert format_v3_feature_value("RIAGENDR", 1) == "Nam"
    assert format_v3_feature_value("LBXSCR", None) == "Chưa nhập"

    df_low = build_v3_feature_dataframe(
        {
            "RIDAGEYR": 30,
            "RIAGENDR": 2,
            "BMXHT": 160.0,
            "BMXWT": 52.0,
            "FPG_bridged": 60.0,
            "INS_bridged": 5.0,
        }
    )
    assert np.isnan(df_low.iloc[0]["HOMA_B"])
    assert int(df_low.iloc[0]["homa_b_invalid_fpg_le63"]) == 1


def test_apptest_v3_clinical_tab_prediction_and_exact_shap() -> None:
    from app.ui.v3_clinical import is_v3_bundle_available

    if not is_v3_bundle_available():
        return

    expected = [
        ("Lâm sàng: Đường huyết bình thường", 0),
        ("Lâm sàng: Nguy cơ tiền tiểu đường", 1),
        ("Lâm sàng: Nguy cơ tiểu đường ẩn", 2),
    ]
    for idx, (sample_name, exp_cls) in enumerate(expected):
        at = AppTest.from_file(APP_PATH, default_timeout=45).run()
        assert not at.exception
        next(b for b in at.button if b.label == "Bắt đầu đánh giá sức khỏe").click().run()
        assert not at.exception

        next(b for b in at.button if b.label == sample_name).click().run()
        assert not at.exception
        assert at.session_state["v3_active_sample_name"] == sample_name

        next(b for b in at.button if b.label == "Phân tích bằng Model V3").click().run()
        assert not at.exception
        assert at.session_state["active_result_model"] == "v3"
        pred = at.session_state["v3_cached_pred"]
        assert pred is not None
        assert pred["predicted_class"] == exp_cls
        assert np.isclose(sum(pred["probabilities"]), 1.0, atol=1e-6)

        if idx == 1:
            # Kiểm tra SHAP chính xác trên 48 boosters + bật Dark Mode ngay trên Kết quả V3
            next(
                b for b in at.button if b.label == "Tính giải thích SHAP chính xác (~1 giây)"
            ).click().run()
            assert not at.exception
            shap_res = at.session_state["v3_cached_shap"]
            assert shap_res is not None
            assert float(shap_res["additivity_error"]) < 1e-4

            at.button(key="global_theme_toggle_btn").click().run()
            assert not at.exception
            assert at.session_state["theme_mode"] == "dark"
