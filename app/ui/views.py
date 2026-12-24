"""Các trang giao diện tiếng Việt cho GlucoLens: Trang chủ, Đánh giá, Kết quả, Giới thiệu."""

from __future__ import annotations

from html import escape
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from huggingface_hub.errors import (
    HfHubHTTPError,
    LocalEntryNotFoundError,
    XetDownloadError,
)

from app.ui.charts import (
    build_advanced_probability_and_score_chart,
    build_all_clusters_chart,
    build_plain_shap_chart,
    build_shap_drivers_table,
    render_technical_waterfall_figure,
)
from app.ui.components import (
    open_quick_guide_dialog,
    open_reset_confirm_dialog,
    render_bmi_calculator_card,
    render_callout,
    render_data_table_html,
    render_disclaimer_banner,
    render_page_header,
    render_probability_bars_html,
    render_question_control,
    render_step_progress,
)
from app.ui.content import (
    AGE_GROUP_PLAIN,
    BMI_CATEGORY_PLAIN,
    CLASS_META,
    EXAMPLE_PROFILE_DESCRIPTIONS,
    EXAMPLE_PROFILES,
    FEATURE_NAMES,
    QUESTIONS,
    REVIEW_STEP_INDEX,
    STEP_SHORT_TITLES,
    STEP_TITLES,
    STEPS,
    format_feature_value,
    localize_cluster_profile,
)
from app.ui.state import (
    apply_section_shortcut,
    completion_counts,
    has_any_progress,
    load_sample_profile,
    load_v3_sample_profile,
    reset_v3_assessment,
    run_prediction,
    step_completion_counts,
    validate_raw_inputs,
    validate_step,
)
from app.ui.theme import get_active_theme_mode, get_glucolens_icon_data_uri
from app.ui.v3_clinical import (
    V3_DERIVED_COLS,
    V3_EDUCATION_LABELS,
    V3_ETHNICITY_LABELS,
    V3_EXAMPLE_DESCRIPTIONS,
    V3_EXAMPLE_PROFILES,
    V3_FEATURE_NAMES,
    V3_SEX_LABELS,
    V3_SMOKE_FREQ_LABELS,
    V3_UNIT_MGDL,
    V3_UNIT_MMOLL,
    V3_YES_NO,
    build_v3_feature_dataframe,
    convert_display_to_nhanes,
    convert_nhanes_to_display,
    format_v3_feature_value,
    get_display_unit,
    get_v3_bundle_repo_id,
    is_v3_bundle_available,
    is_v3_bundle_local,
    load_v3_benchmark_summary,
    load_v3_bundle,
    run_v3_prediction,
    run_v3_shap_explanation,
    validate_v3_inputs,
)
from data_mining.bundle_v2 import BundleIntegrityError
from data_mining.config import CLASS_IDS
from data_mining.nhanes_clinical_v3 import ALLOWED_FEATURES_V3_C

_SECTION_SHORTCUTS: dict[str, tuple[str, dict[str, int | float], str]] = {
    "medical": (
        "Chưa mắc bệnh nền & đã kiểm tra cholesterol",
        {
            "HighBP": 0,
            "HighChol": 0,
            "CholCheck": 1,
            "Stroke": 0,
            "HeartDiseaseorAttack": 0,
        },
        "Đã điền nhanh mục Tiền sử y tế (có thể chỉnh từng câu bên dưới).",
    ),
    "lifestyle": (
        "Lối sống lành mạnh (vận động, không hút thuốc, ăn rau quả)",
        {
            "Smoker": 0,
            "PhysActivity": 1,
            "Fruits": 1,
            "Veggies": 1,
            "HvyAlcoholConsump": 0,
        },
        "Đã điền nhanh mục Lối sống (có thể chỉnh từng câu bên dưới).",
    ),
    "general": (
        "0 ngày sức khỏe kém (thể chất & tinh thần)",
        {"MentHlth": 0, "PhysHlth": 0},
        "Đã điền 0 ngày cho cả tinh thần và thể chất.",
    ),
    "access": (
        "Có bảo hiểm y tế, không gặp rào cản chi phí",
        {"AnyHealthcare": 1, "NoDocbcCost": 0},
        "Đã điền nhanh mục Tiếp cận y tế.",
    ),
}


def _render_section_shortcut(step_key: str) -> None:
    if step_key not in _SECTION_SHORTCUTS:
        return
    btn_label, updates, toast_msg = _SECTION_SHORTCUTS[step_key]
    with st.container(border=True, key=f"card-shortcut-{step_key}"):
        s_l, s_r = st.columns([1.15, 1.35], vertical_alignment="center")
        with s_l:
            st.caption("Điền nhanh 1 chạm (tùy chọn — bạn có thể sửa lại bất kỳ câu nào):")
        with s_r:
            if st.button(
                btn_label,
                key=f"shortcut_btn_{step_key}",
                icon=":material/bolt:",
                width="stretch",
            ):
                apply_section_shortcut(updates)
                st.toast(toast_msg, icon=":material/check:")
                st.rerun()
    st.space("small")


def _render_questions_for_step(step_key: str, cols: tuple[str, ...], errs: dict[str, str]) -> None:
    """Bố trí câu hỏi gọn gàng theo lưới 2 cột (giữ nguyên thứ tự widget chuẩn)."""
    if step_key == "body":
        b_l, b_r = st.columns([1.0, 1.25], gap="large")
        with b_l:
            render_question_control("BMI", field_error=errs.get("BMI"))
        with b_r:
            render_bmi_calculator_card()
        return

    _render_section_shortcut(step_key)

    for start_idx in range(0, len(cols), 2):
        pair = cols[start_idx : start_idx + 2]
        if len(pair) == 2:
            ui_l, ui_r = st.columns(2, gap="medium")
            with ui_l:
                render_question_control(pair[0], field_error=errs.get(pair[0]))
            with ui_r:
                render_question_control(pair[1], field_error=errs.get(pair[1]))
        else:
            render_question_control(pair[0], field_error=errs.get(pair[0]))


def render_home_view(
    pages: dict[str, st.Page],
    cohort_baselines: dict[str, float],
    bundle: dict[str, Any],
    cluster_model: Any,
) -> None:
    """Hiển thị Trang chủ GlucoLens (bảng màu IAI) với nút CTA chính và 3 hồ sơ thử nhanh."""
    total_n = int(cohort_baselines.get("total_n", 0))
    survey_total = total_n if total_n > 0 else 202944
    n_classes_share = {
        0: float(cohort_baselines.get("pct_no_diabetes", 84.24)),
        1: float(cohort_baselines.get("pct_prediabetes", 1.83)),
        2: float(cohort_baselines.get("pct_diabetes", 13.93)),
    }
    logo_uri = get_glucolens_icon_data_uri()
    logo_img = f'<img src="{logo_uri}" alt="Logo GlucoLens" />' if logo_uri else ""

    answered, total = completion_counts(st.session_state["answers"])
    has_result = st.session_state.get("submitted_answers") is not None

    hero_l, hero_r = st.columns([1.35, 1.0], gap="large")
    with hero_l, st.container(border=True, key="card-iai-hero"):
        st.html(
            f'<div class="gl-hero-brand">'
            f"{logo_img}"
            f'<div><div class="gl-hero-brand-name">GlucoLens</div>'
            f'<div class="gl-hero-brand-sub">Khám phá Nguy cơ Tiểu đường · CDC BRFSS 2015</div></div>'
            f"</div>"
            f'<h1 class="gl-h1">Đánh giá yếu tố nguy cơ tiểu đường trong 2 phút</h1>'
            f'<p class="gl-lead">Trả lời 21 câu hỏi gần gũi về sức khỏe và thói quen hằng ngày để '
            f"đối chiếu hồ sơ của bạn với khảo sát CDC BRFSS 2015, kèm giải thích rõ từng yếu tố "
            f"tác động bằng biểu đồ SHAP.</p>"
            f'<div class="gl-stats">'
            f'<div class="gl-stat"><strong>253.680</strong><span>mẫu khảo sát CDC</span></div>'
            f'<div class="gl-stat"><strong>21 câu hỏi</strong><span>6 mục ngắn gọn</span></div>'
            f'<div class="gl-stat"><strong>3 nhóm</strong><span>Không bệnh · Tiền · ĐTĐ</span></div>'
            f"</div>"
        )
        st.space("medium")
        c_cta1, c_cta2 = st.columns([1.35, 1.0], vertical_alignment="center")
        with c_cta1:
            if has_result:
                cta_lbl = "Xem kết quả gần nhất"
                target = pages["results"]
            elif answered > 0:
                cta_lbl = f"Tiếp tục đánh giá ({answered}/{total})"
                target = pages["assessment"]
            else:
                cta_lbl = "Bắt đầu đánh giá sức khỏe"
                target = pages["assessment"]
            if st.button(
                cta_lbl,
                key="home_primary_cta",
                type="primary",
                icon=":material/arrow_forward:",
                width="stretch",
            ):
                st.switch_page(target)
        with c_cta2:
            sec_lbl = "Chỉnh sửa câu trả lời" if has_result else "Cách hoạt động"
            if st.button(
                sec_lbl,
                key="home_secondary_cta",
                icon=":material/edit_note:" if has_result else ":material/help:",
                width="stretch",
            ):
                if has_result:
                    st.switch_page(pages["assessment"])
                else:
                    open_quick_guide_dialog()

        if st.button(
            "Giới thiệu & Giới hạn",
            key="home_about_cta",
            type="tertiary",
            icon=":material/info:",
        ):
            st.switch_page(pages["about"])

    with hero_r, st.container(border=True, key="card-home-samples"):
        st.markdown('<h2 class="gl-h2">Thử nhanh hồ sơ mẫu (1 chạm)</h2>', unsafe_allow_html=True)
        st.caption("Không cần nhập thông tin cá nhân — chọn một hồ sơ mẫu để xem ngay kết quả.")
        for idx, s_name in enumerate(EXAMPLE_PROFILES):
            st.markdown(f"**{s_name}**")
            st.caption(EXAMPLE_PROFILE_DESCRIPTIONS[s_name])
            if st.button(
                "Xem thử hồ sơ này",
                key=f"home_load_sample_{idx}",
                icon=":material/play_arrow:",
                width="stretch",
            ):
                load_sample_profile(s_name)
                _, _, vdf = validate_raw_inputs(st.session_state["submitted_answers"])
                assert vdf is not None
                _ = run_prediction(bundle, cluster_model, vdf)
                st.toast(f"Đã nạp hồ sơ mẫu: {s_name}", icon=":material/check_circle:")
                st.switch_page(pages["results"])
            if idx < len(EXAMPLE_PROFILES) - 1:
                st.space("xsmall")

    st.space("medium")
    render_disclaimer_banner()

    st.space("medium")
    st.markdown('<h2 class="gl-h2">Ba nhóm kết quả dự đoán</h2>', unsafe_allow_html=True)
    st.caption(
        "Mô hình ước lượng mức độ tương đồng với ba nhóm trong khảo sát CDC "
        f"(tập huấn luyện: n = {survey_total:,} người trưởng thành)."
    )
    cat_cols = st.columns(3, gap="medium")
    for cls_id, col in zip(CLASS_IDS, cat_cols):
        meta = CLASS_META[cls_id]
        share = n_classes_share[cls_id]
        with col:
            st.html(
                f'<article class="gl-tile gl-tile-accent gl-tone-{meta.tone}">'
                f'<span class="gl-badge gl-tone gl-tone-{meta.tone}">'
                f"Nhóm {cls_id} · ~{share:.1f}% khảo sát</span>"
                f'<h3 class="gl-h3" style="margin-top:10px;">{escape(meta.label)}</h3>'
                f"<p>{escape(meta.meaning)}</p>"
                f"</article>"
            )

    st.space("medium")
    st.markdown('<h2 class="gl-h2">Quy trình 3 bước đơn giản</h2>', unsafe_allow_html=True)
    how_cols = st.columns(3, gap="medium")
    steps_copy = (
        (
            "1",
            "Điền 6 mục câu hỏi ngắn",
            "Thông tin cá nhân, BMI, tiền sử y tế, lối sống, sức khỏe chung và tiếp cận y tế — có nút điền nhanh từng mục.",
        ),
        (
            "2",
            "Đối chiếu với mô hình ML",
            "Mô hình tăng cường độ dốc (GBDT) phân tích đủ 21 biến và tính xác suất cho cả ba nhóm.",
        ),
        (
            "3",
            "Hiểu rõ lý do & hồ sơ",
            "Biểu đồ SHAP chỉ ra yếu tố kéo xác suất tăng/giảm và đối sánh với 6 nhóm hồ sơ sức khỏe khảo sát.",
        ),
    )
    for (num, heading, body), col in zip(steps_copy, how_cols):
        with col:
            st.html(
                f'<article class="gl-tile">'
                f'<div class="gl-step-num">{num}</div>'
                f'<h3 class="gl-h3">{escape(heading)}</h3>'
                f"<p>{escape(body)}</p>"
                f"</article>"
            )


def _submit_assessment(
    bundle: dict[str, Any],
    cluster_model: Any,
    pages: dict[str, st.Page],
) -> None:
    answers = st.session_state["answers"]
    is_valid, errs, vdf = validate_raw_inputs(answers)
    if not is_valid or vdf is None:
        st.session_state["show_step_errors"] = True
        render_callout(
            "Vui lòng hoàn thành các câu hỏi bắt buộc",
            f"Còn {len(errs)} câu chưa có giá trị hợp lệ trước khi xem kết quả.",
            tone="danger",
        )
        return

    with st.spinner("Đang phân tích hồ sơ sức khỏe và tạo giải thích SHAP..."):
        st.session_state["submitted_answers"] = dict(answers)
        st.session_state["active_result_model"] = "brfss"
        _ = run_prediction(bundle, cluster_model, vdf)
    st.toast("Hoàn tất đánh giá! Đang chuyển tới kết quả.", icon=":material/check_circle:")
    st.switch_page(pages["results"])


def _render_review_step(
    bundle: dict[str, Any],
    cluster_model: Any,
    pages: dict[str, st.Page],
) -> None:
    answers = st.session_state["answers"]
    answered, total = completion_counts(answers)

    with st.container(border=True, key="card-review-summary"):
        st.markdown("### Xem lại câu trả lời của bạn")
        st.caption(
            f"Đã trả lời {answered}/{total} câu hỏi. Nhấn Sửa ở bất kỳ mục nào để cập nhật "
            "mà không làm mất các mục còn lại."
        )

        if answered < total:
            render_callout(
                "Một số câu hỏi chưa được trả lời",
                f"Vui lòng bổ sung {total - answered} câu còn thiếu trước khi gửi đánh giá.",
                tone="warning",
            )
            st.space("small")

        for pair_start in range(0, len(STEPS), 2):
            cols = st.columns(2, gap="medium")
            for offset, ui_col in enumerate(cols):
                idx = pair_start + offset
                if idx >= len(STEPS):
                    continue
                step = STEPS[idx]
                s_done, s_tot = step_completion_counts(idx, answers)
                with ui_col, st.container(border=True, key=f"card-flat-rev-{idx}"):
                    h1, h2 = st.columns([2.1, 1.0], vertical_alignment="center")
                    with h1:
                        badge_color = "green" if s_done == s_tot else "orange"
                        st.markdown(f"**{idx + 1}. {step.title}**")
                        st.badge(f"{s_done}/{s_tot} câu", color=badge_color)
                    with h2:
                        if st.button(
                            "Sửa",
                            key=f"rev_edit_{idx}",
                            icon=":material/edit:",
                            width="stretch",
                        ):
                            st.session_state["current_step"] = idx
                            st.session_state["show_step_errors"] = False
                            st.rerun()

                    dl_rows: list[str] = []
                    for col_name in step.cols:
                        val = answers.get(col_name)
                        missing_cls = ' class="missing"' if val is None else ""
                        display_val = format_feature_value(col_name, val)
                        dl_rows.append(
                            f"<dt>{escape(QUESTIONS[col_name].short)}</dt>"
                            f"<dd{missing_cls}>{escape(display_val)}</dd>"
                        )
                    st.html(f'<dl class="gl-review">{"".join(dl_rows)}</dl>')

        st.space("medium")
        nav_l, nav_r = st.columns([1.0, 1.5], vertical_alignment="center")
        with nav_l:
            if st.button(
                "Quay lại Tiếp cận y tế",
                key="btn_back_from_review",
                icon=":material/arrow_back:",
                width="stretch",
            ):
                st.session_state["current_step"] = REVIEW_STEP_INDEX - 1
                st.session_state["show_step_errors"] = False
                st.rerun()
        with nav_r:
            if st.button(
                "Xem kết quả dự đoán",
                key="btn_submit_review",
                type="primary",
                icon=":material/analytics:",
                width="stretch",
            ):
                _submit_assessment(bundle, cluster_model, pages)


def _v3_sync_num(col: str) -> None:
    unit_mode = str(st.session_state.get("v3_lab_unit", V3_UNIT_MGDL))
    raw_val = st.session_state.get(f"v3w_{col}")
    v3_ans = st.session_state["v3_answers"]
    if raw_val is None:
        v3_ans.pop(col, None)
    else:
        nhanes_val = convert_display_to_nhanes(col, float(raw_val), unit_mode)
        if nhanes_val is None:
            v3_ans.pop(col, None)
        else:
            v3_ans[col] = nhanes_val
    st.session_state["v3_active_sample_name"] = None
    st.session_state["v3_cached_shap_key"] = None
    st.session_state["v3_cached_shap"] = None


def _v3_sync_cat(col: str) -> None:
    raw_val = st.session_state.get(f"v3w_{col}")
    v3_ans = st.session_state["v3_answers"]
    if raw_val is None:
        v3_ans.pop(col, None)
    else:
        v3_ans[col] = float(raw_val)
    st.session_state["v3_active_sample_name"] = None
    st.session_state["v3_cached_shap_key"] = None
    st.session_state["v3_cached_shap"] = None


def _v3_on_unit_change() -> None:
    st.session_state["v3_lab_unit"] = st.session_state.get("v3_unit_radio", V3_UNIT_MGDL)
    # Xóa key widget để hiển thị lại theo đơn vị mới từ dict chuẩn v3_answers.
    for k in list(st.session_state.keys()):
        if str(k).startswith("v3w_"):
            del st.session_state[k]


def _v3_load_sample_cb(name: str) -> None:
    load_v3_sample_profile(name, V3_EXAMPLE_PROFILES[name])
    st.toast(f"Đã nạp hồ sơ mẫu V3: {name}", icon=":material/check:")


def _render_v3_num_input(
    col: str,
    unit_mode: str,
    *,
    required: bool = False,
    step: float = 0.1,
    fmt: str = "%.1f",
    err: str | None = None,
) -> None:
    unit = get_display_unit(col, unit_mode)
    suffix = f" ({unit})" if unit else ""
    req_mark = " *" if required else ""
    label = f"{V3_FEATURE_NAMES[col]}{suffix}{req_mark}"
    wkey = f"v3w_{col}"
    stored = st.session_state["v3_answers"].get(col)
    st.session_state[wkey] = convert_nhanes_to_display(
        col, None if stored is None else float(stored), unit_mode
    )
    st.number_input(
        label,
        value=None,
        step=step,
        format=fmt,
        placeholder="Bắt buộc nhập" if required else "Tùy chọn (bỏ trống nếu chưa có)",
        key=wkey,
        on_change=_v3_sync_num,
        args=(col,),
    )
    if err:
        st.html(f'<div class="gl-field-error" role="alert"><span>{escape(err)}</span></div>')


def _render_v3_select_input(
    col: str,
    options: dict[int, str],
    *,
    required: bool = False,
    err: str | None = None,
) -> None:
    req_mark = " *" if required else ""
    wkey = f"v3w_{col}"
    stored = st.session_state["v3_answers"].get(col)
    st.session_state[wkey] = None if stored is None else round(float(stored))
    st.selectbox(
        f"{V3_FEATURE_NAMES[col]}{req_mark}",
        options=list(options.keys()),
        index=None,
        placeholder="Chọn một mục..." if required else "Tùy chọn...",
        format_func=lambda k, m=options: m[k],
        key=wkey,
        on_change=_v3_sync_cat,
        args=(col,),
    )
    if err:
        st.html(f'<div class="gl-field-error" role="alert"><span>{escape(err)}</span></div>')


def _render_v3_assessment_tab(pages: dict[str, st.Page]) -> None:
    """Biểu mẫu nhập liệu lâm sàng Model V3-C (NHANES, 5 trường bắt buộc + chỉ số tùy chọn)."""
    if not is_v3_bundle_available():
        render_callout(
            "Chưa tìm thấy tệp mô hình V3-C",
            "Thư mục models/v3/v3_c_bundle/ hiện chưa sẵn sàng trên đĩa và tính năng tự động tải "
            "từ Hugging Face đang tắt (GLUCOLENS_V3_AUTO_DOWNLOAD=0).",
            tone="warning",
        )
        return

    if not is_v3_bundle_local():
        repo_id = get_v3_bundle_repo_id()
        render_callout(
            "Model V3-C sẽ tự động tải từ Hugging Face",
            f"Máy hiện chưa có đầy đủ tệp mô hình trong models/v3/v3_c_bundle/. "
            f"Khi phân tích lần đầu (hoặc khi nhấn nút bên dưới), ứng dụng sẽ tự động tải "
            f"từ {repo_id} (~90 MB) và xác minh checksum SHA-256 trước khi chạy.",
            tone="info",
        )
        if st.button(
            "Tải trước Model V3-C từ Hugging Face (~90 MB)",
            key="btn_v3_preload_hf",
            icon=":material/cloud_download:",
        ):
            try:
                load_v3_bundle()
                st.toast("Đã tải và xác minh Model V3-C thành công.")
                st.rerun()
            except (
                BundleIntegrityError,
                FileNotFoundError,
                HfHubHTTPError,
                LocalEntryNotFoundError,
                OSError,
                RuntimeError,
                ValueError,
                XetDownloadError,
            ) as exc:
                render_callout(
                    "Không thể tải Model V3-C từ Hugging Face",
                    f"Vui lòng kiểm tra kết nối mạng hoặc tải thủ công bằng lệnh "
                    f"`uv run python scripts/hf_v3_bundle.py download` ({exc}).",
                    tone="warning",
                )
        st.space("small")

    render_callout(
        "Chế độ Nghiên cứu · Model V3-C (NHANES · 48 bộ tăng cường GBDT)",
        "Ước lượng trạng thái HbA1c cho người ≥ 18 tuổi, nhịn ăn ≥ 8 giờ và chưa từng được bác sĩ "
        "chẩn đoán tiểu đường hay tiền tiểu đường. Không thay thế xét nghiệm HbA1c lâm sàng.",
        tone="info",
    )
    st.space("small")

    unit_mode = str(st.session_state.get("v3_lab_unit", V3_UNIT_MGDL))
    with st.container(border=True, key="card-flat-v3-bar"):
        u1, u2, u3 = st.columns([2.2, 1.15, 0.85], vertical_alignment="center")
        with u1:
            st.session_state["v3_unit_radio"] = unit_mode
            st.radio(
                "Đơn vị xét nghiệm",
                options=[V3_UNIT_MGDL, V3_UNIT_MMOLL],
                horizontal=True,
                key="v3_unit_radio",
                on_change=_v3_on_unit_change,
            )
        with u2, st.popover("Tải hồ sơ lâm sàng mẫu", icon=":material/biotech:", width="stretch"):
            st.caption("Chọn một trong 3 hồ sơ lâm sàng đã kiểm chứng trên Model V3-C:")
            for s_idx, s_name in enumerate(V3_EXAMPLE_PROFILES):
                st.caption(V3_EXAMPLE_DESCRIPTIONS[s_name])
                st.button(
                    s_name,
                    key=f"v3_sample_{s_idx}",
                    width="stretch",
                    on_click=_v3_load_sample_cb,
                    args=(s_name,),
                )
        with u3:
            st.button(
                "Xóa dữ liệu V3",
                key="btn_reset_v3",
                icon=":material/delete_outline:",
                width="stretch",
                on_click=reset_v3_assessment,
            )

    st.space("small")
    v3_ans = st.session_state["v3_answers"]
    errs: dict[str, str] = {}
    if st.session_state.get("v3_show_errors"):
        _, errs, _ = validate_v3_inputs(v3_ans)
        if errs:
            render_callout(
                "Vui lòng kiểm tra lại các chỉ số lâm sàng",
                f"Có {len(errs)} trường cần bổ sung hoặc nằm ngoài miền giá trị hợp lý.",
                tone="danger",
            )
            st.space("small")

    with st.container(border=True, key="card-v3-core-demo"):
        st.markdown("### 1. Nhân khẩu học & Nhân trắc")
        st.caption(
            "Các trường có dấu * là bắt buộc. Vòng eo giúp mô hình tính thêm WHtR và TyG×WHtR."
        )
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            _render_v3_num_input(
                "RIDAGEYR", unit_mode, required=True, step=1.0, fmt="%.0f", err=errs.get("RIDAGEYR")
            )
            _render_v3_num_input(
                "BMXHT", unit_mode, required=True, step=0.5, fmt="%.1f", err=errs.get("BMXHT")
            )
            _render_v3_num_input(
                "BMXWAIST",
                unit_mode,
                required=False,
                step=0.5,
                fmt="%.1f",
                err=errs.get("BMXWAIST"),
            )
        with c2:
            _render_v3_select_input(
                "RIAGENDR", V3_SEX_LABELS, required=True, err=errs.get("RIAGENDR")
            )
            _render_v3_num_input(
                "BMXWT", unit_mode, required=True, step=0.5, fmt="%.1f", err=errs.get("BMXWT")
            )

    st.space("small")
    with st.container(border=True, key="card-v3-core-glycemic"):
        st.markdown("### 2. Đường huyết & Mỡ máu lúc đói (nhịn ăn ≥ 8 giờ)")
        st.caption(
            "Chỉ bắt buộc Đường huyết đói (FPG). Bổ sung Triglyceride, HDL, Cholesterol toàn phần "
            "và Insulin sẽ tăng đáng kể độ tin cậy ước lượng."
        )
        g1, g2 = st.columns(2, gap="medium")
        with g1:
            _render_v3_num_input(
                "FPG_bridged",
                unit_mode,
                required=True,
                step=0.1 if unit_mode == V3_UNIT_MMOLL else 1.0,
                fmt="%.2f" if unit_mode == V3_UNIT_MMOLL else "%.1f",
                err=errs.get("FPG_bridged"),
            )
            _render_v3_num_input(
                "LBDHDD",
                unit_mode,
                step=0.1 if unit_mode == V3_UNIT_MMOLL else 1.0,
                fmt="%.2f" if unit_mode == V3_UNIT_MMOLL else "%.1f",
                err=errs.get("LBDHDD"),
            )
            _render_v3_num_input(
                "INS_bridged", unit_mode, step=0.1, fmt="%.2f", err=errs.get("INS_bridged")
            )
        with g2:
            _render_v3_num_input(
                "TG_bridged",
                unit_mode,
                step=0.1 if unit_mode == V3_UNIT_MMOLL else 1.0,
                fmt="%.2f" if unit_mode == V3_UNIT_MMOLL else "%.1f",
                err=errs.get("TG_bridged"),
            )
            _render_v3_num_input(
                "LBXTC",
                unit_mode,
                step=0.1 if unit_mode == V3_UNIT_MMOLL else 1.0,
                fmt="%.2f" if unit_mode == V3_UNIT_MMOLL else "%.1f",
                err=errs.get("LBXTC"),
            )

    st.space("small")
    with st.container(border=True, key="card-v3-core-bp"):
        st.markdown("### 3. Huyết áp & Tiền sử cơ bản (tùy chọn)")
        b1, b2 = st.columns(2, gap="medium")
        with b1:
            _render_v3_num_input(
                "SBP_mean", unit_mode, step=1.0, fmt="%.0f", err=errs.get("SBP_mean")
            )
            _render_v3_select_input("BPQ020", V3_YES_NO, err=errs.get("BPQ020"))
            _render_v3_select_input("SMQ020", V3_YES_NO, err=errs.get("SMQ020"))
        with b2:
            _render_v3_num_input(
                "DBP_mean", unit_mode, step=1.0, fmt="%.0f", err=errs.get("DBP_mean")
            )
            _render_v3_select_input("BPQ080", V3_YES_NO, err=errs.get("BPQ080"))
            _render_v3_num_input(
                "SLQ_sleep_hrs", unit_mode, step=0.5, fmt="%.1f", err=errs.get("SLQ_sleep_hrs")
            )

    st.space("small")
    biopro_cols = (
        "LBXSCR",
        "LBXSATSI",
        "LBXSASSI",
        "LBXSGTSI",
        "LBXSUA",
        "LBXSAL",
        "LBXSTB",
        "LBXSBU",
        "LBXSGB",
        "LBXSTP",
        "LBXSC3SI",
        "LBXSKSI",
        "LBXSNASI",
        "LBXSCLSI",
        "LBXSPH",
        "LBXSCA",
    )
    with st.expander("Sinh hóa gan – thận – điện giải (tùy chọn · 16 chỉ số)", expanded=False):
        st.caption(
            "Các trường bỏ trống sẽ được Model V3-C xử lý tự nhiên bằng cơ chế NaN của cây GBDT "
            "(không tự động điền giá trị giả)."
        )
        for i in range(0, len(biopro_cols), 2):
            ec1, ec2 = st.columns(2, gap="medium")
            with ec1:
                _render_v3_num_input(
                    biopro_cols[i], unit_mode, step=0.1, fmt="%.2f", err=errs.get(biopro_cols[i])
                )
            if i + 1 < len(biopro_cols):
                with ec2:
                    _render_v3_num_input(
                        biopro_cols[i + 1],
                        unit_mode,
                        step=0.1,
                        fmt="%.2f",
                        err=errs.get(biopro_cols[i + 1]),
                    )

    cbc_cols = (
        "LBXWBCSI",
        "LBXRBCSI",
        "LBXHGB",
        "LBXHCT",
        "LBXMCVSI",
        "LBXMCHSI",
        "LBXMC",
        "LBXRDW",
        "LBXPLTSI",
        "NLR",
    )
    with st.expander("Công thức máu CBC (tùy chọn · 10 chỉ số)", expanded=False):
        for i in range(0, len(cbc_cols), 2):
            cc1, cc2 = st.columns(2, gap="medium")
            with cc1:
                _render_v3_num_input(
                    cbc_cols[i], unit_mode, step=0.1, fmt="%.2f", err=errs.get(cbc_cols[i])
                )
            if i + 1 < len(cbc_cols):
                with cc2:
                    _render_v3_num_input(
                        cbc_cols[i + 1],
                        unit_mode,
                        step=0.1,
                        fmt="%.2f",
                        err=errs.get(cbc_cols[i + 1]),
                    )

    with st.expander("Thông tin nhân khẩu bổ sung NHANES (tùy chọn)", expanded=False):
        dc1, dc2 = st.columns(2, gap="medium")
        with dc1:
            _render_v3_select_input("DMDEDUC2", V3_EDUCATION_LABELS, err=errs.get("DMDEDUC2"))
            _render_v3_select_input("RIDRETH1", V3_ETHNICITY_LABELS, err=errs.get("RIDRETH1"))
        with dc2:
            _render_v3_num_input(
                "INDFMPIR", unit_mode, step=0.1, fmt="%.2f", err=errs.get("INDFMPIR")
            )
            _render_v3_select_input("SMQ040", V3_SMOKE_FREQ_LABELS, err=errs.get("SMQ040"))

    # Thanh xem trước các chỉ số phái sinh tự tính theo thời gian thực
    preview_df = build_v3_feature_dataframe(v3_ans)
    pr = preview_df.iloc[0]
    preview_items = [
        ("BMI", pr["BMXBMI"], "kg/m²"),
        ("WHtR", pr["WHtR"], ""),
        ("MAP", pr["MAP"], "mmHg"),
        ("TyG", pr["TyG"], ""),
        ("Non-HDL", pr["Non_HDL"], "mg/dL"),
        ("eGFR", pr["eGFR_CKD_EPI_2021"], "mL/phút"),
    ]
    valid_previews = [
        f'<div class="gl-kpi"><div class="k">{escape(lbl)}</div>'
        f'<div class="v">{float(val):.2f}{(" " + unit) if unit else ""}</div></div>'
        for lbl, val, unit in preview_items
        if np.isfinite(float(val))
    ]
    if valid_previews:
        st.space("small")
        st.caption("Chỉ số sinh hóa tự động tính từ dữ liệu bạn vừa nhập:")
        st.html(f'<section class="gl-kpis">{"".join(valid_previews)}</section>')

    st.space("medium")
    if st.button(
        "Phân tích bằng Model V3",
        key="btn_submit_v3",
        type="primary",
        icon=":material/biotech:",
        width="stretch",
    ):
        ok, _v_errs, v3_df = validate_v3_inputs(st.session_state["v3_answers"])
        if not ok or v3_df is None:
            st.session_state["v3_show_errors"] = True
            st.rerun()
        with st.spinner("Đang suy luận trên Model V3-C (48 cây GBDT)..."):
            st.session_state["v3_submitted_answers"] = dict(st.session_state["v3_answers"])
            st.session_state["active_result_model"] = "v3"
            _ = run_v3_prediction(v3_df)
        st.toast("Hoàn tất phân tích Model V3-C!", icon=":material/check_circle:")
        st.switch_page(pages["results"])


def _render_brfss_assessment_tab(
    pages: dict[str, st.Page],
    bundle: dict[str, Any],
    cluster_model: Any,
) -> None:
    """Biểu mẫu khảo sát bảng hỏi BRFSS 2015 (V1/V2) giữ nguyên toàn bộ luồng hiện có."""
    answers = st.session_state["answers"]
    answered, total = completion_counts(answers)

    with st.container(border=True, key="card-flat-assess-bar"):
        t1, t2, t3, t4 = st.columns([1.65, 1.55, 1.0, 0.85], vertical_alignment="center")
        with t1:
            st.markdown(f"**Tiến độ:** {answered}/{total} câu hỏi")
            st.progress(answered / total)
        with t2:
            mode = st.segmented_control(
                "Chế độ hiển thị",
                options=["Theo từng bước", "Tất cả các mục"],
                key="form_mode",
                label_visibility="collapsed",
            )
            if mode is None:
                st.session_state["form_mode"] = "Theo từng bước"
        with t3, st.popover("Tải mẫu", icon=":material/person_add:", width="stretch"):
            st.caption("Điền nhanh toàn bộ biểu mẫu bằng hồ sơ mẫu:")
            for s_idx, s_name in enumerate(EXAMPLE_PROFILES):
                if st.button(s_name, key=f"assess_sample_{s_idx}", width="stretch"):
                    load_sample_profile(s_name)
                    st.session_state["current_step"] = 0
                    st.toast(f"Đã nạp hồ sơ '{s_name}'.", icon=":material/check:")
                    st.rerun()
        with t4:
            if st.button(
                "Xóa",
                key="btn_open_reset_assess",
                icon=":material/delete_outline:",
                disabled=not has_any_progress(),
                width="stretch",
            ):
                open_reset_confirm_dialog()

    st.space("small")

    if st.session_state.get("form_mode") == "Tất cả các mục":
        if answered == total:
            if st.button(
                "Xem kết quả dự đoán",
                key="btn_submit_all_top",
                type="primary",
                icon=":material/analytics:",
                width="stretch",
            ):
                _submit_assessment(bundle, cluster_model, pages)
            st.space("small")

        st.caption("Tất cả 6 mục hiển thị bên dưới. Mở từng mục để xem hoặc chỉnh sửa nhanh.")
        show_errs = bool(st.session_state.get("show_step_errors"))
        for idx, step in enumerate(STEPS):
            s_done, s_tot = step_completion_counts(idx, answers)
            step_errs = validate_step(idx, answers) if show_errs else {}
            with st.expander(
                f"{idx + 1}. {step.title}  ·  {s_done}/{s_tot} câu",
                expanded=(idx == 0 or bool(step_errs)),
            ):
                st.caption(step.description)
                _render_questions_for_step(step.key, step.cols, step_errs)

        st.space("medium")
        if st.button(
            "Xem kết quả dự đoán",
            key="btn_submit_all_sections",
            type="primary",
            icon=":material/analytics:",
            width="stretch",
        ):
            _submit_assessment(bundle, cluster_model, pages)
        return

    current_step = int(st.session_state.get("current_step", 0))
    current_step = max(0, min(current_step, REVIEW_STEP_INDEX))
    st.session_state["current_step"] = current_step

    render_step_progress(current_step, answers)

    with st.container(horizontal=True, wrap=True, gap="small", key="step-jump-bar"):
        for idx, short_title in enumerate(STEP_SHORT_TITLES):
            btn_type = "primary" if idx == current_step else "secondary"
            if st.button(f"{idx + 1}. {short_title}", key=f"step_jump_{idx}", type=btn_type):
                st.session_state["current_step"] = idx
                st.session_state["show_step_errors"] = False
                st.rerun()

    st.space("small")

    if current_step == REVIEW_STEP_INDEX:
        _render_review_step(bundle, cluster_model, pages)
        return

    step = STEPS[current_step]
    step_errs = (
        validate_step(current_step, answers) if st.session_state.get("show_step_errors") else {}
    )

    with st.container(border=True, key=f"card-step-{step.key}"):
        st.markdown(f"### {current_step + 1}. {step.title}")
        st.caption(f"{step.description} Các câu có dấu * là bắt buộc.")

        if step_errs:
            render_callout(
                "Vui lòng bổ sung các câu còn thiếu",
                f"Còn {len(step_errs)} mục trong bước này cần hoàn thiện trước khi đi tiếp.",
                tone="danger",
            )
            st.space("small")

        _render_questions_for_step(step.key, step.cols, step_errs)

        st.space("medium")
        if current_step == REVIEW_STEP_INDEX - 1 and answered == total:
            nav_l, nav_mid, nav_r = st.columns([0.9, 1.15, 1.25], vertical_alignment="center")
            with nav_l:
                if st.button(
                    "Bước trước",
                    key=f"btn_prev_{current_step}",
                    icon=":material/arrow_back:",
                    width="stretch",
                ):
                    st.session_state["show_step_errors"] = False
                    st.session_state["current_step"] = current_step - 1
                    st.rerun()
            with nav_mid:
                if st.button(
                    f"Tiếp: {STEP_TITLES[current_step + 1]}",
                    key=f"btn_next_{current_step}",
                    icon=":material/checklist:",
                    width="stretch",
                ):
                    st.session_state["show_step_errors"] = False
                    st.session_state["current_step"] = current_step + 1
                    st.rerun()
            with nav_r:
                if st.button(
                    "Xem kết quả dự đoán",
                    key="btn_quick_submit_step5",
                    type="primary",
                    icon=":material/analytics:",
                    width="stretch",
                ):
                    _submit_assessment(bundle, cluster_model, pages)
        else:
            nav_l, nav_r = st.columns([1.0, 1.4], vertical_alignment="center")
            with nav_l:
                back_lbl = "Quay về Trang chủ" if current_step == 0 else "Bước trước"
                if st.button(
                    back_lbl,
                    key=f"btn_prev_{current_step}",
                    icon=":material/arrow_back:",
                    width="stretch",
                ):
                    st.session_state["show_step_errors"] = False
                    if current_step == 0:
                        st.switch_page(pages["home"])
                    else:
                        st.session_state["current_step"] = current_step - 1
                        st.rerun()
            with nav_r:
                if st.button(
                    f"Tiếp: {STEP_TITLES[current_step + 1]}",
                    key=f"btn_next_{current_step}",
                    type="primary",
                    icon=":material/arrow_forward:",
                    width="stretch",
                ):
                    errs_now = validate_step(current_step, st.session_state["answers"])
                    if errs_now:
                        st.session_state["show_step_errors"] = True
                        st.rerun()
                    else:
                        st.session_state["show_step_errors"] = False
                        st.session_state["current_step"] = current_step + 1
                        st.rerun()


def render_assessment_view(
    pages: dict[str, st.Page],
    bundle: dict[str, Any],
    cluster_model: Any,
) -> None:
    """Trang Đánh giá sức khỏe gồm 2 tab: Khảo sát BRFSS (V1/V2) và Xét nghiệm NHANES (Model V3)."""
    render_page_header(
        "Đánh giá sức khỏe",
        "Chọn mô hình đánh giá phù hợp với dữ liệu bạn có",
        "Dùng bảng hỏi đời thường BRFSS (không cần xét nghiệm máu) hoặc nhập chỉ số xét nghiệm lâm sàng cho Model V3-C.",
    )
    tab_brfss, tab_v3 = st.tabs(
        [
            "Khảo sát bảng hỏi (BRFSS · V1/V2)",
            "Xét nghiệm lâm sàng (NHANES · Model V3)",
        ]
    )
    with tab_brfss:
        _render_brfss_assessment_tab(pages, bundle, cluster_model)
    with tab_v3:
        _render_v3_assessment_tab(pages)


def _render_v3_results_view(
    pages: dict[str, st.Page],
    v3_submitted: dict[str, Any],
) -> None:
    """Hiển thị kết quả sàng lọc, phân luồng S2, SHAP theo yêu cầu và chỉ số sinh hóa V3-C."""
    theme_mode = get_active_theme_mode()
    if not is_v3_bundle_available():
        render_callout(
            "Không tìm thấy tệp mô hình V3-C",
            "Vui lòng đảm bảo thư mục models/v3/v3_c_bundle/ đầy đủ trước khi xem kết quả.",
            tone="warning",
        )
        return

    ok, errs, v3_df = validate_v3_inputs(v3_submitted)
    if not ok or v3_df is None:
        render_callout(
            "Dữ liệu V3 đã gửi cần kiểm tra lại", "; ".join(errs.values()), tone="danger"
        )
        if st.button("Quay về nhập liệu Model V3", type="primary", key="btn_v3_back_err"):
            st.switch_page(pages["assessment"])
        return

    try:
        pred = run_v3_prediction(v3_df)
    except (
        BundleIntegrityError,
        FileNotFoundError,
        HfHubHTTPError,
        LocalEntryNotFoundError,
        OSError,
        RuntimeError,
        ValueError,
        XetDownloadError,
    ) as exc:
        render_callout(
            "Không thể nạp hoặc tải Model V3-C",
            "Vui lòng kiểm tra kết nối mạng hoặc tải thủ công bằng lệnh "
            f"`uv run python scripts/hf_v3_bundle.py download` ({exc}).",
            tone="warning",
        )
        if st.button("Quay về nhập liệu Model V3", type="primary", key="btn_v3_back_load_err"):
            st.switch_page(pages["assessment"])
        return
    probs: list[float] = pred["probabilities"]
    pred_cls = int(pred["predicted_class"])
    highest_prob_cls = int(np.argmax(probs))
    meta = CLASS_META[pred_cls]
    row = v3_df.iloc[0]

    render_page_header(
        "Kết quả Model V3-C · NHANES",
        "Ước lượng trạng thái HbA1c từ hồ sơ lâm sàng",
        f"Sử dụng 5-Fold Calibrated Committee ({pred['n_active_boosters']} cây GBDT, "
        f"{pred['n_entered_features']}/{len(ALLOWED_FEATURES_V3_C)} đặc trưng có giá trị).",
    )

    act_l, act_m, act_r = st.columns([1.8, 1.0, 1.0], vertical_alignment="center")
    with act_l:
        s_name = st.session_state.get("v3_active_sample_name")
        if s_name:
            st.badge(f"Hồ sơ mẫu: {s_name}", icon=":material/biotech:", color="blue")
        else:
            st.badge(
                "Hồ sơ xét nghiệm tự nhập · V3-C", icon=":material/check_circle:", color="green"
            )
    with act_m:
        if st.button(
            "Chỉnh sửa chỉ số V3",
            key="res_edit_v3",
            icon=":material/edit:",
            width="stretch",
        ):
            st.switch_page(pages["assessment"])
    with act_r:
        st.button(
            "Xóa kết quả V3",
            key="res_clear_v3",
            icon=":material/delete_outline:",
            width="stretch",
            on_click=reset_v3_assessment,
        )

    st.space("small")
    render_callout(
        "Chế độ Nghiên cứu · Không thay thế chẩn đoán lâm sàng",
        "Model V3-C được huấn luyện trên quần thể người trưởng thành Hoa Kỳ nhịn ăn ≥ 8 giờ, chưa từng "
        "chẩn đoán tiểu đường/tiền tiểu đường (NHANES 2005–2020). Chỉ xét nghiệm HbA1c trực tiếp "
        "do bác sĩ chỉ định mới xác nhận chẩn đoán.",
        tone="info",
    )
    st.space("medium")

    with st.container(border=True, key="card-verdict"):
        col_hero, col_probs = st.columns([1.05, 1.15], gap="large")
        with col_hero:
            st.html(
                f'<div class="gl-result gl-tone-{meta.tone}">'
                f'<div class="gl-kicker">Nhóm sàng lọc V3-C · Lớp {pred_cls}</div>'
                f'<div class="gl-result-top">'
                f'<div class="gl-result-icon" aria-hidden="true">{pred_cls}</div>'
                f'<div class="gl-result-label">{escape(meta.label)}</div>'
                f"</div>"
                f"<p><strong>{escape(meta.summary)}</strong></p>"
                f"<p>{escape(meta.meaning)}</p>"
                f"</div>"
            )
            if pred_cls != highest_prob_cls:
                st.caption(
                    f"Hiển thị Lớp {pred_cls} do quy tắc hệ số tối ưu Macro-F1 "
                    f"({[round(m, 2) for m in pred['multipliers']]})."
                )
        with col_probs:
            st.markdown("### Phân bố xác suất hiệu chuẩn (3 nhóm HbA1c)")
            render_probability_bars_html(probs, pred_cls)
            st.space("small")
            margin = float(pred["simplex_margin"])
            tau_ref = float(pred["tau_ref"])
            if pred["refer_flag"]:
                render_callout(
                    "Vùng ranh giới — Nên xét nghiệm HbA1c trực tiếp",
                    f"Biên tin cậy Simplex Margin = {margin:.3f} < ngưỡng tham chiếu {tau_ref:.3f}. "
                    "Hồ sơ nằm gần ranh giới giữa hai nhóm nên cần kiểm chứng trực tiếp bằng xét nghiệm máu.",
                    tone="warning",
                )
            else:
                st.caption(
                    f"Phân luồng S2: Biên tin cậy Simplex Margin = **{margin:.3f}** "
                    f"(≥ ngưỡng `{tau_ref:.3f}` — nằm ngoài vùng biên nhạy cảm)."
                )

    st.space("small")
    fpg_mg = float(row["FPG_bridged"])
    fpg_mm = fpg_mg / 18.0182
    tyg_val = float(row["TyG"])
    bmi_val = float(row["BMXBMI"])
    whtr_val = float(row["WHtR"])
    sbp_val = float(row["SBP_mean"])
    dbp_val = float(row["DBP_mean"])
    egfr_val = float(row["eGFR_CKD_EPI_2021"])
    bp_txt = (
        f"{sbp_val:.0f}/{dbp_val:.0f} mmHg"
        if np.isfinite(sbp_val) and np.isfinite(dbp_val)
        else "Chưa nhập"
    )
    egfr_txt = f"eGFR: {egfr_val:.1f} mL/phút" if np.isfinite(egfr_val) else "Chưa nhập Creatinine"

    st.html(
        f'<section class="gl-kpis" aria-label="Tóm tắt chỉ số lâm sàng V3-C">'
        f'<div class="gl-kpi"><div class="k">Đường huyết đói (FPG)</div>'
        f'<div class="v">{fpg_mg:.1f} mg/dL</div>'
        f'<div class="h">Tương đương {fpg_mm:.2f} mmol/L</div></div>'
        f'<div class="gl-kpi"><div class="k">Chỉ số TyG</div>'
        f'<div class="v">{f"{tyg_val:.2f}" if np.isfinite(tyg_val) else "Chưa đủ TG"}</div>'
        f'<div class="h">ln(TG × FPG / 2)</div></div>'
        f'<div class="gl-kpi"><div class="k">BMI & Tỷ số eo / cao</div>'
        f'<div class="v">{f"{bmi_val:.1f} kg/m²" if np.isfinite(bmi_val) else "—"}</div>'
        f'<div class="h">{f"WHtR: {whtr_val:.2f}" if np.isfinite(whtr_val) else "Chưa nhập vòng eo"}</div></div>'
        f'<div class="gl-kpi"><div class="k">Huyết áp & Chức năng thận</div>'
        f'<div class="v">{escape(bp_txt)}</div>'
        f'<div class="h">{escape(egfr_txt)}</div></div>'
        f"</section>"
    )

    st.space("medium")
    tab_shap, tab_labs, tab_tech = st.tabs(
        [
            "Yếu tố ảnh hưởng (SHAP V3-C)",
            "Chỉ số phái sinh & Đầu vào",
            "Bước tiếp theo & Chi tiết kỹ thuật V3-C",
        ]
    )

    cached_shap = (
        st.session_state.get("v3_cached_shap")
        if st.session_state.get("v3_cached_shap_key") == st.session_state.get("v3_cached_pred_key")
        else None
    )
    selected_cls = pred_cls

    with tab_shap, st.container(border=True, key="card-v3-shap"):
        st.markdown("### Giải thích SHAP chính xác trên toàn bộ 48 boosters")
        st.caption(
            "Do độ trễ đo thực tế của KernelSHAP trên toàn bộ tổ hợp 48 cây là ~0.9 giây (chưa đạt "
            "ngưỡng phục vụ tức thời < 150 ms), giải thích chính xác được chạy theo yêu cầu bên dưới "
            "và không sử dụng mô hình thay thế (surrogate)."
        )
        if cached_shap is None:
            if st.button(
                "Tính giải thích SHAP chính xác (~1 giây)",
                key="btn_compute_v3_shap",
                type="primary",
                icon=":material/query_stats:",
            ):
                with st.spinner("Đang tính KernelSHAP chính xác trên 48 boosters..."):
                    cached_shap = run_v3_shap_explanation(v3_df)
                st.toast("Đã hoàn tất giải thích SHAP V3-C!", icon=":material/check_circle:")
                st.rerun()
        else:
            st.badge(
                f"Sai số cộng tính SHAP: {cached_shap['additivity_error']:.2e} (< 1e-4)",
                icon=":material/verified:",
                color="green",
            )
            selected_cls = st.segmented_control(
                "Chọn nhóm cần giải thích (V3-C)",
                options=list(CLASS_IDS),
                default=pred_cls,
                format_func=lambda c: (
                    f"{CLASS_META[c].label}" + (" (Sàng lọc)" if c == pred_cls else "")
                ),
                key="v3_shap_cls_selector",
            )
            if selected_cls is None:
                selected_cls = pred_cls
            expl = cached_shap["explanations"][selected_cls]
            base_pct = float(cached_shap["expected_values"][selected_cls]) * 100.0
            curr_pct = float(probs[selected_cls]) * 100.0
            st.markdown(
                f"Với nhóm **{CLASS_META[selected_cls].label}**, mức nền NHANES là "
                f"**{base_pct:.1f}%**, và hồ sơ hiện tại đưa xác suất tới **{curr_pct:.1f}%**."
            )
            st.plotly_chart(
                build_plain_shap_chart(
                    expl,
                    selected_cls,
                    top_n=10,
                    shap_space="probability",
                    theme_mode=theme_mode,
                    feature_names_map=V3_FEATURE_NAMES,
                    value_formatter=format_v3_feature_value,
                ),
                width="stretch",
            )

            vals = np.asarray(expl.values, dtype=np.float64) * 100.0
            data_vals = np.asarray(expl.data, dtype=np.float64)
            feat_names = list(expl.feature_names)
            indexed = list(zip(feat_names, data_vals, vals))
            up_f = sorted([x for x in indexed if x[2] > 0.05], key=lambda x: x[2], reverse=True)[:5]
            dn_f = sorted([x for x in indexed if x[2] < -0.05], key=lambda x: x[2])[:5]
            u_col, d_col = st.columns(2, gap="medium")
            with u_col:
                st.markdown(f"**Yếu tố làm tăng {CLASS_META[selected_cls].label}**")
                if up_f:
                    items = "".join(
                        f'<li class="gl-factor up">'
                        f'<div><span class="name">{escape(V3_FEATURE_NAMES.get(c, c))}</span>'
                        f'<span class="val">{escape(format_v3_feature_value(c, None if not np.isfinite(dv) else float(dv)))}</span></div>'
                        f'<span class="eff">▲ +{eff:.2f} đpt</span></li>'
                        for c, dv, eff in up_f
                    )
                    st.html(f'<ul class="gl-factors">{items}</ul>')
                else:
                    st.html('<p class="gl-empty-note">Không có yếu tố nào đẩy rõ rệt lên cao.</p>')
            with d_col:
                st.markdown(f"**Yếu tố làm giảm {CLASS_META[selected_cls].label}**")
                if dn_f:
                    items = "".join(
                        f'<li class="gl-factor down">'
                        f'<div><span class="name">{escape(V3_FEATURE_NAMES.get(c, c))}</span>'
                        f'<span class="val">{escape(format_v3_feature_value(c, None if not np.isfinite(dv) else float(dv)))}</span></div>'
                        f'<span class="eff">▼ {eff:.2f} đpt</span></li>'
                        for c, dv, eff in dn_f
                    )
                    st.html(f'<ul class="gl-factors">{items}</ul>')
                else:
                    st.html(
                        '<p class="gl-empty-note">Không có yếu tố nào kéo rõ rệt xuống thấp.</p>'
                    )

    with tab_labs, st.container(border=True, key="card-v3-labs"):
        st.markdown("### Chỉ số sinh hóa phái sinh & giá trị đầu vào")
        st.caption(
            "Các chỉ số phái sinh được tính tự động theo đúng công thức NHANES trong pipeline V3-C. "
            "Các biến tùy chọn chưa nhập được hiển thị 'Chưa nhập' (mô hình xử lý NaN gốc)."
        )
        lab_rows = []
        for c in V3_DERIVED_COLS:
            val = float(row[c])
            lab_rows.append(
                {
                    "Nhóm": "Tự tính",
                    "Chỉ số": V3_FEATURE_NAMES[c],
                    "Mã biến": c,
                    "Giá trị": format_v3_feature_value(c, None if not np.isfinite(val) else val),
                }
            )
        for c in ALLOWED_FEATURES_V3_C:
            if c in V3_DERIVED_COLS:
                continue
            val = float(row[c])
            if np.isfinite(val):
                lab_rows.append(
                    {
                        "Nhóm": "Đầu vào",
                        "Chỉ số": V3_FEATURE_NAMES[c],
                        "Mã biến": c,
                        "Giá trị": format_v3_feature_value(c, val),
                    }
                )
        render_data_table_html(
            pd.DataFrame(lab_rows),
            aria_label="Bảng chỉ số sinh hóa phái sinh và đầu vào V3-C",
            max_height_px=440,
        )

    with tab_tech:
        with st.container(border=True, key="card-v3-next-steps"):
            st.markdown(f"### Gợi ý bước tiếp theo cho nhóm {meta.label}")
            for i_st, step_txt in enumerate(meta.next_steps, start=1):
                st.markdown(f"**{i_st}.** {step_txt}")
            st.info(
                "Kết quả V3-C dùng để minh họa nghiên cứu khả năng dự đoán trạng thái HbA1c từ xét nghiệm "
                "lúc đói. Vui lòng trao đổi với bác sĩ chuyên khoa để được xét nghiệm và tư vấn chẩn đoán."
            )

        st.space("small")
        with st.expander(
            "Chi tiết kỹ thuật nâng cao V3-C (Điểm quyết định, Waterfall SHAP & Holdout)",
            expanded=False,
        ):
            st.plotly_chart(
                build_advanced_probability_and_score_chart(
                    probs,
                    pred["multipliers"],
                    pred_cls,
                    decision_rule=pred["decision_rule"],
                    theme_mode=theme_mode,
                ),
                width="stretch",
            )
            if cached_shap is not None:
                st.divider()
                expl_t = cached_shap["explanations"][selected_cls]
                wl, wr = st.columns([1.2, 1.0], gap="medium")
                with wl:
                    fig_wf = render_technical_waterfall_figure(
                        expl_t, selected_cls, theme_mode=theme_mode
                    )
                    st.pyplot(fig_wf, clear_figure=True, width="stretch")
                    plt.close(fig_wf)
                with wr:
                    st.markdown("**Đóng góp đầy đủ 64 đặc trưng V3-C**")
                    render_data_table_html(
                        build_shap_drivers_table(
                            expl_t,
                            selected_cls,
                            feature_names_map=V3_FEATURE_NAMES,
                            value_formatter=format_v3_feature_value,
                        ),
                        aria_label="Bảng đóng góp SHAP 64 đặc trưng V3-C",
                        max_height_px=420,
                    )

            st.divider()
            st.markdown("#### Chỉ số kiểm định Holdout `2021–2023` & Cổng phục vụ (V3-C)")
            summary = load_v3_benchmark_summary()
            holdout = summary.get("holdout", {})
            bench = summary.get("benchmark", {})
            if holdout:
                bci = holdout.get("bootstrap_ci_95", {})
                jci = holdout.get("survey_jackknife_ci_95", {})
                rows_h = [
                    {
                        "Chỉ số": "Unweighted 3C Macro-F1 (Holdout 2021–2023)",
                        "Giá trị": f"{holdout.get('headline_unweighted_macro_f1', 0):.4f} "
                        f"[{bci.get('ci_pct_low', 0):.4f}, {bci.get('ci_pct_high', 0):.4f}]",
                    },
                    {
                        "Chỉ số": "Survey-weighted Jackknife Macro-F1",
                        "Giá trị": f"{jci.get('point', 0):.4f} ± {jci.get('se', 0):.4f}",
                    },
                    {
                        "Chỉ số": "ROC-AUC (OvR) / PR-AUC lớp 2",
                        "Giá trị": f"{holdout.get('roc_auc_ovr', 0):.4f} / {holdout.get('pr_auc_c2', 0):.4f}",
                    },
                    {
                        "Chỉ số": "Chênh lệch vs ADA FPG Rule",
                        "Giá trị": f"+{holdout.get('ada_fpg_comparator', {}).get('boot_paired_vs_ada', {}).get('delta_point', 0):.4f}",
                    },
                    {
                        "Chỉ số": "Chênh lệch vs FPG-only Calibrated ML",
                        "Giá trị": f"+{bci.get('paired_delta', {}).get('delta_point', 0):.4f}",
                    },
                    {
                        "Chỉ số": "Xếp hạng mục tiêu ≥ 0.80",
                        "Giá trị": f"{holdout.get('three_tier_verdict', {}).get('tier', 'Tier 3')} "
                        "(nghiên cứu, dưới 0.80)",
                    },
                ]
                if bench:
                    rows_h.append(
                        {
                            "Chỉ số": "Độ trễ predict-only / E2E SHAP (p95)",
                            "Giá trị": f"{bench.get('predict_only_ms', {}).get('p95', 0):.2f} ms / "
                            f"{bench.get('e2e_shap_ms', {}).get('p95', 0):.2f} ms",
                        }
                    )
                    rows_h.append(
                        {
                            "Chỉ số": "Sai số cộng tính E2E SHAP (max)",
                            "Giá trị": f"{bench.get('additivity_error', {}).get('max', 0):.2e} (< 1e-4)",
                        }
                    )
                render_data_table_html(pd.DataFrame(rows_h), aria_label="Bảng kiểm định Model V3-C")
            else:
                st.caption("Không tìm thấy báo cáo JSON Holdout/Benchmark trên đĩa.")


def render_results_view(
    pages: dict[str, st.Page],
    bundle: dict[str, Any],
    cluster_model: Any,
    cohort_baselines: dict[str, float],
    fairness_df: pd.DataFrame | None,
) -> None:
    """Hiển thị kết quả BRFSS (V1/V2) hoặc Lâm sàng NHANES (Model V3-C) kèm nút chuyển."""
    theme_mode = get_active_theme_mode()
    brfss_submitted = st.session_state.get("submitted_answers")
    v3_submitted = st.session_state.get("v3_submitted_answers")

    if brfss_submitted is None and v3_submitted is None:
        render_page_header(
            "Kết quả dự đoán",
            "Chưa có bài đánh giá nào được gửi",
            "Hoàn thành 6 mục khảo sát BRFSS, nhập chỉ số xét nghiệm Model V3-C, hoặc chọn một hồ sơ mẫu.",
        )
        with st.container(border=True, key="card-empty-results"):
            render_callout(
                "Sẵn sàng khi bạn cần",
                "Dữ liệu chỉ xử lý ngay trong phiên trình duyệt hiện tại và không lưu ra ngoài.",
                tone="info",
            )
            st.space("small")
            c1, c2 = st.columns(2)
            with c1:
                if st.button(
                    "Bắt đầu đánh giá sức khỏe",
                    key="empty_start_assess",
                    type="primary",
                    icon=":material/assignment:",
                    width="stretch",
                ):
                    st.switch_page(pages["assessment"])
            with c2:
                first_sample = next(iter(EXAMPLE_PROFILES))
                if st.button(
                    f"Thử mẫu: {first_sample}",
                    key="empty_load_sample",
                    icon=":material/play_arrow:",
                    width="stretch",
                ):
                    load_sample_profile(first_sample)
                    _, _, vdf = validate_raw_inputs(st.session_state["submitted_answers"])
                    assert vdf is not None
                    _ = run_prediction(bundle, cluster_model, vdf)
                    st.toast(f"Đã nạp hồ sơ mẫu: {first_sample}", icon=":material/check_circle:")
                    st.rerun()
        return

    if brfss_submitted is not None and v3_submitted is not None:
        active_m = str(st.session_state.get("active_result_model", "brfss"))
        sw1, sw2 = st.columns(2, gap="small")
        with sw1:
            if st.button(
                "Xem kết quả Khảo sát (BRFSS)",
                key="switch_res_brfss",
                type="primary" if active_m == "brfss" else "secondary",
                icon=":material/assignment:",
                width="stretch",
            ):
                st.session_state["active_result_model"] = "brfss"
                st.rerun()
        with sw2:
            if st.button(
                "Xem kết quả Lâm sàng (Model V3-C)",
                key="switch_res_v3",
                type="primary" if active_m == "v3" else "secondary",
                icon=":material/biotech:",
                width="stretch",
            ):
                st.session_state["active_result_model"] = "v3"
                st.rerun()
        st.space("small")

    show_v3 = v3_submitted is not None and (
        brfss_submitted is None or st.session_state.get("active_result_model") == "v3"
    )
    if show_v3:
        _render_v3_results_view(pages, v3_submitted)
        return

    submitted = brfss_submitted

    is_valid, errs, vdf = validate_raw_inputs(submitted)
    if not is_valid or vdf is None:
        render_callout("Dữ liệu đã gửi cần kiểm tra lại", "; ".join(errs), tone="danger")
        if st.button("Quay về Đánh giá sức khỏe", type="primary"):
            st.switch_page(pages["assessment"])
        return

    payload = run_prediction(bundle, cluster_model, vdf)
    explain_res = payload["explain"]
    cluster_profile_vi = localize_cluster_profile(payload["cluster_profile"])
    multipliers = payload["multipliers"]
    raw_row = payload["raw_row"]
    trans_row = explain_res["transformed_row"]

    probs: list[float] = [float(p) for p in explain_res["probabilities"]]
    pred_cls = int(explain_res["predicted_class"])
    highest_prob_cls = int(np.argmax(probs))
    meta = CLASS_META[pred_cls]

    render_page_header(
        "Kết quả dự đoán",
        "Tóm tắt đánh giá theo mô hình khảo sát",
        "Xem nhóm sàng lọc, xác suất cả ba nhóm, các yếu tố tác động chính và hồ sơ tương đồng.",
    )

    act_l, act_m, act_r = st.columns([1.8, 1.0, 1.0], vertical_alignment="center")
    with act_l:
        sample_name = st.session_state.get("active_sample_name")
        if sample_name:
            st.badge(f"Hồ sơ mẫu: {sample_name}", icon=":material/person:", color="blue")
        else:
            st.badge("Hồ sơ cá nhân tự nhập", icon=":material/check_circle:", color="green")
    with act_m:
        if st.button(
            "Chỉnh sửa câu trả lời",
            key="res_edit_answers",
            icon=":material/edit:",
            width="stretch",
        ):
            st.session_state["current_step"] = REVIEW_STEP_INDEX
            st.switch_page(pages["assessment"])
    with act_r:
        if st.button(
            "Đánh giá mới",
            key="res_new_assess",
            icon=":material/refresh:",
            width="stretch",
        ):
            open_reset_confirm_dialog()

    st.space("small")
    render_disclaimer_banner(compact=True)
    st.space("medium")

    # Thẻ kết luận & phân bố xác suất hợp nhất ngay đầu trang (viền nhận diện IAI).
    with st.container(border=True, key="card-verdict"):
        col_hero, col_probs = st.columns([1.05, 1.15], gap="large")
        with col_hero:
            st.html(
                f'<div class="gl-result gl-tone-{meta.tone}">'
                f'<div class="gl-kicker">Nhóm sàng lọc · Lớp {pred_cls}</div>'
                f'<div class="gl-result-top">'
                f'<div class="gl-result-icon" aria-hidden="true">{pred_cls}</div>'
                f'<div class="gl-result-label">{escape(meta.label)}</div>'
                f"</div>"
                f"<p><strong>{escape(meta.summary)}</strong></p>"
                f"<p>{escape(meta.meaning)}</p>"
                f"</div>"
            )
            if pred_cls != highest_prob_cls:
                st.caption(
                    f"Vì sao hiển thị Lớp {pred_cls} dù Lớp {highest_prob_cls} có xác suất thô cao nhất? "
                    "Tiền tiểu đường chỉ chiếm dưới 2% khảo sát, nên mô hình áp dụng hệ số nhạy để giảm nguy cơ bỏ sót."
                )
        with col_probs:
            st.markdown("### Phân bố xác suất trên cả ba nhóm")
            render_probability_bars_html(probs, pred_cls)
            st.space("small")
            st.caption(
                "Lưu ý: Xác suất mô hình đo mức độ giống với mẫu khảo sát — không phải nguy cơ "
                "lâm sàng đã kiểm định và không dùng để chẩn đoán bệnh."
            )

    st.space("small")
    raw_bmi = float(raw_row["BMI"])
    bmi_cat_idx = int(trans_row["BMI_Category"])
    age_grp_idx = int(trans_row["Age_Group"])
    cardio_score = int(trans_row["CardioRiskScore"])
    lifestyle_score = int(trans_row["LifestyleScore"])
    unhealthy_days = int(trans_row["TotalUnhealthyDays"])

    st.html(
        f'<section class="gl-kpis" aria-label="Tóm tắt các chỉ số sức khỏe của bạn">'
        f'<div class="gl-kpi"><div class="k">Chỉ số BMI</div>'
        f'<div class="v">{raw_bmi:.1f} kg/m²</div>'
        f'<div class="h">{escape(BMI_CATEGORY_PLAIN[bmi_cat_idx])}</div></div>'
        f'<div class="gl-kpi"><div class="k">Yếu tố nguy cơ tim mạch</div>'
        f'<div class="v">{cardio_score} / 4</div>'
        f'<div class="h">Huyết áp, cholesterol, đột quỵ, bệnh tim</div></div>'
        f'<div class="gl-kpi"><div class="k">Thói quen lối sống lành mạnh</div>'
        f'<div class="v">{lifestyle_score} / 5</div>'
        f'<div class="h">Vận động, trái cây, rau, không khói thuốc, hạn chế rượu</div></div>'
        f'<div class="gl-kpi"><div class="k">Số ngày sức khỏe kém (30 ngày)</div>'
        f'<div class="v">{unhealthy_days} ngày</div>'
        f'<div class="h">Nhóm tuổi: {escape(AGE_GROUP_PLAIN[age_grp_idx])}</div></div>'
        f"</section>"
    )

    st.space("medium")

    tab_shap, tab_cluster, tab_tech = st.tabs(
        [
            "Yếu tố ảnh hưởng (SHAP)",
            "Nhóm hồ sơ sức khỏe",
            "Bước tiếp theo & Chi tiết kỹ thuật",
        ]
    )

    with tab_shap, st.container(border=True, key="card-shap-plain"):
        st.markdown("### Điều gì tạo nên kết quả này?")
        st.caption(
            "Mỗi yếu tố dưới đây đẩy xác suất mô hình tăng hoặc giảm so với mức trung bình của "
            "tập khảo sát. Chọn bất kỳ nhóm nào để xem chi tiết."
        )
        selected_cls = st.segmented_control(
            "Chọn nhóm cần giải thích",
            options=list(CLASS_IDS),
            default=pred_cls,
            format_func=lambda c: (
                f"{CLASS_META[c].label}" + (" (Sàng lọc)" if c == pred_cls else "")
            ),
            key="shap_plain_cls_selector",
        )
        if selected_cls is None:
            selected_cls = pred_cls

        expl = explain_res["explanations"][selected_cls]
        shap_space = str(explain_res.get("shap_space", bundle.get("shap_space", "probability")))
        is_prob_space = shap_space == "probability"
        scale = 100.0 if is_prob_space else 1.0
        unit = "đpt" if is_prob_space else "log-odds"

        if is_prob_space:
            base_pct = float(explain_res["expected_values"][selected_cls]) * 100.0
            curr_pct = float(probs[selected_cls]) * 100.0
            st.markdown(
                f"Với nhóm **{CLASS_META[selected_cls].label}**, mức nền khảo sát là "
                f"**{base_pct:.1f}%**, và các câu trả lời của bạn đưa xác suất tới "
                f"**{curr_pct:.1f}%**."
            )
        else:
            base_lo = float(explain_res["expected_values"][selected_cls])
            st.markdown(
                f"Với nhóm **{CLASS_META[selected_cls].label}**, giá trị SHAP được trình bày "
                f"ở không gian **log-odds** (mức nền `{base_lo:+.3f}`)."
            )

        st.plotly_chart(
            build_plain_shap_chart(
                expl,
                selected_cls,
                top_n=8,
                shap_space=shap_space,
                theme_mode=theme_mode,
            ),
            width="stretch",
        )

        vals = np.asarray(expl.values, dtype=np.float64) * scale
        data_vals = np.asarray(expl.data, dtype=np.float64)
        feat_names = list(expl.feature_names)
        indexed = list(zip(feat_names, data_vals, vals))
        thresh = 0.01 if is_prob_space else 0.005
        up_factors = sorted(
            [x for x in indexed if x[2] > thresh], key=lambda x: x[2], reverse=True
        )[:4]
        dn_factors = sorted([x for x in indexed if x[2] < -thresh], key=lambda x: x[2])[:4]

        c_up, c_dn = st.columns(2, gap="medium")
        with c_up:
            st.markdown(f"**Yếu tố làm tăng {CLASS_META[selected_cls].label}**")
            if up_factors:
                items = "".join(
                    f'<li class="gl-factor up">'
                    f'<div><span class="name">{escape(FEATURE_NAMES.get(c, c))}</span>'
                    f'<span class="val">Bạn chọn: {escape(format_feature_value(c, dv))}</span></div>'
                    f'<span class="eff">▲ +{eff:.2f} {unit}</span></li>'
                    for c, dv, eff in up_factors
                )
                st.html(f'<ul class="gl-factors">{items}</ul>')
            else:
                st.html('<p class="gl-empty-note">Không có yếu tố nào đẩy rõ rệt lên cao.</p>')
        with c_dn:
            st.markdown(f"**Yếu tố làm giảm {CLASS_META[selected_cls].label}**")
            if dn_factors:
                items = "".join(
                    f'<li class="gl-factor down">'
                    f'<div><span class="name">{escape(FEATURE_NAMES.get(c, c))}</span>'
                    f'<span class="val">Bạn chọn: {escape(format_feature_value(c, dv))}</span></div>'
                    f'<span class="eff">▼ {eff:.2f} {unit}</span></li>'
                    for c, dv, eff in dn_factors
                )
                st.html(f'<ul class="gl-factors">{items}</ul>')
            else:
                st.html('<p class="gl-empty-note">Không có yếu tố nào kéo rõ rệt xuống thấp.</p>')

    with tab_cluster, st.container(border=True, key="card-cluster-profile"):
        cid = int(cluster_profile_vi["cluster_id"])
        cname = str(cluster_profile_vi["cluster_name"])
        tier = str(cluster_profile_vi["risk_tier"])
        raw_tier = str(cluster_profile_vi["raw_risk_tier"])
        desc = str(cluster_profile_vi["description"])
        rates = cluster_profile_vi.get("diabetes_rates", {})
        cohort_at_risk = float(cohort_baselines.get("pct_at_risk", 15.76))

        st.markdown("### Nhóm hồ sơ sức khỏe tương đồng")
        st.caption(
            "Phân cụm không giám sát K-Means trên 202.944 hồ sơ huấn luyện (không sử dụng nhãn "
            "tiểu đường). Kết quả chỉ mang tính mô tả tương đồng, không phải chẩn đoán."
        )
        cl_l, cl_r = st.columns([1.0, 1.15], gap="large")
        with cl_l:
            badge_tone = (
                "red"
                if "Very High" in raw_tier
                else (
                    "orange"
                    if "Elevated" in raw_tier
                    else ("blue" if "Moderate" in raw_tier else "green")
                )
            )
            st.markdown(f"#### Nhóm {cid}: {cname}")
            st.badge(f"Mức nền khảo sát: {tier}", color=badge_tone)
            st.write(desc)
            g_no = float(rates.get("no_diabetes_pct", 0.0))
            g_pre = float(rates.get("prediabetes_pct", 0.0))
            g_diab = float(rates.get("diabetes_pct", 0.0))
            g_risk = float(rates.get("at_risk_pct", 0.0))
            k_cols = st.columns(2)
            k_cols[0].metric("Không mắc tiểu đường", f"{g_no:.1f}%")
            k_cols[1].metric(
                "Tiền ĐTĐ + Tiểu đường",
                f"{g_risk:.1f}%",
                delta=f"{g_risk - cohort_at_risk:+.1f} đpt so với TB {cohort_at_risk:.1f}%",
                delta_color="inverse",
            )
            k_cols2 = st.columns(2)
            k_cols2[0].metric("Tiền tiểu đường", f"{g_pre:.1f}%")
            k_cols2[1].metric("Tiểu đường", f"{g_diab:.1f}%")
        with cl_r:
            profiles_df = getattr(cluster_model, "profiles_df_", None)
            if profiles_df is not None and not profiles_df.empty:
                st.plotly_chart(
                    build_all_clusters_chart(
                        profiles_df,
                        cid,
                        cohort_at_risk,
                        theme_mode=theme_mode,
                    ),
                    width="stretch",
                )

    with tab_tech:
        with st.container(border=True, key="card-next-steps"):
            st.markdown(f"### Gợi ý bước tiếp theo cho nhóm {meta.label}")
            for idx_step, step_txt in enumerate(meta.next_steps, start=1):
                st.markdown(f"**{idx_step}.** {step_txt}")
            st.info(
                "Chỉ xét nghiệm máu tiêu chuẩn tại cơ sở y tế — như HbA1c, đường huyết đói "
                "hoặc nghiệm pháp dung nạp glucose được bác sĩ đọc kết quả — mới có thể chẩn đoán "
                "tiền tiểu đường hoặc tiểu đường."
            )

        st.space("small")
        with st.expander(
            "Chi tiết kỹ thuật nâng cao (Biểu đồ Waterfall SHAP, Điểm quyết định & Kiểm định)",
            expanded=False,
        ):
            decision_rule = explain_res.get("decision_rule", bundle.get("decision_rule"))
            st.markdown("#### Xác suất mô hình và điểm quyết định theo ngưỡng")
            if decision_rule and decision_rule.get("type") == "affine":
                al = decision_rule["alpha"]
                be = decision_rule["beta"]
                st.caption(
                    f"Quy tắc Affine đang dùng: `alpha=[{al[0]:.2f}, {al[1]:.4f}, {al[2]:.4f}]`, "
                    f"`beta=[{be[0]:.2f}, {be[1]:.4f}, {be[2]:.4f}]` "
                    f"({bundle.get('cv_label', 'Nested 5-Fold CV')})."
                )
            else:
                st.caption(
                    f"Hệ số nhân đang dùng: `[{multipliers[0]:.2f}, {multipliers[1]:.4f}, {multipliers[2]:.4f}]` "
                    f"({bundle.get('cv_label', 'Nested 5-Fold CV')})."
                )
            st.plotly_chart(
                build_advanced_probability_and_score_chart(
                    probs,
                    multipliers,
                    pred_cls,
                    decision_rule=decision_rule,
                    theme_mode=theme_mode,
                ),
                width="stretch",
            )

            st.divider()
            st.markdown(
                f"#### Biểu đồ Waterfall SHAP ({shap_space}) — {CLASS_META[selected_cls].label}"
            )
            w_l, w_r = st.columns([1.2, 1.0], gap="medium")
            with w_l:
                fig_wf = render_technical_waterfall_figure(
                    expl, selected_cls, theme_mode=theme_mode
                )
                st.pyplot(fig_wf, clear_figure=True, width="stretch")
                plt.close(fig_wf)
            with w_r:
                st.markdown(f"**Đóng góp của cả {len(expl.feature_names)} đặc trưng**")
                render_data_table_html(
                    build_shap_drivers_table(expl, selected_cls),
                    aria_label="Bảng đóng góp SHAP của từng đặc trưng",
                    max_height_px=420,
                )

            st.divider()
            st.markdown("#### Chỉ số kiểm định mô hình & công bằng theo nhóm dân cư")
            cv_m = bundle.get("cv_metrics", {})
            test_m = bundle.get("test_metrics", {})
            metric_rows = [
                ("macro_f1", "Macro-F1"),
                ("recall_0", "Độ nhạy — Lớp 0 (Không mắc ĐTĐ)"),
                ("recall_1", "Độ nhạy — Lớp 1 (Tiền ĐTĐ)"),
                ("recall_2", "Độ nhạy — Lớp 2 (Tiểu đường)"),
                ("precision_1", "Độ chuẩn xác — Lớp 1 (Tiền ĐTĐ)"),
                ("precision_2", "Độ chuẩn xác — Lớp 2 (Tiểu đường)"),
                ("balanced_accuracy", "Balanced Accuracy"),
                ("roc_auc_ovr_macro", "ROC-AUC (OvR Macro)"),
                ("pr_auc_1", "PR-AUC — Lớp 1 (Tiền ĐTĐ)"),
                ("cohen_kappa_weighted", "Weighted Cohen's Kappa"),
                ("accuracy", "Accuracy (tham khảo)"),
            ]
            cv_col_name = (
                "CV 5-Fold lồng nhau (Train)"
                if str(bundle.get("model_version", "v1")) != "v2"
                else str(bundle.get("cv_label", "True Nested CV (Train)"))
            )
            comp_df = pd.DataFrame(
                [
                    {
                        "Chỉ số": lbl,
                        cv_col_name: f"{float(cv_m[k]):.4f}" if k in cv_m else "—",
                        "Tập kiểm tra giữ lại (20%)": f"{float(test_m[k]):.4f}"
                        if k in test_m
                        else "—",
                    }
                    for k, lbl in metric_rows
                    if k in cv_m or k in test_m
                ]
            )
            render_data_table_html(comp_df, aria_label="Bảng chỉ số kiểm định mô hình")

            if fairness_df is not None and not fairness_df.empty:
                st.space("small")
                fair_scope = (
                    "Kiểm định chéo (Out-of-Fold)"
                    if str(bundle.get("model_version", "v1")) == "v2"
                    else "Tập kiểm tra giữ lại"
                )
                st.markdown(f"**Phân tích công bằng theo nhóm ({fair_scope})**")
                col_map = {
                    "attribute": "Thuộc tính",
                    "subgroup": "Phân nhóm",
                    "n_samples": "Số mẫu",
                    "macro_f1": "Macro-F1",
                    "recall_0": "Recall lớp 0",
                    "recall_1": "Recall lớp 1",
                    "recall_2": "Recall lớp 2",
                }
                present_cols = [c for c in col_map if c in fairness_df.columns]
                f_disp = fairness_df[present_cols].copy()
                for rc in ("macro_f1", "recall_0", "recall_1", "recall_2"):
                    if rc in f_disp.columns:
                        f_disp[rc] = f_disp[rc].map(lambda x: f"{float(x):.4f}")
                f_disp = f_disp.rename(columns=col_map)
                render_data_table_html(
                    f_disp,
                    aria_label="Bảng công bằng theo giới tính, tuổi và thu nhập",
                    max_height_px=340,
                )


def render_about_view(
    pages: dict[str, st.Page],
    bundle: dict[str, Any],
    fairness_df: pd.DataFrame | None,
) -> None:
    """Hiển thị trang Giới thiệu, phương pháp và giới hạn bằng tiếng Việt."""
    render_page_header(
        "Giới thiệu & Hướng dẫn",
        "GlucoLens hoạt động như thế nào — và giới hạn cần lưu ý",
        "Giải thích minh bạch về dữ liệu khảo sát, mô hình ba lớp và cách diễn giải kết quả.",
    )

    render_disclaimer_banner()
    st.space("medium")

    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True, key="card-about-how"):
        st.markdown("### Cách sử dụng nhanh")
        st.markdown(
            """
1. Mở **Đánh giá sức khỏe** và trả lời 6 mục câu hỏi (`21` câu tổng cộng).
2. Chưa nhớ chỉ số BMI? Nhập chiều cao và cân nặng ở khung tính nhanh bên cạnh mục **Chỉ số cơ thể**.
3. Dùng các nút điền nhanh 1 chạm hoặc chuyển sang **Tất cả các mục** bất kỳ lúc nào mà không mất dữ liệu.
4. Nhấn biểu tượng mặt trời / mặt trăng ở góc trên bên phải thanh điều hướng để chuyển giữa Chế độ sáng và Chế độ tối.
"""
        )
        if st.button(
            "Đi tới Đánh giá sức khỏe",
            key="about_go_assess",
            type="primary",
            icon=":material/arrow_forward:",
        ):
            st.switch_page(pages["assessment"])

    with c2, st.container(border=True, key="card-about-model"):
        st.markdown("### Kiến trúc phía sau (tóm tắt dễ hiểu)")
        if str(bundle.get("model_version", "v1")) == "v2":
            comps = ", ".join(f"`{k}`" for k in bundle.get("component_weights", {})) or "`GBDT`"
            classifier_line = (
                f"- **Mô hình phân loại (v2):** Tập hợp cây tăng cường độ dốc đã hiệu chuẩn ({comps}) "
                "kèm quy tắc quyết định tối ưu Macro-F1, chọn qua kiểm định chéo lồng nhau."
            )
            shap_line = (
                "- **Giải thích mô hình:** SHAP trong không gian xác suất (Kernel SHAP) trên "
                "21 câu trả lời gốc, bảo đảm tổng đóng góp cộng dồn đúng xác suất."
            )
        else:
            classifier_line = (
                "- **Mô hình phân loại (v1):** Mô hình thứ tự hai ngưỡng (Frank & Hall `LightGBM`) "
                "tách biệt *Không mắc tiểu đường* với *Tiền tiểu đường + Tiểu đường*, và *Tiểu đường* với phần còn lại."
            )
            shap_line = (
                "- **Giải thích mô hình:** `TreeSHAP` chính xác trong không gian xác suất chỉ rõ "
                "từng câu trả lời làm thay đổi xác suất so với mức nền khảo sát."
            )
        st.markdown(
            f"""
- **Bộ dữ liệu:** Khảo sát *BRFSS 2015* của CDC Hoa Kỳ (`253.680` người trưởng thành).
{classifier_line}
{shap_line}
- **Nhóm hồ sơ sức khỏe:** `6` cụm K-Means không giám sát xây dựng hoàn toàn từ đặc trưng sức khỏe và nhân khẩu học, không dùng nhãn tiểu đường.
- **Nhận diện giao diện:** Thiết kế theo bộ màu Viện Trí tuệ Nhân tạo (IAI), Trường ĐH Công nghệ — ĐHQGHN (UET–VNU).
"""
        )

    st.space("medium")
    with st.container(border=True, key="card-about-limits"):
        st.markdown("### Giới hạn trung thực & lưu ý công bằng")
        test_m = bundle.get("test_metrics", {})
        is_v2_bundle = str(bundle.get("model_version", "v1")) == "v2"
        metric_src = test_m if test_m else bundle.get("cv_metrics", {})
        metric_scope = "kiểm tra (test)" if test_m else "kiểm định chéo (CV)"
        rec1 = float(metric_src.get("recall_1", 0.0)) * 100.0
        prec1 = float(metric_src.get("precision_1", 0.0)) * 100.0
        mf1 = float(metric_src.get("macro_f1", 0.0))
        st.markdown(
            f"""
- **Vì sao nhóm Tiền tiểu đường khó nhận diện:** Nhóm này chỉ chiếm **1,83%** dữ liệu khảo sát và trùng lấp nhiều đặc điểm đời thường với cả hai nhóm còn lại. Khi chỉ dựa vào câu hỏi tự khai (không có xét nghiệm glucose hay HbA1c), hiệu năng {metric_scope} ở mức vừa phải (`Macro-F1 = {mf1:.4f}`, `Recall lớp 1 = {rec1:.1f}%`, `Precision lớp 1 = {prec1:.1f}%`).
- **Giới hạn nhãn tự khai:** Câu trả lời phụ thuộc trí nhớ và nhận thức lúc khảo sát; những người chưa được chẩn đoán sẽ nằm ở nhóm *Không mắc tiểu đường*.
- **Chênh lệch độ nhạy theo nhóm dân cư:** Tỷ lệ phát hiện khác biệt giữa các nhóm tuổi, giới tính và thu nhập (bảng tổng hợp dưới đây lấy từ {"kiểm định chéo Out-of-Fold" if is_v2_bundle else "tập kiểm tra giữ lại"}).
"""
        )
        if fairness_df is not None and not fairness_df.empty:
            gap_df = (
                fairness_df.groupby("attribute", sort=False)[
                    ["attr_macro_f1_gap", "attr_recall_1_gap", "attr_recall_2_gap"]
                ]
                .first()
                .reset_index()
                .rename(
                    columns={
                        "attribute": "Thuộc tính nhân khẩu học",
                        "attr_macro_f1_gap": "Chênh lệch Macro-F1",
                        "attr_recall_1_gap": "Chênh lệch Recall tiền ĐTĐ",
                        "attr_recall_2_gap": "Chênh lệch Recall ĐTĐ",
                    }
                )
            )
            for c in (
                "Chênh lệch Macro-F1",
                "Chênh lệch Recall tiền ĐTĐ",
                "Chênh lệch Recall ĐTĐ",
            ):
                if c in gap_df.columns:
                    gap_df[c] = gap_df[c].map(lambda x: f"{float(x):.4f}")
            render_data_table_html(gap_df, aria_label="Bảng tổng hợp chênh lệch công bằng")

    st.space("medium")
    with st.container(border=True, key="card-about-v3"):
        st.markdown("### Model V3-C (NHANES — Xét nghiệm lâm sàng · Chế độ Nghiên cứu)")
        st.markdown(
            """
- **Bộ dữ liệu & nhãn:** Khảo sát *NHANES 2005–2023* của CDC Hoa Kỳ trên người trưởng thành nhịn ăn ≥ 8 giờ, chưa từng được bác sĩ chẩn đoán tiểu đường/tiền tiểu đường (`DIQ010=2 & DIQ160=2`); nhãn **thuần xét nghiệm `HbA1c`** (`<5.7%`, `5.7–6.4%`, `≥6.5%`), không trộn tự khai.
- **Kiến trúc:** `Pure-GBDT 5-Fold Calibrated Committee` gồm `48` bộ tăng cường gốc (`CatBoost`, `XGBoost`, `LightGBM`), đầu vào tối thiểu `5` chỉ số cơ bản và hỗ trợ tùy chọn tới `64` đặc trưng sinh hóa / công thức máu (xử lý `NaN` tự nhiên).
- **Hiệu năng thực đo (Semi-Blind Holdout `2021–2023`, `n = 2,159`, `c2 = 38`):** Unweighted 3-Class **`Macro-F1 = 0.6579`** (`95% CI [0.5994, 0.7066]`, **`AUC = 0.8777`**, **`+0.0853`** so với quy tắc `ADA FPG`, **`+0.0753`** so với `FPG-only ML`). Vẫn ở **Tier 3 (`< 0.80`)** nên chỉ phục vụ nghiên cứu, không thay thế xét nghiệm máu chẩn đoán.
- **Giải thích SHAP chính xác:** Suy luận chính chỉ mất ~`10 ms` (`p95 = 10.63 ms`). Giải thích `KernelSHAP` chính xác trên đủ `48` boosters (`additivity = 5.55e-17 < 1e-4`, `p95 ~ 895 ms`) được chạy **theo yêu cầu** bằng nút bấm trong trang Kết quả — không dùng mô hình thay thế (surrogate).
"""
        )
