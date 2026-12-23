"""Page views for Home, Health Assessment, Results, and About & Guide."""

from __future__ import annotations

from html import escape
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app.ui.charts import (
    build_advanced_probability_and_score_chart,
    build_all_clusters_chart,
    build_plain_probability_chart,
    build_plain_shap_chart,
    build_shap_drivers_table,
    render_technical_waterfall_figure,
)
from app.ui.components import (
    open_quick_guide_dialog,
    open_reset_confirm_dialog,
    render_bmi_calculator_card,
    render_callout,
    render_disclaimer_banner,
    render_page_header,
    render_probability_bars_html,
    render_question_control,
    render_step_progress,
)
from app.ui.content import (
    AGE_GROUP_PLAIN,
    APP_NAME,
    BMI_CATEGORY_PLAIN,
    CLASS_META,
    EXAMPLE_PROFILES,
    FEATURE_NAMES,
    QUESTIONS,
    REVIEW_STEP_INDEX,
    STEP_TITLES,
    STEPS,
    format_feature_value,
)
from app.ui.state import (
    completion_counts,
    has_any_progress,
    load_sample_profile,
    run_prediction,
    step_completion_counts,
    validate_raw_inputs,
    validate_step,
)
from data_mining.config import CLASS_IDS


def render_home_view(
    pages: dict[str, st.Page],
    cohort_baselines: dict[str, float],
    bundle: dict[str, Any],
    cluster_model: Any,
) -> None:
    """Render the welcoming Home dashboard with CTA, category overview, and samples."""
    total_n = int(cohort_baselines.get("total_n", 0))
    survey_total = total_n if total_n > 0 else 202944
    n_classes_share = {
        0: float(cohort_baselines.get("pct_no_diabetes", 84.24)),
        1: float(cohort_baselines.get("pct_prediabetes", 1.83)),
        2: float(cohort_baselines.get("pct_diabetes", 13.93)),
    }

    st.html(
        f'<section class="gl-hero" aria-label="Welcome to {escape(APP_NAME)}">'
        f'<span class="gl-eyebrow">Educational Health Risk Explorer</span>'
        f'<h1 class="gl-h1">Understand diabetes risk indicators in plain language</h1>'
        f'<p class="gl-lead">Answer 21 everyday questions about your health, lifestyle, and '
        f"background to see how your profile compares against patterns from the CDC BRFSS 2015 "
        f"public health survey — plus which factors shaped the result.</p>"
        f'<div class="gl-stats">'
        f'<div class="gl-stat"><strong>253,680</strong><span>US survey responses studied</span></div>'
        f'<div class="gl-stat"><strong>21 questions</strong><span>6 quick guided sections</span></div>'
        f'<div class="gl-stat"><strong>~2 minutes</strong><span>Private in-browser session</span></div>'
        f'<div class="gl-stat"><strong>3 categories</strong><span>No diabetes, prediabetes, diabetes</span></div>'
        f"</div>"
        f"</section>"
    )

    st.space("small")
    answered, total = completion_counts(st.session_state["answers"])
    has_result = st.session_state.get("submitted_answers") is not None

    cta_cols = st.columns([1.4, 1.1, 1.0], vertical_alignment="center")
    with cta_cols[0]:
        if has_result:
            cta_lbl = "View Your Latest Results"
            target = pages["results"]
        elif answered > 0:
            cta_lbl = f"Continue Health Assessment ({answered}/{total})"
            target = pages["assessment"]
        else:
            cta_lbl = "Start Health Assessment"
            target = pages["assessment"]
        if st.button(
            cta_lbl,
            key="home_primary_cta",
            type="primary",
            icon=":material/arrow_forward:",
            width="stretch",
        ):
            st.switch_page(target)
    with cta_cols[1]:
        sec_lbl = "Edit Your Answers" if has_result else "How GlucoLens Works"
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
    with cta_cols[2]:
        if st.button(
            "About & Limitations",
            key="home_about_cta",
            type="tertiary",
            icon=":material/info:",
            width="stretch",
        ):
            st.switch_page(pages["about"])

    st.space("medium")
    render_disclaimer_banner()

    st.space("medium")
    st.markdown('<h2 class="gl-h2">The three prediction categories</h2>', unsafe_allow_html=True)
    st.caption(
        "The model estimates how closely your answers resemble three groups from the CDC survey "
        f"(training split: n = {survey_total:,} adults)."
    )
    cat_cols = st.columns(3, gap="medium")
    for cls_id, col in zip(CLASS_IDS, cat_cols):
        meta = CLASS_META[cls_id]
        share = n_classes_share[cls_id]
        with col:
            st.html(
                f'<article class="gl-tile gl-tile-accent gl-tone-{meta.tone}">'
                f'<span class="gl-badge gl-tone gl-tone-{meta.tone}">'
                f"Class {cls_id} &middot; ~{share:.1f}% of survey</span>"
                f'<h3 class="gl-h3" style="margin-top:10px;">{escape(meta.label)}</h3>'
                f"<p>{escape(meta.meaning)}</p>"
                f"</article>"
            )

    st.space("medium")
    st.markdown('<h2 class="gl-h2">How the prediction system works</h2>', unsafe_allow_html=True)
    how_cols = st.columns(3, gap="medium")
    steps_copy = (
        (
            "1",
            "Answer 6 short sections",
            "Share basic demographics, BMI, medical history, habits, general health, and healthcare access.",
        ),
        (
            "2",
            "Compare with survey patterns",
            "An ordinal machine-learning model weighs all 21 indicators and computes probabilities across all three classes.",
        ),
        (
            "3",
            "See clear reasons & profiles",
            "Local explanations (SHAP) and 6 survey health profiles show what pushed the estimate up or down.",
        ),
    )
    for (num, heading, body), col in zip(steps_copy, how_cols):
        with col:
            st.html(
                f'<article class="gl-tile">'
                f'<div class="gl-icon-circle">{num}</div>'
                f'<h3 class="gl-h3">{escape(heading)}</h3>'
                f"<p>{escape(body)}</p>"
                f"</article>"
            )

    st.space("medium")
    st.markdown('<h2 class="gl-h2">Try an example profile</h2>', unsafe_allow_html=True)
    st.caption(
        "Want to explore the results screen first? Load a fictional example profile without "
        "entering personal details."
    )
    sample_cols = st.columns(3, gap="medium")
    sample_descriptions = {
        "Active younger adult": "Normal BMI, active daily routine, no high blood pressure or cholesterol.",
        "Middle-aged, some risk factors": "Elevated BMI, high cholesterol, and some recent unwell health days.",
        "Older adult, several conditions": "High blood pressure and cholesterol, mobility limits, heart history.",
    }
    for idx, (s_name, s_col) in enumerate(zip(EXAMPLE_PROFILES.keys(), sample_cols)):
        with s_col, st.container(border=True, key=f"card-sample-{idx}"):
            st.markdown(f"**{s_name}**")
            st.caption(sample_descriptions[s_name])
            if st.button(
                "Explore this profile",
                key=f"home_load_sample_{idx}",
                icon=":material/play_arrow:",
                width="stretch",
            ):
                load_sample_profile(s_name)
                _, _, vdf = validate_raw_inputs(st.session_state["submitted_answers"])
                assert vdf is not None
                _ = run_prediction(bundle, cluster_model, vdf)
                st.toast(f"Loaded sample: {s_name}", icon=":material/check_circle:")
                st.switch_page(pages["results"])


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
            "Please complete all required questions",
            f"{len(errs)} question(s) still need a valid answer before generating results.",
            tone="danger",
        )
        return

    with st.spinner("Analyzing health profile and generating explanations..."):
        st.session_state["submitted_answers"] = dict(answers)
        _ = run_prediction(bundle, cluster_model, vdf)
    st.toast("Assessment complete! Showing your results.", icon=":material/check_circle:")
    st.switch_page(pages["results"])


def _render_review_step(
    bundle: dict[str, Any],
    cluster_model: Any,
    pages: dict[str, st.Page],
) -> None:
    answers = st.session_state["answers"]
    answered, total = completion_counts(answers)

    with st.container(border=True, key="card-review-summary"):
        st.markdown("### Review your answers")
        st.caption(
            f"{answered} of {total} questions answered. Select Edit on any section to make changes "
            "without losing your other answers."
        )

        if answered < total:
            render_callout(
                "Some questions are still unanswered",
                f"{total - answered} question(s) still need an answer before you can view results.",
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
                    h1, h2 = st.columns([2.2, 1.0], vertical_alignment="center")
                    with h1:
                        badge_color = "green" if s_done == s_tot else "orange"
                        st.markdown(f"**{idx + 1}. {step.title}**")
                        st.badge(f"{s_done}/{s_tot} answered", color=badge_color)
                    with h2:
                        if st.button(
                            "Edit",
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
                "Back to Healthcare Access",
                key="btn_back_from_review",
                icon=":material/arrow_back:",
                width="stretch",
            ):
                st.session_state["current_step"] = REVIEW_STEP_INDEX - 1
                st.session_state["show_step_errors"] = False
                st.rerun()
        with nav_r:
            if st.button(
                "View Prediction Results",
                key="btn_submit_review",
                type="primary",
                icon=":material/analytics:",
                width="stretch",
            ):
                _submit_assessment(bundle, cluster_model, pages)


def render_assessment_view(
    pages: dict[str, st.Page],
    bundle: dict[str, Any],
    cluster_model: Any,
) -> None:
    """Render the 6-section multi-step (or collapsible all-sections) health assessment."""
    render_page_header(
        "Health Assessment",
        "Tell us about your health profile",
        "Questions are grouped into six brief sections. Required fields are marked with *.",
    )

    answers = st.session_state["answers"]
    answered, total = completion_counts(answers)

    # Top progress & toolbar
    with st.container(border=True, key="card-flat-assess-bar"):
        t1, t2, t3, t4 = st.columns([1.8, 1.4, 1.0, 0.9], vertical_alignment="center")
        with t1:
            st.markdown(f"**Progress:** {answered} of {total} questions answered")
            st.progress(answered / total)
        with t2:
            mode = st.segmented_control(
                "Layout mode",
                options=["Guided steps", "All sections"],
                key="form_mode",
                label_visibility="collapsed",
            )
            if mode is None:
                st.session_state["form_mode"] = "Guided steps"
        with t3, st.popover("Load sample", icon=":material/person_add:", width="stretch"):
            st.caption("Pre-fill the form with a realistic example profile:")
            for s_idx, s_name in enumerate(EXAMPLE_PROFILES):
                if st.button(s_name, key=f"assess_sample_{s_idx}", width="stretch"):
                    load_sample_profile(s_name)
                    st.session_state["current_step"] = 0
                    st.toast(f"Loaded '{s_name}' into form.", icon=":material/check:")
                    st.rerun()
        with t4:
            if st.button(
                "Clear",
                key="btn_open_reset_assess",
                icon=":material/delete_outline:",
                disabled=not has_any_progress(),
                width="stretch",
            ):
                open_reset_confirm_dialog()

    st.space("small")

    if st.session_state.get("form_mode") == "All sections":
        st.caption(
            "All six sections are shown below. Expand any section to review or update your answers."
        )
        show_errs = bool(st.session_state.get("show_step_errors"))
        for idx, step in enumerate(STEPS):
            s_done, s_tot = step_completion_counts(idx, answers)
            step_errs = validate_step(idx, answers) if show_errs else {}
            status_tag = f"{s_done}/{s_tot} answered"
            with st.expander(
                f"{idx + 1}. {step.title}  ·  {status_tag}",
                expanded=(idx == 0 or bool(step_errs)),
            ):
                st.caption(step.description)
                if step.key == "body":
                    render_bmi_calculator_card()
                    st.space("small")
                for col_name in step.cols:
                    render_question_control(col_name, field_error=step_errs.get(col_name))

        st.space("medium")
        if st.button(
            "View Prediction Results",
            key="btn_submit_all_sections",
            type="primary",
            icon=":material/analytics:",
            width="stretch",
        ):
            _submit_assessment(bundle, cluster_model, pages)
        return

    # Guided multi-step mode
    current_step = int(st.session_state.get("current_step", 0))
    current_step = max(0, min(current_step, REVIEW_STEP_INDEX))
    st.session_state["current_step"] = current_step

    render_step_progress(current_step, answers)

    # Accessible wrapping step-jump bar for both desktop and mobile viewports
    with st.container(horizontal=True, wrap=True, gap="small", key="step-jump-bar"):
        for idx, title in enumerate(STEP_TITLES):
            btn_type = "primary" if idx == current_step else "secondary"
            short_lbl = f"{idx + 1}. {title.split(' ')[0]}"
            if st.button(short_lbl, key=f"step_jump_{idx}", type=btn_type):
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
        st.caption(f"{step.description} Questions marked * are required.")

        if step_errs:
            render_callout(
                "Please answer the highlighted questions",
                f"{len(step_errs)} item(s) in this section need your input before advancing.",
                tone="danger",
            )
            st.space("small")

        if step.key == "body":
            render_bmi_calculator_card()
            st.space("small")

        for col_name in step.cols:
            render_question_control(col_name, field_error=step_errs.get(col_name))

        st.space("medium")
        nav_l, nav_r = st.columns([1.0, 1.4], vertical_alignment="center")
        with nav_l:
            back_lbl = "Back to Home" if current_step == 0 else "Previous step"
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
            next_lbl = f"Next: {STEP_TITLES[current_step + 1]}"
            if st.button(
                next_lbl,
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


def render_results_view(
    pages: dict[str, st.Page],
    bundle: dict[str, Any],
    cluster_model: Any,
    cohort_baselines: dict[str, float],
    fairness_df: pd.DataFrame | None,
) -> None:
    """Render prediction results, probabilities, plain-language SHAP, clustering, and technical details."""
    submitted = st.session_state.get("submitted_answers")
    if submitted is None:
        render_page_header(
            "Prediction Results",
            "No assessment submitted yet",
            "Complete the 6-section Health Assessment or explore an example profile to see results.",
        )
        with st.container(border=True, key="card-empty-results"):
            render_callout(
                "Ready when you are",
                "Your results stay private in your current browser session and are only calculated after you submit.",
                tone="info",
            )
            st.space("small")
            c1, c2 = st.columns(2)
            with c1:
                if st.button(
                    "Start Health Assessment",
                    key="empty_start_assess",
                    type="primary",
                    icon=":material/assignment:",
                    width="stretch",
                ):
                    st.switch_page(pages["assessment"])
            with c2:
                first_sample = next(iter(EXAMPLE_PROFILES))
                if st.button(
                    f"Try Sample: {first_sample}",
                    key="empty_load_sample",
                    icon=":material/play_arrow:",
                    width="stretch",
                ):
                    load_sample_profile(first_sample)
                    _, _, vdf = validate_raw_inputs(st.session_state["submitted_answers"])
                    assert vdf is not None
                    _ = run_prediction(bundle, cluster_model, vdf)
                    st.toast(f"Loaded sample: {first_sample}", icon=":material/check_circle:")
                    st.rerun()
        return

    is_valid, errs, vdf = validate_raw_inputs(submitted)
    if not is_valid or vdf is None:
        render_callout(
            "Submitted answers need attention",
            "; ".join(errs),
            tone="danger",
        )
        if st.button("Return to Health Assessment", type="primary"):
            st.switch_page(pages["assessment"])
        return

    payload = run_prediction(bundle, cluster_model, vdf)
    explain_res = payload["explain"]
    cluster_profile = payload["cluster_profile"]
    multipliers = payload["multipliers"]
    raw_row = payload["raw_row"]
    trans_row = explain_res["transformed_row"]

    probs: list[float] = [float(p) for p in explain_res["probabilities"]]
    pred_cls = int(explain_res["predicted_class"])
    highest_prob_cls = int(np.argmax(probs))
    meta = CLASS_META[pred_cls]

    render_page_header(
        "Prediction Results",
        "Your survey-based risk summary",
        "Review the model's screening category, all three class probabilities, key drivers, and similar survey profiles.",
    )

    # Top action strip
    act_l, act_m, act_r = st.columns([1.8, 1.0, 1.0], vertical_alignment="center")
    with act_l:
        sample_name = st.session_state.get("active_sample_name")
        if sample_name:
            st.badge(
                f"Example profile: {sample_name}",
                icon=":material/person:",
                color="blue",
            )
        else:
            st.badge("Custom profile assessment", icon=":material/check_circle:", color="green")
    with act_m:
        if st.button(
            "Edit Answers",
            key="res_edit_answers",
            icon=":material/edit:",
            width="stretch",
        ):
            st.session_state["current_step"] = REVIEW_STEP_INDEX
            st.switch_page(pages["assessment"])
    with act_r:
        if st.button(
            "New Assessment",
            key="res_new_assess",
            icon=":material/refresh:",
            width="stretch",
        ):
            open_reset_confirm_dialog()

    st.space("small")
    render_disclaimer_banner()
    st.space("medium")

    # 1. Summary & Probability Distribution
    col_hero, col_probs = st.columns([1.05, 1.15], gap="large")
    with col_hero, st.container(border=True, key="card-result-hero"):
        st.html(
            f'<div class="gl-result gl-tone-{meta.tone}">'
            f'<div class="gl-kicker">Screening Category &middot; Class {pred_cls}</div>'
            f'<div class="gl-result-top">'
            f'<div class="gl-result-icon" aria-hidden="true">'
            f'<span style="font-size:1.3rem;font-weight:800;">{pred_cls}</span></div>'
            f'<div class="gl-result-label">{escape(meta.label)}</div>'
            f"</div>"
            f"<p><strong>{escape(meta.summary)}</strong></p>"
            f"<p>{escape(meta.meaning)}</p>"
            f"</div>"
        )
        st.space("small")
        if pred_cls != highest_prob_cls:
            st.caption(
                f"Why is Class {pred_cls} flagged when Class {highest_prob_cls} has the highest "
                f"raw probability? Prediabetes makes up under 2% of the survey, so the model applies "
                f"sensitivity multipliers to avoid silently overlooking borderline profiles."
            )
        st.caption(
            "Note: Model probabilities estimate similarity to survey responses — they are not "
            "clinically validated medical risk scores and cannot confirm a diagnosis."
        )

    with col_probs, st.container(border=True, key="card-result-probs"):
        st.markdown("### Probability distribution across all three classes")
        render_probability_bars_html(probs, pred_cls)
        st.plotly_chart(
            build_plain_probability_chart(probs, pred_cls),
            width="stretch",
        )

    st.space("medium")
    # Personal health snapshot KPIs
    raw_bmi = float(raw_row["BMI"])
    bmi_cat_idx = int(trans_row["BMI_Category"])
    age_grp_idx = int(trans_row["Age_Group"])
    cardio_score = int(trans_row["CardioRiskScore"])
    lifestyle_score = int(trans_row["LifestyleScore"])
    unhealthy_days = int(trans_row["TotalUnhealthyDays"])

    st.html(
        f'<section class="gl-kpis" aria-label="Your health summary indicators">'
        f'<div class="gl-kpi"><div class="k">Body Mass Index</div>'
        f'<div class="v">{raw_bmi:.1f} kg/m²</div>'
        f'<div class="h">{escape(BMI_CATEGORY_PLAIN[bmi_cat_idx])}</div></div>'
        f'<div class="gl-kpi"><div class="k">Heart & Vessel Risk Factors</div>'
        f'<div class="v">{cardio_score} of 4</div>'
        f'<div class="h">High BP, cholesterol, stroke, heart history</div></div>'
        f'<div class="gl-kpi"><div class="k">Healthy Lifestyle Habits</div>'
        f'<div class="v">{lifestyle_score} of 5</div>'
        f'<div class="h">Activity, fruit, veg, non-smoking, moderate alcohol</div></div>'
        f'<div class="gl-kpi"><div class="k">Unwell Days (Past 30 Days)</div>'
        f'<div class="v">{unhealthy_days} days</div>'
        f'<div class="h">Age bracket: {escape(AGE_GROUP_PLAIN[age_grp_idx])}</div></div>'
        f"</section>"
    )

    st.space("medium")

    # 2. Plain-Language SHAP Explainability
    with st.container(border=True, key="card-shap-plain"):
        st.markdown("### What shaped this result")
        st.caption(
            "Each factor below shifts the model's probability relative to the CDC survey average. "
            "Pick any category to inspect what pushed its probability up or down."
        )
        selected_cls = st.segmented_control(
            "Inspect factors for category",
            options=list(CLASS_IDS),
            default=pred_cls,
            format_func=lambda c: (
                f"{CLASS_META[c].label}" + (" (Screening)" if c == pred_cls else "")
            ),
            key="shap_plain_cls_selector",
        )
        if selected_cls is None:
            selected_cls = pred_cls

        expl = explain_res["explanations"][selected_cls]
        shap_space = str(explain_res.get("shap_space", bundle.get("shap_space", "probability")))
        is_prob_space = shap_space == "probability"
        scale = 100.0 if is_prob_space else 1.0
        unit = "pp" if is_prob_space else "log-odds"

        if is_prob_space:
            base_pct = float(explain_res["expected_values"][selected_cls]) * 100.0
            curr_pct = float(probs[selected_cls]) * 100.0
            st.markdown(
                f"For **{CLASS_META[selected_cls].label}**, the BRFSS survey-model baseline is "
                f"**{base_pct:.1f}%**, and your answers move it to **{curr_pct:.1f}%** "
                "*(survey-model posterior, not a clinical diagnostic probability)*."
            )
        else:
            base_lo = float(explain_res["expected_values"][selected_cls])
            st.markdown(
                f"For **{CLASS_META[selected_cls].label}**, exact native TreeSHAP attributions "
                f"are displayed in **log-odds space** (baseline `{base_lo:+.3f}` log-odds)."
            )
        st.plotly_chart(
            build_plain_shap_chart(expl, selected_cls, top_n=8, shap_space=shap_space),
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
            st.markdown(f"**Factors increasing {CLASS_META[selected_cls].label}**")
            if up_factors:
                items = "".join(
                    f'<li class="gl-factor up">'
                    f'<div><span class="name">{escape(FEATURE_NAMES.get(c, c))}</span>'
                    f'<span class="val">Your answer: {escape(format_feature_value(c, dv))}</span></div>'
                    f'<span class="eff">▲ +{eff:.2f} {unit}</span></li>'
                    for c, dv, eff in up_factors
                )
                st.html(f'<ul class="gl-factors">{items}</ul>')
            else:
                st.html('<p class="gl-empty-note">No factors notably pushed this score upward.</p>')
        with c_dn:
            st.markdown(f"**Factors decreasing {CLASS_META[selected_cls].label}**")
            if dn_factors:
                items = "".join(
                    f'<li class="gl-factor down">'
                    f'<div><span class="name">{escape(FEATURE_NAMES.get(c, c))}</span>'
                    f'<span class="val">Your answer: {escape(format_feature_value(c, dv))}</span></div>'
                    f'<span class="eff">▼ {eff:.2f} {unit}</span></li>'
                    for c, dv, eff in dn_factors
                )
                st.html(f'<ul class="gl-factors">{items}</ul>')
            else:
                st.html(
                    '<p class="gl-empty-note">No factors notably pushed this score downward.</p>'
                )

    st.space("medium")

    # 3. Health Profile Clustering
    with st.container(border=True, key="card-cluster-profile"):
        cid = int(cluster_profile["cluster_id"])
        cname = str(cluster_profile["cluster_name"])
        tier = str(cluster_profile["risk_tier"])
        desc = str(cluster_profile["description"])
        rates = cluster_profile.get("diabetes_rates", {})
        cohort_at_risk = float(cohort_baselines.get("pct_at_risk", 15.76))

        st.markdown("### Similar health profile group")
        st.caption(
            "An unsupervised grouping across 202,944 training survey records (built without seeing "
            "diabetes labels) places similar health profiles together. Group membership is descriptive "
            "only and is not a clinical diagnosis."
        )
        cl_l, cl_r = st.columns([1.0, 1.15], gap="large")
        with cl_l:
            badge_tone = (
                "red"
                if "Very High" in tier
                else (
                    "orange" if "Elevated" in tier else ("blue" if "Moderate" in tier else "green")
                )
            )
            st.markdown(f"#### Group {cid}: {cname}")
            st.badge(f"Survey Prevalence Tier: {tier}", color=badge_tone)
            st.write(desc)
            g_no = float(rates.get("no_diabetes_pct", 0.0))
            g_pre = float(rates.get("prediabetes_pct", 0.0))
            g_diab = float(rates.get("diabetes_pct", 0.0))
            g_risk = float(rates.get("at_risk_pct", 0.0))
            k_cols = st.columns(2)
            k_cols[0].metric("Group No Diabetes", f"{g_no:.1f}%")
            k_cols[1].metric(
                "Group Prediabetes + Diabetes",
                f"{g_risk:.1f}%",
                delta=f"{g_risk - cohort_at_risk:+.1f} pp vs {cohort_at_risk:.1f}% avg",
                delta_color="inverse",
            )
            k_cols2 = st.columns(2)
            k_cols2[0].metric("Group Prediabetes", f"{g_pre:.1f}%")
            k_cols2[1].metric("Group Diabetes", f"{g_diab:.1f}%")
        with cl_r:
            profiles_df = getattr(cluster_model, "profiles_df_", None)
            if profiles_df is not None and not profiles_df.empty:
                st.plotly_chart(
                    build_all_clusters_chart(
                        profiles_df,
                        cid,
                        cohort_at_risk,
                        cluster_metadata=getattr(cluster_model, "cluster_metadata_", None),
                    ),
                    width="stretch",
                )

    st.space("medium")

    # 4. Suggested Next Steps
    with st.container(border=True, key="card-next-steps"):
        st.markdown(f"### Suggested next steps for {meta.label}")
        for idx_step, step_txt in enumerate(meta.next_steps, start=1):
            st.markdown(f"**{idx_step}.** {step_txt}")
        st.info(
            "Only standard laboratory blood tests — such as HbA1c, fasting plasma glucose, or an "
            "oral glucose tolerance test interpreted by a qualified clinician — can diagnose prediabetes or diabetes."
        )

    st.space("small")

    # 5. Optional Advanced Technical Details
    with st.expander(
        "Advanced Technical Details (SHAP Waterfall, Decision Scores & Validation Metrics)",
        expanded=False,
    ):
        decision_rule = explain_res.get("decision_rule", bundle.get("decision_rule"))
        st.markdown("#### Survey-Model Probabilities vs. Threshold-Adjusted Decision Scores")
        if decision_rule and decision_rule.get("type") == "affine":
            al = decision_rule["alpha"]
            be = decision_rule["beta"]
            st.caption(
                f"Active affine rule: `alpha=[{al[0]:.2f}, {al[1]:.4f}, {al[2]:.4f}]`, "
                f"`beta=[{be[0]:.2f}, {be[1]:.4f}, {be[2]:.4f}]` "
                f"({bundle.get('cv_label', 'Nested 5-Fold CV')})."
            )
        else:
            st.caption(
                f"Active class multipliers: `[{multipliers[0]:.2f}, {multipliers[1]:.4f}, {multipliers[2]:.4f}]` "
                f"({bundle.get('cv_label', 'Nested 5-Fold CV')})."
            )
        st.plotly_chart(
            build_advanced_probability_and_score_chart(
                probs, multipliers, pred_cls, decision_rule=decision_rule
            ),
            width="stretch",
        )

        st.divider()
        st.markdown(
            f"#### Local SHAP Waterfall ({shap_space} space) — {meta.label if selected_cls == pred_cls else CLASS_META[selected_cls].label}"
        )
        w_l, w_r = st.columns([1.25, 1.0], gap="medium")
        with w_l:
            fig_wf = render_technical_waterfall_figure(expl, selected_cls)
            st.pyplot(fig_wf, clear_figure=True, width="stretch")
            plt.close(fig_wf)
        with w_r:
            st.markdown(f"**All {len(expl.feature_names)} Feature Contributions**")
            st.dataframe(
                build_shap_drivers_table(expl, selected_cls),
                hide_index=True,
                width="stretch",
                height=420,
            )

        st.divider()
        st.markdown("#### Model Validation & Subgroup Fairness")
        cv_m = bundle.get("cv_metrics", {})
        test_m = bundle.get("test_metrics", {})
        metric_rows = [
            ("macro_f1", "Macro-F1"),
            ("recall_0", "Recall — Class 0 (No Diabetes)"),
            ("recall_1", "Recall — Class 1 (Prediabetes)"),
            ("recall_2", "Recall — Class 2 (Diabetes)"),
            ("precision_1", "Precision — Class 1 (Prediabetes)"),
            ("precision_2", "Precision — Class 2 (Diabetes)"),
            ("balanced_accuracy", "Balanced Accuracy"),
            ("roc_auc_ovr_macro", "ROC-AUC (OvR Macro)"),
            ("pr_auc_1", "PR-AUC — Class 1 (Prediabetes)"),
            ("cohen_kappa_weighted", "Weighted Cohen's Kappa"),
            ("accuracy", "Accuracy (reference only)"),
        ]
        comp_df = pd.DataFrame(
            [
                {
                    "Metric": lbl,
                    "Nested 5-Fold CV (Train)"
                    if str(bundle.get("model_version", "v1")) != "v2"
                    else bundle.get("cv_label", "True Nested CV (Train)"): round(float(cv_m[k]), 4)
                    if k in cv_m
                    else None,
                    "Held-Out Test Set (20%)": round(float(test_m[k]), 4) if k in test_m else None,
                }
                for k, lbl in metric_rows
                if k in cv_m or k in test_m
            ]
        )
        st.dataframe(comp_df, hide_index=True, width="stretch")

        if fairness_df is not None and not fairness_df.empty:
            fair_scope = (
                "Cross-Validation (Out-of-Fold)"
                if str(bundle.get("model_version", "v1")) == "v2"
                else "Held-Out Test"
            )
            st.markdown(f"**{fair_scope} Subgroup Breakdown (`Sex`, `Age_Group`, `Income_Group`)**")
            cols = [
                c
                for c in (
                    "attribute",
                    "subgroup",
                    "n_samples",
                    "macro_f1",
                    "recall_0",
                    "recall_1",
                    "recall_2",
                )
                if c in fairness_df.columns
            ]
            st.dataframe(fairness_df[cols].round(4), hide_index=True, width="stretch")

    st.space("medium")
    render_disclaimer_banner(compact=True)


def render_about_view(
    pages: dict[str, st.Page],
    bundle: dict[str, Any],
    fairness_df: pd.DataFrame | None,
) -> None:
    """Render the plain-language About, Methodology & User Guide page."""
    render_page_header(
        "About & User Guide",
        "How GlucoLens works — and what it cannot tell you",
        "Clear background on the data, the three-class model, and responsible interpretation.",
    )

    render_disclaimer_banner()
    st.space("medium")

    c1, c2 = st.columns(2, gap="large")
    with c1, st.container(border=True, key="card-about-how"):
        st.markdown("### How to use this tool")
        st.markdown(
            """
1. Open **Health Assessment** and answer 6 plain-language sections (`21` questions total).
2. If you do not know your BMI, use the built-in Metric/Imperial calculator inside **Body Measurements**.
3. Switch between **Guided steps** (one topic at a time) and **All sections** (collapsible overview) anytime without losing your answers.
4. Review your screening category, all three class probabilities, the top factors driving the estimate, and your nearest survey health profile.
"""
        )
        if st.button(
            "Go to Health Assessment",
            key="about_go_assess",
            type="primary",
            icon=":material/arrow_forward:",
        ):
            st.switch_page(pages["assessment"])

    with c2, st.container(border=True, key="card-about-model"):
        st.markdown("### Under the hood (plain overview)")
        if str(bundle.get("model_version", "v1")) == "v2":
            comps = ", ".join(f"`{k}`" for k in bundle.get("component_weights", {})) or "`GBDT`"
            classifier_line = (
                f"- **Classifier (v2):** Calibrated gradient-boosted tree ensemble ({comps}) "
                "with a Macro-F1-optimized decision rule, selected by true nested cross-validation."
            )
            shap_line = (
                "- **Explainability:** Model-agnostic probability-space SHAP (Kernel SHAP) on the "
                "21 original answers, so contributions add up to each class probability."
            )
        else:
            classifier_line = "- **Classifier:** Ordinal two-boundary gradient-boosted trees (Frank & Hall `LightGBM`) separating `No Diabetes` from `Prediabetes + Diabetes`, and `Diabetes` from the rest."
            shap_line = "- **Explainability:** Exact probability-space `TreeSHAP` values show how each answer shifts each class probability from the cohort baseline."
        st.markdown(
            f"""
- **Dataset:** CDC *Behavioral Risk Factor Surveillance System (BRFSS) 2015* (`253,680` adults across the US).
{classifier_line}
{shap_line}
- **Health Profiles:** `6` unsupervised K-Means profile clusters built strictly from health and demographic features without target labels.
"""
        )

    st.space("medium")
    with st.container(border=True, key="card-about-limits"):
        st.markdown("### Honest limitations & fairness notes")
        test_m = bundle.get("test_metrics", {})
        is_v2_bundle = str(bundle.get("model_version", "v1")) == "v2"
        metric_src = test_m if test_m else bundle.get("cv_metrics", {})
        metric_scope = "test" if test_m else "cross-validation"
        rec1 = float(metric_src.get("recall_1", 0.0)) * 100.0
        prec1 = float(metric_src.get("precision_1", 0.0)) * 100.0
        mf1 = float(metric_src.get("macro_f1", 0.0))
        st.markdown(
            f"""
- **Why Prediabetes (`Class 1`) is hard to detect:** Prediabetes represents only **1.83%** of survey respondents and shares overlapping everyday health traits with both healthy and diabetic respondents. Without blood glucose or HbA1c lab tests, self-reported survey answers alone yield modest {metric_scope} separation (`Macro-F1 = {mf1:.4f}`, `Class 1 Recall = {rec1:.1f}%`, `Class 1 Precision = {prec1:.1f}%`).
- **Self-reported survey limits:** Responses reflect memory and awareness at the time of the phone survey; undiagnosed individuals appear as `No Diabetes` in the training labels.
- **Subgroup sensitivity differences:** Recall varies across age brackets and household income groups (shown below from the {"cross-validation (out-of-fold)" if is_v2_bundle else "held-out test"} audit).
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
                        "attribute": "Demographic Attribute",
                        "attr_macro_f1_gap": "Macro-F1 Gap",
                        "attr_recall_1_gap": "Prediabetes Recall Gap",
                        "attr_recall_2_gap": "Diabetes Recall Gap",
                    }
                )
            )
            st.dataframe(gap_df.round(4), hide_index=True, width="stretch")
