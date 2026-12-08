"""Reusable design-system UI components for GlucoLens."""

from __future__ import annotations

from html import escape
from typing import Any

import numpy as np
import streamlit as st

from app.ui.content import (
    APP_NAME,
    BMI_MAX,
    BMI_MIN,
    BMI_MODEL_CAP,
    CLASS_META,
    DISCLAIMER,
    QUESTIONS,
    REVIEW_STEP_INDEX,
    STEP_TITLES,
    STEPS,
    bmi_category,
)
from app.ui.state import (
    completion_counts,
    reset_assessment,
    seed_widget_key,
    set_answer,
    step_completion_counts,
    sync_widget_to_answer,
)
from data_mining.config import CLASS_IDS

_SVG_ICONS: dict[str, str] = {
    "info": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>'
    ),
    "success": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/></svg>'
    ),
    "warning": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/>'
        '<path d="M12 9v4"/><path d="M12 17h.01"/></svg>'
    ),
    "danger": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<polygon points="7.86 2 16.14 2 22 7.86 22 16.14 16.14 22 7.86 22 2 16.14 2 7.86 7.86 2"/>'
        '<line x1="12" y1="8" x2="12" y2="12"/><line x1="12" y1="16" x2="12.01" y2="16"/></svg>'
    ),
    "shield": (
        '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10"/></svg>'
    ),
}


def render_callout(title: str, body: str, tone: str = "info") -> None:
    """Render an accessible status callout with dual icon + color encoding."""
    safe_tone = tone if tone in ("info", "success", "warning", "danger") else "info"
    icon = _SVG_ICONS.get(safe_tone, _SVG_ICONS["info"])
    st.html(
        f'<div class="gl-callout gl-tone-{safe_tone}" role="note" aria-label="{escape(title)}">'
        f"{icon}"
        f"<div><strong>{escape(title)}</strong><p>{escape(body)}</p></div>"
        f"</div>"
    )


def render_disclaimer_banner(compact: bool = False) -> None:
    """Render the mandatory educational and non-diagnostic disclaimer."""
    title = "Educational & Research Tool" if compact else "Important Medical Notice"
    st.html(
        f'<section class="gl-callout gl-tone-info" role="note" '
        f'aria-label="Educational and medical disclaimer">'
        f"{_SVG_ICONS['shield']}"
        f"<div><strong>{escape(title)}</strong><p>{escape(DISCLAIMER)}</p></div>"
        f"</section>"
    )


def render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    """Render a consistent page header with eyebrow kicker, H1, and lead copy."""
    st.html(
        f'<header class="gl-page-header">'
        f'<span class="gl-eyebrow">{escape(eyebrow)}</span>'
        f'<h1 class="gl-h1">{escape(title)}</h1>'
        f'<p class="gl-lead">{escape(subtitle)}</p>'
        f"</header>"
    )


def render_step_progress(current_step: int, answers: dict[str, Any]) -> None:
    """Render the 7-stage horizontal step progress bar and completion summary."""
    answered, total = completion_counts(answers)
    items_html: list[str] = []
    for idx, label in enumerate(STEP_TITLES):
        if idx < len(STEPS):
            step_done, step_total = step_completion_counts(idx, answers)
            is_done = step_done == step_total and idx != current_step
        else:
            is_done = False

        cls = "current" if idx == current_step else ("done" if is_done else "")
        aria_curr = ' aria-current="step"' if idx == current_step else ""
        items_html.append(
            f'<li class="{cls}"{aria_curr}>'
            f'<div class="bar"></div>'
            f'<span class="lbl">{idx + 1}. {escape(label)}</span>'
            f"</li>"
        )

    step_name = STEP_TITLES[current_step]
    st.html(
        f'<nav aria-label="Assessment progress">'
        f'<ol class="gl-steps">{"".join(items_html)}</ol>'
        f'<div class="gl-step-meta">'
        f"Step {current_step + 1} of {len(STEP_TITLES)}: <strong>{escape(step_name)}</strong>"
        f" &middot; {answered} of {total} questions answered"
        f"</div></nav>"
    )


def _render_field_error(message: str | None) -> None:
    if not message:
        return
    st.html(
        f'<div class="gl-field-error" role="alert">'
        f"{_SVG_ICONS['danger']}<span>{escape(message)}</span>"
        f"</div>"
    )


def render_bmi_calculator_card() -> None:
    """Render an inline metric/imperial BMI helper inside the Body Measurements step."""
    with st.container(border=True, key="card-muted-bmi-calc"):
        st.markdown("**Need to calculate your BMI?**")
        st.caption(
            "Choose Metric or Imperial units, enter height and weight, then apply the value."
        )
        unit = st.segmented_control(
            "Measurement units",
            options=["Metric (cm, kg)", "Imperial (ft/in, lb)"],
            key="bmi_unit",
            label_visibility="collapsed",
        )
        if unit is None:
            unit = "Metric (cm, kg)"

        if unit.startswith("Metric"):
            c1, c2 = st.columns(2)
            with c1:
                h_cm = st.number_input(
                    "Height (cm)",
                    min_value=100.0,
                    max_value=240.0,
                    step=0.5,
                    format="%.1f",
                    key="calc_height_cm",
                )
            with c2:
                w_kg = st.number_input(
                    "Weight (kg)",
                    min_value=25.0,
                    max_value=250.0,
                    step=0.5,
                    format="%.1f",
                    key="calc_weight_kg",
                )
            raw_bmi = float(w_kg) / ((float(h_cm) / 100.0) ** 2)
        else:
            c1, c2, c3 = st.columns(3)
            with c1:
                h_ft = st.number_input(
                    "Feet",
                    min_value=3,
                    max_value=7,
                    step=1,
                    key="calc_height_ft",
                )
            with c2:
                h_in = st.number_input(
                    "Inches",
                    min_value=0,
                    max_value=11,
                    step=1,
                    key="calc_height_in",
                )
            with c3:
                w_lb = st.number_input(
                    "Weight (lb)",
                    min_value=60.0,
                    max_value=550.0,
                    step=1.0,
                    format="%.0f",
                    key="calc_weight_lb",
                )
            total_in = max(float(h_ft) * 12.0 + float(h_in), 36.0)
            raw_bmi = 703.0 * float(w_lb) / (total_in**2)

        clamped_bmi = round(float(np.clip(raw_bmi, BMI_MIN, BMI_MAX)), 1)
        cat_label = bmi_category(clamped_bmi)
        c_prev, c_btn = st.columns([1.4, 1.0], vertical_alignment="center")
        with c_prev:
            st.markdown(f"Calculated BMI: **`{clamped_bmi:.1f}`** ({cat_label})")
        with c_btn:
            if st.button("Use this BMI", key="btn_apply_bmi", width="stretch"):
                set_answer("BMI", clamped_bmi)
                st.toast(f"BMI set to {clamped_bmi:.1f} ({cat_label}).", icon=":material/check:")
                st.rerun()


def render_question_control(col: str, field_error: str | None = None) -> None:
    """Render one accessible, plain-language input control backed by canonical state."""
    q = QUESTIONS[col]
    seed_widget_key(col)
    label_text = f"{q.label} *"

    if q.kind in ("yesno", "choice"):
        opts = list(q.options.keys())
        st.radio(
            label_text,
            options=opts,
            index=None,
            format_func=lambda k, m=q.options: m[k],
            horizontal=True,
            help=q.help,
            key=f"w_{col}",
            on_change=sync_widget_to_answer,
            args=(col,),
        )
    elif q.kind == "select":
        opts = list(q.options.keys())
        st.selectbox(
            label_text,
            options=opts,
            index=None,
            placeholder="Choose an option...",
            format_func=lambda k, m=q.options: m[k],
            help=q.help,
            key=f"w_{col}",
            on_change=sync_widget_to_answer,
            args=(col,),
        )
    elif q.kind == "bmi":
        st.number_input(
            label_text,
            min_value=BMI_MIN,
            max_value=BMI_MAX,
            value=None,
            step=0.1,
            format="%.1f",
            placeholder="Enter BMI between 12.0 and 98.0",
            help=q.help,
            key=f"w_{col}",
            on_change=sync_widget_to_answer,
            args=(col,),
        )
        curr_bmi = st.session_state["answers"].get("BMI")
        if curr_bmi is not None:
            cat_label = bmi_category(float(curr_bmi))
            st.badge(
                f"WHO Category: {cat_label}", icon=":material/monitor_weight:", color="primary"
            )
            if float(curr_bmi) > BMI_MODEL_CAP:
                st.caption(
                    f"Note: Values above {BMI_MODEL_CAP:.0f} are accepted and capped at "
                    f"{BMI_MODEL_CAP:.0f} during model inference to reduce survey outlier noise."
                )
    elif q.kind == "days":
        st.number_input(
            label_text,
            min_value=0,
            max_value=30,
            value=None,
            step=1,
            placeholder="Whole number of days (0 – 30)",
            help=q.help,
            key=f"w_{col}",
            on_change=sync_widget_to_answer,
            args=(col,),
        )
        with st.container(horizontal=True, wrap=True, gap="small"):
            for lbl, preset_val in (("0 days", 0), ("3 days", 3), ("7 days", 7), ("14 days", 14)):
                if st.button(lbl, key=f"quick_{col}_{preset_val}"):
                    set_answer(col, preset_val)
                    st.rerun()

    _render_field_error(field_error)


def render_probability_bars_html(probabilities: list[float], predicted_class: int) -> None:
    """Render semantic accessible progress bars across all three diabetes classes."""
    rows: list[str] = []
    for cls_id in CLASS_IDS:
        meta = CLASS_META[cls_id]
        pct = float(probabilities[cls_id]) * 100.0
        bar_w = min(max(pct, 0.0), 100.0)
        tag = '<span class="gl-tag">Screening Category</span>' if cls_id == predicted_class else ""
        rows.append(
            f'<li class="gl-prob-row gl-tone-{meta.tone}">'
            f'<div class="gl-prob-head">'
            f'<span class="gl-prob-name">Class {cls_id}: {escape(meta.label)}{tag}</span>'
            f'<span class="gl-prob-val">{pct:.1f}%</span>'
            f"</div>"
            f'<div class="gl-prob-track" role="progressbar" aria-valuenow="{pct:.1f}" '
            f'aria-valuemin="0" aria-valuemax="100" '
            f'aria-label="{escape(meta.label)} model probability {pct:.1f}%">'
            f'<div class="gl-prob-fill" style="width:{bar_w:.2f}%"></div>'
            f"</div>"
            f"</li>"
        )
    st.html(f'<ul class="gl-prob">{"".join(rows)}</ul>')


def render_skeleton_loading() -> None:
    """Show a lightweight skeleton placeholder while loading artifacts or computing."""
    st.html(
        '<div class="gl-skel" aria-hidden="true">'
        '<span class="lg"></span>'
        '<span style="width:70%"></span>'
        '<span style="width:88%"></span>'
        '<span style="width:55%"></span>'
        "</div>"
    )


@st.dialog("Clear your current answers?", width="small")
def open_reset_confirm_dialog() -> None:
    """Confirm destructive reset before clearing entered health answers and results."""
    st.write(
        "This will erase all answers you have entered so far and clear any displayed results. "
        "You can reload a sample profile anytime."
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Cancel", key="dlg_cancel_reset", width="stretch"):
            st.rerun()
    with c2:
        if st.button(
            "Yes, clear answers", key="dlg_confirm_reset", type="primary", width="stretch"
        ):
            reset_assessment()
            st.toast("Assessment cleared.", icon=":material/refresh:")
            st.rerun()


@st.dialog("How to Use GlucoLens", width="medium")
def open_quick_guide_dialog() -> None:
    """Modal quick guide accessible from any page."""
    st.markdown(
        f"""
1. **Start an Assessment (or Try a Sample):** Open **Health Assessment** and answer 6 short
   sections (`21` questions total), or click any example profile on **Home** to explore right away.
2. **Navigate Without Losing Answers:** Move freely between steps or switch between *Guided steps*
   and *All sections* — all answers stay saved in your current session.
3. **Review Screening Results Responsibly:** See the model's screening category, all three class
   probabilities (`No Diabetes`, `Prediabetes`, `Diabetes`), plain-language SHAP factors, and your
   nearest survey health-profile group.
4. **Medical Notice:** {DISCLAIMER}
"""
    )
    if st.button("Got it", key="dlg_close_guide", type="primary", width="stretch"):
        st.rerun()


def render_footer() -> None:
    """Render consistent footer across all pages."""
    st.html(
        f'<footer class="gl-footer">'
        f"<span><strong>{escape(APP_NAME)}</strong> &middot; CDC BRFSS 2015 Research Explorer "
        f"(n = 253,680)</span>"
        f"<span>{escape(DISCLAIMER)}</span>"
        f"</footer>"
    )


def get_review_step_index() -> int:
    """Return canonical index of the Review & Submit step."""
    return REVIEW_STEP_INDEX
