"""Các thành phần giao diện tái sử dụng cho GlucoLens (tiếng Việt, chuẩn WCAG 2.2 AA)."""

from __future__ import annotations

from html import escape
from typing import Any

import numpy as np
import pandas as pd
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
    STEP_SHORT_TITLES,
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
    """Hiển thị thông báo trạng thái kết hợp đồng thời biểu tượng và màu sắc."""
    safe_tone = tone if tone in ("info", "success", "warning", "danger") else "info"
    icon = _SVG_ICONS.get(safe_tone, _SVG_ICONS["info"])
    st.html(
        f'<div class="gl-callout gl-tone-{safe_tone}" role="note" aria-label="{escape(title)}">'
        f"{icon}"
        f"<div><strong>{escape(title)}</strong><p>{escape(body)}</p></div>"
        f"</div>"
    )


def render_disclaimer_banner(compact: bool = False) -> None:
    """Hiển thị cảnh báo bắt buộc về mục đích giáo dục và không thay thế chẩn đoán."""
    title = "Công cụ giáo dục & nghiên cứu" if compact else "Lưu ý y khoa quan trọng"
    st.html(
        f'<section class="gl-callout gl-tone-info" role="note" '
        f'aria-label="Cảnh báo giáo dục và y khoa">'
        f"{_SVG_ICONS['shield']}"
        f"<div><strong>{escape(title)}</strong><p>{escape(DISCLAIMER)}</p></div>"
        f"</section>"
    )


def render_page_header(context: str, title: str, subtitle: str) -> None:
    """Hiển thị tiêu đề trang đồng nhất (nhãn ngữ cảnh sentence-case, H1, mô tả ngắn)."""
    st.html(
        f'<header class="gl-page-header">'
        f'<div class="gl-context-label">{escape(context)}</div>'
        f'<h1 class="gl-h1">{escape(title)}</h1>'
        f'<p class="gl-lead">{escape(subtitle)}</p>'
        f"</header>"
    )


def render_step_progress(current_step: int, answers: dict[str, Any]) -> None:
    """Hiển thị thanh tiến độ 7 chặng nằm ngang kèm số câu đã hoàn tất."""
    answered, total = completion_counts(answers)
    items_html: list[str] = []
    for idx, short_label in enumerate(STEP_SHORT_TITLES):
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
            f'<span class="lbl">{idx + 1}. {escape(short_label)}</span>'
            f"</li>"
        )

    step_name = STEP_TITLES[current_step]
    st.html(
        f'<nav aria-label="Tiến độ đánh giá">'
        f'<ol class="gl-steps">{"".join(items_html)}</ol>'
        f'<div class="gl-step-meta">'
        f"Bước {current_step + 1} / {len(STEP_TITLES)}: <strong>{escape(step_name)}</strong>"
        f" · Đã trả lời {answered}/{total} câu hỏi"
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


def _apply_bmi_value(bmi_value: float, category_label: str) -> None:
    set_answer("BMI", bmi_value)
    st.toast(f"Đã điền BMI = {bmi_value:.1f} ({category_label}).", icon=":material/check:")


def render_bmi_calculator_card() -> None:
    """Hiển thị bộ tính nhanh chỉ số BMI theo hệ mét hoặc hệ Anh."""
    with st.container(border=True, key="card-muted-bmi-calc"):
        st.markdown("**Chưa biết chỉ số BMI của bạn?**")
        st.caption("Chọn đơn vị, nhập chiều cao và cân nặng, rồi nhấn áp dụng để điền tự động.")
        unit = st.segmented_control(
            "Đơn vị đo",
            options=["Hệ mét (cm, kg)", "Hệ Anh (ft/in, lb)"],
            key="bmi_unit",
            label_visibility="collapsed",
        )
        if unit is None:
            unit = "Hệ mét (cm, kg)"

        if unit.startswith("Hệ mét"):
            c1, c2 = st.columns(2)
            with c1:
                h_cm = st.number_input(
                    "Chiều cao (cm)",
                    min_value=100.0,
                    max_value=240.0,
                    step=0.5,
                    format="%.1f",
                    key="calc_height_cm",
                )
            with c2:
                w_kg = st.number_input(
                    "Cân nặng (kg)",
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
                    "Feet", min_value=3, max_value=7, step=1, key="calc_height_ft"
                )
            with c2:
                h_in = st.number_input(
                    "Inch", min_value=0, max_value=11, step=1, key="calc_height_in"
                )
            with c3:
                w_lb = st.number_input(
                    "Cân nặng (lb)",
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
        c_prev, c_btn = st.columns([1.3, 1.1], vertical_alignment="center")
        with c_prev:
            st.markdown(f"BMI ước tính: **`{clamped_bmi:.1f}`** ({cat_label})")
        with c_btn:
            st.button(
                "Áp dụng chỉ số BMI này",
                key="btn_apply_bmi",
                width="stretch",
                on_click=_apply_bmi_value,
                args=(clamped_bmi, cat_label),
            )


def render_question_control(col: str, field_error: str | None = None) -> None:
    """Hiển thị một trường câu hỏi tiếng Việt dễ tiếp cận liên kết với session state."""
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
            placeholder="Chọn một mục...",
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
            placeholder="Nhập BMI từ 12.0 đến 98.0",
            help=q.help,
            key=f"w_{col}",
            on_change=sync_widget_to_answer,
            args=(col,),
        )
        curr_bmi = st.session_state["answers"].get("BMI")
        if curr_bmi is not None:
            cat_label = bmi_category(float(curr_bmi))
            st.badge(
                f"Phân loại WHO: {cat_label}",
                icon=":material/monitor_weight:",
                color="primary",
            )
            if float(curr_bmi) > BMI_MODEL_CAP:
                st.caption(
                    f"Lưu ý: Giá trị trên {BMI_MODEL_CAP:.0f} vẫn được chấp nhận và được giới hạn "
                    f"ở mức {BMI_MODEL_CAP:.0f} khi mô hình suy luận để giảm nhiễu ngoại lai."
                )
    elif q.kind == "days":
        st.number_input(
            label_text,
            min_value=0,
            max_value=30,
            value=None,
            step=1,
            placeholder="Số ngày nguyên (0 – 30)",
            help=q.help,
            key=f"w_{col}",
            on_change=sync_widget_to_answer,
            args=(col,),
        )
        with st.container(horizontal=True, wrap=True, gap="small"):
            for lbl, preset_val in (("0 ngày", 0), ("3 ngày", 3), ("7 ngày", 7), ("14 ngày", 14)):
                st.button(
                    lbl,
                    key=f"quick_{col}_{preset_val}",
                    on_click=set_answer,
                    args=(col, preset_val),
                )

    _render_field_error(field_error)


def render_probability_bars_html(probabilities: list[float], predicted_class: int) -> None:
    """Hiển thị 3 thanh xác suất dễ đọc kèm thuộc tính ARIA đầy đủ."""
    rows: list[str] = []
    for cls_id in CLASS_IDS:
        meta = CLASS_META[cls_id]
        pct = float(probabilities[cls_id]) * 100.0
        bar_w = min(max(pct, 0.0), 100.0)
        tag = '<span class="gl-tag">Nhóm sàng lọc</span>' if cls_id == predicted_class else ""
        rows.append(
            f'<li class="gl-prob-row gl-tone-{meta.tone}">'
            f'<div class="gl-prob-head">'
            f'<span class="gl-prob-name">Nhóm {cls_id}: {escape(meta.label)}{tag}</span>'
            f'<span class="gl-prob-val">{pct:.1f}%</span>'
            f"</div>"
            f'<div class="gl-prob-track" role="progressbar" aria-valuenow="{pct:.1f}" '
            f'aria-valuemin="0" aria-valuemax="100" '
            f'aria-label="{escape(meta.label)} xác suất mô hình {pct:.1f}%">'
            f'<div class="gl-prob-fill" style="width:{bar_w:.2f}%"></div>'
            f"</div>"
            f"</li>"
        )
    st.html(f'<ul class="gl-prob">{"".join(rows)}</ul>')


def render_data_table_html(
    df: pd.DataFrame,
    aria_label: str,
    max_height_px: int | None = None,
) -> None:
    """Kết xuất bảng HTML ngữ nghĩa tương thích Sáng/Tối (không bị nền trắng ở Dark mode)."""
    if df is None or df.empty:
        st.caption("Không có dữ liệu để hiển thị.")
        return

    cols = list(df.columns)
    numeric_cols = {
        c
        for c in cols
        if pd.api.types.is_numeric_dtype(df[c])
        or all(
            isinstance(v, str) and (v.startswith(("+", "-")) or v.replace(".", "", 1).isdigit())
            for v in df[c].dropna().head(5)
        )
    }
    thead = "".join(
        f'<th scope="col" class="{"num" if c in numeric_cols else ""}">{escape(str(c))}</th>'
        for c in cols
    )
    body_rows: list[str] = []
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            val = row[c]
            text = "—" if val is None or (isinstance(val, float) and np.isnan(val)) else str(val)
            cls_attr = ' class="num"' if c in numeric_cols else ""
            cells.append(f"<td{cls_attr}>{escape(text)}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    style_attr = f' style="max-height:{max_height_px}px; overflow-y:auto;"' if max_height_px else ""
    st.html(
        f'<div class="gl-table-wrap"{style_attr} role="region" aria-label="{escape(aria_label)}">'
        f'<table class="gl-table">'
        f"<thead><tr>{thead}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody>"
        f"</table></div>"
    )


def render_skeleton_loading() -> None:
    """Khung giữ chỗ nhẹ trong lúc nạp mô hình hoặc tính toán."""
    st.html(
        '<div class="gl-skel" aria-hidden="true">'
        '<span class="lg"></span>'
        '<span style="width:70%"></span>'
        '<span style="width:88%"></span>'
        '<span style="width:55%"></span>'
        "</div>"
    )


@st.dialog("Xóa các câu trả lời hiện tại?", width="small")
def open_reset_confirm_dialog() -> None:
    """Xác nhận trước khi xóa toàn bộ câu trả lời và kết quả đã nhập."""
    st.write(
        "Thao tác này sẽ xóa toàn bộ câu trả lời bạn đã nhập cùng kết quả đang hiển thị. "
        "Bạn có thể tải lại hồ sơ mẫu bất cứ lúc nào."
    )
    c1, c2 = st.columns(2)
    with c1:
        if st.button("Hủy", key="dlg_cancel_reset", width="stretch"):
            st.rerun()
    with c2:
        if st.button(
            "Có, xóa câu trả lời", key="dlg_confirm_reset", type="primary", width="stretch"
        ):
            reset_assessment()
            st.toast("Đã xóa biểu mẫu đánh giá.", icon=":material/refresh:")
            st.rerun()


@st.dialog("Hướng dẫn sử dụng GlucoLens", width="medium")
def open_quick_guide_dialog() -> None:
    """Hộp thoại hướng dẫn nhanh mở được từ mọi trang."""
    st.markdown(
        f"""
1. **Bắt đầu đánh giá (hoặc thử mẫu 1 chạm):** Vào **Đánh giá sức khỏe** và điền 6 mục ngắn
   (`21` câu hỏi), hoặc nhấn **Xem thử hồ sơ này** ngay trên **Trang chủ**.
2. **Thao tác tối giản, không mất dữ liệu:** Dùng các nút điền nhanh theo từng mục, chuyển đổi
   giữa *Theo từng bước* và *Tất cả các mục* bất kỳ lúc nào mà vẫn giữ nguyên mọi câu trả lời.
3. **Đổi giao diện Sáng / Tối:** Nhấn biểu tượng mặt trời / mặt trăng ở góc trên bên phải thanh điều hướng để chuyển giữa Chế độ sáng và Chế độ tối.
4. **Đọc kết quả có trách nhiệm:** Xem nhóm sàng lọc, xác suất cả ba nhóm (*Không mắc tiểu đường*,
   *Tiền tiểu đường*, *Tiểu đường*), giải thích SHAP và nhóm hồ sơ khảo sát tương đồng.
5. **Lưu ý y khoa:** {DISCLAIMER}
"""
    )
    if st.button("Đã hiểu", key="dlg_close_guide", type="primary", width="stretch"):
        st.rerun()


def render_footer() -> None:
    """Hiển thị chân trang đồng nhất trên toàn bộ các trang."""
    st.html(
        f'<footer class="gl-footer">'
        f"<span><strong>{escape(APP_NAME)}</strong> · Khám phá Nguy cơ Tiểu đường · "
        f"CDC BRFSS 2015 (n = 253,680)</span>"
        f"<span>{escape(DISCLAIMER)}</span>"
        f"</footer>"
    )


def get_review_step_index() -> int:
    """Trả về chỉ số bước Xem lại & Gửi."""
    return REVIEW_STEP_INDEX
