"""Biểu đồ Plotly và Matplotlib TreeSHAP tương thích Sáng/Tối (IAI · UET–VNU)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
from plotly.subplots import make_subplots

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app.ui.content import (
    CLASS_META,
    CLUSTER_NAMES_VI,
    FEATURE_NAMES,
    format_feature_value,
)
from app.ui.theme import FONT_STACK, get_class_colors, get_tokens, normalize_theme_mode
from data_mining.config import CLASS_IDS


def _hover_style(tokens: dict[str, str]) -> dict[str, Any]:
    return {
        "bgcolor": tokens["surface-elevated"],
        "bordercolor": tokens["border"],
        "font": {"color": tokens["text"], "family": FONT_STACK, "size": 12.5},
    }


def build_plain_probability_chart(
    probabilities: list[float],
    predicted_class: int,
    theme_mode: str = "light",
) -> go.Figure:
    """Biểu đồ cột ngang xác suất 3 nhóm (tương thích chế độ Sáng/Tối)."""
    tokens = get_tokens(theme_mode)
    cls_colors = get_class_colors(theme_mode)
    labels = [
        f"{CLASS_META[c].label}" + (" (Sàng lọc)" if c == predicted_class else "")
        for c in reversed(CLASS_IDS)
    ]
    probs_pct = [float(probabilities[c]) * 100.0 for c in reversed(CLASS_IDS)]
    colors = [cls_colors[c][0] for c in reversed(CLASS_IDS)]

    fig = go.Figure(
        go.Bar(
            x=probs_pct,
            y=labels,
            orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            text=[f"{p:.1f}%" for p in probs_pct],
            textposition="outside",
            textfont={"color": tokens["text"]},
            cliponaxis=False,
            hovertemplate="%{y}<br>Xác suất mô hình: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        height=230,
        margin={"l": 10, "r": 58, "t": 12, "b": 32},
        xaxis={
            "title": {"text": "Xác suất mô hình (%)", "font": {"color": tokens["text-muted"]}},
            "range": [0, max(105.0, max(probs_pct) * 1.2)],
            "gridcolor": tokens["border-soft"],
            "tickfont": {"color": tokens["text-muted"]},
            "zeroline": False,
        },
        yaxis={"automargin": True, "tickfont": {"color": tokens["text"]}},
        font={"family": FONT_STACK, "color": tokens["text"], "size": 13},
        hoverlabel=_hover_style(tokens),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        dragmode=False,
    )
    return fig


def build_plain_shap_chart(
    explanation: shap.Explanation,
    class_idx: int,
    top_n: int = 8,
    shap_space: str = "probability",
    theme_mode: str = "light",
    feature_names_map: dict[str, str] | None = None,
    value_formatter: Callable[[str, float | None], str] | None = None,
) -> go.Figure:
    """Biểu đồ top yếu tố SHAP tăng/giảm dễ hiểu (điểm phần trăm hoặc log-odds)."""
    names_map = feature_names_map or FEATURE_NAMES
    val_fmt = value_formatter or format_feature_value
    tokens = get_tokens(theme_mode)
    neg_bar = "#506A8A" if normalize_theme_mode(theme_mode) == "dark" else "#5D738E"
    scale = 100.0 if shap_space == "probability" else 1.0
    unit = "đpt" if shap_space == "probability" else "log-odds"
    values = np.asarray(explanation.values, dtype=np.float64) * scale
    data_vals = np.asarray(explanation.data, dtype=np.float64)
    feat_names = list(explanation.feature_names)

    order = np.argsort(np.abs(values))[::-1][:top_n]
    order = order[::-1]

    y_labels: list[str] = []
    x_vals: list[float] = []
    bar_colors: list[str] = []
    hover_text: list[str] = []
    text_labels: list[str] = []

    cls_label = CLASS_META[class_idx].label
    metric_noun = "xác suất" if shap_space == "probability" else "điểm log-odds"
    for idx in order:
        col = feat_names[idx]
        pretty_name = names_map.get(col, col)
        pretty_val = val_fmt(
            col, None if not np.isfinite(data_vals[idx]) else float(data_vals[idx])
        )
        shift = float(values[idx])
        arrow = "▲" if shift >= 0 else "▼"
        y_labels.append(f"{pretty_name}: {pretty_val}")
        x_vals.append(shift)
        bar_colors.append(tokens["primary"] if shift >= 0 else neg_bar)
        text_labels.append(f"{arrow} {shift:+.2f} {unit}")
        direction = (
            f"Đẩy {metric_noun} nhóm {cls_label} lên"
            if shift >= 0
            else f"Kéo {metric_noun} nhóm {cls_label} xuống"
        )
        hover_text.append(f"{pretty_name} ({pretty_val})<br>{direction}: {shift:+.2f} {unit}")

    max_abs = max((abs(v) for v in x_vals), default=1.0)
    pad = max(max_abs * 0.4, 0.6)

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=y_labels,
            orientation="h",
            marker_color=bar_colors,
            text=text_labels,
            textposition="outside",
            textfont={"color": tokens["text"]},
            cliponaxis=False,
            hovertext=hover_text,
            hoverinfo="text",
        )
    )
    fig.add_vline(x=0.0, line_color=tokens["border-control"], line_width=1.5)
    axis_title = (
        f"Thay đổi xác suất nhóm {cls_label} (điểm phần trăm — đpt)"
        if shap_space == "probability"
        else f"Thay đổi log-odds nhóm {cls_label}"
    )
    fig.update_layout(
        height=max(300, 38 * len(order) + 64),
        margin={"l": 10, "r": 72, "t": 18, "b": 40},
        xaxis={
            "title": {"text": axis_title, "font": {"color": tokens["text-muted"]}},
            "range": [-(max_abs + pad), max_abs + pad],
            "gridcolor": tokens["border-soft"],
            "tickfont": {"color": tokens["text-muted"]},
            "zeroline": False,
        },
        yaxis={"automargin": True, "tickfont": {"color": tokens["text"]}},
        font={"family": FONT_STACK, "color": tokens["text"], "size": 12.5},
        hoverlabel=_hover_style(tokens),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        dragmode=False,
    )
    return fig


def build_all_clusters_chart(
    profiles_df: pd.DataFrame,
    assigned_cluster_id: int,
    cohort_at_risk_pct: float,
    cluster_metadata: dict[int, dict[str, object]] | None = None,
    theme_mode: str = "light",
) -> go.Figure:
    """So sánh tỷ lệ tiền tiểu đường + tiểu đường trên cả 6 nhóm hồ sơ sức khỏe."""
    del cluster_metadata  # Dùng từ điển tiếng Việt chuẩn từ content.py (không sửa joblib gốc).
    tokens = get_tokens(theme_mode)
    muted_bar = "#506A8A" if normalize_theme_mode(theme_mode) == "dark" else "#6C829B"

    sorted_df = profiles_df.sort_values("pct_at_risk", ascending=True).reset_index(drop=True)
    y_labels: list[str] = []
    colors: list[str] = []
    x_vals = sorted_df["pct_at_risk"].to_numpy(dtype=np.float64)

    for _, row in sorted_df.iterrows():
        cid = int(row["cluster_id"])
        vi_name = CLUSTER_NAMES_VI.get(cid, f"Nhóm {cid}")
        short_name = vi_name.split(": ", 1)[-1]
        if len(short_name) > 40:
            short_name = short_name[:37].rstrip() + "..."
        prefix = f"★ Nhóm {cid}" if cid == assigned_cluster_id else f"Nhóm {cid}"
        y_labels.append(f"{prefix} — {short_name}")
        colors.append(tokens["primary"] if cid == assigned_cluster_id else muted_bar)

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=y_labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in x_vals],
            textposition="outside",
            textfont={"color": tokens["text"]},
            cliponaxis=False,
            customdata=sorted_df[["pct_prediabetes", "pct_diabetes", "pct_total"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Tổng Tiền tiểu đường + Tiểu đường: %{x:.2f}%<br>"
                "Tiền tiểu đường: %{customdata[0]:.2f}% · Tiểu đường: %{customdata[1]:.2f}%<br>"
                "Tỷ trọng trong tập huấn luyện: %{customdata[2]:.1f}%<extra></extra>"
            ),
        )
    )
    if cohort_at_risk_pct > 0:
        fig.add_vline(
            x=cohort_at_risk_pct,
            line_dash="dash",
            line_color=tokens["brand-lime-ui"],
            line_width=2.0,
            annotation_text=f"TB quần thể: {cohort_at_risk_pct:.1f}%",
            annotation_position="top right",
            annotation_font={"color": tokens["brand-lime-text"], "size": 12},
        )

    max_x = max(float(x_vals.max()) if len(x_vals) else 35.0, cohort_at_risk_pct, 25.0)
    fig.update_layout(
        height=330,
        margin={"l": 10, "r": 58, "t": 36, "b": 40},
        xaxis={
            "title": {
                "text": "Tỷ lệ ghi nhận Tiền tiểu đường hoặc Tiểu đường (%)",
                "font": {"color": tokens["text-muted"]},
            },
            "range": [0, max_x * 1.25],
            "gridcolor": tokens["border-soft"],
            "tickfont": {"color": tokens["text-muted"]},
        },
        yaxis={"automargin": True, "tickfont": {"color": tokens["text"]}},
        font={"family": FONT_STACK, "color": tokens["text"], "size": 12.5},
        hoverlabel=_hover_style(tokens),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        dragmode=False,
    )
    return fig


def build_advanced_probability_and_score_chart(
    probabilities: list[float],
    multipliers: list[float],
    predicted_class: int,
    decision_rule: dict[str, Any] | None = None,
    theme_mode: str = "light",
) -> go.Figure:
    """Biểu đồ kỹ thuật 2 tầng so sánh xác suất hiệu chuẩn và điểm quyết định."""
    tokens = get_tokens(theme_mode)
    cls_colors = get_class_colors(theme_mode)
    labels = [f"Lớp {c}: {CLASS_META[c].label}" for c in CLASS_IDS]
    colors = [cls_colors[c][0] for c in CLASS_IDS]
    probs_pct = [p * 100.0 for p in probabilities]

    if decision_rule and decision_rule.get("type") == "affine":
        alphas = [float(x) for x in decision_rule["alpha"]]
        betas = [float(x) for x in decision_rule["beta"]]
        adj_scores = [p * a - b for p, a, b in zip(probabilities, alphas, betas)]
        score_title = "Điểm quyết định sau hiệu chỉnh (Quy tắc Affine α·P − β)"
        hover_tpl = "%{x}<br>Điểm Affine: %{y:.4f}<extra></extra>"
        custom_data = alphas
    else:
        adj_scores = [p * m for p, m in zip(probabilities, multipliers)]
        score_title = "Điểm quyết định sau nhân hệ số (P × Hệ số)"
        hover_tpl = "%{x}<br>Điểm quyết định: %{y:.4f}<br>Hệ số: %{customdata:.3f}x<extra></extra>"
        custom_data = multipliers

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            "Xác suất hiệu chuẩn của mô hình (%)",
            score_title,
        ),
        vertical_spacing=0.24,
    )

    fig.add_trace(
        go.Bar(
            x=labels,
            y=probs_pct,
            marker_color=colors,
            text=[f"{p:.2f}%" for p in probs_pct],
            textposition="outside",
            textfont={"color": tokens["text"]},
            hovertemplate="%{x}<br>Xác suất mô hình: %{y:.2f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )

    line_widths = [3.0 if c == predicted_class else 0.75 for c in CLASS_IDS]
    line_colors = [tokens["text"] if c == predicted_class else tokens["border"] for c in CLASS_IDS]
    fig.add_trace(
        go.Bar(
            x=labels,
            y=adj_scores,
            marker={"color": colors, "line": {"width": line_widths, "color": line_colors}},
            text=[
                f"{score:.3f}" + (" ★" if c == predicted_class else "")
                for c, score in zip(CLASS_IDS, adj_scores)
            ],
            textposition="outside",
            textfont={"color": tokens["text"]},
            customdata=custom_data,
            hovertemplate=hover_tpl,
        ),
        row=2,
        col=1,
    )

    max_prob = max(probs_pct) if probs_pct else 100.0
    max_score = max(adj_scores) if adj_scores else 1.0
    min_score = min(adj_scores) if adj_scores else 0.0
    fig.update_yaxes(
        title_text="Xác suất (%)",
        range=[0, max(18.0, max_prob * 1.26)],
        gridcolor=tokens["border-soft"],
        tickfont={"color": tokens["text-muted"]},
        title_font={"color": tokens["text-muted"]},
        row=1,
        col=1,
    )
    fig.update_yaxes(
        title_text="Điểm quyết định",
        range=[min(0.0, min_score * 1.2), max(0.3, max_score * 1.3)],
        gridcolor=tokens["border-soft"],
        tickfont={"color": tokens["text-muted"]},
        title_font={"color": tokens["text-muted"]},
        row=2,
        col=1,
    )
    fig.update_xaxes(tickfont={"color": tokens["text"]})
    fig.update_annotations(font={"color": tokens["text"], "family": FONT_STACK, "size": 13})
    fig.update_layout(
        showlegend=False,
        height=500,
        margin={"l": 25, "r": 25, "t": 44, "b": 30},
        font={"family": FONT_STACK, "color": tokens["text"], "size": 12.5},
        hoverlabel=_hover_style(tokens),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        dragmode=False,
    )
    return fig


def render_technical_waterfall_figure(
    explanation: shap.Explanation,
    class_idx: int,
    theme_mode: str = "light",
) -> plt.Figure:
    """Tạo biểu đồ TreeSHAP Waterfall Matplotlib rõ nét trên cả nền Sáng và Tối."""
    mode = normalize_theme_mode(theme_mode)
    tokens = get_tokens(mode)

    plt.close("all")
    fig = plt.figure(figsize=(9.0, 5.2), facecolor=tokens["surface"])
    shap.plots.waterfall(explanation, max_display=12, show=False)
    fig = plt.gcf()
    fig.patch.set_facecolor(tokens["surface"])

    for ax in fig.axes:
        ax.set_facecolor(tokens["surface"])
        ax.tick_params(colors=tokens["text"], which="both")
        ax.xaxis.label.set_color(tokens["text-muted"])
        ax.yaxis.label.set_color(tokens["text"])
        for spine in ax.spines.values():
            spine.set_color(tokens["border"])
        for txt in ax.texts:
            curr = txt.get_color()
            if mode == "dark" and str(curr).lower() in ("#000000", "black", "k", "#333333", "gray"):
                txt.set_color(tokens["text"])
            elif mode == "dark" and str(curr).lower() in ("#999999", "#888888", "#666666"):
                txt.set_color(tokens["text-muted"])

    main_ax = fig.axes[0]
    main_ax.set_title(
        f"Biểu đồ Waterfall SHAP — Lớp {class_idx}: {CLASS_META[class_idx].label}",
        fontsize=11.5,
        pad=14,
        color=tokens["text"],
        fontweight="bold",
    )
    fig.tight_layout()
    return fig


def build_shap_drivers_table(
    explanation: shap.Explanation,
    class_idx: int,
    feature_names_map: dict[str, str] | None = None,
    value_formatter: Callable[[str, float | None], str] | None = None,
) -> pd.DataFrame:
    """Tạo bảng xếp hạng toàn bộ yếu tố SHAP bằng tiếng Việt."""
    names_map = feature_names_map or FEATURE_NAMES
    val_fmt = value_formatter or format_feature_value
    values = np.asarray(explanation.values, dtype=np.float64)
    data_vals = np.asarray(explanation.data, dtype=np.float64)
    feat_names = list(explanation.feature_names)
    cls_label = CLASS_META[class_idx].label

    df = pd.DataFrame(
        {
            "Yếu tố": [names_map.get(c, c) for c in feat_names],
            "Mã biến": feat_names,
            "Giá trị của bạn": [
                val_fmt(c, None if not np.isfinite(v) else float(v))
                for c, v in zip(feat_names, data_vals)
            ],
            "Tác động SHAP": values,
            "|SHAP|": np.abs(values),
            "Chiều hướng": [
                f"Tăng P({cls_label})"
                if v > 0
                else (f"Giảm P({cls_label})" if v < 0 else "Trung tính")
                for v in values
            ],
        }
    )
    df = df.sort_values("|SHAP|", ascending=False).drop(columns=["|SHAP|"]).reset_index(drop=True)
    df["Tác động SHAP"] = df["Tác động SHAP"].map(lambda v: f"{v:+.4f}")
    return df
