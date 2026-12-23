"""Accessible, responsive Plotly and TreeSHAP visualizations for GlucoLens."""

from __future__ import annotations

from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
from plotly.subplots import make_subplots

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from app.ui.content import CLASS_META, FEATURE_NAMES, format_feature_value
from app.ui.theme import FONT_STACK, TOKENS
from data_mining.config import CLASS_IDS, CLASS_LABELS


def build_plain_probability_chart(
    probabilities: list[float],
    predicted_class: int,
) -> go.Figure:
    """Create a clean, mobile-friendly horizontal bar chart of the 3 class probabilities."""
    labels = [
        f"{CLASS_META[c].label}" + (" (Screening)" if c == predicted_class else "")
        for c in reversed(CLASS_IDS)
    ]
    probs_pct = [float(probabilities[c]) * 100.0 for c in reversed(CLASS_IDS)]
    colors = [CLASS_META[c].color for c in reversed(CLASS_IDS)]

    fig = go.Figure(
        go.Bar(
            x=probs_pct,
            y=labels,
            orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            text=[f"{p:.1f}%" for p in probs_pct],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}<br>Model Probability: %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(
        height=230,
        margin={"l": 10, "r": 55, "t": 12, "b": 28},
        xaxis={
            "title": "Model Probability (%)",
            "range": [0, max(105.0, max(probs_pct) * 1.18)],
            "gridcolor": TOKENS["border-soft"],
            "zeroline": False,
        },
        yaxis={"automargin": True},
        font={"family": FONT_STACK, "color": TOKENS["text"], "size": 13},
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
) -> go.Figure:
    """Plot top positive and negative plain-language SHAP contributions (pp or log-odds)."""
    scale = 100.0 if shap_space == "probability" else 1.0
    unit = "pp" if shap_space == "probability" else "log-odds"
    values = np.asarray(explanation.values, dtype=np.float64) * scale
    data_vals = np.asarray(explanation.data, dtype=np.float64)
    feat_names = list(explanation.feature_names)

    order = np.argsort(np.abs(values))[::-1][:top_n]
    order = order[::-1]  # largest at top of horizontal bar chart

    y_labels: list[str] = []
    x_vals: list[float] = []
    bar_colors: list[str] = []
    hover_text: list[str] = []
    text_labels: list[str] = []

    cls_label = CLASS_META[class_idx].label
    metric_noun = "probability" if shap_space == "probability" else "log-odds score"
    for idx in order:
        col = feat_names[idx]
        pretty_name = FEATURE_NAMES.get(col, col)
        pretty_val = format_feature_value(col, data_vals[idx])
        shift = float(values[idx])
        arrow = "▲" if shift >= 0 else "▼"
        y_labels.append(f"{pretty_name}: {pretty_val}")
        x_vals.append(shift)
        bar_colors.append(TOKENS["primary"] if shift >= 0 else "#64748B")
        text_labels.append(f"{arrow} {shift:+.2f} {unit}")
        direction = (
            f"Pushes {cls_label} {metric_noun} up"
            if shift >= 0
            else f"Pushes {cls_label} {metric_noun} down"
        )
        hover_text.append(f"{pretty_name} ({pretty_val})<br>{direction}: {shift:+.2f} {unit}")

    max_abs = max((abs(v) for v in x_vals), default=1.0)
    pad = max(max_abs * 0.35, 0.5)

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=y_labels,
            orientation="h",
            marker_color=bar_colors,
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            hovertext=hover_text,
            hoverinfo="text",
        )
    )
    fig.add_vline(x=0.0, line_color=TOKENS["border"], line_width=1.5)
    fig.update_layout(
        height=max(290, 38 * len(order) + 60),
        margin={"l": 10, "r": 65, "t": 18, "b": 34},
        xaxis={
            "title": f"Shift in {cls_label} Probability (percentage points)",
            "range": [-(max_abs + pad), max_abs + pad],
            "gridcolor": TOKENS["border-soft"],
            "zeroline": False,
        },
        yaxis={"automargin": True},
        font={"family": FONT_STACK, "color": TOKENS["text"], "size": 12.5},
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
) -> go.Figure:
    """Compare diabetes + prediabetes prevalence across all 6 discovered health profiles."""
    sorted_df = profiles_df.sort_values("pct_at_risk", ascending=True).reset_index(drop=True)
    y_labels: list[str] = []
    colors: list[str] = []
    x_vals = sorted_df["pct_at_risk"].to_numpy(dtype=np.float64)

    for _, row in sorted_df.iterrows():
        cid = int(row["cluster_id"])
        meta_name = (
            str(cluster_metadata[cid]["cluster_name"])
            if cluster_metadata
            and cid in cluster_metadata
            and "cluster_name" in cluster_metadata[cid]
            else str(row.get("cluster_name", f"Cluster {cid}"))
        )
        short_name = meta_name.split(": ", 1)[-1]
        if len(short_name) > 42:
            short_name = short_name[:39].rstrip() + "..."
        prefix = f"★ Group {cid}" if cid == assigned_cluster_id else f"Group {cid}"
        y_labels.append(f"{prefix} — {short_name}")
        colors.append(TOKENS["primary"] if cid == assigned_cluster_id else "#94A3B8")

    fig = go.Figure(
        go.Bar(
            x=x_vals,
            y=y_labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in x_vals],
            textposition="outside",
            cliponaxis=False,
            customdata=sorted_df[["pct_prediabetes", "pct_diabetes", "pct_total"]].to_numpy(),
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Combined Prediabetes + Diabetes: %{x:.2f}%<br>"
                "Prediabetes: %{customdata[0]:.2f}% · Diabetes: %{customdata[1]:.2f}%<br>"
                "Share of training cohort: %{customdata[2]:.1f}%<extra></extra>"
            ),
        )
    )
    if cohort_at_risk_pct > 0:
        fig.add_vline(
            x=cohort_at_risk_pct,
            line_dash="dash",
            line_color=TOKENS["secondary"],
            line_width=1.8,
            annotation_text=f"Cohort avg: {cohort_at_risk_pct:.1f}%",
            annotation_position="top right",
            annotation_font={"color": TOKENS["secondary"], "size": 12},
        )

    max_x = max(float(x_vals.max()) if len(x_vals) else 35.0, cohort_at_risk_pct, 25.0)
    fig.update_layout(
        height=320,
        margin={"l": 10, "r": 55, "t": 34, "b": 34},
        xaxis={
            "title": "Survey Respondents with Prediabetes or Diabetes (%)",
            "range": [0, max_x * 1.24],
            "gridcolor": TOKENS["border-soft"],
        },
        yaxis={"automargin": True},
        font={"family": FONT_STACK, "color": TOKENS["text"], "size": 12.5},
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
) -> go.Figure:
    """Build dual-panel technical chart comparing calibrated probs and decision scores."""
    labels = [f"Class {c}: {CLASS_LABELS[c]}" for c in CLASS_IDS]
    colors = [CLASS_META[c].color for c in CLASS_IDS]
    probs_pct = [p * 100.0 for p in probabilities]

    if decision_rule and decision_rule.get("type") == "affine":
        alphas = [float(x) for x in decision_rule["alpha"]]
        betas = [float(x) for x in decision_rule["beta"]]
        adj_scores = [p * a - b for p, a, b in zip(probabilities, alphas, betas)]
        score_title = "Threshold-Adjusted Decision Scores (α·P − β Affine Rule)"
        hover_tpl = "%{x}<br>Affine Score: %{y:.4f}<extra></extra>"
        custom_data = alphas
    else:
        adj_scores = [p * m for p, m in zip(probabilities, multipliers)]
        score_title = "Threshold-Adjusted Decision Scores (P × Multiplier)"
        hover_tpl = (
            "%{x}<br>Decision Score: %{y:.4f}<br>Multiplier: %{customdata:.3f}x<extra></extra>"
        )
        custom_data = multipliers

    fig = make_subplots(
        rows=2,
        cols=1,
        subplot_titles=(
            "Survey-Model Calibrated Probabilities (%)",
            score_title,
        ),
        vertical_spacing=0.22,
    )

    fig.add_trace(
        go.Bar(
            x=labels,
            y=probs_pct,
            marker_color=colors,
            text=[f"{p:.2f}%" for p in probs_pct],
            textposition="outside",
            hovertemplate="%{x}<br>Model Probability: %{y:.2f}%<extra></extra>",
        ),
        row=1,
        col=1,
    )

    line_widths = [3.0 if c == predicted_class else 0.5 for c in CLASS_IDS]
    line_colors = [TOKENS["text"] if c == predicted_class else "#FFFFFF" for c in CLASS_IDS]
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
        title_text="Probability (%)", range=[0, max(18.0, max_prob * 1.24)], row=1, col=1
    )
    fig.update_yaxes(
        title_text="Decision Score",
        range=[min(0.0, min_score * 1.2), max(0.3, max_score * 1.28)],
        row=2,
        col=1,
    )
    fig.update_layout(
        showlegend=False,
        height=490,
        margin={"l": 25, "r": 25, "t": 44, "b": 30},
        font={"family": FONT_STACK, "color": TOKENS["text"], "size": 12},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        dragmode=False,
    )
    return fig


def render_technical_waterfall_figure(
    explanation: shap.Explanation,
    class_idx: int,
) -> plt.Figure:
    """Create a Matplotlib TreeSHAP waterfall plot for the Advanced Technical expander."""
    plt.close("all")
    fig = plt.figure(figsize=(9.0, 5.2))
    shap.plots.waterfall(explanation, max_display=12, show=False)
    fig = plt.gcf()
    ax = plt.gca()
    ax.set_title(
        f"Local TreeSHAP Waterfall — Class {class_idx}: {CLASS_LABELS[class_idx]}",
        fontsize=11,
        pad=10,
    )
    fig.tight_layout()
    return fig


def build_shap_drivers_table(explanation: shap.Explanation, class_idx: int) -> pd.DataFrame:
    """Build a sorted driver table from a single-row SHAP Explanation."""
    values = np.asarray(explanation.values, dtype=np.float64)
    data_vals = np.asarray(explanation.data, dtype=np.float64)
    feat_names = list(explanation.feature_names)

    df = pd.DataFrame(
        {
            "Feature": [FEATURE_NAMES.get(c, c) for c in feat_names],
            "Raw Key": feat_names,
            "Your Value": [format_feature_value(c, v) for c, v in zip(feat_names, data_vals)],
            "SHAP Impact": values,
            "|SHAP|": np.abs(values),
            "Direction": [
                f"Increases P({CLASS_LABELS[class_idx]})"
                if v > 0
                else (f"Decreases P({CLASS_LABELS[class_idx]})" if v < 0 else "Neutral")
                for v in values
            ],
        }
    )
    df = df.sort_values("|SHAP|", ascending=False).drop(columns=["|SHAP|"]).reset_index(drop=True)
    df["SHAP Impact"] = df["SHAP Impact"].map(lambda v: f"{v:+.4f}")
    return df
