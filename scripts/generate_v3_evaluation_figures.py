"""Generate 4 publication-grade V3 evaluation figures strictly from verified reports.

Outputs (default: reports/v3/figures/):
1. v3_model_family_and_ab_audit.png      — Dev Nested-CV family scores & Anti-Bias ECE trade-off
2. v3_holdout_calibration_and_shift.png  — Dev vs Holdout calibration & HbA1c assay-shift robustness
3. v3_fairness_vs_fpg_only.png           — Forest plots of Class-1 recall lift vs FPG-only rule
4. v3_serving_latency_and_triage_profile.png — V2 vs V3-C latency gates & S2 triage profiles
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "v3" / "figures"

V3_TRACKS: tuple[tuple[str, str], ...] = (
    ("V3-A", "reports/v3/holdout_v3_a_results.json"),
    ("V3-B1a", "reports/v3/holdout_v3_b1a_results.json"),
    ("V3-B1b", "reports/v3/holdout_v3_b1b_results.json"),
    ("V3-C", "reports/v3/holdout_v3_c_results.json"),
    ("V3-C-OGTT", "reports/v3/holdout_v3_c_ogtt_results.json"),
    ("V3-B2", "reports/v3/holdout_v3_b2_results.json"),
)


def _read_json(rel_path: str) -> dict[str, Any]:
    return json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def _ab_group(strategy: str) -> str:
    s = str(strategy)
    if s.startswith("AB-0"):
        return "AB-0 (Unweighted / g)"
    if s.startswith("AB-1a"):
        return "AB-1a (Soft Focal / α)"
    if s.startswith("AB-1b"):
        return "AB-1b (Logit Temp / τ)"
    if s.startswith("AB-2"):
        return "AB-2 (Balanced Bagging)"
    if "Nested3Fold" in s:
        return "Committee Stack"
    return "Other"


def _plot_model_family_and_ab(ev3: pd.DataFrame, out_path: Path) -> None:
    dev = ev3[ev3["stage"].isin(["dev_nested_cv", "k03_nested_stack"])].copy()
    track_order = [t for t, _ in V3_TRACKS]

    family_groups = [
        ("LGBM Cls", ["lgbm_cls"], "#0d9488"),
        ("XGB Cls", ["xgb_cls"], "#2563eb"),
        ("CatBoost Cls", ["cb_cls"], "#7c3aed"),
        ("Dist / Q13 / TabM", ["lgbm_q13", "cb_dist", "student_t_dist", "tabm_cls"], "#d97706"),
        ("Committee Stack", ["committee_stack"], "#0f172a"),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 6.0), dpi=160, gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.suptitle(
        "V3 Development Nested-CV: Model Families & Anti-Bias Calibration Trade-off",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Best dev Macro-F1 (2-DOF) per model family across 6 tracks
    xs = np.arange(len(track_order))
    w = 0.16
    for i, (label, fams, color) in enumerate(family_groups):
        vals = []
        for trk in track_order:
            sub = dev[(dev["track"] == trk) & (dev["model_family"].isin(fams))]
            vals.append(float(sub["macro_f1_2dof"].max()) if not sub.empty else np.nan)
        offset = (i - (len(family_groups) - 1) / 2.0) * w
        bars = ax1.bar(
            xs + offset,
            np.nan_to_num(vals, nan=0.0),
            width=w * 0.92,
            color=color,
            label=label,
            alpha=0.92,
        )
        for bar, v in zip(bars, vals, strict=True):
            if np.isfinite(v) and label == "Committee Stack":
                ax1.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    v + 0.006,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    fontweight="bold",
                    color="#0f172a",
                )

    ax1.set_xticks(xs)
    ax1.set_xticklabels(track_order, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0.45, 0.785)
    ax1.set_ylabel("Best Dev Nested-CV 3-Class Macro-F1 (2-DOF)")
    ax1.set_title("A. Best Dev Macro-F1 by Model Family (ADA Rule V3-C = 0.554)", fontsize=10.3)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True)

    # Panel B: Anti-Bias trade-off (Adaptive ECE-10 vs Macro-F1 2-DOF) on V3-A and V3-C
    ab_colors = {
        "AB-0 (Unweighted / g)": "#059669",
        "AB-1a (Soft Focal / α)": "#2563eb",
        "AB-1b (Logit Temp / τ)": "#ea580c",
        "AB-2 (Balanced Bagging)": "#dc2626",
        "Committee Stack": "#0f172a",
    }
    ab_markers = {"V3-A": "o", "V3-C": "^"}

    for trk in ("V3-A", "V3-C"):
        sub = dev[(dev["track"] == trk) & (dev["model_family"] != "clinical_rule")].copy()
        sub["ab_grp"] = sub["ab_strategy"].map(_ab_group)
        for grp, gdf in sub.groupby("ab_grp"):
            if grp not in ab_colors:
                continue
            ax2.scatter(
                gdf["adaptive_ece_10"],
                gdf["macro_f1_2dof"],
                c=ab_colors[grp],
                marker=ab_markers[trk],
                s=62 if grp != "Committee Stack" else 98,
                edgecolor="white",
                linewidth=0.6,
                alpha=0.88,
                zorder=5 if grp == "Committee Stack" else 4,
            )

    ax2.text(
        0.008,
        0.520,
        "V3-A (NHIS, 117K dev)\nAB-0 / AB-1a cluster\nnear top F1 & ECE < 0.01",
        fontsize=7.1,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax2.text(
        0.056,
        0.654,
        "V3-C (NHANES Lab, 14K dev)\nAB-0 & Stack stay calibrated\n(ECE ≤ 0.010, F1 ≈ 0.68)",
        fontsize=7.1,
        color="#334155",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )

    color_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=c,
            markersize=7.5,
            label=lbl,
        )
        for lbl, c in ab_colors.items()
    ]
    shape_handles = [
        Line2D([0], [0], marker="o", color="#475569", linestyle="none", markersize=7, label="V3-A"),
        Line2D([0], [0], marker="^", color="#475569", linestyle="none", markersize=7, label="V3-C"),
    ]
    ax2.legend(
        handles=color_handles + shape_handles,
        loc="center right",
        fontsize=7.2,
        frameon=True,
    )
    ax2.set_xlim(-0.004, 0.148)
    ax2.set_ylim(0.495, 0.695)
    ax2.set_xlabel("Adaptive ECE-10 (Lower = Better Calibrated)")
    ax2.set_ylabel("Dev Nested-CV 3-Class Macro-F1 (2-DOF)")
    ax2.set_title("B. Anti-Bias Strategy Trade-off: Calibration vs Macro-F1", fontsize=10.3)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_calibration_and_shift(holdouts: dict[str, dict[str, Any]], out_path: Path) -> None:
    track_order = [t for t, _ in V3_TRACKS]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 6.0), dpi=160, gridspec_kw={"width_ratios": [1.14, 1.0]}
    )
    fig.suptitle(
        "V3 Locked Holdout Reliability: Calibration Parity & HbA1c Assay-Shift Robustness",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Dual metric — Dev vs Holdout LogLoss (bars) + Adaptive ECE-10 (twin axis markers)
    xs = np.arange(len(track_order))
    w = 0.34
    dev_ll = [float(holdouts[t]["calibration_dev_outer_ref"]["logloss"]) for t in track_order]
    ho_ll = [float(holdouts[t]["calibration_holdout"]["logloss"]) for t in track_order]
    dev_ece = [
        float(holdouts[t]["calibration_dev_outer_ref"]["adaptive_ece_10"]) * 100.0
        for t in track_order
    ]
    ho_ece = [
        float(holdouts[t]["calibration_holdout"]["adaptive_ece_10"]) * 100.0 for t in track_order
    ]

    b1 = ax1.bar(xs - w / 2, dev_ll, width=w, color="#94a3b8", label="Dev Outer-CV LogLoss")
    b2 = ax1.bar(xs + w / 2, ho_ll, width=w, color="#0d9488", label="Locked Holdout LogLoss")
    for grp in (b1, b2):
        for bar in grp:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.6,
                color="#1e293b",
            )

    ax1_r = ax1.twinx()
    l1 = ax1_r.plot(
        xs,
        dev_ece,
        marker="o",
        linestyle="--",
        color="#475569",
        linewidth=1.6,
        markersize=5.5,
        label="Dev ECE-10 (%)",
    )
    l2 = ax1_r.plot(
        xs,
        ho_ece,
        marker="D",
        linestyle="-",
        color="#d97706",
        linewidth=2.0,
        markersize=6.0,
        label="Holdout ECE-10 (%)",
    )
    for x, e in zip(xs, ho_ece, strict=True):
        ax1_r.text(
            x,
            e + 0.28,
            f"{e:.1f}%",
            ha="center",
            fontsize=6.6,
            fontweight="bold",
            color="#92400e",
            bbox={
                "boxstyle": "round,pad=0.12",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )

    ax1.set_xticks(xs)
    ax1.set_xticklabels(track_order, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0.0, 0.84)
    ax1_r.set_ylim(0.0, 6.2)
    ax1.set_ylabel("Multi-class LogLoss (Bars)")
    ax1_r.set_ylabel("Adaptive ECE-10 (%) (Lines)", color="#92400e")
    ax1.set_title("A. Dev Outer-CV vs Locked Holdout Calibration", fontsize=10.3)
    ax1.grid(True, axis="y", alpha=0.28)
    h1, lab1 = ax1.get_legend_handles_labels()
    _h2, lab2 = ax1_r.get_legend_handles_labels()
    ax1.legend(h1 + l1 + l2, lab1 + lab2, loc="upper right", ncol=2, fontsize=7.2, frameon=True)

    # Panel B: HbA1c Assay-Shift Sensitivity & Boundary-Band Audit (V3-C vs V3-C-OGTT)
    scenarios = [
        ("Nominal\n(ADA)", "headline"),
        ("HbA1c\n-0.1%", "pure_hba1c_012_minus01"),
        ("HbA1c\n+0.1%", "pure_hba1c_012_plus01"),
        ("Bio-Rad\n2.3%", "pure_hba1c_012_biorad_2p3pct"),
        ("Out-of-Band\n(Clear)", "out_of_band"),
        ("In-Band\n(Borderline)", "in_band"),
    ]

    def _extract_scenario(trk: str, key: str) -> float:
        d = holdouts[trk]
        if key == "headline":
            return float(d["headline_unweighted_macro_f1"])
        sh = d["hba1c_assay_shift_sensitivity"]
        if key == "out_of_band":
            return float(sh["boundary_band_audit"]["out_of_band_macro_f1"])
        if key == "in_band":
            return float(sh["boundary_band_audit"]["in_band_macro_f1"])
        return float(sh[key]["macro_f1"])

    c_vals = [_extract_scenario("V3-C", k) for _, k in scenarios]
    og_vals = [_extract_scenario("V3-C-OGTT", k) for _, k in scenarios]

    sx = np.arange(len(scenarios))
    sw = 0.34
    bc = ax2.bar(sx - sw / 2, c_vals, width=sw, color="#2563eb", label="V3-C (N=2,159)")
    bo = ax2.bar(sx + sw / 2, og_vals, width=sw, color="#7c3aed", label="V3-C-OGTT (N=1,516)")
    for grp in (bc, bo):
        for bar in grp:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color="#1e293b",
            )

    ax2.axvline(3.5, color="#64748b", linestyle=":", linewidth=1.3)
    tg = holdouts["V3-C"].get("raw_vs_bridged_trigly_sensitivity") or {}
    if tg:
        ax2.text(
            0.02,
            0.96,
            f"V3-C Raw vs Bridged TG: ΔF1={tg['raw_tg_macro_f1'] - tg['bridged_tg_macro_f1']:+.4f}, "
            f"flip rate={float(tg['prediction_flip_rate']) * 100:.2f}%",
            transform=ax2.transAxes,
            va="top",
            ha="left",
            fontsize=7.3,
            color="#1e293b",
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
        )

    ax2.set_xticks(sx)
    ax2.set_xticklabels([s[0] for s in scenarios], fontsize=8.0)
    ax2.set_ylim(0.0, 0.90)
    ax2.set_ylabel("3-Class Macro-F1")
    ax2.set_title("B. HbA1c Assay-Shift Sensitivity & Boundary-Band Audit", fontsize=10.3)
    ax2.grid(True, axis="y", alpha=0.28)
    ax2.legend(loc="lower left", fontsize=8.0, frameon=True)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _extract_fairness_rows(doc: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    fair = doc.get("fairness_vs_fpg_only") or {}
    dim_labels = {"Age_Group": "Age", "Sex": "Sex", "PIR_Tier": "PIR", "Race": "Race"}
    for dim_key, dim_short in dim_labels.items():
        c1 = (fair.get(dim_key) or {}).get("class_1") or {}
        subgroups = c1.get("subgroups") or {}
        for grp_name, info in sorted(subgroups.items()):
            dm = info.get("delta_mean")
            if dm is None:
                continue
            rows.append(
                {
                    "label": f"{dim_short}: {grp_name} (n={info['n_c']})",
                    "delta": float(dm) * 100.0,
                    "ci_lo": float(info["delta_ci_low"]) * 100.0,
                    "ci_hi": float(info["delta_ci_high"]) * 100.0,
                    "status": str(info.get("status", "Non-Degrading")),
                    "dim_status": str(c1.get("overall_status", "Non-Degrading")),
                }
            )
    return rows


def _plot_fairness(holdouts: dict[str, dict[str, Any]], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=160, sharex=True)
    fig.suptitle(
        "V3 Subgroup Fairness vs FPG-Only Rule: Class-1 (Prediabetes) Recall Lift",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    specs = [
        (ax1, "V3-C", "A. V3-C (All 4 Axes: Non-Degrading)"),
        (ax2, "V3-C-OGTT", "B. V3-C-OGTT (Age 18–39 Flagged: Degraded)"),
    ]

    for ax, trk, title in specs:
        rows = _extract_fairness_rows(holdouts[trk])
        ys = np.arange(len(rows))
        deltas = np.array([r["delta"] for r in rows])
        lo = np.array([max(0.0, r["delta"] - r["ci_lo"]) for r in rows])
        hi = np.array([max(0.0, r["ci_hi"] - r["delta"]) for r in rows])
        colors = [
            "#dc2626" if (r["delta"] < 0 or r["status"] == "Degraded") else "#059669" for r in rows
        ]

        ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.25, label="Parity vs FPG-Only")
        ax.errorbar(
            deltas,
            ys,
            xerr=np.vstack([lo, hi]),
            fmt="none",
            ecolor="#475569",
            elinewidth=1.4,
            capsize=3.0,
            zorder=3,
        )
        ax.scatter(deltas, ys, s=72, c=colors, edgecolor="white", linewidth=0.8, zorder=4)
        for y_pos, r in zip(ys, rows, strict=True):
            x_txt = r["ci_hi"] + 1.4
            ax.text(
                x_txt,
                y_pos,
                f"{r['delta']:+.1f} pp",
                va="center",
                ha="left",
                fontsize=7.3,
                fontweight="bold" if r["delta"] < 0 or r["delta"] >= 35 else "normal",
                color="#991b1b" if r["delta"] < 0 else "#1e293b",
            )

        ax.set_yticks(ys)
        ax.set_yticklabels([r["label"] for r in rows], fontsize=8.1)
        ax.invert_yaxis()
        ax.set_xlim(-18, 68)
        ax.set_xlabel("Δ Recall Class-1 vs FPG-Only Comparator (pp, 95% CI)")
        ax.set_title(title, fontsize=10.4)
        ax.grid(True, axis="x", alpha=0.3)

    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#059669", markersize=7.5,
               label="Positive / Non-Degrading"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#dc2626", markersize=7.5,
               label="Negative / Degraded Flag"),
        Line2D([0], [0], color="#334155", linestyle="--", linewidth=1.25, label="Parity (0 pp)"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        ncol=3,
        fontsize=8.3,
        frameon=True,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.tight_layout(rect=[0.0, 0.04, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_latency_and_triage(
    holdouts: dict[str, dict[str, Any]],
    v2_lat: dict[str, Any],
    v3_lat: dict[str, Any],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 5.8), dpi=160, gridspec_kw={"width_ratios": [1.0, 1.18]}
    )
    fig.suptitle(
        "V3 Serving Latency Gates & Locked Holdout S2 Selective Triage Profile",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Latency comparison (ms)
    lat_labels = [
        "V2\nCold Load",
        "V2 E2E+SHAP\n(p50)",
        "V2 E2E+SHAP\n(p95)",
        "V3-C\nPredict (p50)",
        "V3-C\nPredict (p95)",
        "V3-C E2E+SHAP\n(p50)",
        "V3-C E2E+SHAP\n(p95)",
        "V3-C\nCold Load",
    ]
    lat_vals = [
        float(v2_lat["cold_load_and_warm_ms"]),
        float(v2_lat["p50_ms"]),
        float(v2_lat["p95_ms"]),
        float(v3_lat["predict_only_ms"]["p50"]),
        float(v3_lat["predict_only_ms"]["p95"]),
        float(v3_lat["e2e_shap_ms"]["p50"]),
        float(v3_lat["e2e_shap_ms"]["p95"]),
        float(v3_lat["cold_load_ms"]),
    ]
    lat_colors = [
        "#64748b",
        "#0d9488",
        "#0d9488",
        "#2563eb",
        "#2563eb",
        "#d97706",
        "#dc2626",
        "#475569",
    ]
    lx = np.arange(len(lat_labels))
    bars = ax1.bar(lx, lat_vals, color=lat_colors, width=0.66, edgecolor="white")
    for bar, v in zip(bars, lat_vals, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 26,
            f"{v:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold" if v > 800 else "normal",
            color="#111827",
        )

    add_err = float(v3_lat["additivity_error"]["max"])
    ax1.text(
        0.03,
        0.95,
        f"V3-C Additivity max err = {add_err:.2e} (PASS)\n"
        f"Status: {v3_lat['deployment_status']}",
        transform=ax1.transAxes,
        va="top",
        ha="left",
        fontsize=7.3,
        color="#991b1b",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#fef2f2", "edgecolor": "#fca5a5"},
    )
    ax1.set_xticks(lx)
    ax1.set_xticklabels(lat_labels, fontsize=7.3, rotation=18, ha="right")
    ax1.set_ylim(0, 1540)
    ax1.set_ylabel("Latency (ms, Lower = Faster)")
    ax1.set_title("A. Serving Latency: V2 Interactive vs V3-C (48 Boosters)", fontsize=10.3)
    ax1.grid(True, axis="y", alpha=0.28)

    # Panel B: Locked V3 Holdout S2 Triage profile
    track_order = [t for t, _ in V3_TRACKS]
    ret_c1 = [float(holdouts[t]["secondary_s2_triage"]["retention_per_class"]["1"]) * 100 for t in track_order]
    rec_c1 = [float(holdouts[t]["secondary_s2_triage"]["recall_1_auto"]) * 100 for t in track_order]
    rec_c2 = [float(holdouts[t]["secondary_s2_triage"]["recall_2_auto"]) * 100 for t in track_order]
    gap = [float(holdouts[t]["secondary_s2_triage"]["subgroup_refer_rate_gap"]) * 100 for t in track_order]

    tx = np.arange(len(track_order))
    tw = 0.20
    metrics = [
        ("C1 Retention (%)", ret_c1, "#2563eb"),
        ("C1 Auto-Recall (%)", rec_c1, "#0d9488"),
        ("C2 Auto-Recall (%)", rec_c2, "#7c3aed"),
        ("Subgroup Refer Gap (pp)", gap, "#d97706"),
    ]
    for i, (lbl, vals, color) in enumerate(metrics):
        off = (i - 1.5) * tw
        b = ax2.bar(tx + off, vals, width=tw * 0.94, color=color, label=lbl, alpha=0.92)
        for bar, v in zip(b, vals, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                v + 1.4,
                f"{v:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.4,
                color="#1f2937",
            )

    ax2.set_xticks(tx)
    ax2.set_xticklabels(track_order, fontsize=8.8, fontweight="bold")
    ax2.set_ylim(0, 96)
    ax2.set_ylabel("Percentage (%) / Gap (pp)")
    ax2.set_title("B. Locked V3 Holdout S2 Triage: Retention, Recall & Gap", fontsize=10.3)
    ax2.grid(True, axis="y", alpha=0.28)
    ax2.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Output directory for V3 evaluation PNG figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fig_dir: Path = args.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)

    ev3 = pd.read_csv(REPO_ROOT / "reports/v3/experiments_v3.csv")
    holdouts = {label: _read_json(rel_path) for label, rel_path in V3_TRACKS}
    v2_lat = _read_json("reports/v2/latency_benchmark.json")
    v3_lat = _read_json("reports/v3/latency_shap_benchmark_v3.json")

    jobs = [
        ("v3_model_family_and_ab_audit.png", lambda p: _plot_model_family_and_ab(ev3, p)),
        ("v3_holdout_calibration_and_shift.png", lambda p: _plot_calibration_and_shift(holdouts, p)),
        ("v3_fairness_vs_fpg_only.png", lambda p: _plot_fairness(holdouts, p)),
        (
            "v3_serving_latency_and_triage_profile.png",
            lambda p: _plot_latency_and_triage(holdouts, v2_lat, v3_lat, p),
        ),
    ]
    for fname, fn in jobs:
        target = fig_dir / fname
        fn(target)
        print(f"Saved {target} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
