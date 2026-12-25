"""Generate the 3 final end-to-end synthesis figures strictly from verified reports.

Outputs (default: reports/v2/figures/):
1. final_synthesis_progression.png   — V1 -> V2 -> V3 -> Option 1 Macro-F1 & per-class F1 arc
2. final_synthesis_data_vs_signal.png — Survey volume vs lab signal & lift over ADA FPG rule
3. final_synthesis_triage_frontier.png — V3 S1/S2 modes & NHANES-B2 policy safety/fairness trade-off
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
from matplotlib.patches import Patch

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "v2" / "figures"

V3_HOLD_SPECS: tuple[tuple[str, str], ...] = (
    ("V3-A", "reports/v3/holdout_v3_a_results.json"),
    ("V3-B1a", "reports/v3/holdout_v3_b1a_results.json"),
    ("V3-B1b", "reports/v3/holdout_v3_b1b_results.json"),
    ("V3-C", "reports/v3/holdout_v3_c_results.json"),
    ("V3-C-OGTT", "reports/v3/holdout_v3_c_ogtt_results.json"),
    ("V3-B2", "reports/v3/holdout_v3_b2_results.json"),
)


def _read_json(rel_path: str) -> dict[str, Any]:
    return json.loads((REPO_ROOT / rel_path).read_text(encoding="utf-8"))


def _load_all_inputs() -> dict[str, Any]:
    v1 = _read_json("reports/final_test_results.json")
    v2_b2 = _read_json("reports/v2/track_b2_external_2021.json")
    ev2 = pd.read_csv(REPO_ROOT / "reports/v2/experiments_v2.csv")
    lda = _read_json("reports/v2/eda/label_distance_corr_summary.json")
    strat_df = pd.read_csv(REPO_ROOT / "reports/v2/selective_triage/strategy_comparison.csv")
    nhanes_val = _read_json("reports/v2/nhanes/nhanes_validation_summary.json")
    nhis_val = _read_json("reports/v2/nhis/nhis_validation_summary.json")
    rc_df = pd.read_csv(REPO_ROOT / "reports/v2/selective_triage/risk_coverage_curves.csv")

    v3_by_track: dict[str, dict[str, Any]] = {}
    for label, rel_path in V3_HOLD_SPECS:
        v3_by_track[label] = _read_json(rel_path)

    top_v2: dict[str, pd.Series] = {}
    for trk in ("track_a", "track_b1_cdc2015", "extended_multiyear"):
        sub = ev2[ev2["track"] == trk]
        top_v2[trk] = sub.sort_values("macro_f1_mean", ascending=False).iloc[0]

    return {
        "v1": v1,
        "v2_b2": v2_b2,
        "top_v2": top_v2,
        "lda": lda,
        "v3": v3_by_track,
        "strat_df": strat_df,
        "rc_df": rc_df,
        "nhanes_val": nhanes_val,
        "nhis_val": nhis_val,
    }


def _plot_progression(data: dict[str, Any], out_path: Path) -> None:
    v1_tm = data["v1"]["test_metrics"]
    v2_b2_cand = data["v2_b2"]["evaluations"]["v2_candidate"]["primary_unadjusted"]
    top_v2 = data["top_v2"]
    v3 = data["v3"]
    strat_df = data["strat_df"]

    tuned_45 = strat_df[
        (strat_df["policy"] == "per_class_tuned") & ((strat_df["target_coverage"] - 0.45).abs() < 1e-3)
    ].iloc[0]
    b2_s2 = v3["V3-B2"]["secondary_s2_triage"]

    def _ci_err(trk: str) -> tuple[float, float]:
        ci = v3[trk]["bootstrap_ci_95"]
        pt = float(v3[trk]["headline_unweighted_macro_f1"])
        return max(0.0, pt - float(ci["ci_pct_low"])), max(0.0, float(ci["ci_pct_high"]) - pt)

    # Ordered bottom -> top on horizontal bar chart
    bars: list[tuple[str, float, float, float, str]] = [
        ("V2 Track B2 (2021 Ext)", float(v2_b2_cand["macro_f1"]), 0.0, 0.0, "survey"),
        ("V1 Track A (Test, 21 feat)", float(v1_tm["macro_f1"]), 0.0, 0.0, "survey"),
        ("V2 Track A (CV Blend)", float(top_v2["track_a"]["macro_f1_mean"]), 0.0, 0.0, "survey"),
        ("V2 Track B1 (45 feat)", float(top_v2["track_b1_cdc2015"]["macro_f1_mean"]), 0.0, 0.0, "survey"),
        (
            "V2 BRFSS Ext (2.29M)",
            float(top_v2["extended_multiyear"]["macro_f1_mean"]),
            0.0,
            0.0,
            "survey",
        ),
        (
            "V3-A (NHIS 2024 Holdout)",
            float(v3["V3-A"]["headline_unweighted_macro_f1"]),
            *_ci_err("V3-A"),
            "survey",
        ),
        (
            "V3-B1a (Clinical, no Gluc)",
            float(v3["V3-B1a"]["headline_unweighted_macro_f1"]),
            *_ci_err("V3-B1a"),
            "clinical",
        ),
        (
            "V3-B1b (Fasting Cohort)",
            float(v3["V3-B1b"]["headline_unweighted_macro_f1"]),
            *_ci_err("V3-B1b"),
            "clinical",
        ),
        (
            "V3-C (Never-Told + FPG)",
            float(v3["V3-C"]["headline_unweighted_macro_f1"]),
            *_ci_err("V3-C"),
            "lab",
        ),
        (
            "V3-C-OGTT (+ FPG + OGTT)",
            float(v3["V3-C-OGTT"]["headline_unweighted_macro_f1"]),
            *_ci_err("V3-C-OGTT"),
            "lab",
        ),
        (
            "V3-B2 (Full Clinical + FPG)",
            float(v3["V3-B2"]["headline_unweighted_macro_f1"]),
            *_ci_err("V3-B2"),
            "lab",
        ),
        (
            f"V3-B2 S2 Triage ({float(b2_s2['coverage']) * 100:.1f}% cov)",
            float(b2_s2["auto_only_macro_f1"]),
            0.0,
            0.0,
            "triage",
        ),
        (
            "NHANES-B2 Tuned (45% cov)",
            float(tuned_45["selective_macro_f1"]),
            max(0.0, float(tuned_45["selective_macro_f1"]) - float(tuned_45["macro_f1_ci95_low"])),
            max(0.0, float(tuned_45["macro_f1_ci95_high"]) - float(tuned_45["selective_macro_f1"])),
            "triage",
        ),
    ]

    regime_colors = {
        "survey": "#64748b",
        "clinical": "#d97706",
        "lab": "#0d9488",
        "triage": "#7c3aed",
    }

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.5, 6.4), dpi=160, gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    fig.suptitle(
        "Project Synthesis: 3-Class Macro-F1 Progression (V1 → V2 → V3 → Selective Triage)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Horizontal progression bar chart
    labels = [b[0] for b in bars]
    vals = np.array([b[1] for b in bars])
    err_lo = np.array([b[2] for b in bars])
    err_hi = np.array([b[3] for b in bars])
    colors = [regime_colors[b[4]] for b in bars]
    ys = np.arange(len(bars))

    ax1.barh(ys, vals, color=colors, height=0.68, edgecolor="white", linewidth=0.5, alpha=0.92)
    has_err = (err_lo > 0) | (err_hi > 0)
    if np.any(has_err):
        ax1.errorbar(
            vals[has_err],
            ys[has_err],
            xerr=np.vstack([err_lo[has_err], err_hi[has_err]]),
            fmt="none",
            ecolor="#1f2937",
            elinewidth=1.2,
            capsize=2.5,
            zorder=5,
        )
    ax1.axvline(0.80, color="#dc2626", linestyle="--", linewidth=1.4, label="Target 0.80")
    for y_pos, val, hi in zip(ys, vals, err_hi, strict=True):
        ax1.text(
            val + hi + 0.008,
            y_pos,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if val >= 0.72 else "normal",
            color="#111827",
        )

    ax1.set_yticks(ys)
    ax1.set_yticklabels(labels, fontsize=8.4)
    ax1.set_xlim(0.35, 0.90)
    ax1.set_xlabel("3-Class Macro-F1 (95% Bootstrap CI where available)")
    ax1.set_title("A. End-to-End Macro-F1 Arc Across Regimes", fontsize=10.8)
    ax1.grid(True, axis="x", alpha=0.3)

    legend_handles = [
        Patch(facecolor=regime_colors["survey"], label="Survey-Only"),
        Patch(facecolor=regime_colors["clinical"], label="Clinical (No Glucose)"),
        Patch(facecolor=regime_colors["lab"], label="Fasting Glucose / OGTT"),
        Patch(facecolor=regime_colors["triage"], label="Selective Triage"),
    ]
    ax1.legend(handles=legend_handles, loc="lower right", fontsize=7.9, frameon=True)

    # Panel B: Per-Class F1 across 7 milestones
    ext_top = top_v2["extended_multiyear"]
    milestones = [
        ("V1\nTrack A", [v1_tm["f1_0"], v1_tm["f1_1"], v1_tm["f1_2"]]),
        ("V2\nBRFSS Ext", [ext_top["f1_c0"], ext_top["f1_c1"], ext_top["f1_c2"]]),
        ("V3-A\nNHIS", v3["V3-A"]["per_class_f1"]),
        ("V3-B1a\nNo Gluc", v3["V3-B1a"]["per_class_f1"]),
        ("V3-C\n+FPG", v3["V3-C"]["per_class_f1"]),
        ("V3-C\n+OGTT", v3["V3-C-OGTT"]["per_class_f1"]),
        ("V3-B2\nFull+FPG", v3["V3-B2"]["per_class_f1"]),
    ]
    m_labels = [m[0] for m in milestones]
    c0 = [float(m[1][0]) for m in milestones]
    c1 = [float(m[1][1]) for m in milestones]
    c2 = [float(m[1][2]) for m in milestones]

    xs = np.arange(len(milestones))
    w = 0.255
    b0 = ax2.bar(xs - w, c0, width=w, color="#475569", label="Class 0 (No Diabetes)")
    b1 = ax2.bar(xs, c1, width=w, color="#d97706", label="Class 1 (Prediabetes)")
    b2 = ax2.bar(xs + w, c2, width=w, color="#0d9488", label="Class 2 (Diabetes)")

    for bar in b1:
        h = bar.get_height()
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.015,
            f"{h:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#92400e",
        )
    for bars_grp in (b0, b2):
        for bar in bars_grp:
            h = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.4,
                color="#334155",
            )

    ax2.set_xticks(xs)
    ax2.set_xticklabels(m_labels, fontsize=8.3)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_ylabel("Per-Class F1 Score")
    ax2.set_title("B. Per-Class F1 Breakdown (Class-1 Prediabetes Surge)", fontsize=10.8)
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend(loc="upper center", ncol=3, fontsize=7.6, frameon=True)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_data_vs_signal(data: dict[str, Any], out_path: Path) -> None:
    v1_tm = data["v1"]["test_metrics"]
    top_v2 = data["top_v2"]
    v3 = data["v3"]
    lda_dist = {r["dataset"]: r for r in data["lda"]["label_audit"]["distributions"]}

    def _prev_c1(key_substr: str) -> float:
        for k, row in lda_dist.items():
            if key_substr in k:
                return float(row["pct_c1"])
        raise KeyError(f"Dataset matching {key_substr!r} not found in label_audit")

    # Panel A: 5 key data regimes
    regimes = [
        (
            f"BRFSS 2015\n254K (C1 {_prev_c1('Track A'):.1f}%)",
            float(v1_tm["macro_f1"]),
            float(v1_tm["pr_auc_1"]),
            float(v1_tm["roc_auc_ovr_macro"]),
        ),
        (
            f"BRFSS Ext\n2.29M (C1 {_prev_c1('BRFSS Extended'):.1f}%)",
            float(top_v2["extended_multiyear"]["macro_f1_mean"]),
            float(top_v2["extended_multiyear"]["pr_auc_c1"]),
            float(top_v2["extended_multiyear"]["roc_auc_ovr"]),
        ),
        (
            f"V3-A NHIS\n183K (C1 {_prev_c1('NHIS'):.1f}%)",
            float(v3["V3-A"]["headline_unweighted_macro_f1"]),
            float(v3["V3-A"]["pr_auc_c1"]),
            float(v3["V3-A"]["roc_auc_ovr"]),
        ),
        (
            "V3-C\nLab + FPG",
            float(v3["V3-C"]["headline_unweighted_macro_f1"]),
            float(v3["V3-C"]["pr_auc_c1"]),
            float(v3["V3-C"]["roc_auc_ovr"]),
        ),
        (
            "V3-B2\nFull + FPG",
            float(v3["V3-B2"]["headline_unweighted_macro_f1"]),
            float(v3["V3-B2"]["pr_auc_c1"]),
            float(v3["V3-B2"]["roc_auc_ovr"]),
        ),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.5, 5.8), dpi=160, gridspec_kw={"width_ratios": [1.22, 1.0]}
    )
    fig.suptitle(
        "Why Data Volume Alone Cannot Break the Ceiling: Survey Scale vs Biomarker Signal",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    xs = np.arange(len(regimes))
    w = 0.255
    f1s = [r[1] for r in regimes]
    pr1s = [r[2] for r in regimes]
    aucs = [r[3] for r in regimes]

    b1 = ax1.bar(xs - w, f1s, width=w, color="#0d9488", label="3-Class Macro-F1")
    b2 = ax1.bar(xs, pr1s, width=w, color="#d97706", label="PR-AUC (Class 1)")
    b3 = ax1.bar(xs + w, aucs, width=w, color="#2563eb", label="OvR ROC-AUC")

    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color="#1f2937",
            )

    ax1.axhline(0.80, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.75)
    ax1.set_xticks(xs)
    ax1.set_xticklabels([r[0] for r in regimes], fontsize=8.3)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_ylabel("Score")
    ax1.set_title("A. 9× More Survey Rows (+0.013 F1) vs Lab + FPG (+0.259 F1)", fontsize=10.5)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel B: Paired Macro-F1 lift over clinical ADA FPG-only comparator
    ada_tracks = ["V3-B1b", "V3-C", "V3-B2", "V3-C-OGTT"]
    ada_rows = []
    for trk in ada_tracks:
        comp = v3[trk].get("ada_fpg_comparator")
        if not comp or "boot_paired_vs_ada" not in comp:
            continue
        bp = comp["boot_paired_vs_ada"]
        delta = float(bp["delta_point"])
        lo = float(bp["ci_low"])
        hi = float(bp["ci_high"])
        ada_rows.append((trk, delta, lo, hi, float(comp["macro_f1"])))

    ys = np.arange(len(ada_rows))
    deltas = np.array([r[1] for r in ada_rows])
    err_l = np.array([max(0.0, r[1] - r[2]) for r in ada_rows])
    err_h = np.array([max(0.0, r[3] - r[1]) for r in ada_rows])
    pt_colors = ["#dc2626" if d < 0 else "#059669" for d in deltas]

    ax2.axvline(0.0, color="#374151", linestyle="--", linewidth=1.25, label="Parity vs ADA FPG-Only")
    ax2.errorbar(
        deltas,
        ys,
        xerr=np.vstack([err_l, err_h]),
        fmt="none",
        ecolor="#1f2937",
        elinewidth=1.8,
        capsize=4.5,
        zorder=4,
    )
    ax2.scatter(deltas, ys, s=95, c=pt_colors, edgecolor="white", linewidth=0.9, zorder=5)

    for y_pos, (trk, d, lo, hi, ref) in zip(ys, ada_rows, strict=True):
        label_txt = f"{d:+.4f}  [95% CI: {lo:+.4f}, {hi:+.4f}]\n(ADA FPG ref = {ref:.3f})"
        if trk == "V3-C-OGTT":
            ax2.text(
                d,
                y_pos - 0.34,
                label_txt,
                va="top",
                ha="center",
                fontsize=7.4,
                color="#111827",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
            )
        elif trk == "V3-B2":
            ax2.text(
                d,
                y_pos - 0.31,
                label_txt,
                va="top",
                ha="center",
                fontsize=7.4,
                color="#111827",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
            )
        else:
            ax2.text(
                hi + 0.009,
                y_pos,
                label_txt,
                va="center",
                ha="left",
                fontsize=7.4,
                color="#111827",
                bbox={"boxstyle": "round,pad=0.2", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
            )

    ax2.set_yticks(ys)
    ax2.set_yticklabels([r[0] for r in ada_rows], fontsize=9.2, fontweight="bold")
    ax2.set_xlim(-0.055, 0.255)
    ax2.set_ylim(-0.62, len(ada_rows) - 0.22)
    ax2.set_xlabel("Paired Δ Macro-F1 (V3 Model − ADA FPG-Only Rule)")
    ax2.set_title("B. Clinical Value: V3 Lift Over ADA FPG-Only Rule", fontsize=10.5)
    ax2.grid(True, axis="x", alpha=0.3)
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True)

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_triage_frontier(data: dict[str, Any], out_path: Path) -> None:
    v3 = data["v3"]
    strat_df = data["strat_df"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.0, 5.8), dpi=160, gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.suptitle(
        "Operational Frontier: V3 Screening Modes (S1/S2) & Abstention Policy Safety Trade-off",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: V3 tracks Full vs S1 Binary vs S2 Triage
    track_order = ["V3-A", "V3-B1a", "V3-B1b", "V3-C", "V3-C-OGTT", "V3-B2"]
    full_f1 = [float(v3[t]["headline_unweighted_macro_f1"]) for t in track_order]
    s1_f1 = [float(v3[t]["secondary_s1_binary"]["binary_macro_f1"]) for t in track_order]
    s2_f1 = [float(v3[t]["secondary_s2_triage"]["auto_only_macro_f1"]) for t in track_order]
    s2_cov = [float(v3[t]["secondary_s2_triage"]["coverage"]) * 100.0 for t in track_order]

    xs = np.arange(len(track_order))
    w = 0.26
    bf = ax1.bar(xs - w, full_f1, width=w, color="#64748b", label="Full 3-Class Macro-F1")
    bs1 = ax1.bar(xs, s1_f1, width=w, color="#0d9488", label="S1 Binary (0 vs {1,2})")
    bs2 = ax1.bar(xs + w, s2_f1, width=w, color="#7c3aed", label="S2 Triage Auto-Only")

    for grp in (bf, bs1):
        for bar in grp:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.01,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.9,
                color="#1f2937",
            )
    for bar, cov in zip(bs2, s2_cov, strict=True):
        h = bar.get_height()
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.01,
            f"{h:.2f}\n({cov:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=6.4,
            fontweight="bold",
            color="#5b21b6",
        )

    ax1.axhline(0.80, color="#dc2626", linestyle="--", linewidth=1.3, label="Target 0.80")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(track_order, fontsize=8.8, fontweight="bold")
    ax1.set_ylim(0.35, 0.90)
    ax1.set_ylabel("Macro-F1")
    ax1.set_title("A. Locked V3 Holdout: Full vs S1 Binary vs S2 Triage", fontsize=10.5)
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(loc="upper left", ncol=2, fontsize=7.6, frameon=True)

    # Panel B: Policy Safety & Fairness trade-off at 50% coverage (NHANES-B2)
    at_50 = strat_df[(strat_df["target_coverage"] - 0.50).abs() < 1e-3].copy()
    policy_labels = {
        "per_class_equal_q": "Per-Class Equal-q\n(Safest & Fairest)",
        "per_class_tuned": "Per-Class Tuned\n(Best Macro-F1)",
        "simplex_margin": "Simplex Margin (S2)",
        "max_prob_raw": "Raw MSP",
        "neg_entropy_raw": "Raw NegEntropy",
    }
    offsets = {
        "per_class_equal_q": (-166, 10),
        "per_class_tuned": (-96, -124),
        "simplex_margin": (-168, -10),
        "max_prob_raw": (32, 82),
        "neg_entropy_raw": (34, 18),
    }

    ax2.axhspan(-0.06, 0.10, color="#fee2e2", alpha=0.62, zorder=0)
    ax2.text(
        0.795,
        0.070,
        "Class-1 Collapse Zone\n(F1_C1 < 0.10)",
        fontsize=7.5,
        color="#991b1b",
        fontweight="bold",
        ha="right",
        va="center",
    )

    gaps = at_50["subgroup_defer_gap"].to_numpy() * 100.0
    sc = ax2.scatter(
        at_50["selective_macro_f1"],
        at_50["selective_f1_c1"],
        c=gaps,
        s=gaps * 4.2 + 70,
        cmap="RdYlGn_r",
        vmin=25,
        vmax=70,
        edgecolor="#1f2937",
        linewidth=1.0,
        zorder=5,
    )
    cbar = fig.colorbar(sc, ax=ax2, pad=0.02, aspect=26)
    cbar.set_label("Age-Group Deferral Gap (pp)", fontsize=8.5)

    for _, row in at_50.iterrows():
        pol = str(row["policy"])
        x = float(row["selective_macro_f1"])
        y = float(row["selective_f1_c1"])
        gap = float(row["subgroup_defer_gap"]) * 100.0
        dx, dy = offsets.get(pol, (8, 8))
        ax2.annotate(
            f"{policy_labels.get(pol, pol)}\n({x:.3f}, C1={y:.3f}, Gap={gap:.1f}pp)",
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.1,
            color="#111827",
            bbox={
                "boxstyle": "round,pad=0.2",
                "facecolor": "white",
                "edgecolor": "#cbd5e1",
                "alpha": 0.9,
            },
            arrowprops={"arrowstyle": "-", "color": "#475569", "lw": 0.8},
            zorder=6,
        )

    ax2.axvline(0.80, color="#dc2626", linestyle="--", linewidth=1.1, alpha=0.75)
    ax2.set_xlim(0.610, 0.822)
    ax2.set_ylim(-0.06, 0.72)
    ax2.set_xlabel("Selective 3-Class Macro-F1 (@50% Coverage)")
    ax2.set_ylabel("Class-1 (Prediabetes) F1 (@50% Coverage)")
    ax2.set_title("B. NHANES-B2 Policy Safety & Fairness (@50% Cov)", fontsize=10.5)
    ax2.grid(True, alpha=0.3)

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
        help="Output directory for the 3 final synthesis PNG figures.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fig_dir: Path = args.figures_dir
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = _load_all_inputs()
    outputs = [
        ("final_synthesis_progression.png", _plot_progression),
        ("final_synthesis_data_vs_signal.png", _plot_data_vs_signal),
        ("final_synthesis_triage_frontier.png", _plot_triage_frontier),
    ]
    for filename, fn in outputs:
        target = fig_dir / filename
        fn(data, target)
        print(f"Saved {target} ({target.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
