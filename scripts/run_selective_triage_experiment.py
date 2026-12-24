"""Reproducible selective prediction / boundary triage experiment (Option 1).

Evaluates leakage-proof nested risk-coverage curves across 5 local cohorts:
- BRFSS Track A (train -> test, 21 raw survey features)
- NHIS 2019-2024 (5-fold StratifiedGroupKFold by HHX, 26 features)
- NHANES-C (Never-Told + Fasting FPG, 16 features, lab HbA1c target)
- NHANES-C-OGTT (Never-Told + FPG + OGTT, 17 features, lab HbA1c target)
- NHANES-B2 (All Fasting + FPG, 16 features, lab HbA1c target)

Also benchmarks 5 abstention policies on NHANES-B2 and compares against the
read-only locked V3 Holdout secondary_s2_triage operating points.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from data_mining.config import DATA_PROCESSED_DIR, RANDOM_STATE, REPORTS_DIR, TARGET_COL
from data_mining.hierarchical import fast_optimize_thresholds
from data_mining.nhis import NHIS_FEATURE_COLS
from data_mining.paths import to_repo_relative
from data_mining.selective_triage import (
    SelectiveTriagePolicy,
    evaluate_selective_operating_point,
    nested_cv_risk_coverage,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEFAULT_OUTPUT_DIR = REPORTS_DIR / "v2" / "selective_triage"
DEFAULT_FIGURES_DIR = REPORTS_DIR / "v2" / "figures"

PRIMARY_COVERAGES: tuple[float, ...] = (
    1.00,
    0.90,
    0.85,
    0.80,
    0.75,
    0.70,
    0.65,
    0.60,
    0.55,
    0.50,
    0.45,
)

STRATEGY_COVERAGES: tuple[float, ...] = (
    1.00,
    0.85,
    0.75,
    0.70,
    0.60,
    0.50,
    0.45,
)

NHANES_BASE_FEATURES: list[str] = [
    "Age",
    "Sex",
    "Race",
    "Education",
    "Marital",
    "IncomePIR",
    "HighBP",
    "HighChol",
    "BMI",
    "Height_cm",
    "Weight_kg",
    "Waist_cm",
    "Hip_cm",
    "WaistHeightRatio",
    "WaistHipRatio",
    "FPG_mgdl",
]

V3_HOLDOUT_TRACKS: tuple[tuple[str, str], ...] = (
    ("V3-A (NHIS 2024)", "reports/v3/holdout_v3_a_results.json"),
    ("V3-B1a", "reports/v3/holdout_v3_b1a_results.json"),
    ("V3-B1b", "reports/v3/holdout_v3_b1b_results.json"),
    ("V3-B2", "reports/v3/holdout_v3_b2_results.json"),
    ("V3-C", "reports/v3/holdout_v3_c_results.json"),
    ("V3-C-OGTT", "reports/v3/holdout_v3_c_ogtt_results.json"),
)


def _bin_age_years(series: pd.Series) -> pd.Series:
    return pd.cut(
        series,
        bins=[-np.inf, 39.999, 59.999, np.inf],
        labels=["18-39", "40-59", "60+"],
    ).astype(str)


def _bin_age_brfss(series: pd.Series) -> pd.Series:
    return pd.cut(
        series,
        bins=[-np.inf, 4.5, 8.5, np.inf],
        labels=["18-39", "40-59", "60+"],
    ).astype(str)


def _make_shallow_lgbm(seed: int) -> LGBMClassifier:
    # Keep n_jobs=4 to avoid OpenMP spinlock stalls on high-core WSL2 hosts.
    return LGBMClassifier(
        objective="multiclass",
        num_class=3,
        max_depth=4,
        num_leaves=15,
        n_estimators=300,
        learning_rate=0.05,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )


def _oof_probs_cv(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray | None,
    n_splits: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y, groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y))

    oof = np.zeros((len(y), 3), dtype=np.float64)
    fold_ids = np.zeros(len(y), dtype=int)
    for fold, (tr_idx, va_idx) in enumerate(splits):
        model = _make_shallow_lgbm(seed + fold)
        model.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = model.predict_proba(X.iloc[va_idx])
        fold_ids[va_idx] = fold
    return oof, fold_ids


def _prepare_numeric_frame(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    out = df[feature_cols].copy()
    for col in out.columns:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = out[col].astype("category")
    return out


def _evaluate_track_a_fixed_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    coverages: tuple[float, ...],
    seed: int,
) -> dict[str, Any]:
    """Fit model, 2-DOF multipliers, and triage thresholds strictly on train OOF; eval on test."""
    feature_cols = [c for c in train_df.columns if c != TARGET_COL]
    X_tr = _prepare_numeric_frame(train_df, feature_cols)
    y_tr = train_df[TARGET_COL].astype(int).to_numpy()
    X_te = _prepare_numeric_frame(test_df, feature_cols)
    y_te = test_df[TARGET_COL].astype(int).to_numpy()
    age_te = _bin_age_brfss(test_df["Age"])

    oof_tr, _ = _oof_probs_cv(X_tr, y_tr, groups=None, n_splits=5, seed=seed)
    model_full = _make_shallow_lgbm(seed)
    model_full.fit(X_tr, y_tr)
    p_te = model_full.predict_proba(X_te)

    mult_tr, _ = fast_optimize_thresholds(y_tr, oof_tr, n_restarts=6, random_state=seed)
    mult_tr = np.asarray(mult_tr, dtype=np.float64)

    curve_rows: list[dict[str, Any]] = []
    for c_idx, cov in enumerate(sorted(coverages, reverse=True)):
        policy = SelectiveTriagePolicy(policy="simplex_margin", target_coverage=cov).fit(
            y_tr, oof_tr, multipliers=mult_tr
        )
        auto_te, pred_te, _ = policy.predict_mask(p_te, multipliers=mult_tr)
        row = evaluate_selective_operating_point(
            y_true=y_te,
            probs=p_te,
            auto_mask=auto_te,
            preds=pred_te,
            policy_name="simplex_margin",
            target_coverage=cov,
            subgroup_series=age_te,
            n_bootstrap=200,
            random_state=seed + 100 + c_idx,
        )
        curve_rows.append(row)

    pts = sorted(
        [(float(r["actual_coverage"]), 1.0 - float(r["selective_macro_f1"])) for r in curve_rows],
        key=lambda x: x[0],
    )
    covs = np.array([p[0] for p in pts], dtype=np.float64)
    risks = np.array([p[1] for p in pts], dtype=np.float64)
    aurc = float(np.trapezoid(risks, covs) / (covs[-1] - covs[0]))
    reach_080 = [float(r["actual_coverage"]) for r in curve_rows if r["selective_macro_f1"] >= 0.80]
    return {
        "cohort": "BRFSS Track A",
        "eval_protocol": "fixed_train_to_test (thresholds fit on 5-fold train OOF)",
        "n_rows": len(y_te),
        "n_features": len(feature_cols),
        "class_counts": {str(c): int(np.sum(y_te == c)) for c in (0, 1, 2)},
        "policy": "simplex_margin",
        "use_raw_probs": False,
        "n_folds": 5,
        "mean_multipliers": [round(float(x), 5) for x in mult_tr],
        "std_multipliers": [0.0, 0.0, 0.0],
        "aurc_macro_f1_error": round(aurc, 6),
        "max_coverage_reaching_080": round(max(reach_080), 6) if reach_080 else None,
        "curve": curve_rows,
    }


def _load_v3_locked_s2_rows(repo_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for label, rel_path in V3_HOLDOUT_TRACKS:
        p = repo_root / rel_path
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        s2 = data.get("secondary_s2_triage") or {}
        ret = s2.get("retention_per_class") or {}
        full_f1 = s2.get("full_cohort_macro_f1")
        auto_f1 = s2.get("auto_only_macro_f1")
        rows.append(
            {
                "track": label,
                "source_file": to_repo_relative(p),
                "n_rows": data.get("n_rows"),
                "winner_name": data.get("winner_name"),
                "verdict": (data.get("three_tier_verdict") or {}).get("verdict"),
                "tau_ref": s2.get("tau_ref"),
                "coverage": s2.get("coverage"),
                "refer_rate": s2.get("refer_rate"),
                "full_cohort_macro_f1": full_f1,
                "auto_only_macro_f1": auto_f1,
                "delta_macro_f1": round(auto_f1 - full_f1, 6)
                if full_f1 is not None and auto_f1 is not None
                else None,
                "retention_c0": ret.get("0"),
                "retention_c1": ret.get("1"),
                "retention_c2": ret.get("2"),
                "recall_1_auto": s2.get("recall_1_auto"),
                "recall_2_auto": s2.get("recall_2_auto"),
                "subgroup_refer_rate_gap": s2.get("subgroup_refer_rate_gap"),
            }
        )
    return rows


def _plot_risk_coverage(
    curves_df: pd.DataFrame,
    v3_df: pd.DataFrame,
    out_path: Path,
) -> None:
    colors = {
        "BRFSS Track A": "#6c757d",
        "NHIS 2019-2024": "#d97706",
        "NHANES-C": "#2563eb",
        "NHANES-C-OGTT": "#7c3aed",
        "NHANES-B2": "#059669",
    }
    order = ["BRFSS Track A", "NHIS 2019-2024", "NHANES-C", "NHANES-C-OGTT", "NHANES-B2"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.suptitle(
        "Option 1: Selective Prediction / Boundary Triage (S2 Simplex Margin, Nested OOF)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )

    # Panel A: Selective Macro-F1 vs Coverage
    ax = axes[0, 0]
    for name in order:
        sub = curves_df[curves_df["cohort"] == name].sort_values("actual_coverage")
        if sub.empty:
            continue
        ax.plot(
            sub["actual_coverage"] * 100.0,
            sub["selective_macro_f1"],
            marker="o",
            markersize=4.5,
            linewidth=2.0,
            color=colors[name],
            label=name,
        )
        ax.fill_between(
            sub["actual_coverage"] * 100.0,
            sub["macro_f1_ci95_low"],
            sub["macro_f1_ci95_high"],
            color=colors[name],
            alpha=0.10,
        )
    if not v3_df.empty:
        v3_colors = {
            "V3-B2": "#065f46",
            "V3-C-OGTT": "#5b21b6",
            "V3-C": "#1e40af",
            "V3-A (NHIS 2024)": "#92400e",
        }
        v3_offsets = {
            "V3-B2": (-46, 10),
            "V3-C-OGTT": (12, 10),
            "V3-C": (14, -22),
            "V3-A (NHIS 2024)": (-56, -24),
        }
        for _, r in v3_df.iterrows():
            if r["track"] not in v3_colors:
                continue
            x = float(r["coverage"]) * 100.0
            y = float(r["auto_only_macro_f1"])
            ax.scatter(
                [x],
                [y],
                marker="*",
                s=130,
                color=v3_colors[r["track"]],
                edgecolor="white",
                linewidth=0.6,
                zorder=6,
            )
            dx, dy = v3_offsets[r["track"]]
            ax.annotate(
                f"{r['track'].split(' ')[0]} S2: {y:.3f}",
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.2,
                fontweight="bold",
                color=v3_colors[r["track"]],
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
                arrowprops={"arrowstyle": "-", "color": v3_colors[r["track"]], "lw": 0.8, "alpha": 0.7},
                zorder=7,
            )
    ax.axhline(0.80, color="#dc2626", linestyle="--", linewidth=1.3, label="Target Macro-F1 = 0.80")
    ax.set_title("A. Selective 3-Class Macro-F1 vs Coverage (★ Locked V3 S2)", fontsize=10.5)
    ax.set_xlabel("Coverage (% Auto-classified)")
    ax.set_ylabel("Selective 3-Class Macro-F1")
    ax.set_xlim(42, 102)
    ax.set_ylim(0.32, 0.86)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="lower left", ncol=2)

    # Panel B: Class-1 (Prediabetes) F1 vs Coverage
    ax = axes[0, 1]
    for name in order:
        sub = curves_df[curves_df["cohort"] == name].sort_values("actual_coverage")
        if sub.empty:
            continue
        ax.plot(
            sub["actual_coverage"] * 100.0,
            sub["selective_f1_c1"],
            marker="s",
            markersize=4.0,
            linewidth=2.0,
            color=colors[name],
            label=name,
        )
    ax.set_title("B. Class-1 (Prediabetes) F1 vs Coverage", fontsize=10.5)
    ax.set_xlabel("Coverage (% Auto-classified)")
    ax.set_ylabel("Selective F1 — Class 1")
    ax.set_xlim(42, 102)
    ax.set_ylim(-0.02, 0.65)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.8, loc="center right", bbox_to_anchor=(0.99, 0.56))

    # Panel C: Class-1 & Class-2 True Retention vs Coverage
    ax = axes[1, 0]
    for name in ["NHANES-B2", "NHANES-C-OGTT", "NHANES-C", "NHIS 2019-2024"]:
        sub = curves_df[curves_df["cohort"] == name].sort_values("actual_coverage")
        if sub.empty:
            continue
        ax.plot(
            sub["actual_coverage"] * 100.0,
            sub["retention_c1"] * 100.0,
            marker="o",
            markersize=3.8,
            linewidth=1.9,
            color=colors[name],
            label=f"{name} (C1)",
        )
        ax.plot(
            sub["actual_coverage"] * 100.0,
            sub["retention_c2"] * 100.0,
            linestyle="--",
            linewidth=1.4,
            alpha=0.8,
            color=colors[name],
            label=f"{name} (C2)",
        )
    ax.plot([45, 100], [45, 100], color="#374151", linestyle=":", linewidth=1.1, label="Parity y=x")
    ax.set_title("C. True-Class Retention (Solid=C1, Dashed=C2)", fontsize=10.5)
    ax.set_xlabel("Coverage (% Auto-classified)")
    ax.set_ylabel("True-Class Auto-classified (%)")
    ax.set_xlim(42, 102)
    ax.set_ylim(20, 104)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.0, loc="lower right", ncol=2)

    # Panel D: Age-Group Deferral Rate Gap vs Coverage
    ax = axes[1, 1]
    for name in order:
        sub = curves_df[curves_df["cohort"] == name].sort_values("actual_coverage")
        if sub.empty:
            continue
        ax.plot(
            sub["actual_coverage"] * 100.0,
            sub["subgroup_defer_gap"] * 100.0,
            marker="^",
            markersize=4.2,
            linewidth=1.9,
            color=colors[name],
            label=name,
        )
    ax.set_title("D. Fairness Audit: Max−Min Age-Group Deferral Gap", fontsize=10.5)
    ax.set_xlabel("Coverage (% Auto-classified)")
    ax.set_ylabel("Deferral Rate Gap (pp, 18-39 vs 40-59 vs 60+)")
    ax.set_xlim(42, 102)
    ax.set_ylim(-1, 68)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, loc="upper right")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def _plot_strategy_comparison(
    strat_df: pd.DataFrame,
    out_path: Path,
) -> None:
    label_map = {
        "simplex_margin": "2DOF + Simplex Margin (S2)",
        "per_class_equal_q": "2DOF + Per-Class Equal-q",
        "per_class_tuned": "2DOF + Per-Class Tuned",
        "max_prob_raw": "Raw Argmax + MSP",
        "neg_entropy_raw": "Raw Argmax + NegEntropy",
    }
    colors = {
        "simplex_margin": "#059669",
        "per_class_equal_q": "#2563eb",
        "per_class_tuned": "#7c3aed",
        "max_prob_raw": "#dc2626",
        "neg_entropy_raw": "#ea580c",
    }
    styles = {
        "simplex_margin": "-",
        "per_class_equal_q": "-",
        "per_class_tuned": "--",
        "max_prob_raw": ":",
        "neg_entropy_raw": "-.",
    }
    order = [
        "per_class_tuned",
        "simplex_margin",
        "per_class_equal_q",
        "max_prob_raw",
        "neg_entropy_raw",
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=160)
    fig.suptitle(
        "NHANES-B2 Abstention Policy Comparison: Why Raw MSP/Entropy Collapse Class 1",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )

    # Panel A: Macro-F1
    ax = axes[0]
    for pol in order:
        sub = strat_df[strat_df["policy"] == pol].sort_values("actual_coverage")
        if sub.empty:
            continue
        ax.plot(
            sub["actual_coverage"] * 100.0,
            sub["selective_macro_f1"],
            marker="o",
            markersize=4.5,
            linewidth=2.1,
            linestyle=styles[pol],
            color=colors[pol],
            label=label_map[pol],
        )
    ax.axhline(0.80, color="#111827", linestyle="--", linewidth=1.2, alpha=0.8, label="Target 0.80")
    ax.set_title("A. Selective 3-Class Macro-F1", fontsize=10.5)
    ax.set_xlabel("Coverage (% Auto-classified)")
    ax.set_ylabel("Macro-F1")
    ax.set_xlim(42, 102)
    ax.set_ylim(0.60, 0.82)
    ax.grid(True, alpha=0.3)
    handles_ab, labels_ab = ax.get_legend_handles_labels()

    # Panel B: Class-1 F1
    ax = axes[1]
    for pol in order:
        sub = strat_df[strat_df["policy"] == pol].sort_values("actual_coverage")
        if sub.empty:
            continue
        ax.plot(
            sub["actual_coverage"] * 100.0,
            sub["selective_f1_c1"],
            marker="s",
            markersize=4.2,
            linewidth=2.1,
            linestyle=styles[pol],
            color=colors[pol],
            label=label_map[pol],
        )
    ax.set_title("B. Class-1 (Prediabetes) F1", fontsize=10.5)
    ax.set_xlabel("Coverage (% Auto-classified)")
    ax.set_ylabel("F1 — Class 1")
    ax.set_xlim(42, 102)
    ax.set_ylim(-0.03, 0.72)
    ax.grid(True, alpha=0.3)

    # Panel C: True-class retention at target coverage = 0.50
    ax = axes[2]
    at_50 = strat_df[(strat_df["target_coverage"] - 0.50).abs() < 1e-3].copy()
    short_labels = {
        "per_class_tuned": "Per-Class\nTuned",
        "simplex_margin": "Simplex\nMargin (S2)",
        "per_class_equal_q": "Per-Class\nEqual-q",
        "max_prob_raw": "Raw\nMSP",
        "neg_entropy_raw": "Raw\nNegEnt",
    }
    xs = np.arange(len(order))
    w = 0.25
    r0, r1, r2 = [], [], []
    for pol in order:
        row = at_50[at_50["policy"] == pol]
        if row.empty:
            r0.append(0.0)
            r1.append(0.0)
            r2.append(0.0)
        else:
            r0.append(float(row["retention_c0"].iloc[0]) * 100.0)
            r1.append(float(row["retention_c1"].iloc[0]) * 100.0)
            r2.append(float(row["retention_c2"].iloc[0]) * 100.0)
    b0 = ax.bar(xs - w, r0, width=w, color="#64748b", label="Class 0 (Normal)")
    b1 = ax.bar(xs, r1, width=w, color="#d97706", label="Class 1 (Prediab)")
    b2 = ax.bar(xs + w, r2, width=w, color="#dc2626", label="Class 2 (Diab)")
    for bars in (b0, b1, b2):
        for bar in bars:
            h = bar.get_height()
            if h >= 4:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 1.2,
                    f"{h:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                )
    ax.set_title("C. True-Class Retention at 50% Coverage", fontsize=10.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([short_labels[p] for p in order], fontsize=8.2)
    ax.set_ylabel("Retained (%)")
    ax.set_ylim(0, 108)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=7.6, loc="upper right")

    fig.legend(
        handles_ab,
        labels_ab,
        loc="lower center",
        ncol=3,
        fontsize=8.2,
        frameon=True,
        bbox_to_anchor=(0.35, -0.05),
    )
    fig.tight_layout(rect=[0.0, 0.08, 1.0, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV and JSON outputs.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Directory for PNG figures.",
    )
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    args = parse_args()
    t0 = time.perf_counter()
    seed = int(args.seed)
    out_dir: Path = args.output_dir
    fig_dir: Path = args.figures_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[1]

    cohort_summaries: list[dict[str, Any]] = []
    all_curve_rows: list[dict[str, Any]] = []

    # 1. BRFSS Track A (train -> test, fixed split, thresholds tuned on train OOF)
    print("[1/5] BRFSS Track A ...")
    tr_df = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")
    te_df = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")
    res_a = _evaluate_track_a_fixed_split(tr_df, te_df, PRIMARY_COVERAGES, seed=seed)
    cohort_summaries.append(res_a)
    for r in res_a["curve"]:
        all_curve_rows.append({"cohort": res_a["cohort"], **r})

    # 2. NHIS 2019-2024 (StratifiedGroupKFold by HHX)
    print("[2/5] NHIS 2019-2024 (StratifiedGroupKFold by HHX) ...")
    nhis_df = pd.read_parquet(DATA_PROCESSED_DIR / "nhis" / "nhis_adults_clean.parquet")
    nhis_df = nhis_df.dropna(subset=[TARGET_COL, "HHX"]).reset_index(drop=True)
    X_nhis = _prepare_numeric_frame(nhis_df, NHIS_FEATURE_COLS)
    y_nhis = nhis_df[TARGET_COL].astype(int).to_numpy()
    g_nhis = nhis_df["HHX"].astype(str).to_numpy()
    age_nhis = _bin_age_years(nhis_df["Age"])
    oof_nhis, folds_nhis = _oof_probs_cv(X_nhis, y_nhis, groups=g_nhis, n_splits=5, seed=seed)
    res_nhis = nested_cv_risk_coverage(
        y_true=y_nhis,
        probs=oof_nhis,
        fold_ids=folds_nhis,
        coverages=PRIMARY_COVERAGES,
        policy="simplex_margin",
        subgroup_series=age_nhis,
        n_restarts=6,
        n_bootstrap=200,
        random_state=seed,
    )
    res_nhis = {
        "cohort": "NHIS 2019-2024",
        "eval_protocol": "5-fold StratifiedGroupKFold(HHX) nested OOF",
        "n_rows": len(y_nhis),
        "n_features": len(NHIS_FEATURE_COLS),
        "class_counts": {str(c): int(np.sum(y_nhis == c)) for c in (0, 1, 2)},
        **res_nhis,
    }
    cohort_summaries.append(res_nhis)
    for r in res_nhis["curve"]:
        all_curve_rows.append({"cohort": res_nhis["cohort"], **r})

    # Load NHANES once for 3 cohorts
    nhanes_df = pd.read_parquet(DATA_PROCESSED_DIR / "nhanes" / "nhanes_adults_clean.parquet")
    base_adult = nhanes_df[
        (nhanes_df["is_pregnant"].fillna(0) != 1)
        & nhanes_df["lab_hba1c_012"].notna()
        & nhanes_df["FPG_mgdl"].notna()
    ].copy()

    nhanes_specs = [
        (
            "NHANES-C",
            base_adult[base_adult["self_report_012"] == 0].reset_index(drop=True),
            NHANES_BASE_FEATURES,
        ),
        (
            "NHANES-C-OGTT",
            base_adult[
                (base_adult["self_report_012"] == 0) & base_adult["OGTT_mgdl"].notna()
            ].reset_index(drop=True),
            [*NHANES_BASE_FEATURES, "OGTT_mgdl"],
        ),
        (
            "NHANES-B2",
            base_adult.reset_index(drop=True),
            NHANES_BASE_FEATURES,
        ),
    ]

    b2_cache: dict[str, Any] = {}
    for idx, (label, sub_df, feat_cols) in enumerate(nhanes_specs, start=3):
        print(f"[{idx}/5] {label} (N={len(sub_df):,}, d={len(feat_cols)}) ...")
        X_sub = _prepare_numeric_frame(sub_df, feat_cols)
        y_sub = sub_df["lab_hba1c_012"].astype(int).to_numpy()
        age_sub = _bin_age_years(sub_df["Age"])
        oof_sub, folds_sub = _oof_probs_cv(X_sub, y_sub, groups=None, n_splits=5, seed=seed)
        res_sub = nested_cv_risk_coverage(
            y_true=y_sub,
            probs=oof_sub,
            fold_ids=folds_sub,
            coverages=PRIMARY_COVERAGES,
            policy="simplex_margin",
            subgroup_series=age_sub,
            n_restarts=6,
            n_bootstrap=200,
            random_state=seed,
        )
        res_sub = {
            "cohort": label,
            "eval_protocol": "5-fold StratifiedKFold nested OOF",
            "n_rows": len(y_sub),
            "n_features": len(feat_cols),
            "class_counts": {str(c): int(np.sum(y_sub == c)) for c in (0, 1, 2)},
            **res_sub,
        }
        cohort_summaries.append(res_sub)
        for r in res_sub["curve"]:
            all_curve_rows.append({"cohort": label, **r})
        if label == "NHANES-B2":
            b2_cache = {"y": y_sub, "oof": oof_sub, "folds": folds_sub, "age": age_sub}

    # 5-policy comparison on NHANES-B2
    print("Running 5-policy comparison on NHANES-B2 ...")
    policy_configs = [
        ("simplex_margin", False),
        ("max_prob", True),
        ("neg_entropy", True),
        ("per_class_equal_q", False),
        ("per_class_tuned", False),
    ]
    strategy_rows: list[dict[str, Any]] = []
    strategy_summaries: list[dict[str, Any]] = []
    for pol_name, raw_flag in policy_configs:
        sres = nested_cv_risk_coverage(
            y_true=b2_cache["y"],
            probs=b2_cache["oof"],
            fold_ids=b2_cache["folds"],
            coverages=STRATEGY_COVERAGES,
            policy=pol_name,
            use_raw_probs=raw_flag,
            subgroup_series=b2_cache["age"],
            min_class_retention=0.35,
            n_restarts=6,
            n_bootstrap=200,
            random_state=seed,
        )
        strategy_summaries.append(
            {
                "policy": sres["policy"],
                "use_raw_probs": sres["use_raw_probs"],
                "aurc_macro_f1_error": sres["aurc_macro_f1_error"],
                "max_coverage_reaching_080": sres["max_coverage_reaching_080"],
                "curve": sres["curve"],
            }
        )
        for r in sres["curve"]:
            strategy_rows.append({"cohort": "NHANES-B2", **r})

    # Read-only locked V3 Holdout S2 triage comparison
    v3_rows = _load_v3_locked_s2_rows(repo_root)

    # Write CSV outputs
    curves_df = pd.DataFrame(all_curve_rows)
    strat_df = pd.DataFrame(strategy_rows)
    v3_df = pd.DataFrame(v3_rows)

    curves_csv = out_dir / "risk_coverage_curves.csv"
    strat_csv = out_dir / "strategy_comparison.csv"
    v3_csv = out_dir / "v3_locked_s2_comparison.csv"
    curves_df.to_csv(curves_csv, index=False)
    strat_df.to_csv(strat_csv, index=False)
    v3_df.to_csv(v3_csv, index=False)

    # Write figures
    fig_rc = fig_dir / "selective_triage_risk_coverage.png"
    fig_strat = fig_dir / "selective_triage_strategy_comparison.png"
    _plot_risk_coverage(curves_df, v3_df, fig_rc)
    _plot_strategy_comparison(strat_df, fig_strat)

    # Write JSON summary with strictly repo-relative POSIX paths
    elapsed = round(time.perf_counter() - t0, 2)
    summary_payload = {
        "schema_version": "1.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "seed": seed,
        "elapsed_seconds": elapsed,
        "model_spec": {
            "family": "LightGBM Shallow",
            "max_depth": 4,
            "num_leaves": 15,
            "n_estimators": 300,
            "learning_rate": 0.05,
            "min_child_samples": 50,
            "n_jobs": 4,
        },
        "primary_coverages": list(PRIMARY_COVERAGES),
        "strategy_coverages": list(STRATEGY_COVERAGES),
        "artifacts": {
            "risk_coverage_curves_csv": to_repo_relative(curves_csv),
            "strategy_comparison_csv": to_repo_relative(strat_csv),
            "v3_locked_s2_comparison_csv": to_repo_relative(v3_csv),
            "risk_coverage_figure_png": to_repo_relative(fig_rc),
            "strategy_comparison_figure_png": to_repo_relative(fig_strat),
        },
        "cohorts": cohort_summaries,
        "nhanes_b2_strategy_comparison": strategy_summaries,
        "v3_locked_s2_comparison": v3_rows,
    }
    summary_json = out_dir / "selective_triage_summary.json"
    summary_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Compact stdout digest
    print(f"\nDone in {elapsed:.1f}s -> {to_repo_relative(summary_json)}")
    print("\n=== Cohort Summary (Simplex Margin S2) ===")
    for c in cohort_summaries:
        full_row = next(r for r in c["curve"] if abs(r["target_coverage"] - 1.0) < 1e-6)
        r70 = next((r for r in c["curve"] if abs(r["target_coverage"] - 0.70) < 1e-6), None)
        r50 = next((r for r in c["curve"] if abs(r["target_coverage"] - 0.50) < 1e-6), None)
        print(
            f"- {c['cohort']:<15} N={c['n_rows']:>6,} | "
            f"Full={full_row['selective_macro_f1']:.4f} | "
            f"@70%={r70['selective_macro_f1']:.4f} (C1={r70['selective_f1_c1']:.3f}) | "
            f"@50%={r50['selective_macro_f1']:.4f} (C1={r50['selective_f1_c1']:.3f}) | "
            f"AURC={c['aurc_macro_f1_error']:.4f} | maxCov>=0.80={c['max_coverage_reaching_080']}"
        )

    print("\n=== NHANES-B2 Policy Comparison @50% Coverage ===")
    for s in strategy_summaries:
        r50 = next(r for r in s["curve"] if abs(r["target_coverage"] - 0.50) < 1e-6)
        print(
            f"- {s['policy']:<18} | Macro-F1={r50['selective_macro_f1']:.4f} | "
            f"F1_C1={r50['selective_f1_c1']:.4f} | "
            f"Ret=[{r50['retention_c0']:.2f}, {r50['retention_c1']:.2f}, {r50['retention_c2']:.2f}] | "
            f"Gap={r50['subgroup_defer_gap']:.3f} | AURC={s['aurc_macro_f1_error']:.4f} | "
            f"maxCov>=0.80={s['max_coverage_reaching_080']}"
        )


if __name__ == "__main__":
    main()
