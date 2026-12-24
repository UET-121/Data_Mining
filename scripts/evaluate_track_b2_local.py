"""Track B2 External Temporal Validation on BRFSS 2021 (4-layer audit + PSI/KS/SMD + Unadjusted primary + Saerens EM sensitivity).

Evaluates any frozen v1 or v2 model bundle against ``data/raw/diabetes_012_health_indicators_BRFSS2021.csv``
(and optionally compares v1 vs v2 side-by-side).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from data_mining.bundle_v2 import V1_BUNDLE_PATH, V2_BUNDLE_PATH, load_model_bundle_checked
from data_mining.config import (
    BINARY_COLS,
    CLASS_IDS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RAW_FEATURE_COLS,
    REPORTS_DIR,
    TARGET_COL,
)
from data_mining.decision_v2 import (
    apply_decision_rule,
    class_balanced_log_loss,
    compute_ece,
    multiclass_log_loss,
    saerens_em_prior_adjust,
    sanitize_proba,
)
from data_mining.evaluate import compute_metrics
from data_mining.paths import to_repo_relative

B2_CSV_PATH: Path = DATA_RAW_DIR / "diabetes_012_health_indicators_BRFSS2021.csv"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _compute_psi(ref: np.ndarray, cur: np.ndarray, n_bins: int = 10) -> float:
    eps = 1e-6
    uniq = np.unique(ref)
    if len(uniq) <= 15:
        cats = np.union1d(uniq, np.unique(cur))
        p_ref = np.array([np.mean(ref == c) for c in cats], dtype=np.float64) + eps
        p_cur = np.array([np.mean(cur == c) for c in cats], dtype=np.float64) + eps
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1)))
        edges[0] = -np.inf
        edges[-1] = np.inf
        p_ref = np.histogram(ref, bins=edges)[0].astype(np.float64) / len(ref) + eps
        p_cur = np.histogram(cur, bins=edges)[0].astype(np.float64) / len(cur) + eps
    p_ref /= p_ref.sum()
    p_cur /= p_cur.sum()
    return float(np.sum((p_cur - p_ref) * np.log(p_cur / p_ref)))


def audit_and_load_b2_2021(
    csv_path: Path = B2_CSV_PATH,
    train_2015_path: Path = DATA_PROCESSED_DIR / "train.parquet",
) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any], pd.DataFrame]:
    """Run all 4 Track B2 schema audit layers + 2015->2021 covariate drift (PSI/KS/SMD)."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Track B2 file not found: {csv_path}")

    df = pd.read_csv(csv_path)
    expected = [TARGET_COL, *RAW_FEATURE_COLS]
    missing = set(expected) - set(df.columns)
    if missing:
        raise ValueError(f"Track B2 missing columns: {sorted(missing)}")
    df = df[expected].copy()

    # Layer 1: Exact value-domain assertions BEFORE income alignment
    domain_checks: dict[str, Any] = {}
    for col in BINARY_COLS:
        vals = set(pd.to_numeric(df[col], errors="coerce").dropna().unique().tolist())
        assert vals.issubset({0.0, 1.0}), f"Binary domain failure on {col}: {sorted(vals)}"
        domain_checks[col] = sorted(int(v) for v in vals)

    assert set(df["GenHlth"].dropna().unique()).issubset({1, 2, 3, 4, 5})
    assert set(df["Age"].dropna().unique()).issubset(set(range(1, 14)))
    assert set(df["Education"].dropna().unique()).issubset(set(range(1, 7)))
    assert df["MentHlth"].between(0, 30).all()
    assert df["PhysHlth"].between(0, 30).all()
    assert df["BMI"].between(10, 100).all()

    raw_income = pd.to_numeric(df["Income"], errors="coerce")
    income_raw_domain = sorted(int(v) for v in raw_income.dropna().unique())
    income_gt8_pct = float((raw_income > 8).mean() * 100.0)
    # Nominal Bracket Schema Alignment: INCOME3 {9, 10, 11} -> 8 (>= $75,000 nominal bracket)
    df["Income"] = raw_income.clip(lower=1.0, upper=8.0)

    y = np.rint(df[TARGET_COL].to_numpy(dtype=np.float64)).astype(int)
    assert set(np.unique(y).tolist()) == {0, 1, 2}

    # Layer 2: Polarity / Monotonicity checks against Diabetes_012 == 2
    p_bp1 = float(np.mean(y[df["HighBP"] == 1] == 2))
    p_bp0 = float(np.mean(y[df["HighBP"] == 0] == 2))
    p_gh5 = float(np.mean(y[df["GenHlth"] == 5] == 2))
    p_gh1 = float(np.mean(y[df["GenHlth"] == 1] == 2))
    p_age13 = float(np.mean(y[df["Age"] == 13] == 2))
    p_age1 = float(np.mean(y[df["Age"] == 1] == 2))
    p_pa1 = float(np.mean(y[df["PhysActivity"] == 1] == 2))
    p_pa0 = float(np.mean(y[df["PhysActivity"] == 0] == 2))

    assert p_bp1 > p_bp0, f"Polarity check failed: HighBP ({p_bp1} <= {p_bp0})"
    assert p_gh5 > p_gh1, f"Polarity check failed: GenHlth ({p_gh5} <= {p_gh1})"
    assert p_age13 > p_age1, f"Polarity check failed: Age ({p_age13} <= {p_age1})"
    assert p_pa1 < p_pa0, f"Polarity check failed: PhysActivity ({p_pa1} >= {p_pa0})"

    # Layer 3: Provenance metadata
    dup_pct = float(df.duplicated().mean() * 100.0)
    provenance: dict[str, Any] = {
        "kaggle_slug": "julnazz/diabetes-health-indicators-dataset",
        "filename": csv_path.name,
        "size_bytes": csv_path.stat().st_size,
        "sha256": _sha256_file(csv_path),
        "n_rows": len(df),
        "duplicate_pct": round(dup_pct, 4),
        "class_counts": {str(c): int(np.sum(y == c)) for c in CLASS_IDS},
        "class_prevalence_pct": {
            str(c): round(float(np.mean(y == c) * 100.0), 4) for c in CLASS_IDS
        },
        "income_raw_domain": income_raw_domain,
        "income_gt8_aligned_to_8_pct": round(income_gt8_pct, 3),
        "income_alignment_note": (
            "Nominal Bracket Schema Alignment ({9,10,11} -> 8 restores >= $75,000 nominal bracket; "
            "NOT purchasing-power equivalent due to 2015-2021 inflation)."
        ),
        "polarity_audit_passed": True,
        "polarity_checks": {
            "HighBP_0_vs_1": [round(p_bp0, 4), round(p_bp1, 4)],
            "GenHlth_1_vs_5": [round(p_gh1, 4), round(p_gh5, 4)],
            "Age_1_vs_13": [round(p_age1, 4), round(p_age13, 4)],
            "PhysActivity_0_vs_1": [round(p_pa0, 4), round(p_pa1, 4)],
        },
        "cholcheck_prevalence": round(float(df["CholCheck"].mean()), 4),
        "provenance_limitation": (
            "Community-cleaned Kaggle derivative of CDC BRFSS 2021 following Teboul conventions; "
            "evaluates temporal transferability under aligned survey-feature definitions."
        ),
    }

    # Layer 4: Covariate shift diagnostics (PSI, KS, SMD) vs 2015 train.parquet
    drift_rows: list[dict[str, Any]] = []
    if train_2015_path.is_file():
        df_15 = pd.read_parquet(train_2015_path)
        for col in RAW_FEATURE_COLS:
            a15 = df_15[col].to_numpy(dtype=np.float64)
            a21 = df[col].to_numpy(dtype=np.float64)
            pooled_sd = float(np.sqrt(0.5 * (np.var(a15) + np.var(a21))))
            smd = float((np.mean(a21) - np.mean(a15)) / pooled_sd) if pooled_sd > 1e-12 else 0.0
            ks_stat = float(ks_2samp(a15, a21).statistic)
            psi = _compute_psi(a15, a21)
            drift_rows.append(
                {
                    "feature": col,
                    "mean_2015": round(float(np.mean(a15)), 4),
                    "mean_2021": round(float(np.mean(a21)), 4),
                    "smd": round(smd, 4),
                    "ks_stat": round(ks_stat, 4),
                    "psi": round(psi, 5),
                }
            )

    drift_df = (
        pd.DataFrame(drift_rows).sort_values("psi", ascending=False)
        if drift_rows
        else pd.DataFrame()
    )
    return df[RAW_FEATURE_COLS].copy(), y, provenance, drift_df


def evaluate_bundle_on_b2(
    bundle_path: Path,
    X_2021: pd.DataFrame,
    y_2021: np.ndarray,
    train_priors_2015: np.ndarray,
) -> dict[str, Any]:
    bundle = load_model_bundle_checked(bundle_path)
    if "pipeline" in bundle:
        proba_raw = bundle["pipeline"].predict_proba(X_2021)
    elif "preprocessor" in bundle and "estimator" in bundle:
        X_t = bundle["preprocessor"].transform(X_2021)
        proba_raw = bundle["estimator"].predict_proba(X_t)
    else:
        raise ValueError(f"Unsupported bundle structure in {bundle_path}")

    proba = sanitize_proba(proba_raw)
    rule = bundle["decision_rule"]

    # Primary: Unadjusted External Evaluation
    pred_unadj = apply_decision_rule(proba, rule)
    m_unadj = compute_metrics(y_2021, pred_unadj, proba)
    m_unadj["logloss"] = multiclass_log_loss(y_2021, proba)
    m_unadj["balanced_logloss"] = class_balanced_log_loss(y_2021, proba)
    m_unadj["ece"] = compute_ece(y_2021, proba)

    # Secondary Sensitivity: Saerens et al. (2002) EM Prior-Shift Adjustment
    proba_em, pi_hat, n_em = saerens_em_prior_adjust(proba, train_priors_2015)
    pred_em = apply_decision_rule(proba_em, rule)
    m_em = compute_metrics(y_2021, pred_em, proba_em)
    m_em["logloss"] = multiclass_log_loss(y_2021, proba_em)
    m_em["balanced_logloss"] = class_balanced_log_loss(y_2021, proba_em)
    m_em["ece"] = compute_ece(y_2021, proba_em)

    return {
        "bundle_path": to_repo_relative(bundle_path),
        "model_version": bundle["model_version"],
        "decision_rule": rule,
        "primary_unadjusted": m_unadj,
        "secondary_saerens_em_sensitivity": {
            "metrics": m_em,
            "estimated_priors_2021": [round(float(x), 5) for x in pi_hat],
            "em_iterations": n_em,
            "assumption_warning": "Assumes pure label shift P_2021(X|Y) == P_2015(X|Y); sensitivity analysis only.",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate frozen v1/v2 bundles on Track B2 BRFSS 2021."
    )
    parser.add_argument("--out-dir", type=Path, default=REPORTS_DIR / "v2")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    X_2021, y_2021, provenance, drift_df = audit_and_load_b2_2021()
    (args.out_dir / "track_b2_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    if not drift_df.empty:
        drift_df.to_csv(args.out_dir / "track_b2_drift_audit.csv", index=False)

    df_15 = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")
    y_15 = df_15[TARGET_COL].to_numpy(dtype=int)
    priors_15 = np.array([float(np.mean(y_15 == c)) for c in CLASS_IDS])

    report: dict[str, Any] = {"provenance": provenance, "evaluations": {}}
    for tag, path in (("v1_baseline", V1_BUNDLE_PATH), ("v2_candidate", V2_BUNDLE_PATH)):
        if path.is_file():
            res = evaluate_bundle_on_b2(path, X_2021, y_2021, priors_15)
            report["evaluations"][tag] = res
            pu = res["primary_unadjusted"]
            pe = res["secondary_saerens_em_sensitivity"]["metrics"]
            print(
                f"[B2-2021] {tag}: Unadj Macro-F1={pu['macro_f1']:.4f}, F1_1={pu['f1_1']:.4f}, "
                f"ROC-AUC={pu['roc_auc_ovr_macro']:.4f}, PR-AUC_1={pu['pr_auc_1']:.4f}, ECE={pu['ece']:.4f} | "
                f"Saerens EM sens Macro-F1={pe['macro_f1']:.4f}"
            )

    out_json = args.out_dir / "track_b2_external_2021.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[B2-2021] Report written to {out_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
