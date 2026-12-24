"""Unit and artifact verification tests for selective prediction / triage (Option 1)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_mining.selective_triage import (
    VALID_POLICIES,
    SelectiveTriagePolicy,
    compute_msp_confidence,
    compute_neg_entropy_confidence,
    compute_simplex_margin,
    evaluate_selective_operating_point,
    nested_cv_risk_coverage,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "reports" / "v2" / "selective_triage"
FIG_DIR = REPO_ROOT / "reports" / "v2" / "figures"
FORBIDDEN_ABS_TOKENS = ("/home/", "C:\\", "C:/", "/Users/", "file:///")


def _make_synthetic_3class(
    n: int = 1200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.Series]:
    rng = np.random.default_rng(seed)
    # Imbalanced 3-class probs resembling screening (C0 dominant, C1 hard middle)
    logits = rng.normal(loc=[1.6, 0.0, 0.2], scale=[1.0, 1.0, 1.2], size=(n, 3))
    exp_l = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = exp_l / exp_l.sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in probs], dtype=int)
    folds = np.arange(n) % 4
    age = pd.Series(rng.choice(["18-39", "40-59", "60+"], size=n))
    return y, probs, folds, age


def test_confidence_score_functions_shapes_and_ordering() -> None:
    probs = np.array(
        [
            [0.90, 0.05, 0.05],  # sharp
            [0.40, 0.35, 0.25],  # ambiguous
            [0.34, 0.33, 0.33],  # near uniform
        ]
    )
    mult = np.array([1.0, 1.0, 1.0])

    s_margin, p_margin = compute_simplex_margin(probs, mult)
    s_msp, p_msp = compute_msp_confidence(probs, mult)
    s_ent, p_ent = compute_neg_entropy_confidence(probs, mult)

    for scores, preds in ((s_margin, p_margin), (s_msp, p_msp), (s_ent, p_ent)):
        assert scores.shape == (3,)
        assert preds.shape == (3,)
        assert np.all(np.isfinite(scores))
        assert preds.tolist() == [0, 0, 0]
        assert scores[0] > scores[1] > scores[2]


@pytest.mark.parametrize("policy_name", VALID_POLICIES)
def test_all_five_policies_fit_and_predict_valid_coverage(policy_name: str) -> None:
    y, probs, _, age = _make_synthetic_3class(n=900, seed=7)
    mult = np.array([1.0, 2.2, 1.8])
    pol = SelectiveTriagePolicy(
        policy=policy_name,
        target_coverage=0.65,
        min_class_retention=0.35,
    ).fit(y, probs, multipliers=mult)

    auto, preds, scores = pol.predict_mask(probs, multipliers=mult)
    assert auto.dtype == bool
    assert auto.shape == (len(y),)
    assert preds.shape == (len(y),)
    assert np.all(np.isfinite(scores))

    cov = float(auto.mean())
    assert 0.55 <= cov <= 0.75

    metrics = evaluate_selective_operating_point(
        y_true=y,
        probs=probs,
        auto_mask=auto,
        preds=preds,
        policy_name=policy_name,
        target_coverage=0.65,
        subgroup_series=age,
        n_bootstrap=30,
        random_state=7,
    )
    assert metrics["n_total"] == len(y)
    assert metrics["n_auto"] == int(auto.sum())
    assert 0.0 <= metrics["selective_macro_f1"] <= 1.0
    assert metrics["macro_f1_ci95_low"] <= metrics["macro_f1_ci95_high"]
    assert metrics["subgroup_defer_gap"] is not None
    assert 0.0 <= metrics["subgroup_defer_gap"] <= 1.0


def test_per_class_equal_q_preserves_minority_class_better_than_raw_msp() -> None:
    y, probs, _, _ = _make_synthetic_3class(n=1500, seed=13)
    target = 0.50

    msp_pol = SelectiveTriagePolicy(policy="max_prob", target_coverage=target).fit(
        y, probs, multipliers=np.ones(3)
    )
    auto_msp, _, _ = msp_pol.predict_mask(probs, multipliers=np.ones(3))
    ret_c1_msp = float(np.mean(auto_msp[y == 1]))

    mult = np.array([1.0, 2.5, 1.8])
    eq_pol = SelectiveTriagePolicy(policy="per_class_equal_q", target_coverage=target).fit(
        y, probs, multipliers=mult
    )
    auto_eq, preds_eq, _ = eq_pol.predict_mask(probs, multipliers=mult)
    ret_c1_eq = float(np.mean(auto_eq[y == 1]))
    pred_c1_ret = float(np.mean(auto_eq[preds_eq == 1]))

    assert 0.44 <= pred_c1_ret <= 0.56
    assert ret_c1_eq > ret_c1_msp


def test_nested_cv_risk_coverage_runs_strictly_out_of_fold() -> None:
    y, probs, folds, age = _make_synthetic_3class(n=600, seed=19)
    res = nested_cv_risk_coverage(
        y_true=y,
        probs=probs,
        fold_ids=folds,
        coverages=(1.0, 0.75, 0.55),
        policy="simplex_margin",
        subgroup_series=age,
        n_restarts=2,
        n_bootstrap=25,
        random_state=19,
    )
    assert res["n_folds"] == 4
    assert len(res["curve"]) == 3
    assert res["aurc_macro_f1_error"] is not None
    assert 0.0 <= res["aurc_macro_f1_error"] <= 1.0
    assert res["curve"][0]["actual_coverage"] == pytest.approx(1.0)


def test_selective_triage_experiment_outputs_schema_and_portability() -> None:
    summary_path = OUT_DIR / "selective_triage_summary.json"
    curves_path = OUT_DIR / "risk_coverage_curves.csv"
    strat_path = OUT_DIR / "strategy_comparison.csv"
    v3_path = OUT_DIR / "v3_locked_s2_comparison.csv"
    fig_rc = FIG_DIR / "selective_triage_risk_coverage.png"
    fig_strat = FIG_DIR / "selective_triage_strategy_comparison.png"

    if not summary_path.exists():
        pytest.skip("Run scripts/run_selective_triage_experiment.py first to generate artifacts.")

    raw_text = summary_path.read_text(encoding="utf-8")
    for token in FORBIDDEN_ABS_TOKENS:
        assert token not in raw_text, f"Forbidden absolute path token {token!r} in summary JSON"

    summary = json.loads(raw_text)
    assert len(summary["cohorts"]) == 5
    assert len(summary["nhanes_b2_strategy_comparison"]) == 5
    assert len(summary["v3_locked_s2_comparison"]) == 6

    curves_df = pd.read_csv(curves_path)
    strat_df = pd.read_csv(strat_path)
    v3_df = pd.read_csv(v3_path)

    expected_cols = {
        "cohort",
        "policy",
        "target_coverage",
        "actual_coverage",
        "selective_macro_f1",
        "selective_f1_c1",
        "retention_c1",
        "subgroup_defer_gap",
    }
    assert expected_cols.issubset(curves_df.columns)
    assert expected_cols.issubset(strat_df.columns)
    assert len(curves_df) == 5 * len(summary["primary_coverages"])
    assert len(strat_df) == 5 * len(summary["strategy_coverages"])
    assert len(v3_df) == 6
    assert fig_rc.exists() and fig_rc.stat().st_size > 10_000
    assert fig_strat.exists() and fig_strat.stat().st_size > 10_000
