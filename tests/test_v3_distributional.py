"""TDD unit tests for distributional HbA1c regression, 13-quantile CDF, PAV & S2 triage."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_mining.config import PROJECT_ROOT
from data_mining.distributional_v3 import (
    QUANTILE_GRID_13,
    TAIL_EPS_LINEAR,
    TAIL_EPS_LOG,
    CatBoostDistributionalHbA1c,
    CumulativeLogisticPAVCalibrator,
    LGBMQuantile13HbA1c,
    SimplexNormalizedMarginTriage,
    aggregate_2dof_multipliers,
    aggregate_5fold_committee_probs,
    compute_calibration_metrics,
    compute_tail_calibration_audit,
    extract_catboost_uncertainty_params,
    gaussian_or_lognormal_class_probs,
    invert_13_quantiles_to_cdf,
    select_cutpoints_on_inner_oof,
    student_t_class_probs,
)


def _synthetic_hba1c_data(
    n: int = 160, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "fpg": rng.normal(100.0, 18.0, size=n),
            "bmi": rng.normal(28.0, 5.0, size=n),
            "age": rng.uniform(20.0, 75.0, size=n),
        }
    )
    hba1c = np.clip(
        4.1 + 0.015 * X["fpg"].to_numpy() + 0.015 * X["bmi"].to_numpy() + rng.normal(0, 0.35, n),
        4.2,
        11.0,
    )
    y_cls = np.where(hba1c >= 6.5, 2, np.where(hba1c >= 5.7, 1, 0)).astype(int)
    return X, hba1c, y_cls


def test_no_forbidden_imports_and_torch_v3_syntax() -> None:
    """distributional_v3.py has 0 torch/onnxruntime/cleanlab; torch_v3.py parses cleanly."""
    dist_path = PROJECT_ROOT / "src" / "data_mining" / "distributional_v3.py"
    dist_tree = ast.parse(dist_path.read_text(encoding="utf-8"), filename=str(dist_path))
    forbidden = {"torch", "onnxruntime", "cleanlab"}
    for node in ast.walk(dist_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden

    torch_path = PROJECT_ROOT / "kaggle_kernels" / "common" / "torch_v3.py"
    assert torch_path.is_file()
    torch_tree = ast.parse(torch_path.read_text(encoding="utf-8"), filename=str(torch_path))
    classes = {node.name for node in ast.walk(torch_tree) if isinstance(node, ast.ClassDef)}
    assert {
        "MenonLogitAdjustedCrossEntropyLoss",
        "TabMClassifierV3",
        "StudentTDistributionalHbA1cNet",
    }.issubset(classes)


def test_catboost_rmse_with_uncertainty_live_raw_vs_default_parity(tmp_path: Path) -> None:
    """Verify RawFormulaVal log(sigma) matches default sqrt(variance) and enforces AB-0."""
    X, hba1c, _ = _synthetic_hba1c_data(n=140, seed=11)
    model = CatBoostDistributionalHbA1c(iterations=25, depth=4, random_state=42, log_target=False)
    with pytest.raises(ValueError):
        model.fit(X, hba1c, sample_weight=np.linspace(0.5, 1.5, len(X)))

    model.fit(X, hba1c)
    assert model.model_.get_param("posterior_sampling") is False
    mu_raw, sd_raw = extract_catboost_uncertainty_params(model.model_, X, use_raw_formula=True)
    mu_def, sd_def = extract_catboost_uncertainty_params(model.model_, X, use_raw_formula=False)
    np.testing.assert_allclose(mu_raw, mu_def, rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(sd_raw, sd_def, rtol=1e-3, atol=1e-5)

    probs = model.predict_proba(X)
    assert probs.shape == (len(X), 3)
    assert np.all(np.isfinite(probs) & (probs >= 0.0))
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)

    # Native save/load parity
    save_dir = tmp_path / "cb_dist"
    model.save_native(save_dir)
    loaded = CatBoostDistributionalHbA1c.load_native(save_dir)
    np.testing.assert_allclose(loaded.predict_proba(X), probs, atol=1e-6)

    # Exact LogNormal CDF check
    p_ln = gaussian_or_lognormal_class_probs(
        np.array([np.log(5.65)]), np.array([0.05]), cutpoints=(5.65, 6.45), log_target=True
    )
    assert p_ln[0, 0] == pytest.approx(0.5, abs=1e-6)


def test_13_quantile_tie_safe_inversion_and_tail_extrapolation(tmp_path: Path) -> None:
    """Strictly 13 quantiles; handles all-tied rows, tails, native save/load, and AB-0 guard."""
    assert len(QUANTILE_GRID_13) == 13
    assert 0.97 in QUANTILE_GRID_13
    assert 0.98 in QUANTILE_GRID_13
    assert TAIL_EPS_LINEAR == pytest.approx(0.05)
    assert TAIL_EPS_LOG == pytest.approx(0.008)

    # Synthetic edge matrix: all-tied at 5.7, partial ties, low tail, high tail
    q_edge = np.vstack(
        [
            np.full(13, 5.7),
            np.array([5.0, 5.1, 5.2, 5.3, 5.4, 5.4, 5.4, 5.7, 5.7, 6.0, 6.3, 6.6, 7.0]),
            np.linspace(7.0, 8.2, 13),  # cutpoints strictly below q_0.05 (lower tail!)
            np.linspace(4.0, 5.2, 13),  # cutpoints strictly above q_0.98 (upper tail!)
        ]
    )
    p_lin = invert_13_quantiles_to_cdf(q_edge, cutpoints=(5.65, 6.45), log_target=False)
    assert p_lin.shape == (4, 3)
    assert np.all(np.isfinite(p_lin) & (p_lin >= 0.0))
    np.testing.assert_allclose(p_lin.sum(axis=1), 1.0, atol=1e-6)
    assert p_lin[2, 2] > 0.95  # far above 6.45 -> mostly class 2
    assert p_lin[3, 0] > 0.95  # far below 5.65 -> mostly class 0

    p_log = invert_13_quantiles_to_cdf(np.log(q_edge), cutpoints=(5.65, 6.45), log_target=True)
    assert np.all(np.isfinite(p_log) & (p_log >= 0.0))
    np.testing.assert_allclose(p_log.sum(axis=1), 1.0, atol=1e-6)

    # Fit LGBMQuantile13HbA1c + AB-0 guard + native save/load
    X, hba1c, _ = _synthetic_hba1c_data(n=150, seed=7)
    qm = LGBMQuantile13HbA1c(n_estimators=15, num_leaves=7, random_state=42)
    with pytest.raises(ValueError):
        qm.fit(X, hba1c, sample_weight=np.linspace(0.5, 1.5, len(X)))
    qm.fit(X, hba1c)
    probs = qm.predict_proba(X)
    assert probs.shape == (len(X), 3)
    np.testing.assert_allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    q_dir = tmp_path / "lgbm_q13"
    qm.save_native(q_dir)
    q_loaded = LGBMQuantile13HbA1c.load_native(q_dir)
    np.testing.assert_allclose(q_loaded.predict_proba(X), probs, atol=1e-6)


def test_tail_calibration_audit_metrics() -> None:
    """Tail calibration audit reports >=6.5%, >=7.0%, tail Brier, and upper-knot metrics."""
    X, hba1c, _ = _synthetic_hba1c_data(n=120, seed=19)
    qm = LGBMQuantile13HbA1c(n_estimators=15, num_leaves=7, random_state=42).fit(X, hba1c)
    q_preds = qm.predict_quantiles(X)
    probs = qm.predict_proba(X)
    audit = compute_tail_calibration_audit(hba1c, q_preds, probs)
    for key in (
        "obs_ge_6_5",
        "pred_ge_6_5",
        "obs_ge_7_0",
        "pred_ge_7_0",
        "tail_brier_c2",
        "upper_knot_pinball",
        "upper_knot_coverage",
    ):
        assert key in audit
    assert set(audit["upper_knot_pinball"].keys()) == {"0.95", "0.97", "0.98"}
    assert set(audit["upper_knot_coverage"].keys()) == {"0.95", "0.97", "0.98"}


def test_cumulative_logistic_pav_calibrator_monotonic_and_json_roundtrip() -> None:
    """Enforces 0 <= P(Y<=0) <= P(Y<=1) <= 1, clip [1e-6, 1], and exact JSON roundtrip."""
    rng = np.random.default_rng(5)
    raw = rng.dirichlet([4.0, 2.0, 1.0], size=180)
    y = rng.choice([0, 1, 2], size=180, p=[0.6, 0.25, 0.15])
    cal = CumulativeLogisticPAVCalibrator().fit(raw, y)

    # Deliberately extreme & adversarial inputs
    extreme = np.array(
        [[0.99999, 0.000005, 0.000005], [0.00001, 0.99998, 0.00001], [0.0, 0.0, 1.0]]
    )
    p_cal = cal.transform(extreme)
    assert p_cal.shape == (3, 3)
    assert np.all(np.isfinite(p_cal) & (p_cal >= 1e-6) & (p_cal <= 1.0))
    np.testing.assert_allclose(p_cal.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(p_cal[:, 0] <= p_cal[:, 0] + p_cal[:, 1] + 1e-12)

    restored = CumulativeLogisticPAVCalibrator.from_dict(cal.to_dict())
    np.testing.assert_allclose(restored.transform(raw), cal.transform(raw), atol=1e-12)


def test_cutpoint_continuity_selector_and_s2_simplex_triage() -> None:
    """Cutpoint selector picks lower LogLoss/Brier; S2 enforces >=75% coverage and full metrics."""
    y = np.array([0] * 60 + [1] * 25 + [2] * 15)
    p_good = np.zeros((100, 3))
    p_good[y == 0] = [0.8, 0.15, 0.05]
    p_good[y == 1] = [0.2, 0.65, 0.15]
    p_good[y == 2] = [0.05, 0.2, 0.75]
    p_bad = np.full((100, 3), 1.0 / 3.0)
    choice = select_cutpoints_on_inner_oof(y, p_good, p_bad)
    assert choice["selected_name"] == "midpoint_5.65_6.45"
    assert choice["selected_cutpoints"] == [5.65, 6.45]

    groups = pd.Series(["G0"] * 50 + ["G1"] * 50)
    triage = SimplexNormalizedMarginTriage(min_coverage=0.75).fit(
        y, p_good, multipliers=np.array([1.0, 1.0, 1.0])
    )
    res = triage.evaluate(y, p_good, multipliers=np.array([1.0, 1.0, 1.0]), subgroup_series=groups)
    assert res["coverage"] >= 0.75
    assert res["refer_rate"] <= 0.25
    for k in (
        "full_cohort_macro_f1",
        "auto_only_macro_f1",
        "coverage",
        "refer_rate",
        "retention_per_class",
        "recall_1_auto",
        "fnr_1_auto",
        "recall_2_auto",
        "fnr_2_auto",
        "subgroup_refer_rate_gap",
    ):
        assert k in res


def test_5fold_committee_aggregation_exact_math() -> None:
    """Verify exact 5-fold mean calibrated probs, geometric-mean lambda, and median tau."""
    folds = [
        np.array([[0.8, 0.1, 0.1], [0.2, 0.3, 0.5]]),
        np.array([[0.6, 0.2, 0.2], [0.1, 0.4, 0.5]]),
        np.array([[0.7, 0.2, 0.1], [0.3, 0.3, 0.4]]),
        np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6]]),
        np.array([[0.9, 0.05, 0.05], [0.2, 0.3, 0.5]]),
    ]
    avg = aggregate_5fold_committee_probs(folds)
    np.testing.assert_allclose(avg, np.mean(np.stack(folds, axis=0), axis=0), atol=1e-12)
    np.testing.assert_allclose(avg.sum(axis=1), 1.0, atol=1e-12)

    lams = [[1.0, 1.0, 4.0], [1.0, 4.0, 4.0], [1.0, 2.0, 2.0], [1.0, 2.0, 2.0], [1.0, 2.0, 8.0]]
    agg_l, agg_t = aggregate_2dof_multipliers(lams, fold_tau_refs=[0.2, 0.5, 0.3, 0.4, 0.9])
    assert agg_l[0] == pytest.approx(1.0, abs=1e-12)
    assert agg_l[1] == pytest.approx(np.exp(np.mean(np.log([1.0, 4.0, 2.0, 2.0, 2.0]))), abs=1e-9)
    assert agg_l[2] == pytest.approx(np.exp(np.mean(np.log([4.0, 4.0, 2.0, 2.0, 8.0]))), abs=1e-9)
    assert agg_t == pytest.approx(0.4, abs=1e-12)


def test_student_t_cdf_calibration_metrics_and_q13_early_stopping() -> None:
    """Verify student_t_class_probs, adaptive ECE/slope/intercept & LGBM-Q13 early stopping."""
    p_st = student_t_class_probs(
        np.array([5.65]), np.array([0.4]), np.array([5.0]), cutpoints=(5.65, 6.45), log_target=False
    )
    assert p_st[0, 0] == pytest.approx(0.5, abs=1e-6)
    np.testing.assert_allclose(p_st.sum(axis=1), 1.0, atol=1e-6)

    X, hba1c, y_cls = _synthetic_hba1c_data(n=180, seed=29)
    qm = LGBMQuantile13HbA1c(n_estimators=120, num_leaves=7, learning_rate=0.1, random_state=42)
    qm.fit(X.iloc[:140], hba1c[:140], eval_set=(X.iloc[140:], hba1c[140:]), early_stopping_rounds=8)
    assert len(qm.best_iterations_) == 13
    assert all(1 <= b <= 120 for b in qm.best_iterations_)

    cal = compute_calibration_metrics(y_cls[140:], qm.predict_proba(X.iloc[140:]))
    for k in ("logloss", "multiclass_brier", "adaptive_ece_10", "slope_c0", "intercept_c0"):
        assert k in cal
    assert cal["logloss"] > 0.0
    assert 0.0 <= cal["adaptive_ece_10"] <= 1.0
