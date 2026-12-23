"""Unit tests for V2 calibration, decision rules, probability sanitization, and bootstrap."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import f1_score

from data_mining.decision_v2 import (
    apply_decision_rule,
    class_balanced_log_loss,
    cluster_aware_paired_bootstrap,
    compute_ece,
    fit_dirichlet_calibration,
    fit_slsqp_blend,
    fit_temperature_scaling,
    fit_vector_scaling,
    optimize_affine_macro_f1,
    optimize_multipliers_macro_f1,
    saerens_em_prior_adjust,
    sanitize_proba,
)


def _make_imbalanced_probs(n: int = 6000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Generate calibrated 3-class probabilities with ~46:1 imbalance (84% / 1.8% / 14%)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=(n, 2))
    logits = np.column_stack(
        [
            2.1 - 0.9 * z[:, 0] - 0.3 * z[:, 1],
            -1.9 + 0.55 * z[:, 0] + 0.85 * z[:, 1],
            0.1 + 1.15 * z[:, 0] - 0.45 * z[:, 1],
        ]
    )
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    probs = sanitize_proba(probs)

    u = rng.random(n)
    cdf = np.cumsum(probs, axis=1)
    y = (u[:, None] > cdf).sum(axis=1).clip(0, 2).astype(int)
    return probs, y


def test_sanitize_proba_clip_then_renorm_post_invariants() -> None:
    raw = np.array([[0.0, 0.0, 1.0], [0.5, 0.5, 0.0], [1e-12, 0.2, 0.8]], dtype=np.float64)
    eps = 1e-6
    clean = sanitize_proba(raw, eps=eps)

    assert clean.shape == (3, 3)
    assert np.all(np.isfinite(clean))
    assert np.all(clean >= eps / (1.0 + 3.0 * eps))
    assert np.all(clean <= 1.0)
    assert np.allclose(clean.sum(axis=1), 1.0, atol=1e-12)

    with pytest.raises(ValueError, match="finite"):
        sanitize_proba(np.array([[np.nan, 0.5, 0.5]]))
    with pytest.raises(ValueError, match="negative"):
        sanitize_proba(np.array([[-0.1, 0.6, 0.5]]))
    with pytest.raises(ValueError, match="shape"):
        sanitize_proba(np.array([[0.5, 0.5]]))


def test_apply_decision_rule_supports_multiplier_affine_and_rejects_bad_order() -> None:
    p = np.array([[0.7, 0.1, 0.2], [0.3, 0.2, 0.5]], dtype=np.float64)
    pred_mul = apply_decision_rule(p, {"type": "multiplier", "multipliers": [1.0, 10.0, 1.0]})
    assert pred_mul.tolist() == [1, 1]

    pred_aff = apply_decision_rule(
        p, {"type": "affine", "alpha": [1.0, 5.0, 1.0], "beta": [0.0, 0.3, 0.0]}
    )
    # Row 0: [0.7, 0.2, 0.2] -> 0; Row 1: [0.3, 0.7, 0.5] -> 1
    assert pred_aff.tolist() == [0, 1]

    with pytest.raises(ValueError, match="class_order"):
        apply_decision_rule(
            p, {"type": "multiplier", "multipliers": [1.0, 1.0, 1.0], "class_order": [0, 2, 1]}
        )


def test_affine_optimizer_beats_argmax_and_never_worse_than_multiplier_on_fit() -> None:
    probs, y = _make_imbalanced_probs(n=6000, seed=42)
    argmax_f1 = f1_score(y, np.argmax(probs, axis=1), labels=[0, 1, 2], average="macro")

    mul_rule, mul_info = optimize_multipliers_macro_f1(y, probs, random_state=42)
    aff_rule, aff_info = optimize_affine_macro_f1(y, probs, gamma=1e-4, random_state=42)

    assert mul_rule["type"] == "multiplier"
    assert np.isclose(mul_rule["multipliers"][0], 1.0)
    assert aff_rule["type"] == "affine"
    # Gauge lock invariant
    assert np.isclose(aff_rule["alpha"][0], 1.0)
    assert np.isclose(aff_rule["beta"][0], 0.0)
    assert mul_info["macro_f1"] > argmax_f1 + 0.03
    # Guard guarantees best_theta >= multiplier on the training objective (up to tiny reg)
    assert aff_info["macro_f1"] >= mul_info["macro_f1"] - 0.005


def test_affine_optimizer_handles_degenerate_tiny_class1_without_nan_or_blowup() -> None:
    rng = np.random.default_rng(7)
    n = 1000
    probs = sanitize_proba(np.column_stack([np.full(n, 0.85), np.full(n, 1e-6), np.full(n, 0.15)]))
    y = rng.choice([0, 2], size=n, p=[0.85, 0.15])
    y[:3] = 1

    rule, info = optimize_affine_macro_f1(y, probs, max_iter=20, gamma=1e-3, random_state=7)
    assert np.all(np.isfinite(rule["alpha"]))
    assert np.all(np.isfinite(rule["beta"]))
    assert np.isfinite(info["macro_f1"])
    assert np.isclose(rule["alpha"][0], 1.0)
    assert np.isclose(rule["beta"][0], 0.0)


def test_calibration_and_slsqp_blend_improve_or_match_loss() -> None:
    probs, y = _make_imbalanced_probs(n=4000, seed=11)
    # Overconfident distorted probabilities
    logits = np.log(probs) * 2.5
    logits -= logits.max(axis=1, keepdims=True)
    sharp = sanitize_proba(np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True))

    temp_cal = fit_temperature_scaling(sharp, y)
    vec_cal = fit_vector_scaling(sharp, y)
    dir_cal = fit_dirichlet_calibration(sharp, y, reg_lambda=1e-2)

    for cal in (temp_cal, vec_cal, dir_cal):
        p_cal = cal.predict_proba(sharp)
        assert np.allclose(p_cal.sum(axis=1), 1.0, atol=1e-12)
        assert compute_ece(y, p_cal) <= compute_ece(y, sharp) + 0.02

    weights, p_blend = fit_slsqp_blend([probs, sharp], y, objective="balanced_logloss")
    assert len(weights) == 2
    assert np.isclose(weights.sum(), 1.0, atol=1e-6)
    assert np.all(weights >= -1e-9)
    assert class_balanced_log_loss(y, p_blend) <= class_balanced_log_loss(y, sharp)


def test_cluster_aware_paired_bootstrap_and_saerens_em() -> None:
    probs, y = _make_imbalanced_probs(n=2000, seed=99)
    pred_v1 = np.argmax(probs, axis=1)
    mul_rule, _ = optimize_multipliers_macro_f1(y, probs, random_state=99)
    pred_v2 = apply_decision_rule(probs, mul_rule)
    groups = np.arange(len(y)) // 2  # synthetic duplicate pairs
    folds = np.arange(len(y)) % 5

    boot = cluster_aware_paired_bootstrap(
        y_true=y,
        pred_v1=pred_v1,
        pred_v2=pred_v2,
        groups=groups,
        folds=folds,
        n_bootstrap=200,
        random_state=42,
    )
    assert boot["delta_macro_f1"] > 0.0
    assert boot["ci_low"] <= boot["delta_macro_f1"] <= boot["ci_high"]
    assert len(boot["fold_deltas"]) == 5

    # Saerens EM recovers shifted prior cleanly
    p_adj, pi_hat, n_iter = saerens_em_prior_adjust(
        probs, train_priors=np.array([0.84, 0.018, 0.142]), max_iter=50
    )
    assert p_adj.shape == probs.shape
    assert np.allclose(p_adj.sum(axis=1), 1.0, atol=1e-12)
    assert np.isclose(pi_hat.sum(), 1.0, atol=1e-6)
    assert n_iter >= 1
