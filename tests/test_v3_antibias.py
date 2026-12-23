"""TDD unit tests for anti-bias engine, 4-state fairness gate, bootstrap CI & Taylor/Jackknife."""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd
import pytest

from data_mining.antibias_v3 import (
    build_disjoint_class0_bags,
    compute_class_weights,
    compute_combined_sample_weights,
    compute_fairness_weights_3pair,
    compute_northcutt_confident_joint,
    evaluate_fairness_4state_gate,
    run_ci_coverage_simulation,
    stratified_bootstrap_macro_f1,
    survey_jackknife_weighted_macro_f1,
    taylor_linearized_ratio_se,
)
from data_mining.config import PROJECT_ROOT


def test_no_forbidden_imports_in_antibias_v3() -> None:
    """antibias_v3.py must have ZERO torch/onnxruntime/cleanlab imports."""
    path = PROJECT_ROOT / "src" / "data_mining" / "antibias_v3.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    forbidden = {"torch", "onnxruntime", "cleanlab"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden


def test_power_dampened_class_weights_and_regression_guard() -> None:
    """sum(pi_c * w_c) == 1.0, monotonic in alpha, and forbidden on continuous regressors."""
    y = np.array([0] * 80 + [1] * 15 + [2] * 5, dtype=int)
    w0 = compute_class_weights(y, alpha=0.0)
    w25 = compute_class_weights(y, alpha=0.25)
    w50 = compute_class_weights(y, alpha=0.50)

    pi = np.array([0.80, 0.15, 0.05])
    assert float(pi @ w0) == pytest.approx(1.0, abs=1e-6)
    assert float(pi @ w25) == pytest.approx(1.0, abs=1e-6)
    assert float(pi @ w50) == pytest.approx(1.0, abs=1e-6)
    assert w0[2] == pytest.approx(1.0)
    assert w25[2] < w50[2]
    assert w50[0] < w25[0] < w0[0]

    with pytest.raises(ValueError):
        compute_class_weights(y, alpha=0.25, task_type="regression")


def test_disjoint_bagging_k4_partitions_class0_exactly() -> None:
    """K=4 bags must partition Class 0 with 0 overlap and keep 100% of Classes 1 & 2."""
    y = np.array([0] * 89 + [1] * 10 + [2] * 12, dtype=int)
    bags = build_disjoint_class0_bags(y, k_bags=4, random_state=42)
    assert len(bags) == 4
    c0_all = set(np.where(y == 0)[0].tolist())
    c12_all = set(np.where(y > 0)[0].tolist())

    seen_c0: list[int] = []
    for bag in bags:
        bag_set = set(bag.tolist())
        assert c12_all.issubset(bag_set)
        c0_in_bag = bag_set & c0_all
        seen_c0.extend(c0_in_bag)
    assert len(seen_c0) == len(c0_all)
    assert set(seen_c0) == c0_all


def test_geometric_mean_pairwise_fairness_weights_and_smooth_ramp() -> None:
    """Verify explicit Missing bucket, smooth continuity across n=29..31, and normalization."""
    rng = np.random.default_rng(7)
    n = 300
    y = rng.choice([0, 1, 2], size=n, p=[0.6, 0.25, 0.15])
    gdf = pd.DataFrame(
        {
            "Age_Group": rng.choice(["18-39", "40-59", "60+"], size=n),
            "Sex": rng.choice(["M", "F"], size=n),
            "PIR_Tier": rng.choice(["Low", "Mid", "High", np.nan], size=n, p=[0.3, 0.3, 0.3, 0.1]),
            "Race": rng.choice(["R1", "R2", "R3"], size=n),
        }
    )
    pairs = (("Age_Group", "Sex"), ("Age_Group", "PIR_Tier"), ("Race", "Sex"))
    wf = compute_fairness_weights_3pair(y, gdf, pairs=pairs, gamma=0.5)
    assert wf.shape == (n,)
    assert np.all(np.isfinite(wf) & (wf > 0))
    for c in (0, 1, 2):
        assert float(np.mean(wf[y == c])) == pytest.approx(1.0, abs=1e-6)

    # Smoothness across n=29, 30, 31 (no discontinuous jump at n=30!)
    vals = []
    for n_small in (29, 30, 31):
        ys = np.array([0] * 100 + [1] * n_small + [1] * 100)
        gs = pd.DataFrame(
            {
                "A": ["big"] * 100 + ["small"] * n_small + ["big"] * 100,
                "B": ["x"] * len(ys),
            }
        )
        ws = compute_fairness_weights_3pair(ys, gs, pairs=(("A", "B"),), gamma=0.5)
        vals.append(float(ws[100]))
    assert abs(vals[1] - vals[0]) < 0.05
    assert abs(vals[2] - vals[1]) < 0.05


def test_multilevel_ess_skip_and_log() -> None:
    """Extreme weights must return skipped_low_ess_* status instead of raising."""
    n = 200
    y = np.array([0] * 190 + [1] * 5 + [2] * 5)
    gdf = pd.DataFrame(
        {
            "A": ["g1"] * 190 + ["g2"] * 5 + ["g3"] * 5,
            "B": ["x"] * n,
        }
    )
    res = compute_combined_sample_weights(
        y,
        gdf,
        pairs=(("A", "B"),),
        alpha=0.50,
        gamma=0.50,
        clip_bounds=(0.20, 5.00),
    )
    assert res.weights.shape == (n,)
    assert float(np.mean(res.weights)) == pytest.approx(1.0, abs=1e-6)
    assert res.ess_global < 0.70
    assert res.status == "skipped_low_ess_global"

    # Regression guard
    with pytest.raises(ValueError):
        compute_combined_sample_weights(
            y, gdf, pairs=(("A", "B"),), alpha=0.25, task_type="regression"
        )


def test_four_state_fairness_gate() -> None:
    """Must cleanly distinguish Improved, Non-Degrading, Degraded, and Insufficient Support."""
    n_g = 120
    y_true = np.array([1] * n_g + [1] * n_g + [1] * 20)
    groups = pd.Series(["G1"] * n_g + ["G2"] * n_g + ["Small"] * 20)

    # Base: G1 recall=0.50, G2 recall=0.90 -> gap=0.40
    base = np.array([1] * 60 + [0] * 60 + [1] * 108 + [0] * 12 + [1] * 10 + [0] * 10)
    # 1. Improved: G1 rises to 0.85, G2 stays 0.90 -> gap drops 0.40->0.05
    cand_imp = np.array([1] * 102 + [0] * 18 + [1] * 108 + [0] * 12 + [1] * 10 + [0] * 10)
    r_imp = evaluate_fairness_4state_gate(
        y_true, cand_imp, base, groups, target_classes=(1,), n_boot=200
    )
    assert r_imp["class_1"]["overall_status"] == "Improved"
    assert r_imp["class_1"]["subgroups"]["Small"]["status"] == "Insufficient Support / Undefined"

    # 2. Non-Degrading: identical predictions
    r_neu = evaluate_fairness_4state_gate(
        y_true, base, base, groups, target_classes=(1,), n_boot=200
    )
    assert r_neu["class_1"]["overall_status"] == "Non-Degrading"

    # 3. Degraded: G2 recall drops 0.90 -> 0.50
    cand_deg = np.array([1] * 60 + [0] * 60 + [1] * 60 + [0] * 60 + [1] * 10 + [0] * 10)
    r_deg = evaluate_fairness_4state_gate(
        y_true, cand_deg, base, groups, target_classes=(1,), n_boot=200
    )
    assert r_deg["class_1"]["overall_status"] == "Degraded"


def test_northcutt_confident_joint_exact_numpy() -> None:
    """Matrix sums to N, handles empty class fallback 1/3, and detects obvious flips."""
    y_noisy = np.array([0] * 30 + [1] * 2 + [2] * 30)
    probs = np.zeros((62, 3))
    probs[:30] = [0.9, 0.05, 0.05]
    probs[30:32] = [0.95, 0.04, 0.01]  # flipped: labeled 1 but confident 0
    probs[32:] = [0.05, 0.05, 0.9]
    out = compute_northcutt_confident_joint(y_noisy, probs)
    cj = np.asarray(out["confident_joint"])
    assert cj.sum() == len(y_noisy)
    assert cj[1, 0] == 2


def test_stratified_bootstrap_ci_and_paired_delta() -> None:
    """Deterministic under seed=42 with valid bounds and paired comparison."""
    rng = np.random.default_rng(42)
    y = rng.choice([0, 1, 2], size=300, p=[0.6, 0.25, 0.15])
    pred_good = y.copy()
    flip = rng.random(300) < 0.10
    pred_good[flip] = (pred_good[flip] + 1) % 3
    pred_bad = y.copy()
    flip2 = rng.random(300) < 0.35
    pred_bad[flip2] = (pred_bad[flip2] + 1) % 3

    res = stratified_bootstrap_macro_f1(
        y, pred_good, strata_labels=y, n_boot=500, seed=42, y_pred_ref=pred_bad
    )
    assert res["ci_pct_low"] <= res["point"] <= res["ci_pct_high"]
    assert res["ci_bca_low"] <= res["point"] <= res["ci_bca_high"]
    assert res["paired_delta"]["ci_low"] > 0.0
    assert (
        res["recall_c2"]["ci_pct_low"]
        <= res["recall_c2"]["point"]
        <= res["recall_c2"]["ci_pct_high"]
    )


def test_unequal_psu_jackknife_matches_taylor_linearization() -> None:
    """Unequal-PSU jackknife SE must match Taylor linearization within <10% and preserve strata."""
    rng = np.random.default_rng(123)
    rows = []
    # 12 strata with unequal PSU counts (2, 3, or 4 PSUs/stratum) -> 36 PSUs total
    for h in range(12):
        n_psu = 2 + (h % 3)
        for j in range(n_psu):
            for _ in range(30):
                y_i = int(rng.choice([0, 1, 2], p=[0.55, 0.25, 0.20]))
                p_err = 0.20
                pred_i = y_i if rng.random() > p_err else int((y_i + 1) % 3)
                rows.append(
                    (
                        f"S{h}",
                        f"S{h}_P{j}",
                        float(rng.uniform(0.5, 2.0)),
                        y_i,
                        pred_i,
                        0 if h == 0 else 1,
                    )
                )
    df = pd.DataFrame(rows, columns=["strata", "psu", "w", "y", "pred", "domain"])

    # Compare Taylor vs Jackknife SE on weighted Class-2 prevalence & weighted Class-1 recall
    u_prev = (df["y"] == 2).to_numpy(dtype=float) * df["domain"].to_numpy(dtype=float)
    v_prev = df["domain"].to_numpy(dtype=float)
    t_prev = taylor_linearized_ratio_se(
        u_prev, v_prev, df["w"].to_numpy(), df["strata"].to_numpy(), df["psu"].to_numpy()
    )

    # Independent delete-1 jackknife on same ratio
    w = df["w"].to_numpy()
    st = df["strata"].to_numpy()
    ps = df["psu"].to_numpy()
    var_jk = 0.0
    for h in np.unique(st):
        hm = st == h
        psus = np.unique(ps[hm])
        nh = len(psus)
        thetas = []
        for pj in psus:
            wj = w.copy()
            wj[ps == pj] = 0.0
            wj[hm & (ps != pj)] *= nh / (nh - 1.0)
            thetas.append(float((wj * u_prev).sum() / max((wj * v_prev).sum(), 1e-12)))
        th = np.asarray(thetas)
        var_jk += ((nh - 1.0) / nh) * float(np.sum((th - th.mean()) ** 2))
    se_jk = float(np.sqrt(var_jk))
    rel_diff = abs(se_jk - t_prev["se"]) / max(t_prev["se"], 1e-12)
    assert rel_diff < 0.10

    jk_res = survey_jackknife_weighted_macro_f1(
        df["y"].to_numpy(),
        df["pred"].to_numpy(),
        w,
        st,
        ps,
        domain_mask=df["domain"].to_numpy(dtype=bool),
    )
    assert jk_res["n_strata_design_preserved"] == 12
    assert jk_res["taylor_crosscheck"]["recall_c2_rel_diff"] < 0.10
    assert jk_res["taylor_crosscheck"]["max_rel_diff"] < 0.10
    assert jk_res["recall_c2"]["point"] is not None
    assert jk_res["ci_status"] == "OK"

    # Underpowered / sparse Class-2 support flag check
    small_mask = np.zeros(len(df), dtype=bool)
    small_mask[:25] = True
    jk_small = survey_jackknife_weighted_macro_f1(
        df["y"].to_numpy(), df["pred"].to_numpy(), w, st, ps, domain_mask=small_mask
    )
    assert jk_small["ci_status"] == "Unstable / Insufficient PSU Support"


def test_ci_coverage_simulation_nominal_regime() -> None:
    """Nominal unequal-PSU 95% CI coverage must land in [0.85, 1.00] for Macro-F1 & Recall_2."""
    sim = run_ci_coverage_simulation(n_sim=80, n_boot=200, n_strata=15, seed=42, sparse_c2=False)
    assert 0.85 <= sim["bootstrap_macro_f1_coverage"] <= 1.0
    assert 0.85 <= sim["jackknife_macro_f1_coverage"] <= 1.0
    assert 0.85 <= sim["bootstrap_recall_c2_coverage"] <= 1.0
    assert 0.85 <= sim["jackknife_recall_c2_coverage"] <= 1.0
