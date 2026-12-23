"""Verification tests for V2 honest tiered SHAP invariants (all 3 classes) and serving pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from catboost import CatBoostClassifier

from data_mining.bundle_v2 import V2BaseMember, V2ServingPipeline
from data_mining.config import CLASS_IDS, RAW_FEATURE_COLS
from data_mining.decision_v2 import ProbabilityCalibrator, apply_decision_rule, sanitize_proba
from data_mining.explain import explain_single_row, warm_shap_explainer
from data_mining.features_v2 import PreprocessorV2


def _make_v2_catboost_bundle(seed: int = 42) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    n = 450
    df = pd.DataFrame(
        {
            "HighBP": rng.integers(0, 2, n),
            "HighChol": rng.integers(0, 2, n),
            "CholCheck": rng.choice([0, 1], size=n, p=[0.05, 0.95]),
            "BMI": rng.uniform(18.0, 48.0, n).round(0),
            "Smoker": rng.integers(0, 2, n),
            "Stroke": rng.choice([0, 1], size=n, p=[0.95, 0.05]),
            "HeartDiseaseorAttack": rng.choice([0, 1], size=n, p=[0.90, 0.10]),
            "PhysActivity": rng.integers(0, 2, n),
            "Fruits": rng.integers(0, 2, n),
            "Veggies": rng.integers(0, 2, n),
            "HvyAlcoholConsump": rng.choice([0, 1], size=n, p=[0.95, 0.05]),
            "AnyHealthcare": rng.choice([0, 1], size=n, p=[0.05, 0.95]),
            "NoDocbcCost": rng.choice([0, 1], size=n, p=[0.90, 0.10]),
            "GenHlth": rng.integers(1, 6, n),
            "MentHlth": rng.integers(0, 31, n),
            "PhysHlth": rng.integers(0, 31, n),
            "DiffWalk": rng.integers(0, 2, n),
            "Sex": rng.integers(0, 2, n),
            "Age": rng.integers(1, 14, n),
            "Education": rng.integers(1, 7, n),
            "Income": rng.integers(1, 9, n),
        }
    )
    # Create clear monotonic clinical signal so Class 2 rises with HighBP, BMI, GenHlth
    score = (
        0.08 * (df["BMI"] - 25.0)
        + 0.9 * df["HighBP"]
        + 0.6 * (df["GenHlth"] - 2.5)
        + 0.15 * (df["Age"] - 6.0)
    )
    y = np.zeros(n, dtype=int)
    y[(score > 0.6) & (score <= 1.3)] = 1
    y[score > 1.3] = 2

    prep = PreprocessorV2(schema="tree_numeric", groups=("G0", "G1", "G2", "G3"))
    X_tr = prep.fit_transform_oof(df, y, n_splits=4)
    cb = CatBoostClassifier(
        iterations=40,
        depth=4,
        learning_rate=0.1,
        loss_function="MultiClass",
        random_seed=seed,
        verbose=0,
    )
    cb.fit(X_tr, y)

    member = V2BaseMember(name="cb_test", strategy="flat", preprocessor=prep, estimators=[cb])
    cal = ProbabilityCalibrator("temperature", {"temperature": 1.15})
    rule = {
        "type": "affine",
        "class_order": [0, 1, 2],
        "alpha": [1.0, 5.0, 1.8],
        "beta": [0.0, 0.02, 0.0],
    }
    pipe = V2ServingPipeline(members=[member], weights=[1.0], calibrator=cal, decision_rule=rule)

    bundle = {
        "model_version": "v2",
        "pipeline": pipe,
        "preprocessor": prep,
        "feature_names": list(RAW_FEATURE_COLS),
        "raw_feature_cols": list(RAW_FEATURE_COLS),
        "decision_rule": rule,
        "shap_space": "probability",
        "shap_background_raw": df.iloc[:30].copy(),
        "shap_kernel_nsamples": 180,
    }
    return bundle, df


def test_v2_probability_space_shap_satisfies_all_six_invariants() -> None:
    bundle, df = _make_v2_catboost_bundle()
    warm_shap_explainer(bundle)

    # Test row with float BMI (edge case)
    test_row = df.iloc[[35]].copy()
    test_row["BMI"] = 33.7

    res = explain_single_row(bundle, test_row)
    probs = np.asarray(res["probabilities"], dtype=np.float64)
    ev = np.asarray(res["expected_values"], dtype=np.float64)
    sv = np.asarray(res["shap_values"], dtype=np.float64)  # (21, 3)

    # Invariant 1: Exact additivity < 1e-4 across ALL 3 classes vs actual predict_proba()
    direct_p = sanitize_proba(bundle["pipeline"].predict_proba(test_row))[0]
    assert np.allclose(probs, direct_p, atol=1e-12)
    for c in CLASS_IDS:
        reconstructed = ev[c] + float(sv[:, c].sum())
        assert abs(direct_p[c] - reconstructed) < 1e-4, (
            f"Class {c} additivity error: {abs(direct_p[c] - reconstructed)}"
        )

    # Invariant 2: Baseline matches E[f(X_bg)] within 1e-3
    bg_mean = sanitize_proba(bundle["pipeline"].predict_proba(bundle["shap_background_raw"])).mean(
        axis=0
    )
    assert np.allclose(ev, bg_mean, atol=1e-3)

    # Invariant 3: Probabilities sum to 1 and probability-space SHAP sums to 0 across classes per feature
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)
    assert np.allclose(sv.sum(axis=1), 0.0, atol=1e-4)

    # Invariant 4: Polymorphic affine decision rule matches apply_decision_rule
    expected_pred = int(apply_decision_rule(direct_p.reshape(1, 3), bundle["decision_rule"])[0])
    assert res["predicted_class"] == expected_pred
    assert res["shap_space"] == "probability"

    # Invariant 5: Independent high-sample reference agreement (Pearson r > 0.95)
    bg_arr = bundle["shap_background_raw"][RAW_FEATURE_COLS].to_numpy(dtype=np.float64)
    ref_ke = shap.KernelExplainer(
        lambda a: sanitize_proba(
            bundle["pipeline"].predict_proba(pd.DataFrame(a, columns=RAW_FEATURE_COLS))
        ),
        bg_arr,
        link="identity",
    )
    ref_sv = np.asarray(
        ref_ke.shap_values(
            test_row[RAW_FEATURE_COLS].to_numpy(dtype=np.float64),
            nsamples=1200,
            l1_reg=False,
            silent=True,
        )
    )
    if ref_sv.ndim == 3 and ref_sv.shape[2] == 3:
        ref_row = ref_sv[0]
    else:
        ref_row = np.stack([a[0] for a in ref_sv], axis=-1)
    corr_c2 = float(np.corrcoef(sv[:, 2], ref_row[:, 2])[0, 1])
    assert corr_c2 > 0.95, f"Low correlation vs independent KernelSHAP reference: {corr_c2:.4f}"

    # Invariant 6: Monotonic directional sanity check (BMI 20 vs 45 increases Class 2 prob)
    low_bmi = test_row.copy()
    high_bmi = test_row.copy()
    low_bmi["BMI"] = 20.0
    high_bmi["BMI"] = 45.0
    p_low = explain_single_row(bundle, low_bmi)["probabilities"][2]
    p_high = explain_single_row(bundle, high_bmi)["probabilities"][2]
    assert p_high > p_low


def test_v2_log_odds_fallback_labels_space_honestly() -> None:
    bundle, df = _make_v2_catboost_bundle()
    bundle["shap_space"] = "log_odds"
    res = explain_single_row(bundle, df.iloc[[40]])
    assert res["shap_space"] == "log_odds"
    assert res["shap_values"].shape[1] == 3
    assert np.all(np.isfinite(res["shap_values"]))
