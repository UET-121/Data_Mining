"""Unit tests for scripts/analyze_data_structure_and_models.py and its generated V2 artifacts."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "analyze_data_structure_and_models.py"
EDA_DIR = REPO_ROOT / "reports" / "v2" / "eda"
V2_FIGURES_DIR = REPO_ROOT / "reports" / "v2" / "figures"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("analyze_data_structure_and_models", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_entropy_ece_and_bayes_ceiling_helpers() -> None:
    mod = _load_script_module()

    # Uniform binary entropy == 1.0 bit; constant == 0.0 bits
    assert np.isclose(mod.shannon_entropy_bits(np.array([0, 0, 1, 1])), 1.0, atol=1e-6)
    assert np.isclose(mod.shannon_entropy_bits(np.array([2, 2, 2])), 0.0, atol=1e-6)

    # Perfect calibration => ECE == 0.0; bounded in [0, 1]
    assert np.isclose(
        mod.expected_calibration_error(np.array([0, 0, 1, 1]), np.array([0.0, 0.0, 1.0, 1.0])),
        0.0,
        atol=1e-6,
    )
    ece_bad = mod.expected_calibration_error(np.array([0, 0, 1, 1]), np.array([0.9, 0.9, 0.1, 0.1]))
    assert 0.7 <= ece_bad <= 1.0

    # Gaussian Bayes ceiling monotonic with D_M and valid bounds
    c0 = mod.gaussian_bayes_ceiling(0.0, pi_pos=0.1576)
    c1 = mod.gaussian_bayes_ceiling(1.25, pi_pos=0.1576)
    c2 = mod.gaussian_bayes_ceiling(2.50, pi_pos=0.1576)
    assert np.isclose(c0["bayes_auc"], 0.5, atol=1e-6)
    assert c0["bayes_auc"] < c1["bayes_auc"] < c2["bayes_auc"] <= 1.0
    assert 0.0 < c1["bayes_max_pos_f1"] < c1["bayes_max_binary_macro_f1"] < 1.0


def test_exact_conflict_mahalanobis_and_prop_odds_on_synthetic() -> None:
    mod = _load_script_module()

    df = pd.DataFrame(
        {
            "f1": [1.0, 1.0, 1.0, 2.0, 2.0, 3.0],
            "f2": [0.0, 0.0, 0.0, 1.0, 1.0, 2.0],
            "Diabetes_012": [0, 0, 2, 1, 1, 2],
        }
    )
    res = mod.compute_exact_conflict_stats(df, ["f1", "f2"], "Diabetes_012")
    assert res["n_rows"] == 6
    assert res["n_unique_profiles"] == 3
    assert res["n_conflict_profiles"] == 1
    assert res["rows_in_conflict_profiles"] == 3
    assert res["breakdown"]["0_vs_2_only"]["profiles"] == 1
    assert np.isclose(res["bayes_error_pct_in_conflict"], 100.0 / 3.0, atol=0.01)

    # Synthetic separable 3-class data for Mahalanobis & proportional odds
    rng = np.random.RandomState(0)
    n = 150
    X0 = rng.normal(loc=[-2.0, -1.0], scale=0.8, size=(n, 2))
    X1 = rng.normal(loc=[0.0, 0.0], scale=0.8, size=(n, 2))
    X2 = rng.normal(loc=[2.0, 1.0], scale=0.8, size=(n, 2))
    X = pd.DataFrame(np.vstack([X0, X1, X2]), columns=["x1", "x2"])
    y = np.array([0] * n + [1] * n + [2] * n)

    dm = mod.compute_mahalanobis_matrix(X, y)
    assert dm["dm_0_2"] > dm["dm_0_1"] > 0.0
    assert dm["dm_0_2"] > dm["dm_1_2"] > 0.0

    po_df, po_sum = mod.compute_proportional_odds_stats(X, y)
    assert list(po_df.columns) == ["feature", "beta_ge1", "beta_ge2", "beta_diff", "abs_diff"]
    assert 0.90 <= po_sum["cosine_similarity"] <= 1.0

    # Prob evaluation schema check
    probs = np.tile([0.7, 0.1, 0.2], (len(y), 1))
    ev = mod.evaluate_prob_predictions("dummy", y, probs, 0.01)
    assert {"model", "roc_auc_ovr", "pr_auc_class1", "log_loss", "bin_roc_auc", "ece_bin"}.issubset(
        ev.keys()
    )


def test_clean_brfss_extended_features_excludes_metadata() -> None:
    mod = _load_script_module()
    df_fake = pd.DataFrame(
        {
            "raw_row_id": [1, 2],
            "survey_weight": [1.0, 1.0],
            "Income_raw": [5.0, 6.0],
            "is_label_conflict": [0, 0],
            "GenHlth": [2.0, 3.0],
            "KidneyDisease": [0.0, 1.0],
            "SleepHours": [np.nan, np.nan],
        }
    )
    cols_all = mod.clean_brfss_extended_features(df_fake, exclude_tier2b=False)
    cols_no2b = mod.clean_brfss_extended_features(df_fake, exclude_tier2b=True)
    assert cols_all == ["GenHlth", "KidneyDisease"]
    assert cols_no2b == ["GenHlth"]


def test_generated_v2_analysis_artifacts_exist_and_valid() -> None:
    summary_path = EDA_DIR / "label_distance_corr_summary.json"
    assert summary_path.exists(), "Run scripts/analyze_data_structure_and_models.py first"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for key in (
        "label_audit",
        "distance_geometry",
        "correlation_and_redundancy",
        "model_selection_diagnostics",
        "model_family_probe",
    ):
        assert key in summary

    assert len(summary["model_family_probe"]) == 8
    assert summary["model_selection_diagnostics"]["proportional_odds"]["cosine_similarity"] > 0.95

    expected_csvs = [
        "label_distribution_audit.csv",
        "distance_geometry_audit.csv",
        "feature_correlation_mi_vif.csv",
        "feature_distribution_profile.csv",
        "proportional_odds_audit.csv",
        "model_family_probe.csv",
    ]
    for name in expected_csvs:
        path = EDA_DIR / name
        assert path.exists() and path.stat().st_size > 100

    expected_figs = [
        "data_label_and_noise_audit.png",
        "data_distance_and_overlap.png",
        "data_correlation_and_structure.png",
        "model_selection_diagnostics.png",
    ]
    for name in expected_figs:
        path = V2_FIGURES_DIR / name
        assert path.exists() and path.stat().st_size > 10_000
