"""Offline unit tests for NHIS 2019–2024 harmonization, leak checks & validation artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_mining import nhis

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_nhis_denylist_blocks_target_and_diabetes_items() -> None:
    nhis.assert_no_nhis_leak(nhis.NHIS_FEATURE_COLS)
    for bad in ("DIBEV_A", "PREDIB_A", "GESDIB_A", "DIBINST_A", "Diabetes_012"):
        with pytest.raises(ValueError, match="Leakage"):
            nhis.assert_no_nhis_leak(["Age", bad])


def test_harmonize_nhis_strict_class1_rule_and_sentinels() -> None:
    raw = pd.DataFrame(
        {
            "HHX": ["H1", "H2", "H3", "H4", "H5"],
            "WTFA_A": [100.0, 200.0, 300.0, 400.0, 500.0],
            "DIBEV_A": [1, 2, 2, 7, 2],
            "PREDIB_A": [1, 1, 2, 1, 9],
            "GESDIB_A": [np.nan, 2, 1, np.nan, np.nan],
            "AGEP_A": [65, 50, 35, 40, 45],
            "SEX_A": [1, 2, 2, 1, 2],
            "HEIGHTTC_A": [70, 64, 99, 68, 66],
            "WEIGHTLBTC_A": [210, 150, 140, 999, 135],
            "HYPEV_A": [1, 2, 9, 2, 2],
            "CHLEV_A": [1, 2, 2, 2, 2],
            "PHSTAT_A": [4, 2, 1, 3, 2],
            "CHDEV_A": [1, 2, 2, 2, 2],
            "MIEV_A": [2, 2, 2, 2, 2],
            "ANGEV_A": [2, 2, 2, 2, 2],
            "STREV_A": [2, 2, 2, 2, 2],
            "SMKEV_A": [1, 2, 2, 2, 2],
            "DIFF_A": [3, 2, 1, 1, 1],
            "EDUC_A": [8, 4, 1, 5, 3],
            "POVRATTC_A": [2.5, 11.0, 4.0, 1.0, 3.0],
            "NOTCOV_A": [2, 1, 2, 2, 2],
            "MEDNG12M_A": [2, 1, 2, 2, 2],
            "ARTHEV_A": [1, 2, 2, 2, 2],
            "ASEV_A": [2, 2, 2, 2, 2],
            "COPDEV_A": [2, 2, 2, 2, 2],
            "DEPEV_A": [2, 2, 2, 2, 2],
            "ANXEV_A": [2, 2, 2, 2, 2],
            "CANEV_A": [2, 2, 2, 2, 2],
            "MARITAL_A": [1, 2, 3, 1, 1],
            "HISPALLP_A": [2, 1, 3, 2, 2],
        }
    )

    df, stats = nhis.harmonize_nhis_year(raw, year=2019)
    # H4 (DIBEV_A=7) and H5 (PREDIB_A=9) dropped; H1 (DIBEV=1 & PREDIB=1) MUST be Class 2!
    assert len(df) == 3
    assert stats["predib_a_eq_1_raw"] == 3
    assert stats["true_class_1"] == 1
    assert df["Diabetes_012"].tolist() == [2, 1, 0]
    assert df.loc[df["HHX"] == "H3", "is_gestational_only"].iloc[0] == 1
    assert df.loc[df["HHX"] == "H3", "BMI"].isna().iloc[0]
    assert df.loc[df["HHX"] == "H2", "IncomePIR"].iloc[0] == 10.0  # clipped from 11.0
    assert df.loc[df["HHX"] == "H1", "DiffWalk"].iloc[0] == 1.0
    assert df.loc[df["HHX"] == "H2", "DiffWalk"].iloc[0] == 0.0
    assert df.loc[df["HHX"] == "H2", "AnyHealthcare"].iloc[0] == 0.0
    assert df.loc[df["HHX"] == "H1", "Education"].iloc[0] == 6.0


def test_nhis_generated_artifacts_exist() -> None:
    summary_path = REPO_ROOT / "reports" / "v2" / "nhis" / "nhis_validation_summary.json"
    if not summary_path.exists():
        pytest.skip("NHIS validation artifacts not generated yet")
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    assert data["pooled_counts"]["total"] > 180_000
    assert 16_000 <= data["pooled_counts"]["1"] <= 18_000
    assert len(data["model_probe_groupcv"]) == 5
    fig_path = Path(data["figure"])
    local_fig_path = REPO_ROOT / "reports" / "v2" / "figures" / fig_path.name
    assert fig_path.is_file() or local_fig_path.is_file()
