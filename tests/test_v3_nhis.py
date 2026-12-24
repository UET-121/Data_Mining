"""Unit tests for NHIS V3 ETL, allowlists, PREGNOW_A universe, and BRFSS teacher crosswalk."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_mining.nhis_v3 import (
    ALLOWED_FEATURES_V3_A,
    BRFSS_NHIS_SHARED_12_COLS,
    PARTIAL_SENSITIVITY_FEATURES_V3_A,
    _nhis_demographic_attrition_smd,
    assert_valid_nhis_v3_features,
    harmonize_brfss_for_nhis_teacher,
    harmonize_nhis_for_brfss_teacher,
    harmonize_nhis_v3_year,
)


def test_nhis_v3_allowlist_and_denylist_strict() -> None:
    """Reject target leaks, insulin-rationing leaks, metadata, and Partial vars in core."""
    assert_valid_nhis_v3_features(ALLOWED_FEATURES_V3_A)
    assert_valid_nhis_v3_features(
        [*ALLOWED_FEATURES_V3_A, *PARTIAL_SENSITIVITY_FEATURES_V3_A], allow_partial=True
    )
    assert_valid_nhis_v3_features(
        [*ALLOWED_FEATURES_V3_A, "teacher_p0", "teacher_p1", "teacher_p2"], allow_teacher=True
    )

    forbidden = [
        "Diabetes_012",
        "DIBEV_A",
        "DIABLAST_A",
        "PREDIB_A",
        "GESDIB_A",
        "INSSKIP12M_A",
        "INSLESS12M_A",
        "INSDLY12M_A",
        "PREGNOW_A",
        "WTFA_A",
        "PSTRAT",
        "PPSU",
        "HHX",
        "record_group_id",
        "survey_year",
        "SRVY_YR",
        "URBRRL_partial",
    ]
    for col in forbidden:
        with pytest.raises(ValueError):
            assert_valid_nhis_v3_features([*ALLOWED_FEATURES_V3_A[:3], col])


def test_pregnow_universe_excludes_age_97_99_and_unknown_18_49() -> None:
    """Only valid males, females 50..85, and females 18..49 with PREGNOW_A==2 are retained."""
    df_raw = pd.DataFrame(
        {
            "HHX": ["H1", "H2", "H3", "H4", "H5", "H6", "H7"],
            "SEX_A": [1, 2, 2, 2, 2, 2, 2],
            "AGEP_A": [40, 60, 97, 99, 30, 30, 30],
            "PREGNOW_A": [np.nan, np.nan, np.nan, np.nan, 2, 1, 9],
            "DIBEV_A": [2, 2, 2, 2, 2, 2, 2],
            "PREDIB_A": [2, 2, 2, 2, 1, 2, 2],
            "GESDIB_A": [2, 2, 2, 2, 2, 2, 2],
            "POVRATTC_A": [11.0, 2.5, 3.0, 3.0, 4.0, 2.0, 2.0],
            "EDUCP_A": [8, 4, 4, 4, 6, 4, 4],
            "WTFA_A": [1000.0] * 7,
            "PSTRAT": [100] * 7,
            "PPSU": [1] * 7,
        }
    )
    out, stats = harmonize_nhis_v3_year(df_raw, year=2022)
    assert out["record_group_id"].tolist() == ["2022_H1", "2022_H2", "2022_H5"]
    assert out["IncomePIR"].iloc[0] == pytest.approx(10.0)
    assert stats["dropped_sex_age"] == 2
    assert stats["dropped_pregnant"] == 1
    assert stats["dropped_preg_unknown"] == 1


def test_gesdib_does_not_override_current_diabetes_or_prediabetes() -> None:
    """GESDIB_A==1 with DIBEV_A==1 stays Class 2 with is_gestational_only==0."""
    df_raw = pd.DataFrame(
        {
            "HHX": ["A", "B", "C"],
            "SEX_A": [2, 2, 2],
            "AGEP_A": [55, 55, 55],
            "PREGNOW_A": [np.nan, np.nan, np.nan],
            "DIBEV_A": [1, 2, 2],
            "PREDIB_A": [1, 1, 2],
            "GESDIB_A": [1, 1, 1],
            "EDUC_A": [1, 4, 9],
            "WTFA_A": [500.0, 500.0, 500.0],
            "PSTRAT": [101, 101, 101],
            "PPSU": [1, 2, 3],
        }
    )
    out, _ = harmonize_nhis_v3_year(df_raw, year=2019)
    assert out["Diabetes_012"].tolist() == [2, 1, 0]
    assert out["is_gestational_only"].tolist() == [0, 0, 1]
    assert out["Education_4lvl"].tolist() == [1.0, 2.0, 4.0]


def test_brfss_nhis_12_feature_teacher_semantic_alignment() -> None:
    """BRFSS and NHIS teacher adapters produce identical 12 columns and aligned values."""
    brfss = pd.DataFrame(
        {
            "Age": [1.0, 13.0],
            "Sex": [1.0, 0.0],
            "BMI": [10.0, 80.0],
            "HighBP": [1.0, 0.0],
            "HighChol": [0.0, 1.0],
            "GenHlth": [2.0, 5.0],
            "HeartDiseaseorAttack": [0.0, 1.0],
            "Stroke": [0.0, 1.0],
            "Smoker": [1.0, 0.0],
            "Education": [3.0, 6.0],
            "AnyHealthcare": [1.0, 0.0],
            "NoDocbcCost": [0.0, 1.0],
        }
    )
    nhis = pd.DataFrame(
        {
            "Age_BRFSS_1_13": [1.0, 13.0],
            "Sex": [1.0, 0.0],
            "BMI": [10.0, 80.0],
            "HighBP": [1.0, 0.0],
            "HighChol": [0.0, 1.0],
            "GenHlth": [2.0, 5.0],
            "HeartDiseaseorAttack": [0.0, 1.0],
            "Stroke": [0.0, 1.0],
            "Smoker": [1.0, 0.0],
            "Education_4lvl": [1.0, 4.0],
            "AnyHealthcare": [1.0, 0.0],
            "NoDocbcCost": [0.0, 1.0],
        }
    )
    xb = harmonize_brfss_for_nhis_teacher(brfss)
    xn = harmonize_nhis_for_brfss_teacher(nhis)
    assert list(xb.columns) == list(BRFSS_NHIS_SHARED_12_COLS)
    assert list(xn.columns) == list(BRFSS_NHIS_SHARED_12_COLS)
    assert "DiffWalk" not in xb.columns
    assert "Income" not in xb.columns
    assert "IncomePIR" not in xn.columns
    pd.testing.assert_frame_equal(xb, xn)


def test_age_85_topcode_98_and_pregnow_code_8_codebook_rules() -> None:
    """AGEP_A==85 stays (bin 13); {97,98,99} dropped even if PREGNOW_A==2; PREGNOW_A==8 dropped."""
    df_raw = pd.DataFrame(
        {
            "HHX": ["K1", "K2", "K3", "K4", "K5"],
            "SEX_A": [2, 2, 2, 2, 2],
            "AGEP_A": [85, 97, 98, 99, 25],
            "PREGNOW_A": [np.nan, 2, 2, 2, 8],
            "DIBEV_A": [2, 2, 2, 2, 2],
            "PREDIB_A": [2, 2, 2, 2, 2],
            "GESDIB_A": [2, 2, 2, 2, 2],
            "EDUCP_A": [4, 4, 4, 4, 4],
            "WTFA_A": [100.0] * 5,
            "PSTRAT": [100] * 5,
            "PPSU": [1] * 5,
        }
    )
    out, stats = harmonize_nhis_v3_year(df_raw, year=2023)
    assert out["record_group_id"].tolist() == ["2023_K1"]
    assert out["Age_BRFSS_1_13"].iloc[0] == pytest.approx(13.0)
    assert stats["dropped_sex_age"] == 3
    assert stats["dropped_preg_unknown"] == 1


def test_nhis_demographic_attrition_reports_race_and_smd() -> None:
    """NHIS attrition audit must report by_race, smd_definition, and exact SMD fields."""
    df = pd.DataFrame(
        {
            "SEX_A": [1, 2, 1, 2],
            "AGEP_A": [30, 50, 45, 70],
            "POVRATTC_A": [1.0, 2.0, 4.0, 11.0],
            "HISPALLP_A": [1, 2, 3, 4],
            "DIBEV_A": [2, 2, 2, 1],
            "PREDIB_A": [2, 1, 2, 2],
        }
    )
    keep = np.array([True, True, False, False])
    res = _nhis_demographic_attrition_smd(df, keep)
    assert "smd_definition" in res
    assert "by_race" in res
    assert "NH White" in res["by_race"]
    assert "NH Asian" in res["by_race"]
    assert "smd" in res["by_race"]["NH White"]
    assert "POVRATTC_A_clip10" in res["smd_continuous"]
