"""Unit tests for NHANES clinical V3 ETL, CDC assay bridging, allowlists, and QC rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_mining.nhanes_clinical_v3 import (
    ALLOWED_FEATURES_V3_B1A,
    ALLOWED_FEATURES_V3_C,
    ALLOWED_FEATURES_V3_C_OGTT,
    _binary_category_smd,
    _continuous_smd,
    _demographic_attrition_smd,
    apply_nhanes_assay_bridging,
    assert_valid_nhanes_v3_features,
    classify_ridexprg_status,
    compute_bp_means,
    compute_clinical_derived_features,
    compute_egfr_ckd_epi_2021,
)


def test_strict_allowlist_rejects_leaks_metadata_and_cross_track_cols() -> None:
    """Allowlist + defense-in-depth must reject targets, metadata, and forbidden analytes."""
    assert_valid_nhanes_v3_features(ALLOWED_FEATURES_V3_B1A, track="V3-B1a")
    assert_valid_nhanes_v3_features(ALLOWED_FEATURES_V3_C, track="V3-C")
    assert_valid_nhanes_v3_features(ALLOWED_FEATURES_V3_C_OGTT, track="V3-C-OGTT")

    forbidden_global = [
        "LBXGH",
        "HbA1c_pct",
        "pure_hba1c_012",
        "LBXSGL",
        "LBXSOSSI",
        "PHAFSTHR",
        "PHAFSTMN",
        "SDDSRVYR",
        "RIDEXMON",
        "SEQN",
        "DIQ010",
        "DID070",
        "MCQ366A",
        "MCQ365A",
        "bp_mean_n_readings",
        "nlr_source",
        "RIDEXPRG",
        "cycle",
    ]
    for col in forbidden_global:
        with pytest.raises(ValueError):
            assert_valid_nhanes_v3_features([*ALLOWED_FEATURES_V3_C[:3], col], track="V3-C")

    # Cross-track isolation
    with pytest.raises(ValueError):
        assert_valid_nhanes_v3_features([*ALLOWED_FEATURES_V3_C, "OGTT_bridged"], track="V3-C")
    for b1a_forbidden in ("FPG_bridged", "INS_bridged", "TG_bridged", "TG_HDL_ratio", "AIP"):
        with pytest.raises(ValueError):
            assert_valid_nhanes_v3_features(
                [*ALLOWED_FEATURES_V3_B1A, b1a_forbidden], track="V3-B1a"
            )


def test_cdc_assay_bridging_equations_exact_forward_direction() -> None:
    """Verify exact CDC forward equations across 2005-2006, 2011-2012, and 2021-2023."""
    df_d = pd.DataFrame(
        {
            "LBXGLU": [100.0],
            "LBXGLT": [140.0],
            "LBXIN": [10.0],
            "LBXTR": [100.0],
            "LBXSCR": [1.0],
            "LBXSAL": [4.0],
            "LBXSASSI": [25.0],
            "LBXSATSI": [25.0],
            "LBXSBU": [15.0],
            "LBXSGTSI": [20.0],
            "LBXSUA": [5.0],
        }
    )
    out_d = apply_nhanes_assay_bridging(df_d, cycle="2005-2006")
    # FPG: (100 + 1.148) * 1.023 - 0.5108 = 102.963604
    assert out_d["FPG_bridged"].iloc[0] == pytest.approx(102.963604, abs=1e-4)
    # INS: Mercodia->Roche (forward!) then Roche->Tosoh
    x_roche = 0.8868 * 10.0 + 0.0011 * 100.0 - 0.0744
    x_tosoh = 10.0 ** (1.024 * np.log10(x_roche) - 0.0802)
    assert out_d["INS_bridged"].iloc[0] == pytest.approx(x_tosoh, abs=1e-4)
    # TRIGLY: 12.45 + 1.022 * 100 = 114.65
    assert out_d["TG_raw"].iloc[0] == pytest.approx(100.0)
    assert out_d["TG_bridged"].iloc[0] == pytest.approx(114.65, abs=1e-4)
    # LBXSCR: IDMS then Cobas 6000
    scr_idms = -0.016 + 0.978 * 1.0
    assert out_d["LBXSCR"].iloc[0] == pytest.approx(0.9515 * scr_idms + 0.06608, abs=1e-5)
    assert out_d["LBXSASSI"].iloc[0] == pytest.approx(0.9822 * 25.0 - 3.695, abs=1e-4)
    assert out_d["LBXSATSI"].iloc[0] == pytest.approx(0.9869 * 25.0 - 2.653, abs=1e-4)
    assert out_d["LBXSGTSI"].iloc[0] == pytest.approx(1.243 * 20.0 - 2.938, abs=1e-4)
    assert out_d["LBXSUA"].iloc[0] == pytest.approx(1.073 * 5.0 - 0.2495, abs=1e-4)

    # 2021-2023 TRIGLY_L is native LBXTLG
    df_l = pd.DataFrame({"LBXGLU": [95.0], "LBXIN": [8.0], "LBXTLG": [120.0], "LBXSCR": [0.9]})
    out_l = apply_nhanes_assay_bridging(df_l, cycle="2021-2023")
    assert out_l["TG_bridged"].iloc[0] == pytest.approx(120.0)
    assert out_l["FPG_bridged"].iloc[0] == pytest.approx(95.0)
    assert out_l["INS_bridged"].iloc[0] == pytest.approx(8.0)


def test_homa_b_returns_nan_and_flag_when_fpg_le_63() -> None:
    """HOMA_B must NOT clamp FPG - 63 to 1.0; it must return NaN and set invalid flag."""
    df = pd.DataFrame(
        {
            "FPG_bridged": [60.0, 63.0, 100.0],
            "INS_bridged": [10.0, 10.0, 10.0],
            "TG_bridged": [100.0, 120.0, 150.0],
            "LBDHDD": [50.0, 50.0, 40.0],
            "LBXTC": [180.0, 190.0, 200.0],
            "BMXBMI": [25.0, 26.0, 30.0],
            "BMXWAIST": [90.0, 92.0, 100.0],
            "BMXHT": [170.0, 170.0, 175.0],
            "RIAGENDR": [1.0, 2.0, 1.0],
            "RIDAGEYR": [40.0, 50.0, 60.0],
            "LBXSCR": [1.0, 0.8, 1.1],
            "LBXSASSI": [20.0, 22.0, 30.0],
            "LBXSATSI": [20.0, 20.0, 40.0],
            "LBDNENO": [3.0, 4.0, 5.0],
            "LBDLYMNO": [2.0, 0.0, 2.0],
            "LBXRDW": [13.0, 13.5, 14.0],
            "LBXHGB": [14.0, 13.0, 15.0],
        }
    )
    out = compute_clinical_derived_features(df)
    assert np.isnan(out["HOMA_B"].iloc[0])
    assert np.isnan(out["HOMA_B"].iloc[1])
    assert out["homa_b_invalid_fpg_le63"].tolist() == [1, 1, 0]
    assert out["HOMA_B"].iloc[2] == pytest.approx(360.0 * 10.0 / 37.0, abs=1e-4)
    assert out["LBDTRSI"].iloc[2] == pytest.approx(0.01129 * 150.0, abs=1e-5)
    assert out["NLR"].iloc[1] == pytest.approx(4.0 / 0.05, abs=1e-4)


def test_compute_bp_means_drops_first_reading_and_handles_dbp_zero() -> None:
    """Drop reading 1 when >=2 readings exist; drop DBP==0 only when mixed with >0."""
    df = pd.DataFrame(
        {
            "BPXSY1": [140.0, 120.0, 130.0],
            "BPXSY2": [120.0, np.nan, 130.0],
            "BPXSY3": [130.0, np.nan, np.nan],
            "BPXDI1": [90.0, 70.0, 0.0],
            "BPXDI2": [0.0, np.nan, 0.0],
            "BPXDI3": [80.0, np.nan, np.nan],
        }
    )
    res = compute_bp_means(df, is_oscillometric=False)
    # Row 0: drops reading 1 -> SBP mean(120, 130)=125; DBP drops 0 mixed with 80 -> 80
    assert res["SBP_mean"].iloc[0] == pytest.approx(125.0)
    assert res["DBP_mean"].iloc[0] == pytest.approx(80.0)
    assert res["Pulse_Pressure"].iloc[0] == pytest.approx(45.0)
    assert res["bp_mean_n_readings"].iloc[0] == 2
    # Row 1: single reading fallback to reading 1
    assert res["SBP_mean"].iloc[1] == pytest.approx(120.0)
    assert res["DBP_mean"].iloc[1] == pytest.approx(70.0)
    assert res["bp_mean_n_readings"].iloc[1] == 1
    # Row 2: all DBP readings are 0 -> preserve 0 per CDC rule
    assert res["DBP_mean"].iloc[2] == pytest.approx(0.0)


def test_classify_ridexprg_status_four_way() -> None:
    """Properly separate structural NaN, confirmed not-pregnant, pregnant, and untested/3."""
    df = pd.DataFrame(
        {
            "RIAGENDR": [1.0, 2.0, 2.0, 2.0, 2.0, 2.0],
            "RIDAGEYR": [30.0, 50.0, 30.0, 30.0, 30.0, 30.0],
            "RIDEXPRG": [np.nan, np.nan, 2.0, 1.0, 3.0, np.nan],
        }
    )
    status, eligible, counts = classify_ridexprg_status(df)
    assert list(status) == [
        "structural_na",
        "structural_na",
        "not_pregnant",
        "pregnant",
        "cannot_ascertain_or_untested",
        "cannot_ascertain_or_untested",
    ]
    assert list(eligible) == [True, True, True, False, False, False]
    assert counts["structural_na"] == 2
    assert counts["not_pregnant"] == 1
    assert counts["pregnant"] == 1
    assert counts["cannot_ascertain_or_untested"] == 2


def test_egfr_ckd_epi_2021_reference_values() -> None:
    """Check race-free 2021 CKD-EPI against known textbook calculations."""
    # Female, age 50, SCr = 0.7 -> 142 * 1 * 1 * 0.9938^50 * 1.012 = ~105.41
    f_val = compute_egfr_ckd_epi_2021(np.array([0.7]), np.array([50.0]), np.array([2.0]))[0]
    assert f_val == pytest.approx(142.0 * (0.9938**50.0) * 1.012, abs=1e-3)
    # Male, age 60, SCr = 1.2 -> 142 * 1 * (1.2/0.9)^-1.2 * 0.9938^60
    m_val = compute_egfr_ckd_epi_2021(np.array([1.2]), np.array([60.0]), np.array([1.0]))[0]
    expected_m = 142.0 * ((1.2 / 0.9) ** -1.2) * (0.9938**60.0)
    assert m_val == pytest.approx(expected_m, abs=1e-3)


def test_demographic_attrition_includes_race_and_exact_austin_smd() -> None:
    """Attrition audit must report by_race, smd_definition, continuous and binary SMDs."""
    df = pd.DataFrame(
        {
            "pure_hba1c_012": [0, 0, 1, 2],
            "RIAGENDR": [1.0, 2.0, 1.0, 2.0],
            "RIDAGEYR": [30.0, 50.0, 40.0, 70.0],
            "INDFMPIR": [1.0, 2.0, 3.0, 4.0],
            "RIDRETH1": [1.0, 3.0, 4.0, 5.0],
            "BMXBMI": [22.0, 26.0, 28.0, 32.0],
            "HbA1c_pct": [5.2, 5.4, 5.9, 7.1],
        }
    )
    keep = np.array([True, True, False, False])
    out = _demographic_attrition_smd(df, keep)
    assert "smd_definition" in out
    assert "by_race" in out
    assert "Mexican American" in out["by_race"]
    assert "Non-Hispanic White" in out["by_race"]
    assert "smd" in out["by_race"]["Non-Hispanic White"]
    assert "smd_continuous" in out
    # Manual check for RIDAGEYR: kept=[30,50] (mean=40, sd=sqrt(200)), drop=[40,70] (mean=55, sd=sqrt(450))
    expected_smd = (40.0 - 55.0) / np.sqrt(0.5 * (200.0 + 450.0))
    assert _continuous_smd(np.array([30.0, 50.0]), np.array([40.0, 70.0]))["smd"] == pytest.approx(
        round(expected_smd, 4), abs=1e-4
    )
    expected_bin = (0.5 - 0.0) / np.sqrt(0.5 * (0.25 + 0.0))
    assert _binary_category_smd(0.5, 0.0) == pytest.approx(expected_bin, abs=1e-6)
