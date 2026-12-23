"""Offline unit tests for NHANES harmonization, ADA lab labeling, and discordance audit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_mining import nhanes as nh


def test_denylist_and_age_brackets() -> None:
    with pytest.raises(ValueError, match="Leakage"):
        nh.assert_no_nhanes_leak(["Age", "LBXGH"])
    with pytest.raises(ValueError, match="Leakage"):
        nh.assert_no_nhanes_leak(["Age", "FPG_mgdl"], allow_fpg=False)
    nh.assert_no_nhanes_leak(["Age", "FPG_mgdl"], allow_fpg=True)

    bins = nh.map_age_to_brfss(np.array([18.0, 24.0, 25.0, 40.0, 79.0, 80.0]))
    assert bins.tolist() == [1.0, 1.0, 2.0, 5.0, 12.0, 13.0]


def test_harmonize_ada_labels_pregnancy_and_sentinels() -> None:
    # 5 participants: 1 child (dropped), 1 pregnant, 1 controlled diagnosed diabetic,
    # 1 undiagnosed prediabetes (HbA1c=6.0), 1 undiagnosed diabetic via FPG=130 only.
    demo = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5],
            "RIAGENDR": [1, 2, 1, 2, 1],
            "RIDAGEYR": [12, 28, 65, 50, 55],
            "RIDRETH3": [3, 3, 4, 1, 6],
            "DMDEDUC2": [np.nan, 5, 7, 4, 9],
            "DMDMARTZ": [np.nan, 1, 77, 2, 99],
            "RIDEXPRG": [np.nan, 1, np.nan, 2, np.nan],
            "INDFMPIR": [2.0, 3.5, 4.0, 1.2, 5.0],
            "WTMECPRP": [100.0, 200.0, 300.0, 400.0, 500.0],
        }
    )
    diq = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5],
            "DIQ010": [2, 2, 1, 2, 2],
            "DIQ160": [2, 2, np.nan, 2, 2],
        }
    )
    bmx = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5],
            "BMXBMI": [18.0, 24.0, 32.0, 29.0, 34.0],
            "BMXHT": [150.0, 165.0, 175.0, 160.0, 170.0],
            "BMXWT": [40.5, 65.0, 98.0, 74.0, 98.0],
            "BMXWAIST": [60.0, 80.0, 110.0, 95.0, 112.0],
            "BMXHIP": [75.0, 95.0, 112.0, 102.0, 110.0],
        }
    )
    bpq = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5],
            "BPQ020": [2, 2, 1, 9, 1],
            "BPQ080": [2, 2, 1, 2, 7],
        }
    )
    ghb = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5],
            "LBXGH": [5.1, 5.2, 5.8, 6.0, 5.4],
        }
    )
    glu = pd.DataFrame(
        {
            "SEQN": [1, 2, 3, 4, 5],
            "WTSAFPRP": [0.0, 0.0, 300.0, 400.0, 500.0],
            "LBXGLU": [np.nan, np.nan, 115.0, 95.0, 130.0],
        }
    )

    df, stats = nh.harmonize_nhanes_tables(demo, diq, bmx, bpq, ghb, glu, cycle="2017-2020")
    assert stats == {
        "rows_total_in_demo": 5,
        "rows_dropped_under_18": 1,
        "rows_adults": 4,
        "rows_pregnant": 1,
    }
    # Check sentinels -> NaN
    assert np.isnan(df.loc[df["SEQN"] == 3, "Education"].iloc[0])
    assert np.isnan(df.loc[df["SEQN"] == 5, "Education"].iloc[0])
    assert np.isnan(df.loc[df["SEQN"] == 4, "HighBP"].iloc[0])
    assert np.isnan(df.loc[df["SEQN"] == 5, "HighChol"].iloc[0])

    # Controlled diagnosed diabetic (SEQN=3, DIQ010=1, HbA1c=5.8) MUST remain Class 2
    r3 = df.loc[df["SEQN"] == 3].iloc[0]
    assert r3["self_report_012"] == 2.0
    assert r3["lab_hba1c_012"] == 2.0
    assert r3["lab_ada_combined_012"] == 2.0

    # Undiagnosed prediabetes (SEQN=4, self=0, HbA1c=6.0)
    r4 = df.loc[df["SEQN"] == 4].iloc[0]
    assert r4["self_report_012"] == 0.0
    assert r4["lab_hba1c_012"] == 1.0
    assert r4["is_undiagnosed_prediabetes"] == 1

    # Undiagnosed diabetes via FPG=130 only (SEQN=5, self=0, HbA1c=5.4, FPG=130)
    r5 = df.loc[df["SEQN"] == 5].iloc[0]
    assert r5["self_report_012"] == 0.0
    assert r5["lab_hba1c_012"] == 0.0
    assert r5["lab_ada_combined_012"] == 2.0

    rates_df, cm_df, audit_meta = nh.compute_discordance_audit(df)
    assert audit_meta["rows_excluded_pregnant"] == 1
    assert audit_meta["rows_non_pregnant"] == 3
    pooled_hba = rates_df[
        (rates_df["cycle"] == "pooled") & (rates_df["lab_reference"] == "lab_hba1c_012")
    ].iloc[0]
    assert pooled_hba["prediabetes_missed_as_class0_unweighted_pct"] == 100.0
    assert not cm_df.empty


def test_nhanes_legacy_2005_ogtt_and_pooled_weight_rescaling() -> None:
    with pytest.raises(ValueError, match="Leakage"):
        nh.assert_no_nhanes_leak(["Age", "LBXGLT"])
    with pytest.raises(ValueError, match="Leakage"):
        nh.assert_no_nhanes_leak(["Age", "OGTT_mgdl"])

    # 2005-2006 legacy columns: RIDRETH1, DMDMARTL, no BMXHIP, plus OGTT_D (LBXGLT)
    demo = pd.DataFrame(
        {
            "SEQN": [10, 11],
            "RIAGENDR": [1, 2],
            "RIDAGEYR": [45, 52],
            "RIDRETH1": [3, 4],
            "DMDEDUC2": [4, 5],
            "DMDMARTL": [6, 3],
            "RIDEXPRG": [np.nan, 2],
            "INDFMPIR": [2.5, 4.0],
            "WTMEC2YR": [1000.0, 2000.0],
        }
    )
    diq = pd.DataFrame({"SEQN": [10, 11], "DIQ010": [2, 2], "DIQ160": [2, 2]})
    bmx = pd.DataFrame(
        {"SEQN": [10, 11], "BMXBMI": [26.0, 31.0], "BMXHT": [175.0, 162.0], "BMXWT": [79.6, 81.3]}
    )
    bpq = pd.DataFrame({"SEQN": [10, 11], "BPQ020": [2, 1], "BPQ080": [2, 2]})
    ghb = pd.DataFrame({"SEQN": [10, 11], "LBXGH": [5.4, 5.5]})
    glu = pd.DataFrame({"SEQN": [10, 11], "LBXGLU": [94.0, 96.0], "WTSAF2YR": [500.0, 600.0]})
    ogtt = pd.DataFrame({"SEQN": [10, 11], "LBXGLT": [155.0, 120.0], "WTSOG2YR": [400.0, 500.0]})

    df, _ = nh.harmonize_nhanes_tables(demo, diq, bmx, bpq, ghb, glu, cycle="2005-2006", ogtt=ogtt)
    assert df["Race"].tolist() == [3.0, 4.0]
    assert df["Marital"].tolist() == [1.0, 2.0]
    assert df["Hip_cm"].isna().all()
    # SEQN=10 has normal HbA1c & FPG but OGTT=155 -> ogtt_only_prediabetes=1
    r10 = df.loc[df["SEQN"] == 10].iloc[0]
    assert r10["lab_ada_combined_012"] == 0.0
    assert r10["lab_ada_ogtt_012"] == 1.0
    assert r10["ogtt_only_prediabetes"] == 1
    assert df.loc[df["SEQN"] == 11, "ogtt_only_prediabetes"].iloc[0] == 0

    # Duration-rescaled pooled weights across unequal cycles (2.0 yr vs 3.2 yr)
    wt_df = pd.DataFrame({"cycle": ["2005-2006", "2017-2020"], "wt": [100.0, 100.0]})
    rescaled = nh.rescale_pooled_weights(wt_df, "wt")
    assert np.isclose(rescaled.iloc[0], 100.0 * (2.0 / 5.2))
    assert np.isclose(rescaled.iloc[1], 100.0 * (3.2 / 5.2))
