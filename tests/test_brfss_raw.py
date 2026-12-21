"""Offline unit tests for multi-year CDC BRFSS harmonization and deduplication."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from data_mining import brfss_raw as br


def test_denylist_blocks_leakage_columns() -> None:
    for col in ("PREDIAB1", "PREDIAB2", "PDIABTS1", "INSULIN1", "DIABAGE2", "_STATE", "SEQNO"):
        assert br.is_denylist_column(col), col
    with pytest.raises(ValueError, match="Denylist"):
        br.assert_no_denylist_columns(["BMI", "PREDIAB2"])
    assert not br.is_denylist_column("Diabetes_012")
    assert not br.is_denylist_column("BMI")


def test_harmonize_2011_fallback_and_2015_skip_routing() -> None:
    # 2011 lacks _FRTLT1/_VEGLT1/DIFFWALK, uses _FRUTSUM/_VEGESUM, EMPLOY, RACE2, _RFDRHV4
    raw_2011 = pd.DataFrame(
        {
            "DIABETE3": [1, 2, 3, 4, 7, 9],
            "_LLCPWT": [100.0, 200.0, 150.0, 50.0, 10.0, 10.0],
            "BPHIGH4": [1, 2, 3, 4, 7, 9],
            "TOLDHI2": [1, 2, 2, 1, 1, 1],
            "_CHOLCHK": [1, 2, 3, 9, 1, 1],
            "_BMI5": [3200, 2400, 9500, 2900, 2500, 2500],
            "HTM4": [170, 165, 180, 175, 170, 170],
            "WTKG3": [9250, 6530, 8000, 8880, 7000, 7000],
            "_FRUTSUM": [150, 50, np.nan, 100, 0, 0],
            "_VEGESUM": [200, 80, 100, np.nan, 0, 0],
            "_RFDRHV4": [2, 1, 9, 1, 1, 1],
            "CVDINFR4": [1, 2, 2, 2, 2, 2],
            "CVDCRHD4": [2, 2, 1, 7, 2, 2],
            "PHYSHLTH": [88, 5, 88, 77, 0, 0],
            "MENTHLTH": [88, 88, 10, 99, 0, 0],
            "POORHLTH": [np.nan, 2, np.nan, np.nan, 0, 0],
            "SEX": [1, 2, 1, 2, 1, 1],
            "_AGEG5YR": [10, 4, 14, 7, 5, 5],
            "INCOME2": [5, 8, 77, 99, 5, 5],
            "EMPLOY": [1, 7, 2, 9, 1, 1],
            "RACE2": [1, 2, 9, 5, 1, 1],
            "CHILDREN": [88, 2, 99, 0, 0, 0],
        }
    )
    out, stats = br.harmonize_brfss_chunk(raw_2011, year=2011, row_id_offset=10)
    assert stats == {"rows_in": 6, "rows_dropped_invalid_target": 2, "rows_gestational_only": 1}
    assert out[br.TARGET_COL].tolist() == [2, 0, 0, 1]
    assert out["is_gestational_only"].tolist() == [0, 1, 0, 0]
    assert out["raw_row_id"].tolist() == [10, 11, 12, 13]
    assert out["HighBP"].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert out["CholCheck"].tolist()[:3] == [1.0, 0.0, 0.0]
    assert np.isnan(out["CholCheck"].iloc[3])
    assert out["BMI"].iloc[0] == pytest.approx(32.0)
    assert np.isnan(out["BMI"].iloc[2])  # 95.0 > 70.0 filtered to NaN
    assert out["Weight_kg"].iloc[0] == pytest.approx(92.5)
    assert out["Fruits"].iloc[0] == 1.0 and out["Fruits"].iloc[1] == 0.0
    assert np.isnan(out["Fruits"].iloc[2])
    assert out["Veggies"].iloc[0] == 1.0 and out["Veggies"].iloc[2] == 1.0
    assert out["HvyAlcoholConsump"].iloc[0] == 1.0 and out["HvyAlcoholConsump"].iloc[1] == 0.0
    assert np.isnan(out["HvyAlcoholConsump"].iloc[2])
    assert out["HeartDiseaseorAttack"].iloc[0] == 1.0
    assert out["HeartDiseaseorAttack"].iloc[1] == 0.0
    assert out["HeartDiseaseorAttack"].iloc[2] == 1.0
    assert np.isnan(out["HeartDiseaseorAttack"].iloc[3])
    # POORHLTH skip routing sets 0 when PhysHlth=0 and MentHlth=0
    assert out["PoorHlth"].iloc[0] == 0.0
    assert np.isnan(out["PoorHlth"].iloc[2])
    assert out["Sex"].tolist() == [1.0, 0.0, 1.0, 0.0]
    assert np.isnan(out["Age"].iloc[2])  # 14 -> NaN
    assert out["DiffWalk"].isna().all()
    assert out["Children"].iloc[0] == 0.0 and np.isnan(out["Children"].iloc[2])


def test_harmonize_2023_schema_and_income_alignment() -> None:
    raw_2023 = pd.DataFrame(
        {
            "DIABETE4": [1, 3, 4],
            "BPHIGH6": [1, 2, 4],
            "TOLDHI3": [1, 2, 2],
            "_CHOLCH3": [1, 3, 2],
            "_BMI5": [3100, 2200, 2800],
            "_HLTHPL1": [1, 2, 1],
            "MEDCOST1": [2, 1, 2],
            "SEXVAR": [1, 2, 1],
            "_AGEG5YR": [11, 3, 8],
            "INCOME3": [11, 9, 5],
            "CHCKDNY2": [1, 2, 2],
            "HAVARTH4": [1, 2, 2],
            "ADDEPEV3": [2, 1, 2],
            "CHCCOPD3": [2, 2, 1],
            "CHCSCNC1": [2, 2, 2],
            "CHCOCNC1": [1, 2, 2],
        }
    )
    out, _ = br.harmonize_brfss_chunk(raw_2023, year=2023)
    assert out["Income"].tolist() == [8.0, 8.0, 5.0]
    assert out["Income_raw"].tolist() == [11.0, 9.0, 5.0]
    assert out["AnyHealthcare"].tolist() == [1.0, 0.0, 1.0]
    assert out["NoDocbcCost"].tolist() == [0.0, 1.0, 0.0]
    assert out["KidneyDisease"].tolist() == [1.0, 0.0, 0.0]
    assert out["Fruits"].isna().all() and out["Veggies"].isna().all()


def test_dedup_and_conflict_flagging() -> None:
    row = {c: 0.0 for c in br.HARMONIZED_FEATURE_COLS}
    row["BMI"] = 25.0
    row2 = dict(row, BMI=35.0)
    df = pd.DataFrame(
        [
            {**row, br.TARGET_COL: 0},
            {**row, br.TARGET_COL: 0},  # exact duplicate
            {**row, br.TARGET_COL: 2},  # conflicting label with row 0
            {**row2, br.TARGET_COL: 1},
        ]
    )
    dedup, stats = br.deduplicate_harmonized(df)
    assert stats["exact_duplicates_dropped"] == 1
    assert len(dedup) == 3

    mask, n_groups, n_rows = br.flag_label_conflicts(dedup)
    assert n_groups == 1 and n_rows == 2
    assert mask.tolist() == [True, True, False]


def test_extended_merge_rejects_overlap_years(tmp_path) -> None:
    with pytest.raises(ValueError, match="overlap"):
        br.build_extended_clean_dataset(staging_dir=tmp_path, years=[2011, 2015])
    with pytest.raises(ValueError, match="overlap"):
        br.build_extended_clean_dataset(staging_dir=tmp_path, years=[2017, 2021])


def test_python_gold_etl_end_to_end(tmp_path) -> None:
    import json

    rng = np.random.default_rng(42)
    in_dir = tmp_path / "staging"
    out_dir = tmp_path / "gold"
    rep_dir = tmp_path / "reports"
    in_dir.mkdir()

    for year in (2017, 2023):
        n = 40
        base = {c: np.zeros(n, dtype=np.float32) for c in br.HARMONIZED_FEATURE_COLS}
        base["BMI"] = rng.uniform(20.0, 38.0, size=n).astype(np.float32)
        base["Age"] = rng.integers(1, 14, size=n).astype(np.float32)
        base["GenHlth"] = rng.integers(1, 6, size=n).astype(np.float32)
        base["HighBP"] = rng.integers(0, 2, size=n).astype(np.float32)
        base["HighChol"] = rng.integers(0, 2, size=n).astype(np.float32)
        base["Income"] = rng.integers(1, 9, size=n).astype(np.float32)
        base["PhysActivity"] = rng.integers(0, 2, size=n).astype(np.float32)
        base["HeartDiseaseorAttack"] = rng.integers(0, 2, size=n).astype(np.float32)
        base["KidneyDisease"] = rng.integers(0, 2, size=n).astype(np.float32)
        df = pd.DataFrame(
            {
                "survey_year": np.full(n, year, dtype=np.int16),
                "raw_row_id": np.arange(n, dtype=np.int32),
                "survey_weight": np.ones(n, dtype=np.float32),
                "survey_weight_norm": np.ones(n, dtype=np.float32),
                "is_gestational_only": np.zeros(n, dtype=np.int8),
                br.TARGET_COL: rng.choice([0, 1, 2], size=n, p=[0.6, 0.15, 0.25]).astype(np.int8),
                **base,
            }
        )
        df.to_parquet(in_dir / f"brfss_{year}.parquet", index=False)

    summary = br.run_python_gold_etl(
        input_dir=in_dir,
        output_dir=out_dir,
        report_dir=rep_dir,
        years=(2017, 2023),
    )
    assert summary["backend"] == "python"
    assert summary["rows_after_cross_year_dedup"] == 80
    gold_root = out_dir / "brfss_gold_partitioned"
    assert (gold_root / "survey_year=2017").is_dir()
    assert (gold_root / "survey_year=2023").is_dir()
    assert len(pd.read_parquet(gold_root)) == 80

    for fname in (
        "yearly_class_distribution.csv",
        "yearly_missingness.csv",
        "temporal_psi.csv",
        "spark_kmeans_profiles.csv",
        "spark_fpgrowth_rules.csv",
        "spark_etl_summary.json",
    ):
        assert (rep_dir / fname).is_file(), fname
    loaded = json.loads((rep_dir / "spark_etl_summary.json").read_text(encoding="utf-8"))
    assert loaded["backend"] == "python"


def test_python_gold_etl_rejects_hdfs_and_overlap_years(tmp_path) -> None:
    with pytest.raises(ValueError, match="hdfs://"):
        br.run_python_gold_etl(
            input_dir="hdfs://localhost:9000/data/brfss/bronze",
            output_dir=tmp_path / "gold",
            report_dir=tmp_path / "reports",
        )
    with pytest.raises(ValueError, match="overlap"):
        br.run_python_gold_etl(
            input_dir=tmp_path,
            output_dir=tmp_path / "gold",
            report_dir=tmp_path / "reports",
            years=(2011, 2015),
        )
