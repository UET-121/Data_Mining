"""Chunk-streaming, leakage-proof CDC BRFSS multi-year harmonizer (2011–2023).

Transforms raw CDC BRFSS SAS XPT archives (2011, 2013, 2017, 2019, 2023) and Track B1
``2015.csv`` into compact, unit-normalized, schema-aligned, deduplicated staging Parquet
files ready for downstream modeling and temporal validation.

Key guarantees:
- Strict denylist guard prevents post-diagnosis/survey-admin columns from entering features.
- Out-of-core chunked streaming keeps RAM usage low across ~6.2 GB of raw survey files.
- Exact cross-year column & unit harmonization (e.g., ``_BMI5/100``, ``WTKG3/100``,
  ``_CHOLCHK*``, inverted ``_RFDRHV*``, ``INCOME3 {9,10,11} -> 8`` preserving ``Income_raw``).
- Track isolation: ``build_extended_clean_dataset`` explicitly excludes ``2015`` (Track A/B1)
  and ``2021`` (Track B2) to prevent respondent leakage across tracks.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import shutil
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from data_mining.config import (
    CLASS_IDS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RANDOM_STATE,
    RAW_FEATURE_COLS,
    REPORTS_DIR,
    TARGET_COL,
)
from data_mining.paths import resolve_repo_path, to_repo_relative

# --------------------------------------------------------------------------- schema & denylist
DENYLIST_PREFIXES: tuple[str, ...] = (
    "PREDIAB",
    "PDIABTS",
    "INSULIN",
    "DIABAGE",
    "FEETCHK",
    "CHKHEMO",
    "EYEEXAM",
    "DIABEYE",
    "DIABEDU",
    "VIDFCLT",
    "VIEYEXM",
    "VICTRCT",
    "PNEUVAC",
    "FLUSHOT",
    "CHECKUP",
    "PERSDOC",
    "BPMEDS",
)
DENYLIST_EXACT: frozenset[str] = frozenset(
    {
        "BLDSUGAR",
        "DOCTDIAB",
        "BLIND",
        "_STATE",
        "SEQNO",
        "IDATE",
        "_PSU",
        "DISPCODE",
        "QSTVER",
    }
)

METADATA_COLS: list[str] = [
    "survey_year",
    "raw_row_id",
    "survey_weight",
    "is_gestational_only",
]
CORE_21_COLS: list[str] = list(RAW_FEATURE_COLS)
TIER_1A_COLS: list[str] = [
    "Height_cm",
    "Weight_kg",
    "SleepHours",
    "Race",
    "Marital",
    "Employment",
    "RentHome",
    "Veteran",
    "Children",
    "UseSmokelessTobacco",
    "PhysActivityIndex",
    "DrinkAny30d",
    "Income_raw",
]
TIER_1B_COLS: list[str] = ["PoorHlth", "DiffConcentrate", "DiffDress", "DiffAlone"]
TIER_2A_COLS: list[str] = [
    "Arthritis",
    "Asthma",
    "Depression",
    "COPD",
    "SkinCancer",
    "OtherCancer",
]
TIER_2B_COLS: list[str] = ["KidneyDisease"]

HARMONIZED_FEATURE_COLS: list[str] = (
    CORE_21_COLS + TIER_1A_COLS + TIER_1B_COLS + TIER_2A_COLS + TIER_2B_COLS
)

SUPPORTED_STAGING_YEARS: frozenset[int] = frozenset({2011, 2013, 2015, 2017, 2019, 2023})
DEFAULT_STAGING_YEARS: tuple[int, ...] = (2011, 2013, 2015, 2017, 2019, 2023)
EXTENDED_DEFAULT_YEARS: tuple[int, ...] = (2011, 2013, 2017, 2019, 2023)
OVERLAP_TRACK_YEARS: frozenset[int] = frozenset({2015, 2021})

# Ordered candidate raw column names across BRFSS 2011-2023.
SOURCE_CANDIDATES: dict[str, tuple[str, ...]] = {
    "target": ("DIABETE4", "DIABETE3"),
    "weight": ("_LLCPWT",),
    "high_bp": ("BPHIGH6", "BPHIGH4"),
    "high_chol": ("TOLDHI3", "TOLDHI2"),
    "chol_check": ("_CHOLCH3", "_CHOLCH2", "_CHOLCH1", "_CHOLCHK"),
    "bmi5": ("_BMI5",),
    "height_cm": ("HTM4",),
    "weight_kg3": ("WTKG3",),
    "smoker": ("SMOKE100",),
    "stroke": ("CVDSTRK3",),
    "mi": ("CVDINFR4",),
    "chd": ("CVDCRHD4",),
    "phys_act": ("EXERANY2",),
    "fruits_bin": ("_FRTLT1A", "_FRTLT1"),
    "veggies_bin": ("_VEGLT1A", "_VEGLT1"),
    "fruits_sum": ("_FRUTSUM",),
    "veggies_sum": ("_VEGESUM",),
    "hvy_alc": ("_RFDRHV8", "_RFDRHV7", "_RFDRHV6", "_RFDRHV5", "_RFDRHV4"),
    "healthcare": ("_HLTHPL1", "HLTHPLN1"),
    "medcost": ("MEDCOST1", "MEDCOST"),
    "gen_hlth": ("GENHLTH",),
    "ment_hlth": ("MENTHLTH",),
    "phys_hlth": ("PHYSHLTH",),
    "poor_hlth": ("POORHLTH",),
    "diff_walk": ("DIFFWALK",),
    "sex": ("SEXVAR", "_SEX", "SEX"),
    "age": ("_AGEG5YR",),
    "education": ("EDUCA",),
    "income": ("INCOME3", "INCOME2"),
    "sleep": ("SLEPTIM1", "SLEPTIME"),
    "race": ("_RACE", "RACE2"),
    "marital": ("MARITAL",),
    "employ": ("EMPLOY1", "EMPLOY"),
    "rent_home": ("RENTHOM1",),
    "veteran": ("VETERAN3",),
    "children": ("CHILDREN",),
    "usenow": ("USENOW3",),
    "pa_index": ("_PAINDX3", "_PAINDX2", "_PAINDX1"),
    "drink_any": ("DRNKANY6", "DRNKANY5"),
    "decide": ("DECIDE",),
    "diff_dres": ("DIFFDRES",),
    "diff_alon": ("DIFFALON",),
    "arthritis": ("HAVARTH4", "HAVARTH3"),
    "asthma": ("ASTHMA3",),
    "depression": ("ADDEPEV3", "ADDEPEV2"),
    "copd": ("CHCCOPD3", "CHCCOPD2", "CHCCOPD1", "CHCCOPD"),
    "skin_cancer": ("CHCSCNC1", "CHCSCNCR"),
    "other_cancer": ("CHCOCNC1", "CHCOCNCR"),
    "kidney": ("CHCKDNY2", "CHCKIDNY"),
}

ALL_CANDIDATE_RAW_COLS: frozenset[str] = frozenset(
    col for group in SOURCE_CANDIDATES.values() for col in group
)


def is_denylist_column(col: str) -> bool:
    """Return True if a raw or output column name violates the leakage denylist."""
    upper = col.strip().upper()
    if upper in DENYLIST_EXACT:
        return True
    return any(upper.startswith(prefix) for prefix in DENYLIST_PREFIXES)


def assert_no_denylist_columns(columns: Sequence[str]) -> None:
    """Raise ValueError if any column in ``columns`` matches the denylist."""
    bad = sorted(col for col in columns if is_denylist_column(col))
    if bad:
        raise ValueError(f"Denylist leakage columns detected in output: {bad}")


# --------------------------------------------------------------------------- decoders
def _get_float_array(df: pd.DataFrame, key: str) -> tuple[np.ndarray, str | None]:
    """Extract the first present candidate column as float64 ndarray, else all-NaN array."""
    for name in SOURCE_CANDIDATES[key]:
        if name in df.columns:
            return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=np.float64), name
    return np.full(len(df), np.nan, dtype=np.float64), None


def _decode_binary_1_2(arr: np.ndarray) -> np.ndarray:
    """Map CDC 1=Yes -> 1, 2=No -> 0, everything else -> NaN."""
    out = np.full(len(arr), np.nan, dtype=np.float32)
    out[arr == 1.0] = 1.0
    out[arr == 2.0] = 0.0
    return out


def _decode_bphigh(arr: np.ndarray) -> np.ndarray:
    """Map CDC BPHIGH4/6: 1=Yes -> 1, 2/3/4=No/Pregnancy/Borderline -> 0, 7/9 -> NaN."""
    out = np.full(len(arr), np.nan, dtype=np.float32)
    out[arr == 1.0] = 1.0
    out[np.isin(arr, [2.0, 3.0, 4.0])] = 0.0
    return out


def _decode_cholcheck(arr: np.ndarray) -> np.ndarray:
    """Map CDC _CHOLCHK/_CHOLCH1/2/3: 1=checked <5y -> 1, 2/3=>5y or never -> 0, 9 -> NaN."""
    out = np.full(len(arr), np.nan, dtype=np.float32)
    out[arr == 1.0] = 1.0
    out[np.isin(arr, [2.0, 3.0])] = 0.0
    return out


def _decode_inverted_1_2(arr: np.ndarray) -> np.ndarray:
    """Map inverted CDC calculated flags (e.g., _RFDRHV*): 2=Yes -> 1, 1=No -> 0, 9 -> NaN."""
    out = np.full(len(arr), np.nan, dtype=np.float32)
    out[arr == 2.0] = 1.0
    out[arr == 1.0] = 0.0
    return out


def _decode_sex(arr: np.ndarray) -> np.ndarray:
    """Map CDC SEX/SEXVAR/_SEX: 1=Male -> 1, 2=Female -> 0, 7/9 -> NaN."""
    out = np.full(len(arr), np.nan, dtype=np.float32)
    out[arr == 1.0] = 1.0
    out[arr == 2.0] = 0.0
    return out


def _decode_days_30(arr: np.ndarray) -> np.ndarray:
    """Map CDC 30-day counts (PHYSHLTH/MENTHLTH/POORHLTH): 88->0, valid [0,30], else NaN."""
    out = np.full(len(arr), np.nan, dtype=np.float32)
    out[arr == 88.0] = 0.0
    valid = (arr >= 0.0) & (arr <= 30.0)
    out[valid] = arr[valid].astype(np.float32)
    return out


def _decode_range(
    arr: np.ndarray,
    lo: float,
    hi: float,
    scale: float = 1.0,
    sentinel_zero: float | None = None,
) -> np.ndarray:
    """Scale numeric column and keep only values inside physiological/codebook [lo, hi]."""
    scaled = arr * scale
    out = np.full(len(arr), np.nan, dtype=np.float32)
    if sentinel_zero is not None:
        out[arr == sentinel_zero] = 0.0
    valid = (scaled >= lo) & (scaled <= hi)
    out[valid] = scaled[valid].astype(np.float32)
    return out


def _decode_ordinal(arr: np.ndarray, valid_max: int) -> np.ndarray:
    """Keep integer ordinal codes inside [1, valid_max], else NaN."""
    out = np.full(len(arr), np.nan, dtype=np.float32)
    valid = np.isfinite(arr) & (arr >= 1.0) & (arr <= float(valid_max))
    out[valid] = np.rint(arr[valid]).astype(np.float32)
    return out


def _decode_heart_disease(mi: np.ndarray, chd: np.ndarray) -> np.ndarray:
    """Combine CVDINFR4 (MI) and CVDCRHD4 (CHD): 1 if either Yes, 0 if both No, else NaN."""
    out = np.full(len(mi), np.nan, dtype=np.float32)
    either_yes = (mi == 1.0) | (chd == 1.0)
    both_no = (mi == 2.0) & (chd == 2.0)
    out[both_no] = 0.0
    out[either_yes] = 1.0
    return out


def _decode_intake(bin_arr: np.ndarray, sum_arr: np.ndarray, has_bin: bool) -> np.ndarray:
    """Decode _FRTLT1*/_VEGLT1* (1->1, 2->0), falling back to _FRUTSUM/_VEGESUM >= 100."""
    if has_bin:
        return _decode_binary_1_2(bin_arr)
    out = np.full(len(sum_arr), np.nan, dtype=np.float32)
    valid = np.isfinite(sum_arr) & (sum_arr >= 0.0) & (sum_arr < 9000.0)
    out[valid] = (sum_arr[valid] >= 100.0).astype(np.float32)
    return out


def _decode_income(arr: np.ndarray, src_col: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Return (Income aligned 1..8, Income_raw 1..11) from INCOME2/INCOME3."""
    valid_max = 11 if src_col == "INCOME3" else 8
    raw_inc = _decode_ordinal(arr, valid_max=valid_max)
    aligned = raw_inc.copy()
    aligned[np.isin(aligned, [9.0, 10.0, 11.0])] = 8.0
    return aligned, raw_inc


def harmonize_brfss_chunk(
    chunk: pd.DataFrame,
    year: int,
    row_id_offset: int = 0,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Harmonize one raw BRFSS chunk into canonical units, names, and compact dtypes."""
    n_in = len(chunk)
    target_raw, _ = _get_float_array(chunk, "target")
    y = np.full(n_in, -1, dtype=np.int8)
    is_gest = np.zeros(n_in, dtype=np.int8)

    y[target_raw == 1.0] = 2  # Diabetes
    y[target_raw == 4.0] = 1  # Prediabetes / borderline
    y[target_raw == 3.0] = 0  # No diabetes
    gest_mask = target_raw == 2.0
    y[gest_mask] = 0  # Gestational-only aligned with Teboul convention
    is_gest[gest_mask] = 1

    keep_mask = y >= 0
    drop_stats = {
        "rows_in": int(n_in),
        "rows_dropped_invalid_target": int((~keep_mask).sum()),
        "rows_gestational_only": int(is_gest[keep_mask].sum()),
    }
    if not np.any(keep_mask):
        empty_cols = METADATA_COLS + [TARGET_COL] + HARMONIZED_FEATURE_COLS
        return pd.DataFrame(columns=empty_cols), drop_stats

    sub = chunk.loc[keep_mask]
    raw_ids = (np.arange(n_in, dtype=np.int64) + int(row_id_offset))[keep_mask].astype(np.int32)

    wt_arr, _ = _get_float_array(sub, "weight")
    wt = np.where(np.isfinite(wt_arr) & (wt_arr > 0.0), wt_arr, np.nan).astype(np.float32)

    phys_raw, _ = _get_float_array(sub, "phys_hlth")
    ment_raw, _ = _get_float_array(sub, "ment_hlth")
    poor_raw, _ = _get_float_array(sub, "poor_hlth")
    phys = _decode_days_30(phys_raw)
    ment = _decode_days_30(ment_raw)
    poor = _decode_days_30(poor_raw)
    # CDC skip pattern: POORHLTH is not asked when both PHYSHLTH=0 and MENTHLTH=0.
    skip_zero = np.isnan(poor) & (phys == 0.0) & (ment == 0.0)
    poor[skip_zero] = 0.0

    mi_raw, _ = _get_float_array(sub, "mi")
    chd_raw, _ = _get_float_array(sub, "chd")
    fr_bin, fr_bin_col = _get_float_array(sub, "fruits_bin")
    fr_sum, _ = _get_float_array(sub, "fruits_sum")
    vg_bin, vg_bin_col = _get_float_array(sub, "veggies_bin")
    vg_sum, _ = _get_float_array(sub, "veggies_sum")
    inc_arr, inc_col = _get_float_array(sub, "income")
    income_aligned, income_raw = _decode_income(inc_arr, inc_col)

    out: dict[str, np.ndarray] = {
        "survey_year": np.full(len(sub), int(year), dtype=np.int16),
        "raw_row_id": raw_ids,
        "survey_weight": wt,
        "is_gestational_only": is_gest[keep_mask],
        TARGET_COL: y[keep_mask],
        # Core 21 (Track A compatible schema & polarity)
        "HighBP": _decode_bphigh(_get_float_array(sub, "high_bp")[0]),
        "HighChol": _decode_binary_1_2(_get_float_array(sub, "high_chol")[0]),
        "CholCheck": _decode_cholcheck(_get_float_array(sub, "chol_check")[0]),
        "BMI": _decode_range(_get_float_array(sub, "bmi5")[0], lo=12.0, hi=70.0, scale=0.01),
        "Smoker": _decode_binary_1_2(_get_float_array(sub, "smoker")[0]),
        "Stroke": _decode_binary_1_2(_get_float_array(sub, "stroke")[0]),
        "HeartDiseaseorAttack": _decode_heart_disease(mi_raw, chd_raw),
        "PhysActivity": _decode_binary_1_2(_get_float_array(sub, "phys_act")[0]),
        "Fruits": _decode_intake(fr_bin, fr_sum, has_bin=fr_bin_col is not None),
        "Veggies": _decode_intake(vg_bin, vg_sum, has_bin=vg_bin_col is not None),
        "HvyAlcoholConsump": _decode_inverted_1_2(_get_float_array(sub, "hvy_alc")[0]),
        "AnyHealthcare": _decode_binary_1_2(_get_float_array(sub, "healthcare")[0]),
        "NoDocbcCost": _decode_binary_1_2(_get_float_array(sub, "medcost")[0]),
        "GenHlth": _decode_ordinal(_get_float_array(sub, "gen_hlth")[0], valid_max=5),
        "MentHlth": ment,
        "PhysHlth": phys,
        "DiffWalk": _decode_binary_1_2(_get_float_array(sub, "diff_walk")[0]),
        "Sex": _decode_sex(_get_float_array(sub, "sex")[0]),
        "Age": _decode_ordinal(_get_float_array(sub, "age")[0], valid_max=13),
        "Education": _decode_ordinal(_get_float_array(sub, "education")[0], valid_max=6),
        "Income": income_aligned,
        # Tier 1A (low reverse-causality risk)
        "Height_cm": _decode_range(_get_float_array(sub, "height_cm")[0], lo=91.0, hi=244.0),
        "Weight_kg": _decode_range(
            _get_float_array(sub, "weight_kg3")[0], lo=23.0, hi=295.0, scale=0.01
        ),
        "SleepHours": _decode_range(_get_float_array(sub, "sleep")[0], lo=1.0, hi=24.0),
        "Race": _decode_ordinal(_get_float_array(sub, "race")[0], valid_max=8),
        "Marital": _decode_ordinal(_get_float_array(sub, "marital")[0], valid_max=6),
        "Employment": _decode_ordinal(_get_float_array(sub, "employ")[0], valid_max=8),
        "RentHome": _decode_ordinal(_get_float_array(sub, "rent_home")[0], valid_max=3),
        "Veteran": _decode_binary_1_2(_get_float_array(sub, "veteran")[0]),
        "Children": _decode_range(
            _get_float_array(sub, "children")[0], lo=0.0, hi=30.0, sentinel_zero=88.0
        ),
        "UseSmokelessTobacco": _decode_ordinal(_get_float_array(sub, "usenow")[0], valid_max=3),
        "PhysActivityIndex": _decode_binary_1_2(_get_float_array(sub, "pa_index")[0]),
        "DrinkAny30d": _decode_binary_1_2(_get_float_array(sub, "drink_any")[0]),
        "Income_raw": income_raw,
        # Tier 1B (concurrent functional status — sensitivity tier)
        "PoorHlth": poor,
        "DiffConcentrate": _decode_binary_1_2(_get_float_array(sub, "decide")[0]),
        "DiffDress": _decode_binary_1_2(_get_float_array(sub, "diff_dres")[0]),
        "DiffAlone": _decode_binary_1_2(_get_float_array(sub, "diff_alon")[0]),
        # Tier 2A (general comorbidities)
        "Arthritis": _decode_binary_1_2(_get_float_array(sub, "arthritis")[0]),
        "Asthma": _decode_binary_1_2(_get_float_array(sub, "asthma")[0]),
        "Depression": _decode_binary_1_2(_get_float_array(sub, "depression")[0]),
        "COPD": _decode_binary_1_2(_get_float_array(sub, "copd")[0]),
        "SkinCancer": _decode_binary_1_2(_get_float_array(sub, "skin_cancer")[0]),
        "OtherCancer": _decode_binary_1_2(_get_float_array(sub, "other_cancer")[0]),
        # Tier 2B (high reverse-causality risk — sensitivity only)
        "KidneyDisease": _decode_binary_1_2(_get_float_array(sub, "kidney")[0]),
    }

    df_out = pd.DataFrame(out)
    assert_no_denylist_columns(list(df_out.columns))
    return df_out, drop_stats


# --------------------------------------------------------------------------- audit & dedup
def flag_label_conflicts(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = HARMONIZED_FEATURE_COLS,
    target_col: str = TARGET_COL,
) -> tuple[np.ndarray, int, int]:
    """Identify rows sharing identical feature vectors with conflicting target labels.

    Uses a fast 64-bit pandas row hash pre-filter and exact column verification only on
    colliding buckets to stay memory-efficient at >2M rows.
    """
    feat_list = list(feature_cols)
    feat_hash = pd.util.hash_pandas_object(df[feat_list], index=False).to_numpy(dtype=np.uint64)
    y_vals = df[target_col].to_numpy(dtype=np.int8)

    hash_df = pd.DataFrame({"h": feat_hash, "y": y_vals})
    y_nunique = hash_df.groupby("h", sort=False)["y"].nunique()
    cand_hashes = y_nunique[y_nunique > 1].index

    conflict_mask = np.zeros(len(df), dtype=bool)
    n_groups = 0
    if len(cand_hashes) > 0:
        cand_pos = np.flatnonzero(np.isin(feat_hash, cand_hashes))
        sub = df.iloc[cand_pos]
        grp = sub.groupby(feat_list, dropna=False, sort=False, observed=True)[target_col]
        n_uni = grp.transform("nunique").to_numpy()
        local_conflict = n_uni > 1
        conflict_mask[cand_pos[local_conflict]] = True
        if np.any(local_conflict):
            n_groups = int(
                sub.loc[local_conflict]
                .groupby(feat_list, dropna=False, sort=False, observed=True)
                .ngroups
            )
    return conflict_mask, n_groups, int(conflict_mask.sum())


def deduplicate_harmonized(
    df: pd.DataFrame,
    feature_cols: Sequence[str] = HARMONIZED_FEATURE_COLS,
    target_col: str = TARGET_COL,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Drop exact duplicates on (features + target) using fast hash + exact verification."""
    subset = list(feature_cols) + [target_col]
    row_hash = pd.util.hash_pandas_object(df[subset], index=False).to_numpy(dtype=np.uint64)

    # First mark candidate hash collisions; only run exact DataFrame.duplicated on them.
    counts = pd.Series(row_hash).value_counts()
    dup_hashes = counts[counts > 1].index
    dup_mask = np.zeros(len(df), dtype=bool)
    if len(dup_hashes) > 0:
        cand_pos = np.flatnonzero(np.isin(row_hash, dup_hashes))
        sub_dup = df.iloc[cand_pos].duplicated(subset=subset, keep="first").to_numpy(dtype=bool)
        dup_mask[cand_pos[sub_dup]] = True

    dup_by_class = {
        str(c): int((dup_mask & (df[target_col].to_numpy() == c)).sum()) for c in CLASS_IDS
    }
    stats = {
        "rows_before": len(df),
        "exact_duplicates_dropped": int(dup_mask.sum()),
        "exact_duplicates_by_class": dup_by_class,
        "rows_after": int((~dup_mask).sum()),
    }
    return df.loc[~dup_mask].reset_index(drop=True), stats


def _compute_anthropometry_audit(df: pd.DataFrame) -> dict[str, Any]:
    both = df[["Height_cm", "Weight_kg", "BMI"]].dropna()
    if both.empty:
        return {"n_checked": 0, "pct_within_0_5": None}
    bmi_derived = both["Weight_kg"] / np.square(both["Height_cm"] / 100.0)
    abs_err = np.abs(bmi_derived - both["BMI"])
    return {
        "n_checked": len(both),
        "pct_within_0_5": round(float((abs_err < 0.5).mean() * 100.0), 4),
        "max_abs_err": round(float(abs_err.max()), 4),
    }


def _compute_polarity_audit(df: pd.DataFrame) -> dict[str, Any]:
    is_d2 = df[TARGET_COL].to_numpy() == 2

    def _rate(mask: np.ndarray) -> float | None:
        return round(float(is_d2[mask].mean()), 6) if np.any(mask) else None

    bp = df["HighBP"].to_numpy()
    gh = df["GenHlth"].to_numpy()
    age = df["Age"].to_numpy()
    pa = df["PhysActivity"].to_numpy()

    r_bp1, r_bp0 = _rate(bp == 1.0), _rate(bp == 0.0)
    r_gh5, r_gh1 = _rate(gh == 5.0), _rate(gh == 1.0)
    r_age13, r_age1 = _rate(age == 13.0), _rate(age == 1.0)
    r_pa1, r_pa0 = _rate(pa == 1.0), _rate(pa == 0.0)

    passed = bool(
        (r_bp1 is not None and r_bp0 is not None and r_bp1 > r_bp0)
        and (r_gh5 is not None and r_gh1 is not None and r_gh5 > r_gh1)
        and (r_age13 is not None and r_age1 is not None and r_age13 > r_age1)
        and (r_pa1 is not None and r_pa0 is not None and r_pa1 < r_pa0)
    )
    return {
        "passed": passed,
        "p_d2_highbp_1_vs_0": [r_bp1, r_bp0],
        "p_d2_genhlth_5_vs_1": [r_gh5, r_gh1],
        "p_d2_age_13_vs_1": [r_age13, r_age1],
        "p_d2_physact_1_vs_0": [r_pa1, r_pa0],
    }


def _write_parquet_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        df.to_parquet(tmp, index=False, compression="zstd")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


# --------------------------------------------------------------------------- streaming runner
def _resolve_raw_path(year: int, raw_dir: Path) -> tuple[Path, str]:
    if year == 2015:
        return raw_dir / "2015.csv", "csv"
    return raw_dir / "brfss" / str(year) / f"LLCP{year}.XPT", "xport"


def process_brfss_year(
    year: int,
    raw_dir: Path = DATA_RAW_DIR,
    out_dir: Path = DATA_PROCESSED_DIR / "brfss_staging",
    chunksize: int = 50_000,
    deduplicate: bool = True,
) -> dict[str, Any]:
    """Stream one BRFSS year, harmonize columns/units, deduplicate, audit, and save Parquet."""
    if year not in SUPPORTED_STAGING_YEARS:
        raise ValueError(f"Unsupported year {year}. Supported: {sorted(SUPPORTED_STAGING_YEARS)}")

    raw_path, fmt = _resolve_raw_path(year, raw_dir)
    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw BRFSS file for {year} not found at {raw_path}")

    chunks: list[pd.DataFrame] = []
    rows_in = 0
    rows_dropped_target = 0
    rows_gest = 0

    if fmt == "csv":
        available = pd.read_csv(raw_path, nrows=0).columns.tolist()
        usecols = [c for c in available if c in ALL_CANDIDATE_RAW_COLS]
        reader = pd.read_csv(raw_path, usecols=usecols, chunksize=chunksize, low_memory=False)
        for raw_chunk in reader:
            clean, stats = harmonize_brfss_chunk(raw_chunk, year=year, row_id_offset=rows_in)
            rows_in += stats["rows_in"]
            rows_dropped_target += stats["rows_dropped_invalid_target"]
            rows_gest += stats["rows_gestational_only"]
            if not clean.empty:
                chunks.append(clean)
    else:
        with pd.read_sas(raw_path, format="xport", encoding="infer", chunksize=chunksize) as reader:
            for raw_chunk in reader:
                keep_cols = [c for c in raw_chunk.columns if c in ALL_CANDIDATE_RAW_COLS]
                clean, stats = harmonize_brfss_chunk(
                    raw_chunk[keep_cols], year=year, row_id_offset=rows_in
                )
                rows_in += stats["rows_in"]
                rows_dropped_target += stats["rows_dropped_invalid_target"]
                rows_gest += stats["rows_gestational_only"]
                if not clean.empty:
                    chunks.append(clean)

    df = pd.concat(chunks, ignore_index=True)
    del chunks

    dedup_stats: dict[str, Any] = {
        "rows_before": len(df),
        "exact_duplicates_dropped": 0,
        "exact_duplicates_by_class": {str(c): 0 for c in CLASS_IDS},
        "rows_after": len(df),
    }
    if deduplicate:
        df, dedup_stats = deduplicate_harmonized(df)

    conflict_mask, n_conflict_groups, n_conflict_rows = flag_label_conflicts(df)
    df["is_label_conflict"] = conflict_mask

    # Normalize survey weights to mean=1.0 within each year for safe multi-year pooling.
    wt = df["survey_weight"].to_numpy(dtype=np.float64)
    pos_wt = np.isfinite(wt) & (wt > 0.0)
    wt_mean = float(wt[pos_wt].mean()) if np.any(pos_wt) else 1.0
    wt_norm = np.where(pos_wt, wt / wt_mean, np.nan).astype(np.float32)
    df["survey_weight_norm"] = wt_norm

    assert_no_denylist_columns(list(df.columns))

    out_path = out_dir / f"brfss_{year}.parquet"
    _write_parquet_atomic(df, out_path)

    class_counts = {str(c): int((df[TARGET_COL] == c).sum()) for c in CLASS_IDS}
    missing_pct = {
        col: round(float(df[col].isna().mean() * 100.0), 3) for col in HARMONIZED_FEATURE_COLS
    }
    absent_core21 = [c for c in CORE_21_COLS if missing_pct[c] == 100.0]

    return {
        "year": int(year),
        "raw_file": to_repo_relative(raw_path),
        "output_file": to_repo_relative(out_path),
        "output_size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "rows_in": int(rows_in),
        "rows_dropped_invalid_target": int(rows_dropped_target),
        "rows_gestational_only_kept_as_0": int(rows_gest),
        "deduplication": dedup_stats,
        "conflict_groups": int(n_conflict_groups),
        "conflict_rows": int(n_conflict_rows),
        "class_counts": class_counts,
        "absent_core21_cols": absent_core21,
        "anthropometry": _compute_anthropometry_audit(df),
        "polarity": _compute_polarity_audit(df),
        "missing_pct": missing_pct,
    }


def build_extended_clean_dataset(
    staging_dir: Path = DATA_PROCESSED_DIR / "brfss_staging",
    years: Sequence[int] = EXTENDED_DEFAULT_YEARS,
    deduplicate: bool = True,
) -> dict[str, Any]:
    """Merge non-overlapping staged BRFSS years into one clean, cross-year deduplicated Parquet.

    Explicitly rejects ``2015`` (Track A/B1) and ``2021`` (Track B2) to preserve track isolation.
    """
    req_years = sorted(int(y) for y in years)
    overlap = sorted(set(req_years) & OVERLAP_TRACK_YEARS)
    if overlap:
        raise ValueError(
            f"Years {overlap} overlap existing tracks (2015=Track A/B1, 2021=Track B2) "
            "and must not be merged into brfss_extended_clean.parquet."
        )

    frames = []
    for y in req_years:
        p = staging_dir / f"brfss_{y}.parquet"
        if not p.is_file():
            raise FileNotFoundError(f"Staged Parquet missing for {y}: {p}")
        frames.append(pd.read_parquet(p))

    df = pd.concat(frames, ignore_index=True)
    del frames

    dedup_stats: dict[str, Any] = {
        "rows_before": len(df),
        "exact_duplicates_dropped": 0,
        "exact_duplicates_by_class": {str(c): 0 for c in CLASS_IDS},
        "rows_after": len(df),
    }
    if deduplicate:
        df, dedup_stats = deduplicate_harmonized(df)

    conflict_mask, n_conflict_groups, n_conflict_rows = flag_label_conflicts(df)
    df["is_label_conflict"] = conflict_mask

    assert_no_denylist_columns(list(df.columns))

    out_path = staging_dir / "brfss_extended_clean.parquet"
    _write_parquet_atomic(df, out_path)

    # Identify core-21 features present (not 100% NaN) in every included year.
    universal_core: list[str] = []
    for col in CORE_21_COLS:
        per_year_present = df.groupby("survey_year")[col].apply(lambda s: bool(s.notna().any()))
        if bool(per_year_present.all()):
            universal_core.append(col)

    class_counts = {str(c): int((df[TARGET_COL] == c).sum()) for c in CLASS_IDS}
    year_counts = {str(y): int((df["survey_year"] == y).sum()) for y in req_years}

    return {
        "years": req_years,
        "output_file": to_repo_relative(out_path),
        "output_size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "deduplication": dedup_stats,
        "conflict_groups": int(n_conflict_groups),
        "conflict_rows": int(n_conflict_rows),
        "rows_by_year": year_counts,
        "class_counts": class_counts,
        "universal_core_cols": universal_core,
        "universal_core_count": len(universal_core),
        "missing_pct_overall": {
            col: round(float(df[col].isna().mean() * 100.0), 3) for col in HARMONIZED_FEATURE_COLS
        },
        "polarity": _compute_polarity_audit(df),
    }


def run_staging_pipeline(
    years: Sequence[int] = DEFAULT_STAGING_YEARS,
    raw_dir: Path = DATA_RAW_DIR,
    out_dir: Path = DATA_PROCESSED_DIR / "brfss_staging",
    audit_path: Path = REPORTS_DIR / "v2" / "brfss_staging_audit.json",
    chunksize: int = 50_000,
    deduplicate: bool = True,
    build_merged: bool = True,
) -> dict[str, Any]:
    """Run full Step-1 staging pipeline across requested years and write JSON audit."""
    year_audits: dict[str, Any] = {}
    for year in sorted(int(y) for y in years):
        print(f"[staging] Processing BRFSS {year} (chunksize={chunksize}, dedup={deduplicate})...")
        audit = process_brfss_year(
            year=year,
            raw_dir=raw_dir,
            out_dir=out_dir,
            chunksize=chunksize,
            deduplicate=deduplicate,
        )
        year_audits[str(year)] = audit
        print(
            f"  -> {audit['deduplication']['rows_after']:,} rows "
            f"(dropped target={audit['rows_dropped_invalid_target']:,}, "
            f"exact_dups={audit['deduplication']['exact_duplicates_dropped']:,}, "
            f"conflicts={audit['conflict_rows']:,}), "
            f"size={audit['output_size_mb']:.1f} MB, "
            f"anthro_ok={audit['anthropometry']['pct_within_0_5']}%, "
            f"polarity={audit['polarity']['passed']}"
        )

    merged_audit: dict[str, Any] | None = None
    extended_years = [int(y) for y in years if int(y) not in OVERLAP_TRACK_YEARS]
    if build_merged and extended_years:
        print(f"[staging] Merging non-overlapping extended years {extended_years}...")
        merged_audit = build_extended_clean_dataset(
            staging_dir=out_dir,
            years=extended_years,
            deduplicate=deduplicate,
        )
        print(
            f"  -> brfss_extended_clean.parquet: {merged_audit['deduplication']['rows_after']:,} rows "
            f"(cross-year exact_dups={merged_audit['deduplication']['exact_duplicates_dropped']:,}, "
            f"conflicts={merged_audit['conflict_rows']:,}), "
            f"size={merged_audit['output_size_mb']:.1f} MB, "
            f"universal_core={merged_audit['universal_core_count']}/21, "
            f"polarity={merged_audit['polarity']['passed']}"
        )

    full_audit = {
        "schema_version": "1.0.0",
        "deduplicate": bool(deduplicate),
        "harmonized_feature_count": len(HARMONIZED_FEATURE_COLS),
        "harmonized_features": list(HARMONIZED_FEATURE_COLS),
        "years": year_audits,
        "extended_merged": merged_audit,
    }
    _write_json_atomic(full_audit, audit_path)
    print(f"[staging] Audit written to {audit_path}")
    return full_audit


# --------------------------------------------------------------------------- pure-Python Gold ETL
UNIVERSAL_KMEANS_COLS: list[str] = [
    "HighBP",
    "HighChol",
    "CholCheck",
    "BMI",
    "Smoker",
    "Stroke",
    "HeartDiseaseorAttack",
    "PhysActivity",
    "HvyAlcoholConsump",
    "AnyHealthcare",
    "NoDocbcCost",
    "GenHlth",
    "MentHlth",
    "PhysHlth",
    "Sex",
    "Age",
    "Education",
    "Income",
]

PSI_FEATURES: list[str] = [
    "Age",
    "GenHlth",
    "HighBP",
    "HighChol",
    "Income",
    "Sex",
    "PhysActivity",
    "BMI",
]


def _compute_psi_from_counts(
    base_counts: dict[str, float],
    curr_counts: dict[str, float],
    eps: float = 1e-6,
) -> float:
    keys = sorted(set(base_counts) | set(curr_counts))
    base_total = sum(base_counts.values())
    curr_total = sum(curr_counts.values())
    if base_total <= 0 or curr_total <= 0:
        return float("nan")
    psi = 0.0
    for k in keys:
        p = max(base_counts.get(k, 0.0) / base_total, eps)
        q = max(curr_counts.get(k, 0.0) / curr_total, eps)
        psi += (q - p) * math.log(q / p)
    return float(psi)


def _compute_yearly_class_distribution_pandas(df: pd.DataFrame) -> pd.DataFrame:
    work = df[["survey_year", TARGET_COL]].copy()
    work["w"] = df["survey_weight_norm"].fillna(0.0).astype(np.float64)
    grouped = work.groupby(["survey_year", TARGET_COL], sort=True).agg(
        n_rows=("w", "size"),
        weighted_rows=("w", "sum"),
    )
    grouped = grouped.reset_index()

    rows: list[dict[str, Any]] = []
    for year, grp in grouped.groupby("survey_year"):
        total = float(grp["n_rows"].sum())
        w_total = float(grp["weighted_rows"].sum())
        entry: dict[str, Any] = {"survey_year": int(year), "total_rows": int(total)}
        for c in (0, 1, 2):
            sub = grp[grp[TARGET_COL] == c]
            n_c = float(sub["n_rows"].sum())
            w_c = float(sub["weighted_rows"].sum())
            entry[f"n_class_{c}"] = int(n_c)
            entry[f"pct_class_{c}_unweighted"] = round(100.0 * n_c / total, 4) if total else 0.0
            entry[f"pct_class_{c}_weighted"] = round(100.0 * w_c / w_total, 4) if w_total else 0.0
        rows.append(entry)
    return pd.DataFrame(rows).sort_values("survey_year").reset_index(drop=True)


def _compute_yearly_missingness_pandas(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for year, grp in df.groupby("survey_year", sort=True):
        entry: dict[str, Any] = {"survey_year": int(year)}
        for col in HARMONIZED_FEATURE_COLS:
            entry[col] = round(float(grp[col].isna().mean() * 100.0), 3)
        rows.append(entry)
    return pd.DataFrame(rows).sort_values("survey_year").reset_index(drop=True)


def _compute_temporal_psi_pandas(df: pd.DataFrame, years: Sequence[int]) -> pd.DataFrame:
    if 2023 not in years:
        return pd.DataFrame()
    pairs = [(b, 2023) for b in (2011, 2017) if b in years]
    if not pairs:
        return pd.DataFrame()

    yr_series = df["survey_year"]
    bmi_arr = df["BMI"].to_numpy(dtype=np.float64)
    bmi_bins = np.full(len(df), "MISSING", dtype=object)
    valid_bmi = np.isfinite(bmi_arr)
    bmi_bins[valid_bmi & (bmi_arr < 18.5)] = "under"
    bmi_bins[valid_bmi & (bmi_arr >= 18.5) & (bmi_arr < 25.0)] = "normal"
    bmi_bins[valid_bmi & (bmi_arr >= 25.0) & (bmi_arr < 30.0)] = "overweight"
    bmi_bins[valid_bmi & (bmi_arr >= 30.0) & (bmi_arr < 35.0)] = "obese_1"
    bmi_bins[valid_bmi & (bmi_arr >= 35.0) & (bmi_arr < 40.0)] = "obese_2"
    bmi_bins[valid_bmi & (bmi_arr >= 40.0)] = "obese_3"

    rows: list[dict[str, Any]] = []
    for feat in PSI_FEATURES:
        if feat == "BMI":
            buckets = pd.Series(bmi_bins, index=df.index)
        else:
            buckets = df[feat].astype(str).where(df[feat].notna(), "MISSING")
        ct = pd.crosstab(yr_series, buckets)
        by_year = {int(y): ct.loc[y].astype(float).to_dict() for y in ct.index}
        for base_y, curr_y in pairs:
            psi = _compute_psi_from_counts(by_year.get(base_y, {}), by_year.get(curr_y, {}))
            severity = "low" if psi < 0.1 else ("moderate" if psi < 0.25 else "high")
            rows.append(
                {
                    "feature": feat,
                    "base_year": base_y,
                    "target_year": curr_y,
                    "psi": round(psi, 6),
                    "shift_severity": severity,
                }
            )
    return pd.DataFrame(rows)


def _write_partitioned_gold_parquet_pandas(df: pd.DataFrame, out_dir: Path) -> Path:
    gold_root = out_dir / "brfss_gold_partitioned"
    tmp_root = out_dir / "brfss_gold_partitioned.tmp"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    try:
        for year, grp in df.groupby("survey_year", sort=True):
            part_dir = tmp_root / f"survey_year={int(year)}"
            part_dir.mkdir(parents=True, exist_ok=True)
            grp.drop(columns=["survey_year"]).to_parquet(
                part_dir / "part-0.parquet", index=False, compression="zstd"
            )
        if gold_root.exists():
            shutil.rmtree(gold_root)
        os.replace(tmp_root, gold_root)
    finally:
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
    return gold_root


def _run_kmeans_pandas(
    df: pd.DataFrame, k: int = 6, random_state: int = RANDOM_STATE
) -> pd.DataFrame:
    """Fit full-scale MiniBatchKMeans strictly without Diabetes_012, then profile post-hoc."""
    X_raw = df[UNIVERSAL_KMEANS_COLS].to_numpy(dtype=np.float32)
    X_imp = SimpleImputer(strategy="median").fit_transform(X_raw)
    X_scaled = StandardScaler().fit_transform(X_imp)

    km = MiniBatchKMeans(
        n_clusters=k,
        batch_size=16_384,
        n_init=10,
        max_iter=100,
        random_state=random_state,
    )
    labels = km.fit_predict(X_scaled)
    total = float(len(df))
    y_vals = df[TARGET_COL].to_numpy(dtype=np.int8)

    rows: list[dict[str, Any]] = []
    for cid in range(k):
        m = labels == cid
        size = int(m.sum())
        if size == 0:
            continue
        sub = df.loc[m]
        yc = y_vals[m]
        rows.append(
            {
                "cluster_id": cid,
                "size": size,
                "pct_total": round(100.0 * size / total, 2),
                "mean_BMI": round(float(sub["BMI"].mean()), 2),
                "mean_Age": round(float(sub["Age"].mean()), 2),
                "mean_GenHlth": round(float(sub["GenHlth"].mean()), 2),
                "pct_HighBP": round(float(sub["HighBP"].mean() * 100.0), 2),
                "pct_HighChol": round(float(sub["HighChol"].mean() * 100.0), 2),
                "pct_no_diabetes": round(float((yc == 0).mean() * 100.0), 2),
                "pct_prediabetes": round(float((yc == 1).mean() * 100.0), 2),
                "pct_diabetes": round(float((yc == 2).mean() * 100.0), 2),
                "pct_at_risk": round(float(np.isin(yc, [1, 2]).mean() * 100.0), 2),
            }
        )
    return pd.DataFrame(rows).sort_values("pct_at_risk").reset_index(drop=True)


def _run_exact_rules_pandas(
    df: pd.DataFrame,
    min_support: float = 0.002,
    min_confidence: float = 0.025,
) -> pd.DataFrame:
    """Exact bitmask association rule mining matching Spark FPGrowth items (1-to-3 antecedents)."""
    n_rows = len(df)
    if n_rows == 0:
        return pd.DataFrame(
            columns=[
                "antecedent_str",
                "consequent_str",
                "support",
                "confidence",
                "lift",
                "consequent_base_rate",
            ]
        )

    bmi = df["BMI"].to_numpy(dtype=np.float32)
    age = df["Age"].to_numpy(dtype=np.float32)
    gh = df["GenHlth"].to_numpy(dtype=np.float32)
    y = df[TARGET_COL].to_numpy(dtype=np.int8)

    antecedent_defs: list[tuple[str, np.ndarray]] = [
        ("HighBP=1", df["HighBP"].to_numpy(dtype=np.float32) == 1.0),
        ("HighChol=1", df["HighChol"].to_numpy(dtype=np.float32) == 1.0),
        ("BMI_Obese", bmi >= 30.0),
        ("BMI_Overweight", (bmi >= 25.0) & (bmi < 30.0)),
        ("Age_65plus", age >= 10.0),
        ("Age_40_64", (age >= 5.0) & (age <= 9.0)),
        ("GenHlth_Poor", gh >= 4.0),
        ("GenHlth_Fair", gh == 3.0),
        ("NoPhysActivity", df["PhysActivity"].to_numpy(dtype=np.float32) == 0.0),
        ("HeartDisease=1", df["HeartDiseaseorAttack"].to_numpy(dtype=np.float32) == 1.0),
        ("KidneyDisease=1", df["KidneyDisease"].to_numpy(dtype=np.float32) == 1.0),
        ("LowIncome", df["Income"].to_numpy(dtype=np.float32) <= 3.0),
    ]
    consequent_defs: list[tuple[str, np.ndarray]] = [
        ("Diabetes=1", y == 1),
        ("Diabetes=2", y == 2),
    ]

    n_ant = len(antecedent_defs)
    n_items = n_ant + len(consequent_defs)
    bits = np.zeros(n_rows, dtype=np.int32)
    for i, (_, mask) in enumerate(antecedent_defs):
        bits |= mask.astype(np.int32) << i
    for j, (_, mask) in enumerate(consequent_defs):
        bits |= mask.astype(np.int32) << (n_ant + j)

    counts = np.bincount(bits, minlength=1 << n_items)
    all_masks = np.arange(1 << n_items, dtype=np.int32)

    base_rates = {name: float(mask.sum()) / n_rows for name, mask in consequent_defs}
    rules: list[dict[str, Any]] = []

    for j, (cons_name, _) in enumerate(consequent_defs):
        c_bit = 1 << (n_ant + j)
        base_rate = base_rates[cons_name]
        if base_rate <= 0.0:
            continue
        for size in (1, 2, 3):
            for combo in itertools.combinations(range(n_ant), size):
                a_mask = 0
                for idx in combo:
                    a_mask |= 1 << idx
                ac_mask = a_mask | c_bit
                a_cnt = int(counts[(all_masks & a_mask) == a_mask].sum())
                if a_cnt == 0:
                    continue
                ac_cnt = int(counts[(all_masks & ac_mask) == ac_mask].sum())
                sup = ac_cnt / n_rows
                if sup < min_support:
                    continue
                conf = ac_cnt / a_cnt
                if conf < min_confidence:
                    continue
                ant_str = " + ".join(sorted(antecedent_defs[idx][0] for idx in combo))
                rules.append(
                    {
                        "antecedent_str": ant_str,
                        "consequent_str": cons_name,
                        "support": round(sup, 6),
                        "confidence": round(conf, 6),
                        "lift": round(conf / base_rate, 4),
                        "consequent_base_rate": round(base_rate, 6),
                    }
                )

    if not rules:
        return pd.DataFrame(
            columns=[
                "antecedent_str",
                "consequent_str",
                "support",
                "confidence",
                "lift",
                "consequent_base_rate",
            ]
        )

    rules_df = pd.DataFrame(rules).sort_values("lift", ascending=False)
    return (
        rules_df.groupby("consequent_str", group_keys=False)
        .head(25)
        .sort_values(["consequent_str", "lift"], ascending=[False, False])
        .reset_index(drop=True)
    )


def run_python_gold_etl(
    input_dir: str | Path = DATA_PROCESSED_DIR / "brfss_staging",
    output_dir: str | Path = DATA_PROCESSED_DIR / "brfss_spark_gold",
    report_dir: Path = REPORTS_DIR / "v2" / "spark",
    years: Sequence[int] = EXTENDED_DEFAULT_YEARS,
    skip_mllib: bool = False,
) -> dict[str, Any]:
    """Pure-Python fallback for machines without Spark/Java/Hadoop (local paths only)."""
    in_str = str(input_dir).strip()
    out_str = str(output_dir).strip()
    if in_str.startswith("hdfs://") or out_str.startswith("hdfs://"):
        raise ValueError(
            "Pure-Python backend does not support hdfs:// URIs. "
            "Use --backend spark (via spark-submit) for HDFS paths."
        )

    req_years = sorted(int(y) for y in years)
    overlap = sorted(set(req_years) & OVERLAP_TRACK_YEARS)
    if overlap:
        raise ValueError(
            f"Years {overlap} overlap Track A/B1 (2015) or Track B2 (2021) and are excluded."
        )

    in_path = resolve_repo_path(in_str)
    out_path = resolve_repo_path(out_str)
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    print(f"[python-etl] Running pure-Python Gold ETL (no Spark/Java required) | years={req_years}")

    t0 = time.perf_counter()
    frames = []
    for y in req_years:
        p = in_path / f"brfss_{y}.parquet"
        if not p.is_file():
            raise FileNotFoundError(f"Staged Parquet missing for {y}: {p}")
        frames.append(pd.read_parquet(p))
    df = pd.concat(frames, ignore_index=True)
    del frames
    assert_no_denylist_columns(list(df.columns))
    n_before = len(df)
    t_load = time.perf_counter() - t0
    print(f"[python-etl] Loaded {n_before:,} rows across {len(req_years)} years in {t_load:.2f}s")

    t0 = time.perf_counter()
    df, dedup_stats = deduplicate_harmonized(df)
    n_after = len(df)
    n_dups = dedup_stats["exact_duplicates_dropped"]
    conflict_mask, n_conflict_groups, n_conflict_rows = flag_label_conflicts(df)
    df["is_label_conflict"] = conflict_mask
    t_dedup = time.perf_counter() - t0
    print(
        f"[python-etl] Dedup: {n_before:,} -> {n_after:,} (dropped {n_dups:,}), "
        f"conflicts={n_conflict_groups:,} groups / {n_conflict_rows:,} rows in {t_dedup:.2f}s"
    )

    t0 = time.perf_counter()
    cls_df = _compute_yearly_class_distribution_pandas(df)
    miss_df = _compute_yearly_missingness_pandas(df)
    psi_df = _compute_temporal_psi_pandas(df, req_years)
    cls_df.to_csv(report_dir / "yearly_class_distribution.csv", index=False)
    miss_df.to_csv(report_dir / "yearly_missingness.csv", index=False)
    if not psi_df.empty:
        psi_df.to_csv(report_dir / "temporal_psi.csv", index=False)
    t_audit = time.perf_counter() - t0
    print(f"[python-etl] Audits saved to {report_dir} in {t_audit:.2f}s")

    t0 = time.perf_counter()
    gold_root = _write_partitioned_gold_parquet_pandas(df, out_path)
    t_write = time.perf_counter() - t0
    print(f"[python-etl] Wrote partitioned Gold Parquet to {gold_root} in {t_write:.2f}s")

    kmeans_summary: list[dict[str, Any]] | None = None
    rules_count = 0
    t_mllib = 0.0
    if not skip_mllib:
        t0 = time.perf_counter()
        km_df = _run_kmeans_pandas(df, k=6, random_state=RANDOM_STATE)
        km_df.to_csv(report_dir / "spark_kmeans_profiles.csv", index=False)
        kmeans_summary = km_df.to_dict(orient="records")
        print(f"[python-etl] Full-scale MiniBatchKMeans (k=6 on {n_after:,} rows) saved.")

        fp_df = _run_exact_rules_pandas(df, min_support=0.002, min_confidence=0.025)
        fp_df.to_csv(report_dir / "spark_fpgrowth_rules.csv", index=False)
        rules_count = len(fp_df)
        print(f"[python-etl] Exact bitmask rules saved ({rules_count} top rules).")
        t_mllib = time.perf_counter() - t0

    summary: dict[str, Any] = {
        "backend": "python",
        "spark_version": None,
        "master": "local-python",
        "input_uri": to_repo_relative(in_path),
        "gold_output_uri": to_repo_relative(gold_root),
        "years": req_years,
        "rows_before_cross_year_dedup": n_before,
        "rows_after_cross_year_dedup": n_after,
        "cross_year_exact_dups_dropped": n_dups,
        "conflict_groups": n_conflict_groups,
        "conflict_rows": n_conflict_rows,
        "core_21_count": len(CORE_21_COLS),
        "harmonized_feature_count": len(HARMONIZED_FEATURE_COLS),
        "kmeans_profiles": kmeans_summary,
        "fpgrowth_top_rules_saved": rules_count,
        "timings_sec": {
            "load": round(t_load, 2),
            "dedup_and_conflicts": round(t_dedup, 2),
            "audits": round(t_audit, 2),
            "write_gold_parquet": round(t_write, 2),
            "mllib": round(t_mllib, 2),
            "total": round(time.perf_counter() - t_all, 2),
        },
    }
    summary_path = report_dir / "spark_etl_summary.json"
    _write_json_atomic(summary, summary_path)
    print(
        f"[python-etl] Summary written to {summary_path} (total={summary['timings_sec']['total']}s)"
    )
    return summary
