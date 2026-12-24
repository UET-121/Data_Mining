"""NHIS Sample Adult V3 ETL (2019, 2021–2023 Dev -> 2024 Holdout) & BRFSS teacher crosswalk.

Implements PLAN_v3 (Rev 4) §1.3, §3.2, and §3.3:
- Excludes 2020 from primary Dev CV (10,415 unlinked 2019 follow-back adults).
- Uses year-prefixed ``record_group_id = f"{survey_year}_{HHX}"`` and ``strat_year``.
- Enforces exact ``PREGNOW_A`` universe with bounded ``AGEP_A ∈ [50, 85]`` (rejects 97/99).
- Excludes all ``Partial`` crosswalk columns (e.g. ``URBRRL -> URBRRL23``) from primary core
  ``ALLOWED_FEATURES_V3_A``; places them into ``PARTIAL_SENSITIVITY_FEATURES_V3_A``.
- Provides exact 12-feature semantic harmonization for the frozen BRFSS 2011/2013/2017 teacher
  (explicitly omitting ``DiffWalk`` [100% missing in BRFSS 2011] and ``Income/POVRATTC_A``).
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_mining.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, REPORTS_DIR, TARGET_COL
from data_mining.paths import to_repo_relative


def _map_age_to_brfss(age_years: np.ndarray) -> np.ndarray:
    """Map continuous age (18+) to CDC BRFSS ``_AGEG5YR`` 1..13 five-year bins."""
    out = np.full(len(age_years), np.nan, dtype=np.float32)
    valid = np.isfinite(age_years) & (age_years >= 18.0)
    bins = np.floor((age_years[valid] - 15.0) / 5.0)
    out[valid] = np.clip(bins, 1.0, 13.0).astype(np.float32)
    return out


NHIS_V3_DEV_YEARS: tuple[int, ...] = (2019, 2021, 2022, 2023)
NHIS_V3_HOLDOUT_YEAR: int = 2024
NHIS_V3_ALL_YEARS: tuple[int, ...] = (*NHIS_V3_DEV_YEARS, NHIS_V3_HOLDOUT_YEAR)

ALLOWED_FEATURES_V3_A: tuple[str, ...] = (
    "Age",
    "Age_BRFSS_1_13",
    "Sex",
    "BMI",
    "Height_cm",
    "Weight_kg",
    "HighBP",
    "HighChol",
    "GenHlth",
    "HeartDiseaseorAttack",
    "Stroke",
    "Smoker",
    "DiffWalk",
    "DiffWalk_level",
    "Education_4lvl",
    "IncomePIR",
    "AnyHealthcare",
    "NoDocbcCost",
    "Arthritis",
    "Asthma",
    "COPD",
    "Depression",
    "Anxiety",
    "Cancer",
    "Marital",
    "RaceHisp",
    "HYP12M_A",
    "CHL12M_A",
    "HYPDIF_A",
    "RXDG12M_A",
)

PARTIAL_SENSITIVITY_FEATURES_V3_A: tuple[str, ...] = ("URBRRL_partial",)
TEACHER_PROB_FEATURES_V3_A: tuple[str, ...] = ("teacher_p0", "teacher_p1", "teacher_p2")

BRFSS_NHIS_SHARED_12_COLS: tuple[str, ...] = (
    "Age_BRFSS_1_13",
    "Sex",
    "BMI",
    "HighBP",
    "HighChol",
    "GenHlth",
    "HeartDiseaseorAttack",
    "Stroke",
    "Smoker",
    "Education_4lvl",
    "AnyHealthcare",
    "NoDocbcCost",
)

NHIS_V3_METADATA_COLS: tuple[str, ...] = (
    "survey_year",
    "HHX",
    "record_group_id",
    TARGET_COL,
    "is_gestational_only",
    "WTFA_A",
    "w_pooled",
    "PSTRAT",
    "PPSU",
    "strat_year",
    "psu_year",
)

_DENY_PREFIXES: tuple[str, ...] = (
    "dib",
    "diab",
    "predib",
    "gesdib",
)

_DENY_REGEXES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p)
    for p in (
        r"^ins(skip|less|dly)",
        r"^pregnow_a$",
        r"^wtfa",
        r"^pstrat$",
        r"^ppsu$",
        r"^hhx$",
        r"^record_group_id$",
        r"^survey_year$",
        r"^srvy_yr$",
        r"^intv_mon$",
        r"^intv_qrt$",
        r"^is_gestational_only$",
    )
)


def assert_valid_nhis_v3_features(
    feature_cols: Sequence[str],
    allow_teacher: bool = False,
    allow_partial: bool = False,
) -> None:
    """Enforce strict NHIS V3 allowlist (excluding Partial unless requested) plus denylist."""
    allow = set(ALLOWED_FEATURES_V3_A)
    if allow_partial:
        allow.update(PARTIAL_SENSITIVITY_FEATURES_V3_A)
    if allow_teacher:
        allow.update(TEACHER_PROB_FEATURES_V3_A)

    bad: list[str] = []
    for col in feature_cols:
        low = col.lower()
        if any(low.startswith(pref) for pref in _DENY_PREFIXES):
            bad.append(f"{col} (deny-prefix)")
            continue
        if any(rx.search(low) for rx in _DENY_REGEXES):
            bad.append(f"{col} (deny-regex)")
            continue
        if col not in allow:
            bad.append(f"{col} (not in V3-A allowlist)")
    if bad:
        raise ValueError(f"Forbidden/non-allowlisted NHIS V3 features: {bad}")


def _col_float(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)


def _binary_1_2(arr: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float32)
    out[arr == 1.0] = 1.0
    out[arr == 2.0] = 0.0
    return out


def _valid_range(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float32)
    mask = np.isfinite(arr) & (arr >= lo) & (arr <= hi)
    out[mask] = arr[mask].astype(np.float32)
    return out


def _valid_int(arr: np.ndarray, lo: int, hi: int) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float32)
    mask = np.isfinite(arr) & (arr >= float(lo)) & (arr <= float(hi))
    out[mask] = np.rint(arr[mask]).astype(np.float32)
    return out


def _harmonize_nhis_education_4lvl(df: pd.DataFrame, year: int) -> np.ndarray:
    """Map EDUC_A (2019) / EDUCP_A (2021–2024) to shared 4-level scale (1=<HS .. 4=Bachelor+)."""
    col = "EDUC_A" if year <= 2020 and "EDUC_A" in df.columns else "EDUCP_A"
    arr = _col_float(df, col)
    out = np.full(len(arr), np.nan, dtype=np.float32)
    if col == "EDUC_A":
        out[np.isin(arr, [0.0, 1.0, 2.0])] = 1.0  # < High school (never .. 12th no diploma)
        out[np.isin(arr, [3.0, 4.0])] = 2.0  # GED / HS graduate
        out[np.isin(arr, [5.0, 6.0, 7.0])] = 3.0  # Some college / Associate
        out[np.isin(arr, [8.0, 9.0, 10.0, 11.0])] = 4.0  # Bachelor's+
    else:
        out[np.isin(arr, [1.0, 2.0])] = 1.0
        out[np.isin(arr, [3.0, 4.0])] = 2.0
        out[np.isin(arr, [5.0, 6.0, 7.0])] = 3.0
        out[np.isin(arr, [8.0, 9.0, 10.0])] = 4.0
    return out


def _composite_cardio(df: pd.DataFrame) -> np.ndarray:
    chd = _binary_1_2(_col_float(df, "CHDEV_A"))
    mi = _binary_1_2(_col_float(df, "MIEV_A"))
    ang = _binary_1_2(_col_float(df, "ANGEV_A"))
    out = np.full(len(df), np.nan, dtype=np.float32)
    any_yes = (chd == 1.0) | (mi == 1.0) | (ang == 1.0)
    all_no = (chd == 0.0) & (mi == 0.0) & (ang == 0.0)
    out[all_no] = 0.0
    out[any_yes] = 1.0
    return out


def harmonize_nhis_v3_year(df_raw: pd.DataFrame, year: int) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply exact PREGNOW_A universe, target decoding, and strict V3-A harmonization."""
    n_raw = len(df_raw)
    sex_raw = _col_float(df_raw, "SEX_A")
    age_raw = _col_float(df_raw, "AGEP_A")
    preg_raw = _col_float(df_raw, "PREGNOW_A")

    # Step 1: Valid sex & bounded age [18, 85] (rejects 97/99 Ref/DK!)
    valid_sa = (
        np.isin(sex_raw, [1.0, 2.0]) & np.isfinite(age_raw) & (age_raw >= 18.0) & (age_raw <= 85.0)
    )
    dropped_sa = int((~valid_sa).sum())

    # Step 2: PREGNOW_A universe (only females 18-49 asked; males & females 50..85 structural NA)
    fem_18_49 = valid_sa & (sex_raw == 2.0) & (age_raw >= 18.0) & (age_raw <= 49.0)
    preg_yes = fem_18_49 & (preg_raw == 1.0)
    preg_unk = fem_18_49 & (np.isin(preg_raw, [7.0, 8.0, 9.0]) | np.isnan(preg_raw))
    non_preg = valid_sa & ~preg_yes & ~preg_unk

    # Step 3: Target decoding (DIBEV_A / PREDIB_A; never mix GESDIB_A into Diabetes_012!)
    dib = _col_float(df_raw, "DIBEV_A")
    pred = _col_float(df_raw, "PREDIB_A")
    ges = _col_float(df_raw, "GESDIB_A")
    target = np.full(n_raw, -1, dtype=np.int8)
    target[dib == 1.0] = 2
    target[(dib == 2.0) & (pred == 1.0)] = 1
    target[(dib == 2.0) & (pred == 2.0)] = 0
    valid_y = non_preg & (target >= 0)
    dropped_y = int((non_preg & (target < 0)).sum())

    sub = df_raw.loc[valid_y].reset_index(drop=True)
    y = target[valid_y]
    ges_sub = ges[valid_y]
    dib_sub = dib[valid_y]
    pred_sub = pred[valid_y]
    is_gest_only = ((ges_sub == 1.0) & (dib_sub == 2.0) & (pred_sub == 2.0)).astype(np.int8)

    age = _valid_range(_col_float(sub, "AGEP_A"), 18.0, 85.0)
    sex_s = _col_float(sub, "SEX_A")
    sex = np.where(sex_s == 1.0, 1.0, np.where(sex_s == 2.0, 0.0, np.nan)).astype(np.float32)

    height_in = _valid_range(_col_float(sub, "HEIGHTTC_A"), 59.0, 76.0)
    weight_lb = _valid_range(_col_float(sub, "WEIGHTLBTC_A"), 100.0, 299.0)
    bmi = np.where(
        np.isfinite(height_in) & np.isfinite(weight_lb) & (height_in > 0),
        np.clip((weight_lb * 703.0) / (height_in * height_in), 12.0, 70.0),
        np.nan,
    ).astype(np.float32)

    diff_raw = _valid_int(_col_float(sub, "DIFF_A"), 1, 4)
    diff_bin = np.full(len(sub), np.nan, dtype=np.float32)
    diff_bin[np.isin(diff_raw, [1.0, 2.0])] = 0.0
    diff_bin[np.isin(diff_raw, [3.0, 4.0])] = 1.0

    notcov = _col_float(sub, "NOTCOV_A")
    any_hc = np.full(len(sub), np.nan, dtype=np.float32)
    any_hc[notcov == 2.0] = 1.0
    any_hc[notcov == 1.0] = 0.0

    pov = _valid_range(_col_float(sub, "POVRATTC_A"), 0.0, 11.0)
    pov = np.where(np.isfinite(pov), np.minimum(pov, 10.0), np.nan).astype(np.float32)

    hhx = sub["HHX"].astype(str).to_numpy()
    rec_id = np.array([f"{year}_{h}" for h in hhx], dtype=object)
    if len(set(rec_id)) != len(rec_id):
        raise RuntimeError(f"Duplicate within-year record_group_id detected in NHIS {year}")

    pstrat = pd.to_numeric(sub["PSTRAT"], errors="coerce").fillna(-1).astype(int)
    ppsu = pd.to_numeric(sub["PPSU"], errors="coerce").fillna(-1).astype(int)
    strat_yr = np.array([f"{year}_{s}" for s in pstrat], dtype=object)
    psu_yr = np.array([f"{s}_{p}" for s, p in zip(strat_yr, ppsu)], dtype=object)

    # Partial sensitivity column kept cleanly separate from core allowlist
    urb_col = "URBRRL23" if year == 2024 and "URBRRL23" in sub.columns else "URBRRL"
    urb_partial = _valid_int(_col_float(sub, urb_col), 1, 4)

    out = pd.DataFrame(
        {
            "survey_year": np.int16(year),
            "HHX": hhx,
            "record_group_id": rec_id,
            TARGET_COL: y,
            "is_gestational_only": is_gest_only,
            "WTFA_A": _valid_range(_col_float(sub, "WTFA_A"), 0.0, 1e9).astype(np.float64),
            "PSTRAT": pstrat.to_numpy(dtype=np.int32),
            "PPSU": ppsu.to_numpy(dtype=np.int32),
            "strat_year": strat_yr,
            "psu_year": psu_yr,
            "Age": age,
            "Age_BRFSS_1_13": _map_age_to_brfss(age),
            "Sex": sex,
            "BMI": bmi,
            "Height_cm": (height_in * 2.54).astype(np.float32),
            "Weight_kg": (weight_lb * 0.45359237).astype(np.float32),
            "HighBP": _binary_1_2(_col_float(sub, "HYPEV_A")),
            "HighChol": _binary_1_2(_col_float(sub, "CHLEV_A")),
            "GenHlth": _valid_int(_col_float(sub, "PHSTAT_A"), 1, 5),
            "HeartDiseaseorAttack": _composite_cardio(sub),
            "Stroke": _binary_1_2(_col_float(sub, "STREV_A")),
            "Smoker": _binary_1_2(_col_float(sub, "SMKEV_A")),
            "DiffWalk": diff_bin,
            "DiffWalk_level": diff_raw,
            "Education_4lvl": _harmonize_nhis_education_4lvl(sub, year),
            "IncomePIR": pov,
            "AnyHealthcare": any_hc,
            "NoDocbcCost": _binary_1_2(_col_float(sub, "MEDNG12M_A")),
            "Arthritis": _binary_1_2(_col_float(sub, "ARTHEV_A")),
            "Asthma": _binary_1_2(_col_float(sub, "ASEV_A")),
            "COPD": _binary_1_2(_col_float(sub, "COPDEV_A")),
            "Depression": _binary_1_2(_col_float(sub, "DEPEV_A")),
            "Anxiety": _binary_1_2(_col_float(sub, "ANXEV_A")),
            "Cancer": _binary_1_2(_col_float(sub, "CANEV_A")),
            "Marital": _valid_int(_col_float(sub, "MARITAL_A"), 1, 3),
            "RaceHisp": _valid_int(_col_float(sub, "HISPALLP_A"), 1, 7),
            "HYP12M_A": _binary_1_2(_col_float(sub, "HYP12M_A")),
            "CHL12M_A": _binary_1_2(_col_float(sub, "CHL12M_A")),
            "HYPDIF_A": _binary_1_2(_col_float(sub, "HYPDIF_A")),
            "RXDG12M_A": _binary_1_2(_col_float(sub, "RXDG12M_A")),
            "URBRRL_partial": urb_partial,
        }
    )

    vc = {str(c): int((y == c).sum()) for c in (0, 1, 2)}
    stats = {
        "year": year,
        "rows_raw": n_raw,
        "dropped_sex_age": dropped_sa,
        "dropped_pregnant": int(preg_yes.sum()),
        "dropped_preg_unknown": int(preg_unk.sum()),
        "dropped_invalid_target": dropped_y,
        "rows_final": len(out),
        "class_counts": vc,
        "n_gesdib_eq_1_with_c2": int(((ges_sub == 1.0) & (y == 2)).sum()),
        "n_gesdib_eq_1_with_c1": int(((ges_sub == 1.0) & (y == 1)).sum()),
        "n_gestational_only": int(is_gest_only.sum()),
    }
    return out, stats


def harmonize_brfss_for_nhis_teacher(df_brfss: pd.DataFrame) -> pd.DataFrame:
    """Map BRFSS staging columns (2011/2013/2017) onto the 12 exact-semantic teacher features."""
    edu_raw = _col_float(df_brfss, "Education")
    edu4 = np.full(len(df_brfss), np.nan, dtype=np.float32)
    edu4[np.isin(edu_raw, [1.0, 2.0, 3.0])] = 1.0
    edu4[edu_raw == 4.0] = 2.0
    edu4[edu_raw == 5.0] = 3.0
    edu4[edu_raw == 6.0] = 4.0

    bmi = _col_float(df_brfss, "BMI")
    bmi_clip = np.where(np.isfinite(bmi), np.clip(bmi, 12.0, 70.0), np.nan).astype(np.float32)

    out = pd.DataFrame(
        {
            "Age_BRFSS_1_13": _valid_int(_col_float(df_brfss, "Age"), 1, 13),
            "Sex": np.where(
                np.isin(_col_float(df_brfss, "Sex"), [0.0, 1.0]),
                _col_float(df_brfss, "Sex"),
                np.nan,
            ).astype(np.float32),
            "BMI": bmi_clip,
            "HighBP": _valid_int(_col_float(df_brfss, "HighBP"), 0, 1),
            "HighChol": _valid_int(_col_float(df_brfss, "HighChol"), 0, 1),
            "GenHlth": _valid_int(_col_float(df_brfss, "GenHlth"), 1, 5),
            "HeartDiseaseorAttack": _valid_int(_col_float(df_brfss, "HeartDiseaseorAttack"), 0, 1),
            "Stroke": _valid_int(_col_float(df_brfss, "Stroke"), 0, 1),
            "Smoker": _valid_int(_col_float(df_brfss, "Smoker"), 0, 1),
            "Education_4lvl": edu4,
            "AnyHealthcare": _valid_int(_col_float(df_brfss, "AnyHealthcare"), 0, 1),
            "NoDocbcCost": _valid_int(_col_float(df_brfss, "NoDocbcCost"), 0, 1),
        }
    )
    return out[list(BRFSS_NHIS_SHARED_12_COLS)]


def harmonize_nhis_for_brfss_teacher(df_nhis: pd.DataFrame) -> pd.DataFrame:
    """Select and clip NHIS V3 columns onto the exact 12-feature BRFSS teacher schema."""
    bmi = _col_float(df_nhis, "BMI")
    bmi_clip = np.where(np.isfinite(bmi), np.clip(bmi, 12.0, 70.0), np.nan).astype(np.float32)
    out = pd.DataFrame(
        {
            "Age_BRFSS_1_13": _valid_int(_col_float(df_nhis, "Age_BRFSS_1_13"), 1, 13),
            "Sex": _valid_int(_col_float(df_nhis, "Sex"), 0, 1),
            "BMI": bmi_clip,
            "HighBP": _valid_int(_col_float(df_nhis, "HighBP"), 0, 1),
            "HighChol": _valid_int(_col_float(df_nhis, "HighChol"), 0, 1),
            "GenHlth": _valid_int(_col_float(df_nhis, "GenHlth"), 1, 5),
            "HeartDiseaseorAttack": _valid_int(_col_float(df_nhis, "HeartDiseaseorAttack"), 0, 1),
            "Stroke": _valid_int(_col_float(df_nhis, "Stroke"), 0, 1),
            "Smoker": _valid_int(_col_float(df_nhis, "Smoker"), 0, 1),
            "Education_4lvl": _valid_int(_col_float(df_nhis, "Education_4lvl"), 1, 4),
            "AnyHealthcare": _valid_int(_col_float(df_nhis, "AnyHealthcare"), 0, 1),
            "NoDocbcCost": _valid_int(_col_float(df_nhis, "NoDocbcCost"), 0, 1),
        }
    )
    return out[list(BRFSS_NHIS_SHARED_12_COLS)]


def _composite_collision_rate(df_dev: pd.DataFrame, df_hold: pd.DataFrame) -> dict[str, Any]:
    def _keys(d: pd.DataFrame) -> set[tuple[int, int, int, float, float]]:
        yrs = _col_float(d, "survey_year")
        birth = np.rint(yrs - _col_float(d, "Age"))
        sex = _col_float(d, "Sex")
        race = _col_float(d, "RaceHisp")
        ht = np.round(_col_float(d, "Height_cm"), 1)
        wt = np.round(_col_float(d, "Weight_kg"), 1)
        keys = set()
        for s, b, r, h, w in zip(sex, birth, race, ht, wt):
            if (
                np.isfinite(s)
                and np.isfinite(b)
                and np.isfinite(r)
                and np.isfinite(h)
                and np.isfinite(w)
            ):
                keys.add((int(s), int(b), int(r), float(h), float(w)))
        return keys

    ka = _keys(df_dev)
    kb = _keys(df_hold)
    inter = len(ka & kb)
    return {
        "n_unique_dev_keys": len(ka),
        "n_unique_holdout_keys": len(kb),
        "n_quasi_id_collisions": inter,
        "holdout_collision_rate_pct": round(100.0 * inter / max(len(kb), 1), 3),
    }


def _write_crosswalk_csv(path: Path) -> None:
    rows = [
        (
            "Age / Age_BRFSS_1_13",
            "AGEP_A (18..85)",
            "Exact",
            "core",
            "Top-coded 85+; BRFSS bin 13=80+",
        ),
        ("Sex", "SEX_A (1=M,2=F)", "Exact", "core", "1->1, 2->0"),
        (
            "BMI / Height_cm / Weight_kg",
            "HEIGHTTC_A, WEIGHTLBTC_A",
            "Exact",
            "core",
            "Clipped BMI [12,70]",
        ),
        ("HighBP / HighChol", "HYPEV_A, CHLEV_A", "Exact", "core", "1->1, 2->0"),
        ("GenHlth", "PHSTAT_A", "Exact", "core", "1=Excellent..5=Poor"),
        (
            "HeartDiseaseorAttack",
            "CHDEV_A|MIEV_A|ANGEV_A",
            "Exact",
            "core",
            "Composite ever-told CHD/MI/Angina",
        ),
        ("Stroke / Smoker", "STREV_A, SMKEV_A", "Exact", "core", "1->1, 2->0"),
        (
            "DiffWalk / DiffWalk_level",
            "DIFF_A (1..4)",
            "Exact",
            "core",
            "Excluded from BRFSS 2011 teacher (100% NaN in 2011)",
        ),
        (
            "Education_4lvl",
            "EDUC_A (2019), EDUCP_A (2021-24)",
            "Exact",
            "core",
            "4-level harmonized across NHIS & BRFSS",
        ),
        ("IncomePIR", "POVRATTC_A", "Exact", "core", "Clipped at 10.0 (2019=10 vs 2021-24=11)"),
        (
            "AnyHealthcare / NoDocbcCost",
            "NOTCOV_A, MEDNG12M_A",
            "Exact",
            "core",
            "NOTCOV_A inverted (2->1, 1->0)",
        ),
        (
            "HYP12M_A / CHL12M_A / HYPDIF_A / RXDG12M_A",
            "Native NHIS",
            "Exact",
            "core",
            "Present all 5 years 2019,2021-24",
        ),
        (
            "URBRRL_partial",
            "URBRRL (2019-23) -> URBRRL23 (2024)",
            "Partial",
            "V3-A-PartialSens_ONLY",
            "Excluded from primary core allowlist",
        ),
        (
            "DRK* / PA18* / MOD* / VIG*",
            "Even-year rotated modules",
            "Partial",
            "excluded_core",
            "Not consistently available across Dev+Holdout",
        ),
    ]
    df = pd.DataFrame(rows, columns=["feature", "nhis_source", "status", "placement", "notes"])
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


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


_NHIS_SMD_DEFINITION: dict[str, str] = {
    "continuous": "(mean_kept - mean_drop) / sqrt((s_kept^2 + s_drop^2) / 2) with ddof=1 (Austin 2009)",
    "binary_category": "(p_kept - p_drop) / sqrt((p_kept*(1-p_kept) + p_drop*(1-p_drop)) / 2) (Austin 2009)",
    "thresholds": "|SMD| < 0.10 negligible; 0.10-0.20 mild; > 0.20 notable imbalance",
}

_NHIS_RACE_MAP: dict[float, str] = {
    1.0: "Hispanic",
    2.0: "NH White",
    3.0: "NH Black",
    4.0: "NH Asian",
    5.0: "NH AIAN",
    6.0: "NH AIAN+Other",
    7.0: "Other/Multiple",
}


def _nhis_binary_smd(p_kept: float, p_drop: float) -> float:
    denom = float(np.sqrt(0.5 * (p_kept * (1.0 - p_kept) + p_drop * (1.0 - p_drop))))
    return (p_kept - p_drop) / denom if denom > 0.0 else 0.0


def _nhis_continuous_smd(kept_vals: np.ndarray, drop_vals: np.ndarray) -> dict[str, float | None]:
    kv = kept_vals[np.isfinite(kept_vals)]
    dv = drop_vals[np.isfinite(drop_vals)]
    if kv.size < 2 or dv.size < 2:
        return {
            "mean_kept": round(float(kv.mean()), 4) if kv.size else None,
            "sd_kept": None,
            "mean_drop": round(float(dv.mean()), 4) if dv.size else None,
            "sd_drop": None,
            "smd": None,
        }
    mk, md = float(kv.mean()), float(dv.mean())
    sk, sd = float(kv.std(ddof=1)), float(dv.std(ddof=1))
    pooled = float(np.sqrt(0.5 * (sk * sk + sd * sd)))
    smd = (mk - md) / pooled if pooled > 0.0 else 0.0
    return {
        "mean_kept": round(mk, 4),
        "sd_kept": round(sk, 4),
        "mean_drop": round(md, 4),
        "sd_drop": round(sd, 4),
        "smd": round(smd, 4),
    }


def _nhis_codebook_check(df_raw: pd.DataFrame, year: int) -> dict[str, Any]:
    """Verify raw NHIS AGEP_A and PREGNOW_A skip rules against the NCHS codebook."""
    sex = _col_float(df_raw, "SEX_A")
    age = _col_float(df_raw, "AGEP_A")
    preg = _col_float(df_raw, "PREGNOW_A")
    fem_age_unk = (sex == 2.0) & np.isin(age, [97.0, 98.0, 99.0])
    return {
        "year": year,
        "sex_codes": {str(k): int(v) for k, v in pd.Series(sex).value_counts(dropna=False).items()},
        "age_eq_85_topcode": int((age == 85.0).sum()),
        "age_special_97_98_99": {
            str(code): int((age == float(code)).sum()) for code in (97, 98, 99)
        },
        "males_with_non_na_pregnow": int(((sex == 1.0) & np.isfinite(preg)).sum()),
        "fem_18_49_na_pregnow": int(
            ((sex == 2.0) & (age >= 18.0) & (age <= 49.0) & np.isnan(preg)).sum()
        ),
        "fem_50_85_non_na_pregnow": int(
            ((sex == 2.0) & (age >= 50.0) & (age <= 85.0) & np.isfinite(preg)).sum()
        ),
        "fem_age_97_99_asked_pregnow": {
            str(k): int(v)
            for k, v in pd.Series(preg[fem_age_unk]).value_counts(dropna=False).items()
        },
        "pregnow_code_counts": {
            str(k): int(v) for k, v in pd.Series(preg).value_counts(dropna=False).items()
        },
        "codebook_note": (
            "Matches NCHS codebook: AGEP_A=85 top-codes 85+ (kept as bin 13); "
            "AGEP_A in {97,98,99} are Refused/NA/DK (excluded even when asked PREGNOW_A); "
            "PREGNOW_A is strictly asked of females 18-49 (and unknown-age females); "
            "PREGNOW_A=8 (Not Ascertained) excluded under dropped_preg_unknown."
        ),
    }


def _nhis_demographic_attrition_smd(
    df_raw_pool: pd.DataFrame, keep_mask: np.ndarray
) -> dict[str, Any]:
    km = np.asarray(keep_mask, dtype=bool)
    n_kept = int(km.sum())
    n_drop = int((~km).sum())
    sex = _col_float(df_raw_pool, "SEX_A")
    age = _col_float(df_raw_pool, "AGEP_A")
    pov = _col_float(df_raw_pool, "POVRATTC_A")
    race = _col_float(df_raw_pool, "HISPALLP_A")
    dib = _col_float(df_raw_pool, "DIBEV_A")
    pred = _col_float(df_raw_pool, "PREDIB_A")

    y_raw = np.full(len(df_raw_pool), -1, dtype=np.int8)
    y_raw[dib == 1.0] = 2
    y_raw[(dib == 2.0) & (pred == 1.0)] = 1
    y_raw[(dib == 2.0) & (pred == 2.0)] = 0

    out: dict[str, Any] = {
        "smd_definition": dict(_NHIS_SMD_DEFINITION),
        "n_kept": n_kept,
        "n_dropped": n_drop,
        "kept_rate_pct": round(100.0 * n_kept / max(len(df_raw_pool), 1), 2),
        "by_class": {},
        "by_sex": {},
        "by_age_group": {},
        "by_pir_tier": {},
        "by_race": {},
        "smd_continuous": {},
    }
    valid_y = y_raw >= 0
    nk_y = max(int((valid_y & km).sum()), 1)
    nd_y = max(int((valid_y & ~km).sum()), 1)
    for c in (0, 1, 2):
        cm = valid_y & (y_raw == c)
        tot_c = int(cm.sum())
        kept_c = int((cm & km).sum())
        drop_c = tot_c - kept_c
        pk, pd_ = kept_c / nk_y, drop_c / nd_y
        out["by_class"][str(c)] = {
            "total": tot_c,
            "kept": kept_c,
            "kept_pct": round(100.0 * kept_c / max(tot_c, 1), 2),
            "p_kept": round(pk, 5),
            "p_drop": round(pd_, 5),
            "smd": round(_nhis_binary_smd(pk, pd_), 4),
        }

    age_valid = np.where(np.isfinite(age) & (age >= 18.0) & (age <= 85.0), age, np.nan)
    pov_clip = np.where(
        np.isfinite(pov) & (pov >= 0.0) & (pov <= 11.0), np.minimum(pov, 10.0), np.nan
    )
    max_abs_smd = 0.0
    for label, s_vals in (
        ("by_sex", pd.Series(sex).map({1.0: "Male", 2.0: "Female"}).fillna("Missing")),
        (
            "by_age_group",
            pd.Series(
                pd.cut(age_valid, bins=[17, 39, 59, 86], labels=["18-39", "40-59", "60+"]),
                dtype=object,
            ).fillna("Missing"),
        ),
        (
            "by_pir_tier",
            pd.Series(
                pd.cut(
                    pov_clip,
                    bins=[-0.01, 1.3, 3.5, 10.1],
                    labels=["Low(<1.3)", "Mid(1.3-3.5)", "High(>3.5)"],
                ),
                dtype=object,
            ).fillna("Missing"),
        ),
        ("by_race", pd.Series(race).map(_NHIS_RACE_MAP).fillna("Missing")),
    ):
        tbl: dict[str, dict[str, Any]] = {}
        arr = s_vals.to_numpy()
        for g in sorted(s_vals.unique().tolist()):
            gm = arr == g
            tot_g = int(gm.sum())
            kept_g = int((gm & km).sum())
            drop_g = tot_g - kept_g
            pk, pd_ = kept_g / max(n_kept, 1), drop_g / max(n_drop, 1)
            smd = _nhis_binary_smd(pk, pd_)
            max_abs_smd = max(max_abs_smd, abs(smd))
            tbl[str(g)] = {
                "total": tot_g,
                "kept": kept_g,
                "kept_pct": round(100.0 * kept_g / max(tot_g, 1), 2),
                "p_kept": round(pk, 5),
                "p_drop": round(pd_, 5),
                "smd": round(smd, 4),
            }
        out[label] = tbl

    out["smd_continuous"]["AGEP_A_18_85"] = _nhis_continuous_smd(age_valid[km], age_valid[~km])
    out["smd_continuous"]["POVRATTC_A_clip10"] = _nhis_continuous_smd(pov_clip[km], pov_clip[~km])
    out["max_abs_demographic_smd"] = round(max_abs_smd, 4)
    return out


def _support_dict(df: pd.DataFrame) -> dict[str, Any]:
    y = df[TARGET_COL].to_numpy(dtype=int)
    n = len(df)
    vc = {str(c): int((y == c).sum()) for c in (0, 1, 2)}
    pct = {str(c): round(100.0 * vc[str(c)] / max(n, 1), 3) for c in (0, 1, 2)}
    return {
        "n_rows": n,
        "class_counts": vc,
        "class_pcts": pct,
        "ratio_0_1_2": f"{vc['0'] / max(vc['1'], 1):.2f} : 1 : {vc['2'] / max(vc['1'], 1):.2f}",
        "k4_bag_ratio": f"{vc['0'] / (4 * max(vc['1'], 1)):.2f} : 1 : {vc['2'] / max(vc['1'], 1):.2f}",
        "n_strata_total": int(df["strat_year"].nunique()),
        "n_strata_with_c1": int(df.loc[y == 1, "strat_year"].nunique()),
        "n_strata_with_c2": int(df.loc[y == 2, "strat_year"].nunique()),
        "n_psu_total": int(df["psu_year"].nunique()),
        "n_psu_with_c1": int(df.loc[y == 1, "psu_year"].nunique()),
        "n_psu_with_c2": int(df.loc[y == 2, "psu_year"].nunique()),
    }


def build_nhis_v3_datasets(
    raw_dir: Path = DATA_RAW_DIR / "nhis",
    out_dir: Path = DATA_PROCESSED_DIR / "nhis_v3",
    report_dir: Path = REPORTS_DIR / "v3",
) -> dict[str, Any]:
    """Build NHIS V3 Dev ({2019, 2021–2023}) and Locked Holdout (2024) datasets + audits."""
    assert_valid_nhis_v3_features(ALLOWED_FEATURES_V3_A)
    frames: list[pd.DataFrame] = []
    year_stats: list[dict[str, Any]] = []
    codebook_checks: list[dict[str, Any]] = []
    raw_dev_parts: list[pd.DataFrame] = []
    keep_dev_parts: list[np.ndarray] = []
    raw_hold_parts: list[pd.DataFrame] = []
    keep_hold_parts: list[np.ndarray] = []
    raw_audit_cols = [
        "SEX_A",
        "AGEP_A",
        "PREGNOW_A",
        "DIBEV_A",
        "PREDIB_A",
        "POVRATTC_A",
        "HISPALLP_A",
    ]
    for y in NHIS_V3_ALL_YEARS:
        csv_path = raw_dir / str(y) / f"adult{y % 100:02d}.csv"
        df_raw = pd.read_csv(csv_path, low_memory=False)
        codebook_checks.append(_nhis_codebook_check(df_raw, y))
        sex_r = _col_float(df_raw, "SEX_A")
        age_r = _col_float(df_raw, "AGEP_A")
        preg_r = _col_float(df_raw, "PREGNOW_A")
        dib_r = _col_float(df_raw, "DIBEV_A")
        pred_r = _col_float(df_raw, "PREDIB_A")
        valid_sa = (
            np.isin(sex_r, [1.0, 2.0]) & np.isfinite(age_r) & (age_r >= 18.0) & (age_r <= 85.0)
        )
        fem_18_49 = valid_sa & (sex_r == 2.0) & (age_r >= 18.0) & (age_r <= 49.0)
        non_preg = valid_sa & ~(
            fem_18_49 & (np.isin(preg_r, [1.0, 7.0, 8.0, 9.0]) | np.isnan(preg_r))
        )
        valid_y = non_preg & ((dib_r == 1.0) | ((dib_r == 2.0) & np.isin(pred_r, [1.0, 2.0])))
        slim = df_raw[[c for c in raw_audit_cols if c in df_raw.columns]].copy()
        if y in NHIS_V3_DEV_YEARS:
            raw_dev_parts.append(slim)
            keep_dev_parts.append(valid_y)
        else:
            raw_hold_parts.append(slim)
            keep_hold_parts.append(valid_y)
        df_y, st = harmonize_nhis_v3_year(df_raw, y)
        frames.append(df_y)
        year_stats.append(st)

    all_df = pd.concat(frames, ignore_index=True)
    dev_df = all_df.loc[all_df["survey_year"].isin(NHIS_V3_DEV_YEARS)].copy().reset_index(drop=True)
    hold_df = (
        all_df.loc[all_df["survey_year"] == NHIS_V3_HOLDOUT_YEAR].copy().reset_index(drop=True)
    )

    # Pooled annual-average weight for 4 Dev years; raw WTFA_A for single Holdout year 2024
    dev_df["w_pooled"] = dev_df["WTFA_A"] / float(len(NHIS_V3_DEV_YEARS))
    hold_df["w_pooled"] = hold_df["WTFA_A"].copy()

    rec_overlap = len(set(dev_df["record_group_id"]) & set(hold_df["record_group_id"]))
    if rec_overlap != 0:
        raise RuntimeError(f"record_group_id overlap between Dev and Holdout: {rec_overlap}")

    _write_parquet_atomic(dev_df, out_dir / "nhis_v3_dev.parquet")
    _write_parquet_atomic(hold_df, out_dir / "nhis_v3_holdout_2024.parquet")
    _write_crosswalk_csv(report_dir / "nhis_semantic_crosswalk.csv")

    audit = {
        "schema_version": "1.0.0",
        "excluded_year": 2020,
        "holdout_status": "Semi-Blind Locked Holdout (locked from PLAN_v3 Rev 1 onward)",
        "record_group_id_overlap": rec_overlap,
        "composite_quasi_id_dev_vs_holdout": _composite_collision_rate(dev_df, hold_df),
        "dev_summary": _support_dict(dev_df),
        "holdout_2024_summary": _support_dict(hold_df),
        "year_attrition": year_stats,
        "codebook_verification_age_pregnow": codebook_checks,
        "attrition_dev": _nhis_demographic_attrition_smd(
            pd.concat(raw_dev_parts, ignore_index=True), np.concatenate(keep_dev_parts)
        ),
        "attrition_holdout_2024": _nhis_demographic_attrition_smd(
            pd.concat(raw_hold_parts, ignore_index=True), np.concatenate(keep_hold_parts)
        ),
        "partial_excluded_from_core": list(PARTIAL_SENSITIVITY_FEATURES_V3_A),
        "output_dir": to_repo_relative(out_dir),
    }
    _write_json_atomic(audit, report_dir / "nhis_schema_audit.json")
    return audit
