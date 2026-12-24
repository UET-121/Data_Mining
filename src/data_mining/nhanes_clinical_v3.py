"""NHANES (2005–2023) clinical V3 ETL, strict allowlists, CDC assay bridging & audit pipeline.

Implements PLAN_v3 (Rev 4) §1.2–§1.3, §3.1, and §3.3:
- Target is strictly ``pure_hba1c_012`` (never ``lab_hba1c_012``).
- Primary cohort ``V3-C`` is ``Fasting Never-Clinician-Told Adults``:
  ``DIQ010 == 2 & DIQ160 == 2``, excluding only explicit self-reported medication or Ref/DK
  (``DIQ050/DIQ070 ∈ {1, 7, 9}``; ``DID070`` mapped to ``DIQ070`` in 2005–2008). Skip-routed
  ``NaN`` is NEVER interpreted as independently verified untreated.
- ``RIDEXPRG`` separates structural out-of-universe ``NaN`` from ``pregnant (1)`` and
  ``cannot_ascertain_or_untested (3 or eligible female 20–44 NaN)``.
- Strict per-track feature allowlists are the primary guard against leakage, reinforced by a
  case-insensitive defense-in-depth denylist.
- Physically separates Dev parquets from Semi-Blind Locked Holdout parquets.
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

from data_mining.config import DATA_PROCESSED_DIR, DATA_RAW_DIR, REPORTS_DIR
from data_mining.paths import to_repo_relative

NHANES_V3_CYCLES: tuple[str, ...] = (
    "2005-2006",
    "2007-2008",
    "2009-2010",
    "2011-2012",
    "2013-2014",
    "2015-2016",
    "2017-2020",
    "2021-2023",
)
NHANES_V3_DEV_CYCLES: tuple[str, ...] = NHANES_V3_CYCLES[:-1]
NHANES_V3_HOLDOUT_CYCLE: str = "2021-2023"
NHANES_OGTT_DEV_CYCLES: tuple[str, ...] = (
    "2005-2006",
    "2007-2008",
    "2009-2010",
    "2011-2012",
    "2013-2014",
)
NHANES_OGTT_HOLDOUT_CYCLE: str = "2015-2016"

NHANES_CYCLE_DURATIONS_YEARS: dict[str, float] = {
    "2005-2006": 2.0,
    "2007-2008": 2.0,
    "2009-2010": 2.0,
    "2011-2012": 2.0,
    "2013-2014": 2.0,
    "2015-2016": 2.0,
    "2017-2020": 3.2,
    "2021-2023": 2.0,
}

_CYCLE_SUFFIX: dict[str, str] = {
    "2005-2006": "D",
    "2007-2008": "E",
    "2009-2010": "F",
    "2011-2012": "G",
    "2013-2014": "H",
    "2015-2016": "I",
    "2017-2020": "P",
    "2021-2023": "L",
}

ALLOWED_FEATURES_V3_B1A_BASE: tuple[str, ...] = (
    "RIDAGEYR",
    "RIAGENDR",
    "RIDRETH1",
    "DMDEDUC2",
    "INDFMPIR",
    "BMXBMI",
    "BMXWAIST",
    "BMXHT",
    "BMXWT",
    "WHtR",
    "SBP_mean",
    "DBP_mean",
    "Pulse_Pressure",
    "MAP",
    "BPQ020",
    "BPQ080",
    "SMQ020",
    "SMQ040",
    "SLQ_sleep_hrs",
    "LBXSCR",
    "eGFR_CKD_EPI_2021",
    "LBXSATSI",
    "LBXSASSI",
    "AST_ALT_ratio",
    "LBXSGB",
    "LBXSGTSI",
    "LBXSUA",
    "LBXSTB",
    "LBXSAL",
    "LBXSBU",
    "LBXSTP",
    "LBXSC3SI",
    "LBXSKSI",
    "LBXSNASI",
    "LBXSCLSI",
    "LBXSPH",
    "LBXSCA",
    "LBXTC",
    "LBDHDD",
    "Non_HDL",
)

ALLOWED_FEATURES_V3_CBC: tuple[str, ...] = (
    "LBXWBCSI",
    "LBXRBCSI",
    "LBXHGB",
    "LBXHCT",
    "LBXMCVSI",
    "LBXMCHSI",
    "LBXMC",
    "LBXRDW",
    "LBXPLTSI",
    "NLR",
    "RDW_HGB_ratio",
)

ALLOWED_FEATURES_V3_B1A: tuple[str, ...] = ALLOWED_FEATURES_V3_B1A_BASE + ALLOWED_FEATURES_V3_CBC
ALLOWED_FEATURES_V3_B1B: tuple[str, ...] = ALLOWED_FEATURES_V3_B1A + (
    "TG_bridged",
    "LBDTRSI",
    "TG_HDL_ratio",
    "AIP",
    "INS_bridged",
)
ALLOWED_FEATURES_V3_B2: tuple[str, ...] = ALLOWED_FEATURES_V3_B1B + (
    "FPG_bridged",
    "TyG",
    "TyG_BMI",
    "TyG_WHtR",
    "HOMA_IR",
    "HOMA_B",
    "homa_b_invalid_fpg_le63",
    "QUICKI",
)
ALLOWED_FEATURES_V3_C: tuple[str, ...] = ALLOWED_FEATURES_V3_B2
ALLOWED_FEATURES_V3_C_OGTT: tuple[str, ...] = ALLOWED_FEATURES_V3_C + ("OGTT_bridged",)

TRACK_ALLOWLISTS: dict[str, frozenset[str]] = {
    "V3-B1a-noCBC": frozenset(ALLOWED_FEATURES_V3_B1A_BASE),
    "V3-B1a": frozenset(ALLOWED_FEATURES_V3_B1A),
    "V3-B1b-noCBC": frozenset(
        ALLOWED_FEATURES_V3_B1A_BASE
        + ("TG_bridged", "LBDTRSI", "TG_HDL_ratio", "AIP", "INS_bridged")
    ),
    "V3-B1b": frozenset(ALLOWED_FEATURES_V3_B1B),
    "V3-B2": frozenset(ALLOWED_FEATURES_V3_B2),
    "V3-C": frozenset(ALLOWED_FEATURES_V3_C),
    "V3-C-OGTT": frozenset(ALLOWED_FEATURES_V3_C_OGTT),
}

NHANES_V3_METADATA_COLS: frozenset[str] = frozenset(
    {
        "SEQN",
        "cycle",
        "SDDSRVYR",
        "RIDEXMON",
        "SDMVSTRA",
        "SDMVPSU",
        "strat_cycle",
        "psu_cycle",
        "WTMEC",
        "WTPH",
        "WTSAF",
        "WTSOG",
        "w_pooled_b1a",
        "w_pooled_saf",
        "w_pooled_ogtt",
        "PHAFSTHR",
        "PHAFSTMN",
        "RIDEXPRG",
        "ridexprg_status",
        "DIQ010",
        "DIQ160",
        "DIQ050",
        "DIQ070",
        "med_status_note",
        "bp_device_is_osc",
        "bp_mean_n_readings",
        "nlr_source",
        "TG_raw",
        "FPG_raw",
        "INS_raw",
        "HbA1c_pct",
        "pure_hba1c_012",
        "pure_hba1c_012_minus01",
        "pure_hba1c_012_plus01",
        "pure_hba1c_012_biorad_asym",
        "pure_hba1c_012_biorad_2p3pct",
        "is_hba1c_boundary_band",
    }
)

_DENY_PREFIXES: tuple[str, ...] = (
    "lbxgh",
    "hba1c",
    "pure_hba1c",
    "lab_hba1c",
    "lab_ada",
    "diq",
    "did",
    "dib",
    "diab",
    "predib",
    "gesdib",
    "mcq365",
    "mcq366",
    "mcq370",
    "mcq371",
)

_DENY_REGEXES: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pat)
    for pat in (
        r"^self_report_012$",
        r"^lbxsgl$",
        r"^lbdsglsi$",
        r"^lbxsossi$",
        r"ogtt.*(na|null|miss|has)",
        r"^has_ogtt$",
        r"fasting.*(na|null|miss)",
        r"^is_undiagnosed",
        r"^wt_",
        r"^wtsaf",
        r"^wtmec",
        r"^wtph",
        r"^wtsog",
        r"^sdmv",
        r"^seqn$",
        r"^cycle$",
        r"^sddsrvyr$",
        r"^ridexmon$",
        r"^phafst",
        r"^bp_device",
        r"^bp_mean_n_readings$",
        r"^nlr_source$",
        r"^assay_period$",
        r"^is_pregnant$",
        r"^ridexprg$",
    )
)


def assert_valid_nhanes_v3_features(feature_cols: Sequence[str], track: str) -> None:
    """Enforce strict per-track allowlist plus defense-in-depth case-insensitive denylist."""
    if track not in TRACK_ALLOWLISTS:
        raise ValueError(f"Unknown NHANES V3 track {track!r}; expected {sorted(TRACK_ALLOWLISTS)}")
    allow = TRACK_ALLOWLISTS[track]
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
            bad.append(f"{col} (not in {track} allowlist)")
    if bad:
        raise ValueError(f"Forbidden/non-allowlisted features for {track}: {bad}")


def _col_float(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)


def _valid_range(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float64)
    mask = np.isfinite(arr) & (arr >= lo) & (arr <= hi)
    out[mask] = arr[mask]
    return out


def _binary_1_2(arr: np.ndarray) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float32)
    out[arr == 1.0] = 1.0
    out[arr == 2.0] = 0.0
    return out


def _positive_clip(arr: np.ndarray, floor: float) -> np.ndarray:
    out = arr.copy()
    mask = np.isfinite(out)
    out[mask] = np.maximum(out[mask], floor)
    return out


def apply_nhanes_assay_bridging(df: pd.DataFrame, cycle: str) -> pd.DataFrame:
    """Apply verbatim CDC forward bridging equations into target modern analyzer scales."""
    out = df.copy()
    fpg_raw = _col_float(out, "LBXGLU")
    ogtt_raw = _col_float(out, "LBXGLT")
    ins_raw = _col_float(out, "LBXIN")

    out["FPG_raw"] = fpg_raw
    out["INS_raw"] = ins_raw

    # LBXGLU (mg/dL) -> Cobas C311/C503
    if cycle == "2005-2006":
        fpg_b = 1.023 * (fpg_raw + 1.148) - 0.5108
    elif cycle in {"2007-2008", "2009-2010", "2011-2012", "2013-2014"}:
        # Note: 2013-2014 ModP->C501 has no CDC equation; 2015+ era sensitivity required.
        fpg_b = 1.023 * fpg_raw - 0.5108
    else:
        fpg_b = fpg_raw.copy()
    out["FPG_bridged"] = _positive_clip(fpg_b, 1.0)

    # LBXGLT (mg/dL) -> Cobas C311 (2005-2016)
    if cycle == "2005-2006":
        ogtt_b = 1.023 * (ogtt_raw + 1.148) - 0.5108
    elif cycle in {"2007-2008", "2009-2010", "2011-2012", "2013-2014"}:
        ogtt_b = 1.023 * ogtt_raw - 0.5108
    else:
        ogtt_b = ogtt_raw.copy()
    out["OGTT_bridged"] = _positive_clip(ogtt_b, 1.0)

    # LBXIN (uU/mL) -> Tosoh AIA-900 (forward Mercodia -> Roche -> Tosoh)
    if cycle in {"2005-2006", "2007-2008", "2009-2010"}:
        x_roche = 0.8868 * ins_raw + 0.0011 * (ins_raw**2) - 0.0744
        x_roche = _positive_clip(x_roche, 1e-3)
        ins_b = np.where(
            np.isfinite(x_roche),
            10.0 ** (1.024 * np.log10(np.where(np.isfinite(x_roche), x_roche, 1.0)) - 0.0802),
            np.nan,
        )
    elif cycle == "2011-2012":
        x_r = _positive_clip(ins_raw, 1e-3)
        ins_b = np.where(
            np.isfinite(x_r),
            10.0 ** (1.024 * np.log10(np.where(np.isfinite(x_r), x_r, 1.0)) - 0.0802),
            np.nan,
        )
    else:
        ins_b = ins_raw.copy()
    out["INS_bridged"] = _positive_clip(ins_b, 0.01)

    # TRIGLY (mg/dL, verified in TRIGLY_L.htm) -> Cobas 8000 non-glycerol-blanked
    if cycle == "2021-2023":
        tg_raw = _col_float(out, "LBXTLG")
        tg_b = tg_raw.copy()
    else:
        tg_raw = _col_float(out, "LBXTR")
        tg_b = 12.45 + 1.022 * tg_raw
    out["TG_raw"] = tg_raw
    out["TG_bridged"] = _positive_clip(tg_b, 1.0)

    # BIOPRO -> Cobas 6000/8000 (2005-2006 IDMS first for LBXSCR)
    if cycle in {"2005-2006", "2007-2008", "2009-2010", "2011-2012", "2013-2014", "2015-2016"}:
        scr = _col_float(out, "LBXSCR")
        if cycle == "2005-2006":
            scr = -0.016 + 0.978 * scr
        out["LBXSCR"] = _positive_clip(0.9515 * scr + 0.06608, 0.1)
        out["LBXSAL"] = _positive_clip(0.9581 * _col_float(out, "LBXSAL") - 0.0108, 0.3)
        out["LBXSASSI"] = _positive_clip(0.9822 * _col_float(out, "LBXSASSI") - 3.695, 1.0)
        out["LBXSATSI"] = _positive_clip(0.9869 * _col_float(out, "LBXSATSI") - 2.653, 1.0)
        out["LBXSBU"] = _positive_clip(0.9992 * _col_float(out, "LBXSBU") - 0.4484, 1.0)
        out["LBXSGTSI"] = _positive_clip(1.243 * _col_float(out, "LBXSGTSI") - 2.938, 1.0)
        out["LBXSUA"] = _positive_clip(1.073 * _col_float(out, "LBXSUA") - 0.2495, 0.1)

    return out


def compute_bp_means(df: pd.DataFrame, is_oscillometric: bool) -> pd.DataFrame:
    """Average valid BP readings, dropping reading 1 when >=2 exist, with CDC DBP==0 rule."""
    if is_oscillometric:
        sbp_cols = [c for c in ("BPXOSY1", "BPXOSY2", "BPXOSY3") if c in df.columns]
        dbp_cols = [c for c in ("BPXODI1", "BPXODI2", "BPXODI3") if c in df.columns]
    else:
        sbp_cols = [c for c in ("BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4") if c in df.columns]
        dbp_cols = [c for c in ("BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4") if c in df.columns]

    n = len(df)
    sbp_mat = (
        np.column_stack([_col_float(df, c) for c in sbp_cols]) if sbp_cols else np.empty((n, 0))
    )
    dbp_mat = (
        np.column_stack([_col_float(df, c) for c in dbp_cols]) if dbp_cols else np.empty((n, 0))
    )

    sbp_out = np.full(n, np.nan, dtype=np.float64)
    dbp_out = np.full(n, np.nan, dtype=np.float64)
    n_used = np.zeros(n, dtype=np.int16)

    for i in range(n):
        sv = (
            sbp_mat[i][np.isfinite(sbp_mat[i]) & (sbp_mat[i] > 0)]
            if sbp_mat.shape[1]
            else np.array([])
        )
        if sv.size >= 2:
            sv_use = sv[1:]
        else:
            sv_use = sv
        if sv_use.size > 0:
            sbp_out[i] = float(np.mean(sv_use))

        dv = (
            dbp_mat[i][np.isfinite(dbp_mat[i]) & (dbp_mat[i] >= 0)]
            if dbp_mat.shape[1]
            else np.array([])
        )
        if dv.size >= 2:
            dv_use = dv[1:]
        else:
            dv_use = dv
        if dv_use.size > 0:
            dv_pos = dv_use[dv_use > 0]
            # CDC rule: drop 0 readings only when mixed with positive readings.
            dv_final = dv_pos if dv_pos.size > 0 else dv_use
            dbp_out[i] = float(np.mean(dv_final))

        n_used[i] = int(max(sv_use.size, dv_use.size))

    pp = sbp_out - dbp_out
    map_val = dbp_out + (pp / 3.0)
    return pd.DataFrame(
        {
            "SBP_mean": sbp_out,
            "DBP_mean": dbp_out,
            "Pulse_Pressure": pp,
            "MAP": map_val,
            "bp_mean_n_readings": n_used,
        },
        index=df.index,
    )


def compute_egfr_ckd_epi_2021(
    scr_mgdl: np.ndarray,
    age_years: np.ndarray,
    sex_male_1_female_2: np.ndarray,
) -> np.ndarray:
    """Compute race-free CKD-EPI 2021 eGFR (mL/min/1.73 m^2)."""
    scr = np.asarray(scr_mgdl, dtype=np.float64)
    age = np.asarray(age_years, dtype=np.float64)
    sex = np.asarray(sex_male_1_female_2, dtype=np.float64)
    out = np.full(len(scr), np.nan, dtype=np.float64)
    valid = np.isfinite(scr) & (scr > 0) & np.isfinite(age) & (age > 0) & np.isin(sex, [1.0, 2.0])
    if not valid.any():
        return out
    is_female = sex[valid] == 2.0
    kappa = np.where(is_female, 0.7, 0.9)
    alpha = np.where(is_female, -0.241, -0.302)
    ratio = scr[valid] / kappa
    sex_mult = np.where(is_female, 1.012, 1.0)
    out[valid] = (
        142.0
        * (np.minimum(ratio, 1.0) ** alpha)
        * (np.maximum(ratio, 1.0) ** -1.200)
        * (0.9938 ** age[valid])
        * sex_mult
    )
    return out


def compute_clinical_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute derived clinical biomarkers safely (no HOMA_B clamping when FPG <= 63)."""
    out = df.copy()
    waist = _col_float(out, "BMXWAIST")
    ht = _col_float(out, "BMXHT")
    bmi = _col_float(out, "BMXBMI")
    tc = _col_float(out, "LBXTC")
    hdl = _col_float(out, "LBDHDD")
    tg = _col_float(out, "TG_bridged")
    fpg = _col_float(out, "FPG_bridged")
    ins = _col_float(out, "INS_bridged")
    scr = _col_float(out, "LBXSCR")
    age = _col_float(out, "RIDAGEYR")
    sex = _col_float(out, "RIAGENDR")
    ast = _col_float(out, "LBXSASSI")
    alt = _col_float(out, "LBXSATSI")
    neut = _col_float(out, "LBDNENO")
    lymph = _col_float(out, "LBDLYMNO")
    rdw = _col_float(out, "LBXRDW")
    hgb = _col_float(out, "LBXHGB")

    out["WHtR"] = np.where((waist > 0) & (ht > 0), waist / ht, np.nan)
    out["Non_HDL"] = np.where(np.isfinite(tc) & np.isfinite(hdl), tc - hdl, np.nan)
    out["eGFR_CKD_EPI_2021"] = compute_egfr_ckd_epi_2021(scr, age, sex)
    out["AST_ALT_ratio"] = np.where((ast > 0) & (alt > 0), ast / alt, np.nan)

    # NLR using absolute counts (prefer LBDNENO/max(LBDLYMNO, 0.05)); fallback to % ratio if needed.
    nlr_abs = np.where(
        np.isfinite(neut) & np.isfinite(lymph), neut / np.maximum(lymph, 0.05), np.nan
    )
    pct_n = _col_float(out, "LBXNEPCT")
    pct_l = _col_float(out, "LBXLYPCT")
    nlr_pct = np.where(
        np.isfinite(pct_n) & np.isfinite(pct_l), pct_n / np.maximum(pct_l, 0.5), np.nan
    )
    out["NLR"] = np.where(np.isfinite(nlr_abs), nlr_abs, nlr_pct)
    out["nlr_source"] = np.where(
        np.isfinite(nlr_abs), "abs_count", np.where(np.isfinite(nlr_pct), "percent", "missing")
    )
    out["RDW_HGB_ratio"] = np.where((rdw > 0) & (hgb > 0), rdw / hgb, np.nan)

    tg_si = np.where(tg > 0, 0.01129 * tg, np.nan)
    hdl_si = np.where(hdl > 0, 0.02586 * hdl, np.nan)
    out["LBDTRSI"] = tg_si
    out["TG_HDL_ratio"] = np.where((tg > 0) & (hdl > 0), tg / hdl, np.nan)
    out["AIP"] = np.where(
        (tg_si > 0) & (hdl_si > 0),
        np.log10(np.where((tg_si > 0) & (hdl_si > 0), tg_si / hdl_si, 1.0)),
        np.nan,
    )

    tyg_valid = (tg > 0) & (fpg > 0)
    out["TyG"] = np.where(tyg_valid, np.log(np.where(tyg_valid, tg * fpg / 2.0, 1.0)), np.nan)
    out["TyG_BMI"] = out["TyG"] * bmi
    out["TyG_WHtR"] = out["TyG"] * out["WHtR"]

    homa_ir_valid = (fpg > 0) & (ins > 0)
    out["HOMA_IR"] = np.where(homa_ir_valid, fpg * ins / 405.0, np.nan)
    # Never clamp (FPG - 63) to 1.0! Mark invalid flag explicitly and emit NaN.
    fpg_invalid = np.isfinite(fpg) & (fpg <= 63.0)
    homa_b_valid = (fpg > 63.0) & (ins > 0)
    out["HOMA_B"] = np.where(
        homa_b_valid, 360.0 * ins / np.where(homa_b_valid, fpg - 63.0, 1.0), np.nan
    )
    out["homa_b_invalid_fpg_le63"] = fpg_invalid.astype(np.int8)
    ins_safe = np.where(homa_ir_valid, ins, 10.0)
    fpg_safe = np.where(homa_ir_valid, fpg, 10.0)
    out["QUICKI"] = np.where(
        homa_ir_valid,
        1.0 / (np.log10(ins_safe) + np.log10(fpg_safe)),
        np.nan,
    )
    return out


def classify_ridexprg_status(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Classify RIDEXPRG into 4 distinct statuses preserving structural out-of-universe NaN."""
    sex = _col_float(df, "RIAGENDR")
    age = _col_float(df, "RIDAGEYR")
    preg = _col_float(df, "RIDEXPRG")

    in_univ_fem = (sex == 2.0) & (age >= 20.0) & (age <= 44.0)
    is_struct_na = np.isnan(preg) & ((sex == 1.0) | ((sex == 2.0) & ~in_univ_fem))
    is_not_preg = preg == 2.0
    is_preg = preg == 1.0

    status = np.full(len(df), "cannot_ascertain_or_untested", dtype=object)
    status[is_struct_na] = "structural_na"
    status[is_not_preg] = "not_pregnant"
    status[is_preg] = "pregnant"

    eligible = is_struct_na | is_not_preg
    counts = {
        "structural_na": int(is_struct_na.sum()),
        "not_pregnant": int(is_not_preg.sum()),
        "pregnant": int(is_preg.sum()),
        "cannot_ascertain_or_untested": int((status == "cannot_ascertain_or_untested").sum()),
    }
    return status, eligible, counts


def _pure_hba1c_label(hba1c: np.ndarray, cut1: float = 5.7, cut2: float = 6.5) -> np.ndarray:
    y = np.full(len(hba1c), -1, dtype=np.int8)
    valid = np.isfinite(hba1c)
    y[valid & (hba1c < cut1)] = 0
    y[valid & (hba1c >= cut1) & (hba1c < cut2)] = 1
    y[valid & (hba1c >= cut2)] = 2
    return y


def _read_xpt_optional(cycle_dir: Path, filename: str) -> pd.DataFrame | None:
    path = cycle_dir / filename
    if not path.is_file():
        return None
    return pd.read_sas(path, format="xport")


def _module_name(stem: str, cycle: str) -> str:
    sfx = _CYCLE_SUFFIX[cycle]
    return f"P_{stem}.xpt" if sfx == "P" else f"{stem}_{sfx}.xpt"


def _harmonize_sleep_hours(slq: pd.DataFrame | None, n_rows: int, seqn: pd.Series) -> np.ndarray:
    if slq is None or "SEQN" not in slq.columns:
        return np.full(n_rows, np.nan, dtype=np.float64)
    col = "SLD012" if "SLD012" in slq.columns else "SLD010H"
    if col not in slq.columns:
        return np.full(n_rows, np.nan, dtype=np.float64)
    s_map = slq[["SEQN", col]].copy()
    s_vals = _valid_range(_col_float(s_map, col), 2.0, 14.0)
    s_map["_val"] = s_vals
    merged = pd.DataFrame({"SEQN": seqn}).merge(s_map[["SEQN", "_val"]], on="SEQN", how="left")
    return merged["_val"].to_numpy(dtype=np.float64)


def harmonize_nhanes_clinical_cycle(raw_dir: Path, cycle: str) -> pd.DataFrame:
    """Load, join, bridge, and harmonize one NHANES cycle (adults >= 18)."""
    cycle_dir = raw_dir / cycle
    is_osc = cycle in {"2017-2020", "2021-2023"}

    demo = _read_xpt_optional(cycle_dir, _module_name("DEMO", cycle))
    if demo is None:
        raise FileNotFoundError(f"Missing DEMO XPT for {cycle} in {cycle_dir}")

    def _merge_cols(
        base: pd.DataFrame, tbl: pd.DataFrame | None, keep: Sequence[str]
    ) -> pd.DataFrame:
        if tbl is None:
            return base
        cols = ["SEQN"] + [
            c for c in keep if c in tbl.columns and c != "SEQN" and c not in base.columns
        ]
        if len(cols) == 1:
            return base
        return base.merge(tbl[cols], on="SEQN", how="left")

    wt_mec_col = "WTMECPRP" if cycle == "2017-2020" else "WTMEC2YR"
    wt_saf_col = "WTSAFPRP" if cycle == "2017-2020" else "WTSAF2YR"

    demo_keep = [
        c
        for c in (
            "SEQN",
            "SDDSRVYR",
            "RIDEXMON",
            "RIAGENDR",
            "RIDAGEYR",
            "RIDRETH1",
            "DMDEDUC2",
            "RIDEXPRG",
            "INDFMPIR",
            "SDMVSTRA",
            "SDMVPSU",
            wt_mec_col,
        )
        if c in demo.columns
    ]
    df = demo[demo_keep].copy()
    df["cycle"] = cycle
    df["WTMEC"] = _col_float(df, wt_mec_col)
    if wt_mec_col in df.columns:
        df = df.drop(columns=[wt_mec_col])

    # GHB (note: WTPH2YR lives in GHB_L.xpt for 2021-2023!)
    ghb = _read_xpt_optional(cycle_dir, _module_name("GHB", cycle))
    df = _merge_cols(df, ghb, ("LBXGH", "WTPH2YR"))
    df["WTPH"] = _col_float(df, "WTPH2YR") if cycle == "2021-2023" else df["WTMEC"].copy()
    if "WTPH2YR" in df.columns:
        df = df.drop(columns=["WTPH2YR"])

    # GLU (drop PHAFSTHR/PHAFSTMN from GLU_H before merging FASTQX_H to prevent collisions)
    glu = _read_xpt_optional(cycle_dir, _module_name("GLU", cycle))
    if glu is not None:
        drop_dup = [
            c for c in ("PHAFSTHR", "PHAFSTMN") if c in glu.columns and cycle == "2013-2014"
        ]
        if drop_dup:
            glu = glu.drop(columns=drop_dup)
        glu_keep = [
            c for c in ("LBXGLU", "LBXIN", "PHAFSTHR", "PHAFSTMN", wt_saf_col) if c in glu.columns
        ]
        df = _merge_cols(df, glu, glu_keep)
    df["WTSAF"] = _col_float(df, wt_saf_col)
    if wt_saf_col in df.columns:
        df = df.drop(columns=[wt_saf_col])

    # INS_H/I/P/L (2013-2023)
    if cycle in {"2013-2014", "2015-2016", "2017-2020", "2021-2023"}:
        ins = _read_xpt_optional(cycle_dir, _module_name("INS", cycle))
        df = _merge_cols(df, ins, ("LBXIN",))

    # FASTQX_H/I/P/L (2013-2023)
    if cycle in {"2013-2014", "2015-2016", "2017-2020", "2021-2023"}:
        fqx = _read_xpt_optional(cycle_dir, _module_name("FASTQX", cycle))
        df = _merge_cols(df, fqx, ("PHAFSTHR", "PHAFSTMN"))

    # OGTT (2005-2016 only)
    ogtt = _read_xpt_optional(cycle_dir, _module_name("OGTT", cycle))
    df = _merge_cols(df, ogtt, ("LBXGLT", "WTSOG2YR"))
    df["WTSOG"] = _col_float(df, "WTSOG2YR") if "WTSOG2YR" in df.columns else np.nan
    if "WTSOG2YR" in df.columns:
        df = df.drop(columns=["WTSOG2YR"])

    # DIQ (map DID070 -> DIQ070 explicitly in 2005-2008 and assert presence!)
    diq = _read_xpt_optional(cycle_dir, _module_name("DIQ", cycle))
    if diq is None:
        raise FileNotFoundError(f"Missing DIQ XPT for {cycle}")
    diq_sub = diq.copy()
    if "DIQ070" not in diq_sub.columns:
        if "DID070" not in diq_sub.columns:
            raise KeyError(f"Neither DIQ070 nor DID070 found in DIQ for {cycle}")
        diq_sub["DIQ070"] = diq_sub["DID070"]
    df = _merge_cols(df, diq_sub, ("DIQ010", "DIQ160", "DIQ050", "DIQ070"))

    # Anthropometry, BPQ, SMQ
    df = _merge_cols(
        df,
        _read_xpt_optional(cycle_dir, _module_name("BMX", cycle)),
        ("BMXBMI", "BMXWAIST", "BMXHT", "BMXWT"),
    )
    df = _merge_cols(
        df, _read_xpt_optional(cycle_dir, _module_name("BPQ", cycle)), ("BPQ020", "BPQ080")
    )
    df = _merge_cols(
        df, _read_xpt_optional(cycle_dir, _module_name("SMQ", cycle)), ("SMQ020", "SMQ040")
    )

    # BPX vs BPXO
    bp_mod = _module_name("BPXO" if is_osc else "BPX", cycle)
    bpx = _read_xpt_optional(cycle_dir, bp_mod)
    if bpx is not None:
        bp_cols = (
            ("BPXOSY1", "BPXOSY2", "BPXOSY3", "BPXODI1", "BPXODI2", "BPXODI3")
            if is_osc
            else ("BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4")
        )
        bp_join = _merge_cols(df[["SEQN"]], bpx, bp_cols)
        bp_means = compute_bp_means(bp_join, is_oscillometric=is_osc)
        for col in bp_means.columns:
            df[col] = bp_means[col].to_numpy()
    df["bp_device_is_osc"] = np.int8(1 if is_osc else 0)

    # Sleep hours
    slq = _read_xpt_optional(cycle_dir, _module_name("SLQ", cycle))
    df["SLQ_sleep_hrs"] = _harmonize_sleep_hours(slq, len(df), df["SEQN"])

    # Lipids, BIOPRO, CBC
    df = _merge_cols(df, _read_xpt_optional(cycle_dir, _module_name("TCHOL", cycle)), ("LBXTC",))
    df = _merge_cols(df, _read_xpt_optional(cycle_dir, _module_name("HDL", cycle)), ("LBDHDD",))
    df = _merge_cols(
        df, _read_xpt_optional(cycle_dir, _module_name("TRIGLY", cycle)), ("LBXTR", "LBXTLG")
    )
    df = _merge_cols(
        df,
        _read_xpt_optional(cycle_dir, _module_name("BIOPRO", cycle)),
        (
            "LBXSCR",
            "LBXSATSI",
            "LBXSASSI",
            "LBXSGB",
            "LBXSGTSI",
            "LBXSUA",
            "LBXSTB",
            "LBXSAL",
            "LBXSBU",
            "LBXSTP",
            "LBXSC3SI",
            "LBXSKSI",
            "LBXSNASI",
            "LBXSCLSI",
            "LBXSPH",
            "LBXSCA",
        ),
    )
    df = _merge_cols(
        df,
        _read_xpt_optional(cycle_dir, _module_name("CBC", cycle)),
        (
            "LBXWBCSI",
            "LBXRBCSI",
            "LBXHGB",
            "LBXHCT",
            "LBXMCVSI",
            "LBXMCHSI",
            "LBXMC",
            "LBXRDW",
            "LBXPLTSI",
            "LBDNENO",
            "LBDLYMNO",
            "LBXNEPCT",
            "LBXLYPCT",
        ),
    )

    # Filter adults >= 18 before derived math
    df = df.loc[_col_float(df, "RIDAGEYR") >= 18.0].reset_index(drop=True)

    # Recode survey binaries cleanly (1=Yes->1, 2=No->0, else NaN)
    df["BPQ020"] = _binary_1_2(_col_float(df, "BPQ020"))
    df["BPQ080"] = _binary_1_2(_col_float(df, "BPQ080"))
    df["SMQ020"] = _binary_1_2(_col_float(df, "SMQ020"))
    smq040 = _col_float(df, "SMQ040")
    smq040_clean = np.full(len(df), np.nan, dtype=np.float32)
    smq040_clean[np.isin(smq040, [1.0, 2.0, 3.0])] = smq040[np.isin(smq040, [1.0, 2.0, 3.0])]
    df["SMQ040"] = smq040_clean
    dmd = _col_float(df, "DMDEDUC2")
    df["DMDEDUC2"] = np.where(np.isin(dmd, [1.0, 2.0, 3.0, 4.0, 5.0]), dmd, np.nan).astype(
        np.float32
    )
    df["INDFMPIR"] = _valid_range(_col_float(df, "INDFMPIR"), 0.0, 5.0)

    # Apply CDC assay bridging & derived clinical features
    df = apply_nhanes_assay_bridging(df, cycle=cycle)
    df = compute_clinical_derived_features(df)

    # Pregnancy 4-way status
    preg_status, _, _ = classify_ridexprg_status(df)
    df["ridexprg_status"] = preg_status

    # Design keys (cycle-prefixed so strata/PSUs stay unique when pooling)
    stra = pd.to_numeric(df["SDMVSTRA"], errors="coerce").fillna(-1).astype(int)
    psu = pd.to_numeric(df["SDMVPSU"], errors="coerce").fillna(-1).astype(int)
    df["strat_cycle"] = df["cycle"].astype(str) + "_" + stra.astype(str)
    df["psu_cycle"] = df["strat_cycle"].astype(str) + "_" + psu.astype(str)

    # Target pure_hba1c_012 + 3-part HbA1c sensitivity targets (no adjustment to raw HbA1c!)
    hba1c = _col_float(df, "LBXGH")
    df["HbA1c_pct"] = hba1c
    df["pure_hba1c_012"] = _pure_hba1c_label(hba1c, 5.7, 6.5)
    df["pure_hba1c_012_minus01"] = _pure_hba1c_label(hba1c, 5.6, 6.4)
    df["pure_hba1c_012_plus01"] = _pure_hba1c_label(hba1c, 5.8, 6.6)
    df["pure_hba1c_012_biorad_asym"] = _pure_hba1c_label(hba1c, 5.57, 6.35)
    df["pure_hba1c_012_biorad_2p3pct"] = _pure_hba1c_label(np.round(hba1c * 1.023, 1), 5.7, 6.5)
    df["is_hba1c_boundary_band"] = (
        ((hba1c >= 5.6) & (hba1c <= 5.8)) | ((hba1c >= 6.4) & (hba1c <= 6.6))
    ).astype(np.int8)

    # Honest medication skip-pattern status label
    d50 = _col_float(df, "DIQ050")
    d70 = _col_float(df, "DIQ070")
    exp_med = np.isin(d50, [1.0, 7.0, 9.0]) | np.isin(d70, [1.0, 7.0, 9.0])
    both_no = (d50 == 2.0) & (d70 == 2.0)
    df["med_status_note"] = np.where(
        exp_med,
        "explicit_med_or_ref_dk",
        np.where(both_no, "self_reported_no", "unasked_skip_pattern_not_verified_untreated"),
    )
    return df


def _add_pooled_weights(df: pd.DataFrame, weight_col: str, cycles: Sequence[str]) -> np.ndarray:
    total_dur = sum(NHANES_CYCLE_DURATIONS_YEARS[c] for c in cycles)
    durs = df["cycle"].map(NHANES_CYCLE_DURATIONS_YEARS).to_numpy(dtype=np.float64)
    raw = _col_float(df, weight_col)
    return np.where(np.isfinite(raw) & (raw > 0), raw * (durs / total_dur), 0.0)


def _support_summary(df: pd.DataFrame) -> dict[str, Any]:
    y = df["pure_hba1c_012"].to_numpy(dtype=int)
    n = len(df)
    vc = {str(c): int((y == c).sum()) for c in (0, 1, 2)}
    pct = {str(c): round(100.0 * vc[str(c)] / max(n, 1), 3) for c in (0, 1, 2)}
    return {
        "n_rows": n,
        "class_counts": vc,
        "class_pcts": pct,
        "n_strata_total": int(df["strat_cycle"].nunique()),
        "n_strata_with_c2": int(df.loc[y == 2, "strat_cycle"].nunique()),
        "n_psu_total": int(df["psu_cycle"].nunique()),
        "n_psu_with_c2": int(df.loc[y == 2, "psu_cycle"].nunique()),
    }


_SMD_DEFINITION: dict[str, str] = {
    "continuous": "(mean_kept - mean_drop) / sqrt((s_kept^2 + s_drop^2) / 2) with ddof=1 (Austin 2009)",
    "binary_category": "(p_kept - p_drop) / sqrt((p_kept*(1-p_kept) + p_drop*(1-p_drop)) / 2) (Austin 2009)",
    "thresholds": "|SMD| < 0.10 negligible; 0.10-0.20 mild; > 0.20 notable imbalance",
}


def _continuous_smd(kept_vals: np.ndarray, drop_vals: np.ndarray) -> dict[str, float | None]:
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


def _binary_category_smd(p_kept: float, p_drop: float) -> float:
    denom = float(np.sqrt(0.5 * (p_kept * (1.0 - p_kept) + p_drop * (1.0 - p_drop))))
    return (p_kept - p_drop) / denom if denom > 0.0 else 0.0


def _demographic_attrition_smd(df_all: pd.DataFrame, keep_mask: np.ndarray) -> dict[str, Any]:
    km = np.asarray(keep_mask, dtype=bool)
    sub_keep = df_all.loc[km]
    sub_drop = df_all.loc[~km]
    n_kept = len(sub_keep)
    n_drop = len(sub_drop)
    out: dict[str, Any] = {
        "smd_definition": dict(_SMD_DEFINITION),
        "n_kept": n_kept,
        "n_dropped": n_drop,
        "kept_rate_pct": round(100.0 * n_kept / max(len(df_all), 1), 2),
        "by_class": {},
        "by_sex": {},
        "by_age_group": {},
        "by_pir_tier": {},
        "by_race": {},
        "smd_continuous": {},
    }
    valid_y = df_all["pure_hba1c_012"].isin([0, 1, 2]).to_numpy()
    nk_y = max(int((valid_y & km).sum()), 1)
    nd_y = max(int((valid_y & ~km).sum()), 1)
    for c in (0, 1, 2):
        cm = valid_y & (df_all["pure_hba1c_012"].to_numpy() == c)
        tot_c = int(cm.sum())
        kept_c = int((cm & km).sum())
        drop_c = tot_c - kept_c
        pk = kept_c / nk_y
        pd_ = drop_c / nd_y
        out["by_class"][str(c)] = {
            "total": tot_c,
            "kept": kept_c,
            "kept_pct": round(100.0 * kept_c / max(tot_c, 1), 2),
            "p_kept": round(pk, 5),
            "p_drop": round(pd_, 5),
            "smd": round(_binary_category_smd(pk, pd_), 4),
        }

    race_map = {
        1.0: "Mexican American",
        2.0: "Other Hispanic",
        3.0: "Non-Hispanic White",
        4.0: "Non-Hispanic Black",
        5.0: "Other/Multi-Racial",
    }
    max_abs_smd = 0.0
    for label, col_vals in (
        ("by_sex", df_all["RIAGENDR"].map({1.0: "Male", 2.0: "Female"}).fillna("Missing")),
        (
            "by_age_group",
            pd.cut(
                df_all["RIDAGEYR"],
                bins=[17, 39, 59, 120],
                labels=["18-39", "40-59", "60+"],
            )
            .astype(object)
            .fillna("Missing"),
        ),
        (
            "by_pir_tier",
            pd.cut(
                df_all["INDFMPIR"],
                bins=[-0.01, 1.3, 3.5, 6.0],
                labels=["Low(<1.3)", "Mid(1.3-3.5)", "High(>3.5)"],
            )
            .astype(object)
            .fillna("Missing"),
        ),
        ("by_race", df_all["RIDRETH1"].map(race_map).fillna("Missing")),
    ):
        tbl: dict[str, dict[str, Any]] = {}
        vals_arr = col_vals.to_numpy()
        for g in sorted(col_vals.unique().tolist()):
            gm = vals_arr == g
            tot_g = int(gm.sum())
            kept_g = int((gm & km).sum())
            drop_g = tot_g - kept_g
            pk = kept_g / max(n_kept, 1)
            pd_ = drop_g / max(n_drop, 1)
            smd = _binary_category_smd(pk, pd_)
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

    for cont_col in ("RIDAGEYR", "BMXBMI", "INDFMPIR", "HbA1c_pct"):
        if cont_col in df_all.columns:
            vals = _col_float(df_all, cont_col)
            out["smd_continuous"][cont_col] = _continuous_smd(vals[km], vals[~km])
    out["max_abs_demographic_smd"] = round(max_abs_smd, 4)
    return out


def _build_hba1c_assay_audit(
    v3_c_dev: pd.DataFrame,
    v3_c_hold: pd.DataFrame,
    b1a_dev: pd.DataFrame,
    b1a_hold: pd.DataFrame,
    out_path: Path,
) -> dict[str, Any]:
    """Summarize 8-cycle HbA1c distribution shifts, boundary bands & Bio-Rad +2.3% impact."""

    def _cycle_stats(df: pd.DataFrame, w_col: str) -> dict[str, dict[str, Any]]:
        res: dict[str, dict[str, Any]] = {}
        for cyc, g in df.groupby("cycle", sort=True):
            h = g["HbA1c_pct"].to_numpy(dtype=np.float64)
            w = g[w_col].to_numpy(dtype=np.float64)
            y = g["pure_hba1c_012"].to_numpy(dtype=int)
            bnd = g["is_hba1c_boundary_band"].to_numpy(dtype=int)
            w_sum = float(np.sum(w))
            res[str(cyc)] = {
                "n": len(g),
                "mean_unwt": round(float(np.mean(h)), 4),
                "mean_wt": round(float(np.sum(w * h) / w_sum), 4) if w_sum > 0 else None,
                "median": round(float(np.median(h)), 2),
                "p10": round(float(np.percentile(h, 10)), 2),
                "p90": round(float(np.percentile(h, 90)), 2),
                "p95": round(float(np.percentile(h, 95)), 2),
                "pct_c0": round(100.0 * float(np.mean(y == 0)), 3),
                "pct_c1": round(100.0 * float(np.mean(y == 1)), 3),
                "pct_c2": round(100.0 * float(np.mean(y == 2)), 3),
                "pct_boundary_band": round(100.0 * float(np.mean(bnd == 1)), 3),
            }
        return res

    y_std = v3_c_hold["pure_hba1c_012"].to_numpy(dtype=int)
    reclass: dict[str, dict[str, Any]] = {}
    for col, desc in (
        ("pure_hba1c_012_minus01", "Symmetric -0.1% cutpoints (5.6 / 6.4)"),
        ("pure_hba1c_012_plus01", "Symmetric +0.1% cutpoints (5.8 / 6.6)"),
        ("pure_hba1c_012_biorad_2p3pct", "Bio-Rad -> Tosoh +2.3% scaling round(HbA1c*1.023, 1)"),
        ("pure_hba1c_012_biorad_asym", "Asymmetric Bio-Rad cutpoints (5.57 / 6.35)"),
    ):
        y_alt = v3_c_hold[col].to_numpy(dtype=int)
        flips = int((y_alt != y_std).sum())
        reclass[col] = {
            "description": desc,
            "n_reclassified": flips,
            "pct_reclassified": round(100.0 * flips / max(len(y_std), 1), 3),
            "class_counts": {str(c): int((y_alt == c).sum()) for c in (0, 1, 2)},
            "c0_to_c1": int(((y_std == 0) & (y_alt == 1)).sum()),
            "c1_to_c0": int(((y_std == 1) & (y_alt == 0)).sum()),
            "c1_to_c2": int(((y_std == 1) & (y_alt == 2)).sum()),
            "c2_to_c1": int(((y_std == 2) & (y_alt == 1)).sum()),
        }

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "analyzer_history_note": (
            "2005-2006 Tosoh G7/2.2+; 2007-2008 unexplained rightward shift; "
            "2009-2020 Tosoh G8; 2021-2023 (GHB_L) mid-cycle Tosoh G8 -> Bio-Rad D-100 "
            "(Tosoh +2.3%, r=0.999, unadjusted by CDC, no per-row analyzer flag)."
        ),
        "raw_label_modified": False,
        "v3_b1a_by_cycle": _cycle_stats(pd.concat([b1a_dev, b1a_hold], ignore_index=True), "WTPH"),
        "v3_c_by_cycle": _cycle_stats(pd.concat([v3_c_dev, v3_c_hold], ignore_index=True), "WTSAF"),
        "v3_c_holdout_2021_2023_cutpoint_reclassification": reclass,
        "pipeline_gate_note": (
            "Because up to ~10.3% of V3-C 2021-2023 holdout labels lie near the +/-0.1% boundary "
            "(and 23.4% in [5.6,5.8] or [6.4,6.6]), Job 3 MUST report all 3 sensitivity evaluations "
            "alongside the raw standard 5.7/6.5 headline metric."
        ),
    }
    _write_json_atomic(payload, out_path)
    return payload


def _composite_collision_rate(df_a: pd.DataFrame, df_b: pd.DataFrame) -> dict[str, Any]:
    def _keys(d: pd.DataFrame, yr_offset_map: dict[str, int]) -> set[tuple[Any, ...]]:
        yrs = d["cycle"].map(yr_offset_map).to_numpy(dtype=float)
        birth_est = np.rint(yrs - _col_float(d, "RIDAGEYR"))
        ht_r = np.round(_col_float(d, "BMXHT"), 1)
        sex = _col_float(d, "RIAGENDR")
        eth = _col_float(d, "RIDRETH1")
        out = set()
        for s, b, e, h in zip(sex, birth_est, eth, ht_r):
            if np.isfinite(s) and np.isfinite(b) and np.isfinite(e) and np.isfinite(h):
                out.add((int(s), int(b), int(e), float(h)))
        return out

    mid_yr = {
        "2005-2006": 2006,
        "2007-2008": 2008,
        "2009-2010": 2010,
        "2011-2012": 2012,
        "2013-2014": 2014,
        "2015-2016": 2016,
        "2017-2020": 2019,
        "2021-2023": 2022,
    }
    ka = _keys(df_a, mid_yr)
    kb = _keys(df_b, mid_yr)
    inter = len(ka & kb)
    return {
        "n_unique_dev_keys": len(ka),
        "n_unique_holdout_keys": len(kb),
        "n_quasi_id_collisions": inter,
        "holdout_collision_rate_pct": round(100.0 * inter / max(len(kb), 1), 3),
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


def build_nhanes_v3_datasets(
    raw_dir: Path = DATA_RAW_DIR / "nhanes",
    out_dir: Path = DATA_PROCESSED_DIR / "nhanes_v3",
    audit_path: Path = REPORTS_DIR / "v3" / "nhanes_clinical_audit.json",
) -> dict[str, Any]:
    """Build physically-separated NHANES V3 Dev and Semi-Blind Locked Holdout parquets."""
    frames = [harmonize_nhanes_clinical_cycle(raw_dir, c) for c in NHANES_V3_CYCLES]
    all_df = pd.concat(frames, ignore_index=True)

    # Validate allowlists match columns produced (excluding metadata)
    assert_valid_nhanes_v3_features(ALLOWED_FEATURES_V3_B1A, "V3-B1a")
    assert_valid_nhanes_v3_features(ALLOWED_FEATURES_V3_C, "V3-C")
    assert_valid_nhanes_v3_features(ALLOWED_FEATURES_V3_C_OGTT, "V3-C-OGTT")

    dev_mask_full = all_df["cycle"].isin(NHANES_V3_DEV_CYCLES)
    hold_mask_full = all_df["cycle"] == NHANES_V3_HOLDOUT_CYCLE

    # Assert SEQN disjointness between Dev and Holdout
    seqn_dev = set(all_df.loc[dev_mask_full, "SEQN"].astype(int))
    seqn_hold = set(all_df.loc[hold_mask_full, "SEQN"].astype(int))
    seqn_overlap = len(seqn_dev & seqn_hold)
    if seqn_overlap != 0:
        raise RuntimeError(f"SEQN overlap detected between Dev and Holdout: {seqn_overlap}")

    # Common eligibility masks
    _, nonpreg_eligible, ridexprg_counts = classify_ridexprg_status(all_df)
    has_hba1c = all_df["pure_hba1c_012"].isin([0, 1, 2])
    has_fpg = np.isfinite(_col_float(all_df, "FPG_bridged"))
    fast_8h = _col_float(all_df, "PHAFSTHR") >= 8.0
    diq010 = _col_float(all_df, "DIQ010")
    diq160 = _col_float(all_df, "DIQ160")
    d50 = _col_float(all_df, "DIQ050")
    d70 = _col_float(all_df, "DIQ070")
    med_excl = np.isin(d50, [1.0, 7.0, 9.0]) | np.isin(d70, [1.0, 7.0, 9.0])

    # Track cohorts
    b1a_elig = (
        nonpreg_eligible
        & has_hba1c
        & np.isin(diq010, [1.0, 2.0, 3.0])
        & (_col_float(all_df, "WTPH") > 0)
    )
    b2_elig = (
        nonpreg_eligible
        & has_hba1c
        & has_fpg
        & fast_8h
        & np.isin(diq010, [1.0, 2.0, 3.0])
        & (_col_float(all_df, "WTSAF") > 0)
    )
    c_elig = (
        nonpreg_eligible
        & has_hba1c
        & has_fpg
        & fast_8h
        & (diq010 == 2.0)
        & (diq160 == 2.0)
        & (~med_excl)
        & (_col_float(all_df, "WTSAF") > 0)
    )
    aux1_elig = (
        nonpreg_eligible
        & has_hba1c
        & has_fpg
        & fast_8h
        & (diq010 == 2.0)
        & (diq160 == 1.0)
        & (~med_excl)
        & (_col_float(all_df, "WTSAF") > 0)
    )
    aux2_elig = (
        nonpreg_eligible
        & has_hba1c
        & has_fpg
        & fast_8h
        & (diq010 == 3.0)
        & (~med_excl)
        & (_col_float(all_df, "WTSAF") > 0)
    )
    ogtt_elig = (
        nonpreg_eligible
        & has_hba1c
        & has_fpg
        & np.isfinite(_col_float(all_df, "OGTT_bridged"))
        & fast_8h
        & (diq010 == 2.0)
        & (diq160 == 2.0)
        & (~med_excl)
        & (_col_float(all_df, "WTSOG") > 0)
    )

    def _slice_with_weights(
        mask: np.ndarray, cycles: Sequence[str], w_col: str, out_w_name: str
    ) -> pd.DataFrame:
        sub = all_df.loc[mask & all_df["cycle"].isin(cycles)].copy().reset_index(drop=True)
        sub[out_w_name] = _add_pooled_weights(sub, w_col, cycles)
        return sub

    # Keep only allowlisted features + metadata columns for each track
    meta_keep = [c for c in sorted(NHANES_V3_METADATA_COLS) if c in all_df.columns]

    def _select_cols(sub: pd.DataFrame, feat_cols: Sequence[str], extra_w: str) -> pd.DataFrame:
        cols = list(dict.fromkeys([*meta_keep, extra_w, *feat_cols]))
        return sub[[c for c in cols if c in sub.columns]]

    v3_c_dev = _select_cols(
        _slice_with_weights(c_elig, NHANES_V3_DEV_CYCLES, "WTSAF", "w_pooled_saf"),
        ALLOWED_FEATURES_V3_C,
        "w_pooled_saf",
    )
    v3_c_hold = _select_cols(
        _slice_with_weights(c_elig, (NHANES_V3_HOLDOUT_CYCLE,), "WTSAF", "w_pooled_saf"),
        ALLOWED_FEATURES_V3_C,
        "w_pooled_saf",
    )
    aux1_dev = _select_cols(
        _slice_with_weights(aux1_elig, NHANES_V3_DEV_CYCLES, "WTSAF", "w_pooled_saf"),
        ALLOWED_FEATURES_V3_C,
        "w_pooled_saf",
    )
    aux1_hold = _select_cols(
        _slice_with_weights(aux1_elig, (NHANES_V3_HOLDOUT_CYCLE,), "WTSAF", "w_pooled_saf"),
        ALLOWED_FEATURES_V3_C,
        "w_pooled_saf",
    )
    aux2_dev = _select_cols(
        _slice_with_weights(aux2_elig, NHANES_V3_DEV_CYCLES, "WTSAF", "w_pooled_saf"),
        ALLOWED_FEATURES_V3_C,
        "w_pooled_saf",
    )
    aux2_hold = _select_cols(
        _slice_with_weights(aux2_elig, (NHANES_V3_HOLDOUT_CYCLE,), "WTSAF", "w_pooled_saf"),
        ALLOWED_FEATURES_V3_C,
        "w_pooled_saf",
    )
    ogtt_dev = _select_cols(
        _slice_with_weights(ogtt_elig, NHANES_OGTT_DEV_CYCLES, "WTSOG", "w_pooled_ogtt"),
        ALLOWED_FEATURES_V3_C_OGTT,
        "w_pooled_ogtt",
    )
    ogtt_hold = _select_cols(
        _slice_with_weights(ogtt_elig, (NHANES_OGTT_HOLDOUT_CYCLE,), "WTSOG", "w_pooled_ogtt"),
        ALLOWED_FEATURES_V3_C_OGTT,
        "w_pooled_ogtt",
    )
    b2_dev = _select_cols(
        _slice_with_weights(b2_elig, NHANES_V3_DEV_CYCLES, "WTSAF", "w_pooled_saf"),
        ALLOWED_FEATURES_V3_B2,
        "w_pooled_saf",
    )
    b2_hold = _select_cols(
        _slice_with_weights(b2_elig, (NHANES_V3_HOLDOUT_CYCLE,), "WTSAF", "w_pooled_saf"),
        ALLOWED_FEATURES_V3_B2,
        "w_pooled_saf",
    )
    b1a_dev = _select_cols(
        _slice_with_weights(b1a_elig, NHANES_V3_DEV_CYCLES, "WTPH", "w_pooled_b1a"),
        ALLOWED_FEATURES_V3_B1A,
        "w_pooled_b1a",
    )
    b1a_hold = _select_cols(
        _slice_with_weights(b1a_elig, (NHANES_V3_HOLDOUT_CYCLE,), "WTPH", "w_pooled_b1a"),
        ALLOWED_FEATURES_V3_B1A,
        "w_pooled_b1a",
    )

    outputs = {
        "v3_c_dev.parquet": v3_c_dev,
        "v3_c_holdout_2021_2023.parquet": v3_c_hold,
        "v3_c_aux_toldpre_dev.parquet": aux1_dev,
        "v3_c_aux_toldpre_holdout.parquet": aux1_hold,
        "v3_c_aux_borderline_dev.parquet": aux2_dev,
        "v3_c_aux_borderline_holdout.parquet": aux2_hold,
        "v3_c_ogtt_dev_2005_2014.parquet": ogtt_dev,
        "v3_c_ogtt_holdout_2015_2016.parquet": ogtt_hold,
        "v3_b2_dev.parquet": b2_dev,
        "v3_b2_holdout_2021_2023.parquet": b2_hold,
        "v3_b1a_dev.parquet": b1a_dev,
        "v3_b1a_holdout_2021_2023.parquet": b1a_hold,
    }
    for fname, frame in outputs.items():
        _write_parquet_atomic(frame, out_dir / fname)

    # Check DIQ050/DIQ070 skip breakdown inside DIQ010==2 & DIQ160==2 before med excl
    raw_v3c_mask = (
        nonpreg_eligible
        & has_hba1c
        & has_fpg
        & fast_8h
        & (diq010 == 2.0)
        & (diq160 == 2.0)
        & (_col_float(all_df, "WTSAF") > 0)
    )
    med_audit = {}
    for lbl, cm in (("dev_2005_2020", dev_mask_full), ("holdout_2021_2023", hold_mask_full)):
        s0 = all_df.loc[raw_v3c_mask & cm]
        med_audit[lbl] = {
            "n_before_med_filter": len(s0),
            "DIQ050_counts": {
                str(k): int(v) for k, v in s0["DIQ050"].value_counts(dropna=False).items()
            },
            "DIQ070_counts": {
                str(k): int(v) for k, v in s0["DIQ070"].value_counts(dropna=False).items()
            },
        }

    audit: dict[str, Any] = {
        "schema_version": "1.0.0",
        "holdout_status": "Semi-Blind Locked Holdout (locked from PLAN_v3 Rev 1 onward)",
        "total_adults_ge18": len(all_df),
        "ridexprg_4way_counts": ridexprg_counts,
        "seqn_dev_holdout_overlap": seqn_overlap,
        "composite_quasi_id_dev_vs_holdout": _composite_collision_rate(
            all_df.loc[dev_mask_full], all_df.loc[hold_mask_full]
        ),
        "medication_skip_audit_v3c": med_audit,
        "tracks": {
            "V3-C_dev": _support_summary(v3_c_dev),
            "V3-C_holdout_2021_2023": _support_summary(v3_c_hold),
            "V3-C-Aux-ToldPre_dev": _support_summary(aux1_dev),
            "V3-C-Aux-ToldPre_holdout": _support_summary(aux1_hold),
            "V3-C-Aux-Borderline_dev": _support_summary(aux2_dev),
            "V3-C-Aux-Borderline_holdout": _support_summary(aux2_hold),
            "V3-C-OGTT_dev_2005_2014": _support_summary(ogtt_dev),
            "V3-C-OGTT_holdout_2015_2016": _support_summary(ogtt_hold),
            "V3-B2_dev": _support_summary(b2_dev),
            "V3-B2_holdout_2021_2023": _support_summary(b2_hold),
            "V3-B1a_dev": _support_summary(b1a_dev),
            "V3-B1a_holdout_2021_2023": _support_summary(b1a_hold),
        },
        "attrition_v3c_dev": _demographic_attrition_smd(
            all_df.loc[dev_mask_full], (c_elig & dev_mask_full)[dev_mask_full].to_numpy()
        ),
        "attrition_v3c_holdout": _demographic_attrition_smd(
            all_df.loc[hold_mask_full], (c_elig & hold_mask_full)[hold_mask_full].to_numpy()
        ),
        "output_dir": to_repo_relative(out_dir),
    }
    _write_json_atomic(audit, audit_path)
    _build_hba1c_assay_audit(
        v3_c_dev=v3_c_dev,
        v3_c_hold=v3_c_hold,
        b1a_dev=b1a_dev,
        b1a_hold=b1a_hold,
        out_path=audit_path.parent / "nhanes_hba1c_assay_audit.json",
    )
    return audit
