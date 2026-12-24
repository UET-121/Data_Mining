"""NHANES (2005–2023) lab-validated diabetes audit & signal-ceiling benchmark.

Cross-checks BRFSS-style self-reported diabetes status (``DIQ010`` / ``DIQ160``) against
clinical ADA laboratory biomarkers (``HbA1c`` / ``LBXGH``, fasting plasma glucose
``FPG`` / ``LBXGLU``, and optional 2-hour oral glucose tolerance test ``OGTT`` / ``LBXGLT``
for 2005–2016) to quantify:
1. How much true Prediabetes (Class 1) and Diabetes (Class 2) is missed by self-reports.
2. How much discrimination (ROC-AUC / PR-AUC_1 / Macro-F1) improves when adding measured
   anthropometry (waist/hip) or a cross-biomarker blood test (FPG predicting HbA1c).

Note: NHANES is kept strictly isolated as an independent validation dataset and is never
merged into BRFSS training matrices.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold

from data_mining.config import (
    CLASS_IDS,
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
)
from data_mining.evaluate import nested_cv_threshold_evaluation
from data_mining.paths import to_repo_relative

V2_FIGURES_DIR: Path = REPORTS_DIR / "v2" / "figures"

matplotlib.use("Agg")
import matplotlib.pyplot as plt

NHANES_CYCLE_SPECS: dict[str, dict[str, str]] = {
    "2005-2006": {
        "demo": "DEMO_D.xpt",
        "diq": "DIQ_D.xpt",
        "bmx": "BMX_D.xpt",
        "bpq": "BPQ_D.xpt",
        "ghb": "GHB_D.xpt",
        "glu": "GLU_D.xpt",
        "ogtt": "OGTT_D.xpt",
        "wt_exam": "WTMEC2YR",
        "wt_hba1c": "WTMEC2YR",
        "wt_fasting": "WTSAF2YR",
        "wt_ogtt": "WTSOG2YR",
    },
    "2007-2008": {
        "demo": "DEMO_E.xpt",
        "diq": "DIQ_E.xpt",
        "bmx": "BMX_E.xpt",
        "bpq": "BPQ_E.xpt",
        "ghb": "GHB_E.xpt",
        "glu": "GLU_E.xpt",
        "ogtt": "OGTT_E.xpt",
        "wt_exam": "WTMEC2YR",
        "wt_hba1c": "WTMEC2YR",
        "wt_fasting": "WTSAF2YR",
        "wt_ogtt": "WTSOG2YR",
    },
    "2009-2010": {
        "demo": "DEMO_F.xpt",
        "diq": "DIQ_F.xpt",
        "bmx": "BMX_F.xpt",
        "bpq": "BPQ_F.xpt",
        "ghb": "GHB_F.xpt",
        "glu": "GLU_F.xpt",
        "ogtt": "OGTT_F.xpt",
        "wt_exam": "WTMEC2YR",
        "wt_hba1c": "WTMEC2YR",
        "wt_fasting": "WTSAF2YR",
        "wt_ogtt": "WTSOG2YR",
    },
    "2011-2012": {
        "demo": "DEMO_G.xpt",
        "diq": "DIQ_G.xpt",
        "bmx": "BMX_G.xpt",
        "bpq": "BPQ_G.xpt",
        "ghb": "GHB_G.xpt",
        "glu": "GLU_G.xpt",
        "ogtt": "OGTT_G.xpt",
        "wt_exam": "WTMEC2YR",
        "wt_hba1c": "WTMEC2YR",
        "wt_fasting": "WTSAF2YR",
        "wt_ogtt": "WTSOG2YR",
    },
    "2013-2014": {
        "demo": "DEMO_H.xpt",
        "diq": "DIQ_H.xpt",
        "bmx": "BMX_H.xpt",
        "bpq": "BPQ_H.xpt",
        "ghb": "GHB_H.xpt",
        "glu": "GLU_H.xpt",
        "ogtt": "OGTT_H.xpt",
        "wt_exam": "WTMEC2YR",
        "wt_hba1c": "WTMEC2YR",
        "wt_fasting": "WTSAF2YR",
        "wt_ogtt": "WTSOG2YR",
    },
    "2015-2016": {
        "demo": "DEMO_I.xpt",
        "diq": "DIQ_I.xpt",
        "bmx": "BMX_I.xpt",
        "bpq": "BPQ_I.xpt",
        "ghb": "GHB_I.xpt",
        "glu": "GLU_I.xpt",
        "ogtt": "OGTT_I.xpt",
        "wt_exam": "WTMEC2YR",
        "wt_hba1c": "WTMEC2YR",
        "wt_fasting": "WTSAF2YR",
        "wt_ogtt": "WTSOG2YR",
    },
    "2017-2020": {
        "demo": "P_DEMO.xpt",
        "diq": "P_DIQ.xpt",
        "bmx": "P_BMX.xpt",
        "bpq": "P_BPQ.xpt",
        "ghb": "P_GHB.xpt",
        "glu": "P_GLU.xpt",
        "wt_exam": "WTMECPRP",
        "wt_hba1c": "WTMECPRP",
        "wt_fasting": "WTSAFPRP",
    },
    "2021-2023": {
        "demo": "DEMO_L.xpt",
        "diq": "DIQ_L.xpt",
        "bmx": "BMX_L.xpt",
        "bpq": "BPQ_L.xpt",
        "ghb": "GHB_L.xpt",
        "glu": "GLU_L.xpt",
        "wt_exam": "WTMEC2YR",
        "wt_hba1c": "WTPH2YR",
        "wt_fasting": "WTSAF2YR",
    },
}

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

NHANES_SURVEY_COLS: list[str] = [
    "Age",
    "Age_BRFSS_1_13",
    "Sex",
    "BMI",
    "HighBP",
    "HighChol",
    "Education",
    "Marital",
    "Race",
    "IncomePIR",
]
NHANES_ANTHRO_COLS: list[str] = [
    "Height_cm",
    "Weight_kg",
    "Waist_cm",
    "Hip_cm",
    "WaistHeightRatio",
    "WaistHipRatio",
]
NHANES_LEAK_DENYLIST: frozenset[str] = frozenset(
    {
        "DIQ010",
        "DIQ160",
        "DIQ050",
        "DIQ070",
        "DID040",
        "LBXGH",
        "LBXGLU",
        "LBXGLT",
        "LBDGLUSI",
        "HbA1c_pct",
        "FPG_mgdl",
        "OGTT_mgdl",
        "self_report_012",
        "lab_hba1c_012",
        "lab_ada_combined_012",
        "lab_ada_ogtt_012",
    }
)


def assert_no_nhanes_leak(feature_cols: Sequence[str], allow_fpg: bool = False) -> None:
    """Raise ValueError if a feature list contains target or forbidden lab/diagnosis columns."""
    allowed = {"FPG_mgdl"} if allow_fpg else set()
    bad = sorted(col for col in feature_cols if col in NHANES_LEAK_DENYLIST and col not in allowed)
    if bad:
        raise ValueError(f"Leakage columns detected in NHANES feature list: {bad}")


def map_age_to_brfss(age_years: np.ndarray) -> np.ndarray:
    """Map continuous age (18+) to CDC BRFSS ``_AGEG5YR`` 1..13 five-year bins."""
    out = np.full(len(age_years), np.nan, dtype=np.float32)
    valid = np.isfinite(age_years) & (age_years >= 18.0)
    # 18-24 -> 1, 25-29 -> 2, ..., 75-79 -> 12, 80+ -> 13
    bins = np.floor((age_years[valid] - 15.0) / 5.0)
    out[valid] = np.clip(bins, 1.0, 13.0).astype(np.float32)
    return out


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


def _valid_int_codes(arr: np.ndarray, lo: int, hi: int) -> np.ndarray:
    out = np.full(len(arr), np.nan, dtype=np.float32)
    mask = np.isfinite(arr) & (arr >= float(lo)) & (arr <= float(hi))
    out[mask] = np.rint(arr[mask]).astype(np.float32)
    return out


def _col_float(df: pd.DataFrame, col: str) -> np.ndarray:
    if col not in df.columns:
        return np.full(len(df), np.nan, dtype=np.float64)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)


def _harmonize_marital_legacy(arr: np.ndarray) -> np.ndarray:
    """Map legacy NHANES ``DMDMARTL`` (1..6) onto ``DMDMARTZ`` (1..3) codes."""
    out = np.full(len(arr), np.nan, dtype=np.float32)
    out[np.isin(arr, [1.0, 6.0])] = 1.0  # Married / living with partner
    out[np.isin(arr, [2.0, 3.0, 4.0])] = 2.0  # Widowed / divorced / separated
    out[arr == 5.0] = 3.0  # Never married
    return out


def harmonize_nhanes_tables(
    demo: pd.DataFrame,
    diq: pd.DataFrame,
    bmx: pd.DataFrame,
    bpq: pd.DataFrame,
    ghb: pd.DataFrame,
    glu: pd.DataFrame,
    cycle: str,
    ogtt: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Join NHANES module tables by SEQN, filter adults, decode variables, and build ADA labels."""
    spec = NHANES_CYCLE_SPECS[cycle]

    # Select only needed columns before left-joining onto DEMO to prevent suffix collisions.
    demo_keep = [
        c
        for c in (
            "SEQN",
            "RIAGENDR",
            "RIDAGEYR",
            "RIDRETH3",
            "RIDRETH1",
            "DMDEDUC2",
            "DMDMARTZ",
            "DMDMARTL",
            "RIDEXPRG",
            "INDFMPIR",
            spec["wt_exam"],
        )
        if c in demo.columns
    ]
    diq_keep = [c for c in ("SEQN", "DIQ010", "DIQ160") if c in diq.columns]
    bmx_keep = [
        c for c in ("SEQN", "BMXBMI", "BMXHT", "BMXWT", "BMXWAIST", "BMXHIP") if c in bmx.columns
    ]
    bpq_keep = [c for c in ("SEQN", "BPQ020", "BPQ080") if c in bpq.columns]
    ghb_keep = [c for c in ("SEQN", "LBXGH", spec["wt_hba1c"]) if c in ghb.columns]
    glu_keep = [c for c in ("SEQN", "LBXGLU", spec["wt_fasting"]) if c in glu.columns]

    # Rename lab weight if it matches exam weight (e.g. WTMECPRP / WTMEC2YR) to avoid collision.
    ghb_sub = ghb[ghb_keep].copy()
    if spec["wt_hba1c"] == spec["wt_exam"] and spec["wt_hba1c"] in ghb_sub.columns:
        ghb_sub = ghb_sub.drop(columns=[spec["wt_hba1c"]])

    merged = (
        demo[demo_keep]
        .merge(diq[diq_keep], on="SEQN", how="left")
        .merge(bmx[bmx_keep], on="SEQN", how="left")
        .merge(bpq[bpq_keep], on="SEQN", how="left")
        .merge(ghb_sub, on="SEQN", how="left")
        .merge(glu[glu_keep], on="SEQN", how="left")
    )
    if ogtt is not None and "wt_ogtt" in spec:
        ogtt_keep = [c for c in ("SEQN", "LBXGLT", spec["wt_ogtt"]) if c in ogtt.columns]
        merged = merged.merge(ogtt[ogtt_keep], on="SEQN", how="left")

    n_total = len(merged)
    age_all = _col_float(merged, "RIDAGEYR")
    adult_mask = np.isfinite(age_all) & (age_all >= 18.0)
    adults = merged.loc[adult_mask].reset_index(drop=True)
    stats = {
        "rows_total_in_demo": n_total,
        "rows_dropped_under_18": int((~adult_mask).sum()),
        "rows_adults": len(adults),
    }

    age = _col_float(adults, "RIDAGEYR")
    sex_raw = _col_float(adults, "RIAGENDR")
    sex = np.full(len(adults), np.nan, dtype=np.float32)
    sex[sex_raw == 1.0] = 1.0  # Male
    sex[sex_raw == 2.0] = 0.0  # Female

    height = _valid_range(_col_float(adults, "BMXHT"), 91.0, 244.0)
    weight = _valid_range(_col_float(adults, "BMXWT"), 23.0, 295.0)
    bmi = _valid_range(_col_float(adults, "BMXBMI"), 12.0, 70.0)
    waist = _valid_range(_col_float(adults, "BMXWAIST"), 40.0, 200.0)
    hip = _valid_range(_col_float(adults, "BMXHIP"), 50.0, 200.0)

    whr_ht = np.where(
        np.isfinite(waist) & np.isfinite(height) & (height > 0), waist / height, np.nan
    )
    whr_hip = np.where(np.isfinite(waist) & np.isfinite(hip) & (hip > 0), waist / hip, np.nan)

    hba1c = _valid_range(_col_float(adults, "LBXGH"), 2.0, 25.0)
    fpg = _valid_range(_col_float(adults, "LBXGLU"), 20.0, 900.0)
    ogtt_mgdl = _valid_range(_col_float(adults, "LBXGLT"), 20.0, 1000.0)

    wt_exam = _valid_range(_col_float(adults, spec["wt_exam"]), 0.0, 1e9)
    wt_hba1c = (
        wt_exam.copy()
        if spec["wt_hba1c"] == spec["wt_exam"]
        else _valid_range(_col_float(adults, spec["wt_hba1c"]), 0.0, 1e9)
    )
    wt_fasting = _valid_range(_col_float(adults, spec["wt_fasting"]), 0.0, 1e9)
    wt_ogtt = (
        _valid_range(_col_float(adults, spec["wt_ogtt"]), 0.0, 1e9)
        if "wt_ogtt" in spec
        else np.full(len(adults), np.nan, dtype=np.float32)
    )

    if "RIDRETH3" in adults.columns:
        race = _valid_int_codes(_col_float(adults, "RIDRETH3"), 1, 7)
    else:
        race = _valid_int_codes(_col_float(adults, "RIDRETH1"), 1, 5)

    if "DMDMARTZ" in adults.columns:
        marital = _valid_int_codes(_col_float(adults, "DMDMARTZ"), 1, 3)
    else:
        marital = _harmonize_marital_legacy(_col_float(adults, "DMDMARTL"))

    diq010 = _col_float(adults, "DIQ010")
    diq160 = _col_float(adults, "DIQ160")
    is_preg = (_col_float(adults, "RIDEXPRG") == 1.0).astype(np.int8)

    # Self-reported 3-class label (mirroring BRFSS Diabetes_012)
    self_rep = np.full(len(adults), np.nan, dtype=np.float32)
    self_rep[diq010 == 1.0] = 2.0
    self_rep[(diq010 == 3.0) | ((diq010 == 2.0) & (diq160 == 1.0))] = 1.0
    self_rep[(diq010 == 2.0) & (diq160 == 2.0)] = 0.0

    # Lab ADA label using HbA1c + diagnosed diabetes
    diq_valid = np.isin(diq010, [1.0, 2.0, 3.0])
    lab_hba1c = np.full(len(adults), np.nan, dtype=np.float32)
    has_hba1c = np.isfinite(hba1c) & diq_valid
    lab_hba1c[has_hba1c & (hba1c < 5.7)] = 0.0
    lab_hba1c[has_hba1c & (hba1c >= 5.7) & (hba1c < 6.5)] = 1.0
    lab_hba1c[diq_valid & ((diq010 == 1.0) | (np.isfinite(hba1c) & (hba1c >= 6.5)))] = 2.0
    # Ensure non-diagnosed rows without HbA1c remain NaN.
    lab_hba1c[~((diq010 == 1.0) | has_hba1c)] = np.nan

    # Full ADA label combining HbA1c + FPG on the fasting subsample
    lab_comb = np.full(len(adults), np.nan, dtype=np.float32)
    has_both = np.isfinite(hba1c) & np.isfinite(fpg) & diq_valid
    diab_comb = (
        (diq010 == 1.0)
        | (np.isfinite(hba1c) & (hba1c >= 6.5))
        | (np.isfinite(fpg) & (fpg >= 126.0))
    )
    pred_comb = (
        has_both
        & (~diab_comb)
        & (((hba1c >= 5.7) & (hba1c < 6.5)) | ((fpg >= 100.0) & (fpg < 126.0)))
    )
    norm_comb = has_both & (~diab_comb) & (hba1c < 5.7) & (fpg < 100.0)
    lab_comb[norm_comb] = 0.0
    lab_comb[pred_comb] = 1.0
    lab_comb[diq_valid & diab_comb & (has_both | (diq010 == 1.0))] = 2.0

    # Separate 3-criteria ADA label adding 2-hour OGTT (2005–2016 subsample only)
    lab_ogtt = np.full(len(adults), np.nan, dtype=np.float32)
    has_three = has_both & np.isfinite(ogtt_mgdl)
    diab_ogtt = diab_comb | (np.isfinite(ogtt_mgdl) & (ogtt_mgdl >= 200.0))
    pred_ogtt = (
        has_three
        & (~diab_ogtt)
        & (
            ((hba1c >= 5.7) & (hba1c < 6.5))
            | ((fpg >= 100.0) & (fpg < 126.0))
            | ((ogtt_mgdl >= 140.0) & (ogtt_mgdl < 200.0))
        )
    )
    norm_ogtt = has_three & (~diab_ogtt) & (hba1c < 5.7) & (fpg < 100.0) & (ogtt_mgdl < 140.0)
    lab_ogtt[norm_ogtt] = 0.0
    lab_ogtt[pred_ogtt] = 1.0
    lab_ogtt[diq_valid & diab_ogtt & (has_three | (diq010 == 1.0))] = 2.0

    ogtt_only_pred = (
        has_three
        & (diq010 != 1.0)
        & (hba1c < 5.7)
        & (fpg < 100.0)
        & (ogtt_mgdl >= 140.0)
        & (ogtt_mgdl < 200.0)
    ).astype(np.int8)

    # Undiagnosed flags relative to HbA1c gold standard
    undiag_pred = ((self_rep == 0.0) & (lab_hba1c == 1.0)).astype(np.int8)
    undiag_diab = (((self_rep == 0.0) | (self_rep == 1.0)) & (lab_hba1c == 2.0)).astype(np.int8)

    df_out = pd.DataFrame(
        {
            "cycle": cycle,
            "SEQN": adults["SEQN"].to_numpy(dtype=np.int64),
            "Age": age.astype(np.float32),
            "Age_BRFSS_1_13": map_age_to_brfss(age),
            "Sex": sex,
            "Race": race,
            "Education": _valid_int_codes(_col_float(adults, "DMDEDUC2"), 1, 5),
            "Marital": marital,
            "IncomePIR": _valid_range(_col_float(adults, "INDFMPIR"), 0.0, 5.0),
            "is_pregnant": is_preg,
            "HighBP": _binary_1_2(_col_float(adults, "BPQ020")),
            "HighChol": _binary_1_2(_col_float(adults, "BPQ080")),
            "BMI": bmi,
            "Height_cm": height,
            "Weight_kg": weight,
            "Waist_cm": waist,
            "Hip_cm": hip,
            "WaistHeightRatio": whr_ht.astype(np.float32),
            "WaistHipRatio": whr_hip.astype(np.float32),
            "HbA1c_pct": hba1c,
            "FPG_mgdl": fpg,
            "OGTT_mgdl": ogtt_mgdl,
            "wt_exam": wt_exam,
            "wt_hba1c": wt_hba1c,
            "wt_fasting": wt_fasting,
            "wt_ogtt": wt_ogtt,
            "self_report_012": self_rep,
            "lab_hba1c_012": lab_hba1c,
            "lab_ada_combined_012": lab_comb,
            "lab_ada_ogtt_012": lab_ogtt,
            "ogtt_only_prediabetes": ogtt_only_pred,
            "is_undiagnosed_prediabetes": undiag_pred,
            "is_undiagnosed_diabetes": undiag_diab,
        }
    )
    stats["rows_pregnant"] = int(is_preg.sum())
    return df_out, stats


def load_nhanes_cycle(
    cycle: str,
    raw_dir: Path = DATA_RAW_DIR / "nhanes",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Read raw XPT files for one NHANES cycle and return harmonized adult DataFrame."""
    spec = NHANES_CYCLE_SPECS[cycle]
    cdir = raw_dir / cycle
    tables = {
        key: pd.read_sas(cdir / spec[key], format="xport", encoding="infer")
        for key in ("demo", "diq", "bmx", "bpq", "ghb", "glu")
    }
    ogtt_df: pd.DataFrame | None = None
    if "ogtt" in spec and (cdir / spec["ogtt"]).exists():
        ogtt_df = pd.read_sas(cdir / spec["ogtt"], format="xport", encoding="infer")
    return harmonize_nhanes_tables(
        tables["demo"],
        tables["diq"],
        tables["bmx"],
        tables["bpq"],
        tables["ghb"],
        tables["glu"],
        cycle=cycle,
        ogtt=ogtt_df,
    )


def build_nhanes_clean_dataset(
    raw_dir: Path = DATA_RAW_DIR / "nhanes",
    out_path: Path = DATA_PROCESSED_DIR / "nhanes" / "nhanes_adults_clean.parquet",
    cycles: Sequence[str] = tuple(NHANES_CYCLE_SPECS.keys()),
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load, harmonize, combine NHANES cycles, and save compact Parquet atomically."""
    frames: list[pd.DataFrame] = []
    cycle_stats: dict[str, Any] = {}
    for cycle in cycles:
        df_c, stats = load_nhanes_cycle(cycle, raw_dir=raw_dir)
        frames.append(df_c)
        cycle_stats[cycle] = stats

    df = pd.concat(frames, ignore_index=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    try:
        df.to_parquet(tmp, index=False, compression="zstd")
        os.replace(tmp, out_path)
    finally:
        tmp.unlink(missing_ok=True)

    meta = {
        "cycles": list(cycles),
        "output_file": to_repo_relative(out_path),
        "rows_total_adults": len(df),
        "cycle_stats": cycle_stats,
    }
    return df, meta


# --------------------------------------------------------------------------- discordance audit
def _summarize_pair(
    sub: pd.DataFrame,
    lab_col: str,
    wt_col: str,
    cycle_label: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    valid = sub[["self_report_012", lab_col, wt_col]].dropna().copy()
    valid = valid[valid[wt_col] > 0.0]
    y_self = valid["self_report_012"].to_numpy(dtype=int)
    y_lab = valid[lab_col].to_numpy(dtype=int)
    w = valid[wt_col].to_numpy(dtype=np.float64)

    n = len(valid)
    w_sum = float(w.sum()) if n > 0 else 1.0

    cm_rows: list[dict[str, Any]] = []
    for true_c in CLASS_IDS:
        for pred_c in CLASS_IDS:
            m = (y_lab == true_c) & (y_self == pred_c)
            cm_rows.append(
                {
                    "cycle": cycle_label,
                    "lab_reference": lab_col,
                    "true_lab_class": true_c,
                    "self_report_class": pred_c,
                    "count": int(m.sum()),
                    "weighted_share_pct": round(100.0 * float(w[m].sum()) / w_sum, 4),
                }
            )

    def _rate(num_mask: np.ndarray, den_mask: np.ndarray) -> tuple[float, float]:
        cnt_d = int(den_mask.sum())
        wt_d = float(w[den_mask].sum())
        u_r = round(100.0 * float(num_mask.sum()) / cnt_d, 2) if cnt_d > 0 else 0.0
        w_r = round(100.0 * float(w[num_mask].sum()) / wt_d, 2) if wt_d > 0 else 0.0
        return u_r, w_r

    lab1 = y_lab == 1
    lab2 = y_lab == 2
    p1_missed_u, p1_missed_w = _rate(lab1 & (y_self == 0), lab1)
    p1_rec_u, p1_rec_w = _rate(lab1 & (y_self == 1), lab1)
    d2_undiag_u, d2_undiag_w = _rate(lab2 & (y_self != 2), lab2)
    d2_as0_u, d2_as0_w = _rate(lab2 & (y_self == 0), lab2)
    d2_rec_u, d2_rec_w = _rate(lab2 & (y_self == 2), lab2)

    prev_self_w = {str(c): round(100.0 * float(w[y_self == c].sum()) / w_sum, 2) for c in CLASS_IDS}
    prev_lab_w = {str(c): round(100.0 * float(w[y_lab == c].sum()) / w_sum, 2) for c in CLASS_IDS}
    prev_self_u = {
        str(c): round(100.0 * float((y_self == c).mean()), 2) if n > 0 else 0.0 for c in CLASS_IDS
    }
    prev_lab_u = {
        str(c): round(100.0 * float((y_lab == c).mean()), 2) if n > 0 else 0.0 for c in CLASS_IDS
    }

    kappa = round(float(cohen_kappa_score(y_lab, y_self, weights="quadratic")), 4) if n > 0 else 0.0

    summary = {
        "cycle": cycle_label,
        "lab_reference": lab_col,
        "weight_col": wt_col,
        "n_samples": n,
        "prevalence_self_unweighted_pct": prev_self_u,
        "prevalence_lab_unweighted_pct": prev_lab_u,
        "prevalence_self_weighted_pct": prev_self_w,
        "prevalence_lab_weighted_pct": prev_lab_w,
        "prediabetes_missed_as_class0_unweighted_pct": p1_missed_u,
        "prediabetes_missed_as_class0_weighted_pct": p1_missed_w,
        "prediabetes_self_report_recall_unweighted_pct": p1_rec_u,
        "prediabetes_self_report_recall_weighted_pct": p1_rec_w,
        "diabetes_undiagnosed_any_unweighted_pct": d2_undiag_u,
        "diabetes_undiagnosed_any_weighted_pct": d2_undiag_w,
        "diabetes_missed_as_class0_unweighted_pct": d2_as0_u,
        "diabetes_missed_as_class0_weighted_pct": d2_as0_w,
        "diabetes_self_report_recall_unweighted_pct": d2_rec_u,
        "diabetes_self_report_recall_weighted_pct": d2_rec_w,
        "cohen_kappa_quadratic": kappa,
    }
    return summary, cm_rows


def rescale_pooled_weights(df: pd.DataFrame, wt_col: str) -> pd.Series:
    """Rescale NHANES survey weights when pooling cycles with unequal durations."""
    present_cycles = sorted(df["cycle"].unique().tolist())
    durations = {c: NHANES_CYCLE_DURATIONS_YEARS.get(c, 2.0) for c in present_cycles}
    total_dur = float(sum(durations.values())) if durations else 1.0
    factors = df["cycle"].map(lambda c: durations.get(str(c), 2.0) / total_dur).astype(np.float64)
    return df[wt_col].astype(np.float64) * factors


def compute_discordance_audit(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute unweighted and NCHS-weighted discordance audits excluding active pregnancies."""
    non_preg = df[df["is_pregnant"] == 0].copy()
    excluded_preg = len(df) - len(non_preg)
    present_cycles = sorted(non_preg["cycle"].unique().tolist())

    rate_rows: list[dict[str, Any]] = []
    cm_all: list[dict[str, Any]] = []

    for cycle in present_cycles:
        sub = non_preg[non_preg["cycle"] == cycle]
        for lab_col, wt_col in (
            ("lab_hba1c_012", "wt_hba1c"),
            ("lab_ada_combined_012", "wt_fasting"),
        ):
            summary, cm_rows = _summarize_pair(sub, lab_col, wt_col, cycle)
            rate_rows.append(summary)
            cm_all.extend(cm_rows)

    # Pooled audit with NCHS unequal-cycle duration weight rescaling
    pooled = non_preg.copy()
    for lab_col, wt_col in (
        ("lab_hba1c_012", "wt_hba1c"),
        ("lab_ada_combined_012", "wt_fasting"),
    ):
        pooled_wt_col = f"__pooled_{wt_col}"
        pooled[pooled_wt_col] = rescale_pooled_weights(pooled, wt_col)
        summary, cm_rows = _summarize_pair(pooled, lab_col, pooled_wt_col, "pooled")
        summary["weight_col"] = f"{wt_col}_duration_rescaled"
        rate_rows.append(summary)
        cm_all.extend(cm_rows)

    ogtt_summary: dict[str, Any] = {}
    if "lab_ada_ogtt_012" in non_preg.columns:
        ogtt_valid = non_preg.dropna(subset=["self_report_012", "lab_ada_ogtt_012"])
        ogtt_only_n = (
            int(ogtt_valid["ogtt_only_prediabetes"].sum())
            if "ogtt_only_prediabetes" in ogtt_valid.columns
            else 0
        )
        ogtt_summary = {
            "n_rows_valid_ogtt_cohort": len(ogtt_valid),
            "n_prediabetes_ada_ogtt": int((ogtt_valid["lab_ada_ogtt_012"] == 1.0).sum()),
            "n_ogtt_only_prediabetes_missed_by_hba1c_and_fpg": ogtt_only_n,
        }

    rates_df = pd.DataFrame(rate_rows)
    cm_df = pd.DataFrame(cm_all)
    audit_meta = {
        "cycles": present_cycles,
        "rows_excluded_pregnant": excluded_preg,
        "rows_non_pregnant": len(non_preg),
        "ogtt_separate_label_audit": ogtt_summary,
    }
    return rates_df, cm_df, audit_meta


# --------------------------------------------------------------------------- signal ceiling CV
def _cv_lgbm_nested(
    X: pd.DataFrame,
    y: np.ndarray,
    experiment_name: str,
    n_splits: int = 5,
    random_state: int = RANDOM_STATE,
) -> dict[str, Any]:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_proba = np.zeros((len(y), len(CLASS_IDS)), dtype=np.float64)

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y)):
        model = LGBMClassifier(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state + fold_idx,
            n_jobs=4,
            verbose=-1,
        )
        model.fit(X.iloc[tr_idx], y[tr_idx])
        oof_proba[va_idx] = model.predict_proba(X.iloc[va_idx])

    weights, metrics = nested_cv_threshold_evaluation(
        y, oof_proba, n_splits=n_splits, random_state=random_state
    )
    return {
        "experiment": experiment_name,
        "n_samples": len(y),
        "n_features": X.shape[1],
        "multipliers": [round(float(w), 4) for w in weights],
        "macro_f1": round(float(metrics["macro_f1"]), 4),
        "balanced_accuracy": round(float(metrics["balanced_accuracy"]), 4),
        "roc_auc_ovr_macro": round(float(metrics["roc_auc_ovr_macro"]), 4),
        "pr_auc_ovr_macro": round(float(metrics["pr_auc_ovr_macro"]), 4),
        "pr_auc_1": round(float(metrics["pr_auc_1"]), 4),
        "recall_0": round(float(metrics["recall_0"]), 4),
        "recall_1": round(float(metrics["recall_1"]), 4),
        "recall_2": round(float(metrics["recall_2"]), 4),
        "accuracy": round(float(metrics["accuracy"]), 4),
    }


def run_signal_ceiling_benchmark(df: pd.DataFrame) -> pd.DataFrame:
    """Compare BRFSS-like survey features vs measured exam & cross-biomarker FPG features."""
    non_preg = df[df["is_pregnant"] == 0].copy()

    # Main adult cohort with valid self-report & HbA1c labels.
    main_df = non_preg.dropna(subset=["self_report_012", "lab_hba1c_012"]).copy()
    assert_no_nhanes_leak(NHANES_SURVEY_COLS, allow_fpg=False)
    assert_no_nhanes_leak(NHANES_SURVEY_COLS + NHANES_ANTHRO_COLS, allow_fpg=False)

    # Fasting subsample for non-circular cross-biomarker check (FPG predicting HbA1c).
    fast_df = main_df.dropna(subset=["FPG_mgdl"]).copy()
    fpg_cols = NHANES_SURVEY_COLS + NHANES_ANTHRO_COLS + ["FPG_mgdl"]
    assert_no_nhanes_leak(fpg_cols, allow_fpg=True)

    results = [
        _cv_lgbm_nested(
            main_df[NHANES_SURVEY_COLS],
            main_df["self_report_012"].to_numpy(dtype=int),
            "1_survey_only__to__self_report",
        ),
        _cv_lgbm_nested(
            main_df[NHANES_SURVEY_COLS],
            main_df["lab_hba1c_012"].to_numpy(dtype=int),
            "2_survey_only__to__lab_hba1c",
        ),
        _cv_lgbm_nested(
            main_df[NHANES_SURVEY_COLS + NHANES_ANTHRO_COLS],
            main_df["lab_hba1c_012"].to_numpy(dtype=int),
            "3_survey_plus_waist_hip__to__lab_hba1c",
        ),
        _cv_lgbm_nested(
            fast_df[NHANES_SURVEY_COLS + NHANES_ANTHRO_COLS],
            fast_df["lab_hba1c_012"].to_numpy(dtype=int),
            "4a_fasting_cohort_no_fpg__to__lab_hba1c",
        ),
        _cv_lgbm_nested(
            fast_df[fpg_cols],
            fast_df["lab_hba1c_012"].to_numpy(dtype=int),
            "4b_fasting_cohort_plus_fpg__to__lab_hba1c",
        ),
    ]
    return pd.DataFrame(results)


# --------------------------------------------------------------------------- visualization
def plot_nhanes_discordance(
    rates_df: pd.DataFrame,
    cm_df: pd.DataFrame,
    save_path: Path = V2_FIGURES_DIR / "nhanes_self_report_vs_lab.png",
) -> Path:
    """Plot pooled weighted prevalence gap & self-report vs ADA lab confusion matrix."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))

    # Left: Pooled weighted prevalence (Self-report vs Lab HbA1c vs Lab HbA1c+FPG)
    p_hba = rates_df[
        (rates_df["cycle"] == "pooled") & (rates_df["lab_reference"] == "lab_hba1c_012")
    ].iloc[0]
    p_comb = rates_df[
        (rates_df["cycle"] == "pooled") & (rates_df["lab_reference"] == "lab_ada_combined_012")
    ].iloc[0]
    classes = ["No Diabetes (0)", "Prediabetes (1)", "Diabetes (2)"]
    x = np.arange(3)
    w = 0.25
    vals_self = [p_hba["prevalence_self_weighted_pct"][str(c)] for c in CLASS_IDS]
    vals_hba = [p_hba["prevalence_lab_weighted_pct"][str(c)] for c in CLASS_IDS]
    vals_comb = [p_comb["prevalence_lab_weighted_pct"][str(c)] for c in CLASS_IDS]

    axes[0].bar(x - w, vals_self, width=w, label="Self-Report (BRFSS-like)", color="#4C72B0")
    axes[0].bar(x, vals_hba, width=w, label="Lab: HbA1c (ADA)", color="#DD8452")
    axes[0].bar(x + w, vals_comb, width=w, label="Lab: HbA1c + FPG (ADA)", color="#C44E52")
    for bars in axes[0].containers:
        axes[0].bar_label(bars, fmt="%.1f%%", fontsize=8, padding=2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(classes)
    axes[0].set_ylabel("NCHS-Weighted Prevalence (%)")
    axes[0].set_title("Self-Reported vs True ADA Prevalence (Pooled)")
    axes[0].legend(frameon=True, fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Right: Row-normalized confusion matrix (True Lab HbA1c+FPG vs Self-Report)
    cm_sub = cm_df[
        (cm_df["cycle"] == "pooled") & (cm_df["lab_reference"] == "lab_ada_combined_012")
    ]
    mat = np.zeros((3, 3), dtype=np.float64)
    for _, r in cm_sub.iterrows():
        mat[int(r["true_lab_class"]), int(r["self_report_class"])] = float(r["count"])
    row_sums = mat.sum(axis=1, keepdims=True)
    norm = np.divide(mat, row_sums, out=np.zeros_like(mat), where=row_sums > 0)

    im = axes[1].imshow(norm, cmap="YlOrRd", vmin=0.0, vmax=1.0)
    axes[1].set_xticks(x)
    axes[1].set_yticks(x)
    axes[1].set_xticklabels(["Self: 0", "Self: 1", "Self: 2"])
    axes[1].set_yticklabels(["Lab: 0", "Lab: 1", "Lab: 2"])
    axes[1].set_xlabel("Self-Reported Label")
    axes[1].set_ylabel("True ADA Lab Label (HbA1c + FPG)")
    axes[1].set_title("Pooled Confusion: True ADA Lab vs Self-Report")
    for i in range(3):
        for j in range(3):
            color = "white" if norm[i, j] > 0.55 else "#222222"
            axes[1].text(
                j,
                i,
                f"{norm[i, j] * 100:.1f}%\n({int(mat[i, j]):,})",
                ha="center",
                va="center",
                fontsize=9,
                color=color,
            )
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    cycle_names = sorted(c for c in rates_df["cycle"].unique().tolist() if c != "pooled")
    span = (
        f"{cycle_names[0].split('-')[0]}–{cycle_names[-1].split('-')[1]}, {len(cycle_names)} Cycles"
        if cycle_names
        else "All Cycles"
    )
    fig.suptitle(
        f"NHANES ({span}): Quantifying Self-Report Label Noise",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def plot_nhanes_signal_ceiling(
    bench_df: pd.DataFrame,
    save_path: Path = V2_FIGURES_DIR / "nhanes_signal_ceiling.png",
) -> Path:
    """Plot ROC-AUC OvR, PR-AUC (Class 1), and Macro-F1 across NHANES feature tiers."""
    labels = [
        "Survey → Self",
        "Survey → HbA1c",
        "Survey+Waist/Hip\n→ HbA1c",
        "Fasting: No FPG\n→ HbA1c",
        "Fasting: +FPG\n→ HbA1c",
    ]
    x = np.arange(len(bench_df))
    w = 0.26

    fig, ax = plt.subplots(figsize=(11.5, 5.4))
    ax.bar(x - w, bench_df["roc_auc_ovr_macro"], width=w, label="ROC-AUC OvR", color="#4C72B0")
    ax.bar(x, bench_df["macro_f1"], width=w, label="Macro-F1 (Nested Thr)", color="#55A868")
    ax.bar(x + w, bench_df["pr_auc_1"], width=w, label="PR-AUC (Class 1)", color="#C44E52")

    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score (5-Fold CV)")
    ax.set_title("NHANES Signal Ceiling: Questionnaire vs Measured Exam vs Blood Test (FPG)")
    ax.legend(frameon=True)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    """Atomically write JSON report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
