"""Deep pre-modeling exploratory data analysis across all processed Parquet datasets.

Generates structured CSV/JSON audits under ``reports/v2/eda/`` and diagnostic plots under
``reports/v2/figures/`` covering:
1. Complete Parquet inventory & row-count parity (``brfss_extended_clean`` vs Spark Gold).
2. Feature missingness across 6 BRFSS years (2011-2023) & per-class missingness gap audit.
3. Distribution summaries & 3-class Cohen's d (SMD) separability across all 45 features.
4. Temporal split readiness summary for expanding-window validation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from data_mining.brfss_raw import (
    CORE_21_COLS,
    DEFAULT_STAGING_YEARS,
    HARMONIZED_FEATURE_COLS,
    TIER_1A_COLS,
    TIER_1B_COLS,
    TIER_2A_COLS,
    TIER_2B_COLS,
)
from data_mining.config import CLASS_IDS, DATA_PROCESSED_DIR, REPORTS_DIR, TARGET_COL
from data_mining.paths import to_repo_relative

matplotlib.use("Agg")
import matplotlib.pyplot as plt

EDA_DIR: Path = REPORTS_DIR / "v2" / "eda"
V2_FIGURES_DIR: Path = REPORTS_DIR / "v2" / "figures"


def _feature_tier(col: str) -> str:
    if col in CORE_21_COLS:
        return "Core21"
    if col in TIER_1A_COLS:
        return "Tier1A"
    if col in TIER_1B_COLS:
        return "Tier1B"
    if col in TIER_2A_COLS:
        return "Tier2A"
    if col in TIER_2B_COLS:
        return "Tier2B"
    return "Other"


def _dir_size_bytes(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _parquet_inventory() -> tuple[pd.DataFrame, dict[str, Any]]:
    candidates: list[tuple[str, str, Path]] = [
        ("track_a", "train.parquet", DATA_PROCESSED_DIR / "train.parquet"),
        ("track_a", "test.parquet", DATA_PROCESSED_DIR / "test.parquet"),
        ("track_a", "train_dedup.parquet", DATA_PROCESSED_DIR / "train_dedup.parquet"),
        ("track_a", "test_dedup.parquet", DATA_PROCESSED_DIR / "test_dedup.parquet"),
    ]
    for y in DEFAULT_STAGING_YEARS:
        candidates.append(
            (
                "brfss_staging",
                f"brfss_{y}.parquet",
                DATA_PROCESSED_DIR / "brfss_staging" / f"brfss_{y}.parquet",
            )
        )
    candidates.extend(
        [
            (
                "brfss_staging",
                "brfss_extended_clean.parquet",
                DATA_PROCESSED_DIR / "brfss_staging" / "brfss_extended_clean.parquet",
            ),
            (
                "brfss_spark_gold",
                "brfss_gold_partitioned/",
                DATA_PROCESSED_DIR / "brfss_spark_gold" / "brfss_gold_partitioned",
            ),
            (
                "nhanes",
                "nhanes_adults_clean.parquet",
                DATA_PROCESSED_DIR / "nhanes" / "nhanes_adults_clean.parquet",
            ),
        ]
    )

    rows: list[dict[str, Any]] = []
    ext_rows = None
    gold_rows = None

    for group, name, path in candidates:
        if not path.exists():
            continue
        disk_mb = round(_dir_size_bytes(path) / (1024 * 1024), 3)
        if path.is_file():
            pf = pq.ParquetFile(path)
            n_rows = pf.metadata.num_rows
            n_cols = pf.metadata.num_columns
            est_ram_mb = round(
                pd.read_parquet(path).memory_usage(deep=True).sum() / (1024 * 1024), 2
            )
        else:
            ds = pq.ParquetDataset(path)
            table = ds.read()
            n_rows = table.num_rows
            n_cols = table.num_columns
            est_ram_mb = round(table.nbytes / (1024 * 1024), 2)
        if name == "brfss_extended_clean.parquet":
            ext_rows = n_rows
        elif name == "brfss_gold_partitioned/":
            gold_rows = n_rows
        rows.append(
            {
                "group": group,
                "dataset": name,
                "rows": int(n_rows),
                "cols": int(n_cols),
                "disk_mb": disk_mb,
                "est_ram_mb": est_ram_mb,
            }
        )

    parity = {
        "brfss_extended_rows": ext_rows,
        "spark_gold_rows": gold_rows,
        "exact_match": bool(
            ext_rows is not None and gold_rows is not None and ext_rows == gold_rows
        ),
    }
    return pd.DataFrame(rows), parity


def _missingness_audit(ext_df: pd.DataFrame) -> pd.DataFrame:
    year_miss: dict[int, dict[str, float]] = {}
    for y in DEFAULT_STAGING_YEARS:
        p = DATA_PROCESSED_DIR / "brfss_staging" / f"brfss_{y}.parquet"
        df_y = pd.read_parquet(p, columns=HARMONIZED_FEATURE_COLS)
        year_miss[y] = {
            c: round(float(df_y[c].isna().mean() * 100.0), 3) for c in HARMONIZED_FEATURE_COLS
        }

    y_vals = ext_df[TARGET_COL].to_numpy()
    m0 = y_vals == 0
    m1 = y_vals == 1
    m2 = y_vals == 2

    rows: list[dict[str, Any]] = []
    for col in HARMONIZED_FEATURE_COLS:
        arr_na = ext_df[col].isna().to_numpy()
        miss_c0 = round(float(arr_na[m0].mean() * 100.0), 3)
        miss_c1 = round(float(arr_na[m1].mean() * 100.0), 3)
        miss_c2 = round(float(arr_na[m2].mean() * 100.0), 3)
        gap = round(max(miss_c0, miss_c1, miss_c2) - min(miss_c0, miss_c1, miss_c2), 3)
        absent_years = [str(y) for y in DEFAULT_STAGING_YEARS if year_miss[y][col] >= 99.999]
        entry: dict[str, Any] = {
            "feature": col,
            "tier": _feature_tier(col),
            "is_universal_2011_2023": len(absent_years) == 0,
            "absent_years": ",".join(absent_years) if absent_years else "none",
        }
        for y in DEFAULT_STAGING_YEARS:
            entry[f"miss_{y}_pct"] = year_miss[y][col]
        entry.update(
            {
                "miss_ext_overall_pct": round(float(arr_na.mean() * 100.0), 3),
                "miss_c0_pct": miss_c0,
                "miss_c1_pct": miss_c1,
                "miss_c2_pct": miss_c2,
                "max_class_miss_gap_pp": gap,
                "flag_gap_gt_10pp": bool(gap > 10.0),
            }
        )
        rows.append(entry)
    return pd.DataFrame(rows)


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    var_a = float(np.var(a, ddof=1))
    var_b = float(np.var(b, ddof=1))
    pooled_std = float(np.sqrt(0.5 * (var_a + var_b)))
    if pooled_std <= 1e-12:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / pooled_std)


def _separability_audit(ext_df: pd.DataFrame) -> pd.DataFrame:
    y_vals = ext_df[TARGET_COL].to_numpy()
    m0 = y_vals == 0
    m1 = y_vals == 1
    m2 = y_vals == 2

    rows: list[dict[str, Any]] = []
    for col in HARMONIZED_FEATURE_COLS:
        arr = ext_df[col].to_numpy(dtype=np.float64)
        fin = arr[np.isfinite(arr)]
        if len(fin) == 0:
            continue
        mu0 = float(np.nanmean(arr[m0])) if np.any(np.isfinite(arr[m0])) else float("nan")
        mu1 = float(np.nanmean(arr[m1])) if np.any(np.isfinite(arr[m1])) else float("nan")
        mu2 = float(np.nanmean(arr[m2])) if np.any(np.isfinite(arr[m2])) else float("nan")

        d10 = _cohens_d(arr[m1], arr[m0])
        d21 = _cohens_d(arr[m2], arr[m1])
        d20 = _cohens_d(arr[m2], arr[m0])
        mono = bool(
            np.isfinite(mu0)
            and np.isfinite(mu1)
            and np.isfinite(mu2)
            and ((mu0 <= mu1 <= mu2) or (mu0 >= mu1 >= mu2))
        )
        p05, p50, p95 = np.percentile(fin, [5, 50, 95])
        rows.append(
            {
                "feature": col,
                "tier": _feature_tier(col),
                "n_non_null": len(fin),
                "mean": round(float(np.mean(fin)), 4),
                "std": round(float(np.std(fin, ddof=1)), 4),
                "min": round(float(np.min(fin)), 4),
                "p05": round(float(p05), 4),
                "median": round(float(p50), 4),
                "p95": round(float(p95), 4),
                "max": round(float(np.max(fin)), 4),
                "mean_c0": round(mu0, 4),
                "mean_c1": round(mu1, 4),
                "mean_c2": round(mu2, 4),
                "smd_1_vs_0": round(d10, 4),
                "smd_2_vs_1": round(d21, 4),
                "smd_2_vs_0": round(d20, 4),
                "boundary_score": round(abs(d10) + abs(d21), 4),
                "is_monotonic_012": mono,
            }
        )
    return pd.DataFrame(rows).sort_values("boundary_score", ascending=False).reset_index(drop=True)


def _split_row_summary(name: str, df: pd.DataFrame, has_weights: bool = True) -> dict[str, Any]:
    n = len(df)
    y = df[TARGET_COL].to_numpy()
    row: dict[str, Any] = {"split": name, "n_rows": n}
    for c in CLASS_IDS:
        row[f"n_c{c}"] = int((y == c).sum())
        row[f"pct_c{c}_unweighted"] = round(100.0 * float((y == c).mean()), 3)
    if has_weights and "survey_weight_norm" in df.columns:
        w = df["survey_weight_norm"].to_numpy(dtype=np.float64)
        ok = np.isfinite(w) & (w > 0.0)
        ws = float(w[ok].sum()) if np.any(ok) else 1.0
        for c in CLASS_IDS:
            row[f"pct_c{c}_weighted"] = round(100.0 * float(w[ok & (y == c)].sum()) / ws, 3)
    else:
        for c in CLASS_IDS:
            row[f"pct_c{c}_weighted"] = None
    row["pct_gestational_only"] = (
        round(100.0 * float(df["is_gestational_only"].mean()), 3)
        if "is_gestational_only" in df.columns
        else None
    )
    row["pct_label_conflict"] = (
        round(100.0 * float(df["is_label_conflict"].mean()), 4)
        if "is_label_conflict" in df.columns
        else None
    )
    row["mean_non_null_features"] = round(
        float(
            df[[c for c in HARMONIZED_FEATURE_COLS if c in df.columns]].notna().sum(axis=1).mean()
        ),
        2,
    )
    return row


def _temporal_split_readiness(ext_df: pd.DataFrame) -> pd.DataFrame:
    df_2015 = pd.read_parquet(DATA_PROCESSED_DIR / "brfss_staging" / "brfss_2015.parquet")
    df_tr_a = pd.read_parquet(DATA_PROCESSED_DIR / "train.parquet")
    df_te_a = pd.read_parquet(DATA_PROCESSED_DIR / "test.parquet")

    rows = [
        _split_row_summary(
            "Train_Temporal (2011+2013+2017)",
            ext_df[ext_df["survey_year"].isin([2011, 2013, 2017])],
        ),
        _split_row_summary("Val_Temporal (2019)", ext_df[ext_df["survey_year"] == 2019]),
        _split_row_summary("Test_Temporal_Future (2023)", ext_df[ext_df["survey_year"] == 2023]),
        _split_row_summary("Track_B1_Isolated (2015)", df_2015),
        _split_row_summary("Track_A_Train (v1 2015)", df_tr_a, has_weights=False),
        _split_row_summary("Track_A_Test (v1 2015)", df_te_a, has_weights=False),
    ]
    return pd.DataFrame(rows)


def _plot_missingness_heatmap(miss_df: pd.DataFrame, save_path: Path) -> Path:
    year_cols = [f"miss_{y}_pct" for y in DEFAULT_STAGING_YEARS]
    mat = miss_df[year_cols].to_numpy(dtype=np.float64)
    ylabels = [f"{r.feature} [{r.tier}]" for r in miss_df.itertuples()]

    fig, ax = plt.subplots(figsize=(10.5, 13.5))
    im = ax.imshow(mat, aspect="auto", cmap="YlOrRd", vmin=0.0, vmax=100.0)
    ax.set_xticks(np.arange(len(DEFAULT_STAGING_YEARS)))
    ax.set_xticklabels([str(y) for y in DEFAULT_STAGING_YEARS], fontsize=10)
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_yticklabels(ylabels, fontsize=8)
    ax.set_title(
        "BRFSS Harmonized Feature Missingness (%) by Survey Year", fontsize=12.5, fontweight="bold"
    )
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if val >= 5.0:
                color = "white" if val > 55.0 else "#222222"
                ax.text(j, i, f"{val:.0f}%", ha="center", va="center", fontsize=6.5, color=color)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Missing (%)")
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def _plot_separability(sep_df: pd.DataFrame, save_path: Path, top_n: int = 20) -> Path:
    top = sep_df.head(top_n).copy().iloc[::-1]
    y = np.arange(len(top))
    h = 0.36
    tier_colors = {
        "Core21": "#4C72B0",
        "Tier1A": "#55A868",
        "Tier1B": "#DD8452",
        "Tier2A": "#8172B3",
        "Tier2B": "#C44E52",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.8), sharey=True)
    colors = [tier_colors.get(t, "#666666") for t in top["tier"]]

    axes[0].barh(
        y + h / 2, top["smd_1_vs_0"].abs(), height=h, color=colors, alpha=0.92, label="|d(1 vs 0)|"
    )
    axes[0].set_title("|Cohen's d| — Prediabetes (1) vs No Diabetes (0)")
    axes[0].set_xlabel("Standardized Mean Difference |d|")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    axes[1].barh(
        y + h / 2, top["smd_2_vs_1"].abs(), height=h, color=colors, alpha=0.92, label="|d(2 vs 1)|"
    )
    axes[1].set_title("|Cohen's d| — Diabetes (2) vs Prediabetes (1)")
    axes[1].set_xlabel("Standardized Mean Difference |d|")
    axes[1].grid(axis="x", linestyle="--", alpha=0.35)

    axes[0].set_yticks(y + h / 2)
    axes[0].set_yticklabels([f"{r.feature} [{r.tier}]" for r in top.itertuples()], fontsize=8.5)

    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=t) for t, c in tier_colors.items()]
    fig.legend(
        handles=handles, loc="lower center", ncol=5, frameon=True, bbox_to_anchor=(0.5, -0.02)
    )
    fig.suptitle(
        "Top 20 BRFSS Features by 3-Class Boundary Separability (n = 2,292,620)",
        fontsize=12.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return save_path


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main() -> int:
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    V2_FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("[eda] 1/4 Building Parquet inventory & Spark Gold parity check...")
    inv_df, parity = _parquet_inventory()
    inv_df.to_csv(EDA_DIR / "parquet_inventory.csv", index=False)
    print(
        f"  -> parity exact_match={parity['exact_match']} ({parity['brfss_extended_rows']:,} rows)"
    )

    ext_df = pd.read_parquet(DATA_PROCESSED_DIR / "brfss_staging" / "brfss_extended_clean.parquet")

    print("[eda] 2/4 Auditing missingness across 6 years & 3 classes...")
    miss_df = _missingness_audit(ext_df)
    miss_df.to_csv(EDA_DIR / "feature_missingness_audit.csv", index=False)

    print("[eda] 3/4 Computing distributions & 3-class Cohen's d separability...")
    sep_df = _separability_audit(ext_df)
    sep_df.to_csv(EDA_DIR / "feature_class_separability.csv", index=False)

    print("[eda] 4/4 Summarizing temporal split readiness & saving figures...")
    split_df = _temporal_split_readiness(ext_df)
    split_df.to_csv(EDA_DIR / "temporal_split_readiness.csv", index=False)

    fig_miss = _plot_missingness_heatmap(
        miss_df, V2_FIGURES_DIR / "parquet_missingness_by_year.png"
    )
    fig_sep = _plot_separability(sep_df, V2_FIGURES_DIR / "parquet_class_separability.png")

    flagged_gap = miss_df[miss_df["flag_gap_gt_10pp"]]["feature"].tolist()
    universal_45 = miss_df[miss_df["is_universal_2011_2023"]]["feature"].tolist()
    universal_core21 = [c for c in universal_45 if c in CORE_21_COLS]

    summary = {
        "parity_check": parity,
        "universal_features_2011_2023_count": len(universal_45),
        "universal_core21_count": len(universal_core21),
        "universal_core21_absent": [c for c in CORE_21_COLS if c not in universal_core21],
        "missingness_gap_gt_10pp_features": flagged_gap,
        "top_10_boundary_features": sep_df.head(10)[
            ["feature", "tier", "smd_1_vs_0", "smd_2_vs_1", "smd_2_vs_0", "is_monotonic_012"]
        ].to_dict(orient="records"),
        "temporal_splits": split_df.to_dict(orient="records"),
        "figures": [to_repo_relative(fig_miss), to_repo_relative(fig_sep)],
    }
    _write_json_atomic(summary, EDA_DIR / "parquet_eda_summary.json")
    print(f"[eda] Done! Reports saved under {EDA_DIR} and figures under {V2_FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
