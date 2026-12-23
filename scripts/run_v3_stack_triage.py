"""Local K03 (Job 2): Nested 3-fold inner-inner stacking, PAV calibration, triage & recipe lock.

Strict zero-leakage guarantees (PLAN_v3 Rev 4 §5.1, §6 #19–#20):
- Operates strictly on Dev OOF arrays (``P_in^(k)`` untouched by outer val ``D_k`` and ES).
- Refuses any input parquet whose filename contains holdout/test tokens.
- Fits Layer 2 SLSQP simplex blend, Layer 3A CumulativeLogisticPAVCalibrator, and Layer 3B
  2-DOF multipliers + S2 SimplexNormalizedMarginTriage strictly inside each outer fold ``D_{-k}``.
- Emits ``calibration_parity_<track>.json`` and locks ``winning_recipe_v3_<track>.json`` + ``.sha256``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import average_precision_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import label_binarize

from data_mining.antibias_v3 import (
    evaluate_fairness_4state_gate,
    stratified_bootstrap_macro_f1,
    survey_jackknife_weighted_macro_f1,
)
from data_mining.config import REPORTS_DIR
from data_mining.distributional_v3 import (
    CumulativeLogisticPAVCalibrator,
    SimplexNormalizedMarginTriage,
    aggregate_2dof_multipliers,
    compute_calibration_metrics,
    optimize_2dof_multipliers,
)
from data_mining.training_v3 import (
    REQUIRED_COLUMNS_V3,
    build_fairness_group_df,
    compute_dev_candidate_log_row,
)

FORBIDDEN_DEV_TOKENS: tuple[str, ...] = (
    "holdout",
    "2024",
    "2021_2023",
    "2015_2016",
    "test.parquet",
    "test_dedup.parquet",
    "test_indices",
)

COMPARATOR_CANDIDATE_IDS: frozenset[str] = frozenset(
    {
        "ada_fpg_rule",
        "fpg_only_lgbm_cls",
        "fpg_only_cb_dist",
        "fpg_ogtt_only_lgbm_cls",
    }
)


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _git_head_sha() -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _normalize(probs: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0)
    return p / p.sum(axis=1, keepdims=True)


def _fit_slsqp_blend_weights(p_list: list[np.ndarray], y: np.ndarray) -> np.ndarray:
    m = len(p_list)
    if m == 1:
        return np.array([1.0], dtype=np.float64)
    stack = np.stack([_normalize(p) for p in p_list], axis=0)  # (M, N, 3)

    def _loss(w: np.ndarray) -> float:
        wn = np.maximum(w, 0.0)
        s = float(wn.sum())
        if s <= 0.0:
            return 10.0
        wn /= s
        pb = np.tensordot(wn, stack, axes=(0, 0))
        pb = _normalize(pb)
        return float(log_loss(y, pb, labels=[0, 1, 2]))

    w0 = np.full(m, 1.0 / m, dtype=np.float64)
    res = minimize(
        _loss,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 200, "ftol": 1e-7},
    )
    w_hat = np.maximum(res.x if res.success else w0, 0.0)
    s = float(w_hat.sum())
    return (w_hat / s) if s > 0.0 else w0


def _survey_cols_for_track(
    df: pd.DataFrame, domain: str, track: str
) -> tuple[str, str, str] | None:
    if domain == "nhis":
        cols = ("w_pooled", "strat_year", "psu_year")
    elif track == "V3-C-OGTT":
        cols = ("w_pooled_ogtt", "strat_cycle", "psu_cycle")
    elif track == "V3-B1a":
        cols = ("w_pooled_b1a", "strat_cycle", "psu_cycle")
    else:
        cols = ("w_pooled_saf", "strat_cycle", "psu_cycle")
    return cols if all(c in df.columns for c in cols) else None


def _binary_s1_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    yb = (y_true > 0).astype(int)
    pb = np.clip(probs[:, 1] + probs[:, 2], 1e-6, 1.0 - 1e-6)
    pred = (pb >= 0.5).astype(int)
    return {
        "binary_macro_f1": round(float(f1_score(yb, pred, average="macro", zero_division=0)), 6),
        "binary_roc_auc": round(float(roc_auc_score(yb, pb)), 6)
        if len(np.unique(yb)) == 2
        else 0.5,
    }


def _fit_committee_nested(
    *,
    member_ids: list[str],
    oof_map: dict[str, dict[str, Any]],
    y: np.ndarray,
    fold_ids: np.ndarray,
    n_outer: int,
    subgroup_series: pd.Series,
    artifacts_dir: Path,
    artifacts_manifest: dict[str, Any],
    track: str,
) -> dict[str, Any]:
    """Fit genuinely nested Layer 2 -> Layer 3A -> Layer 3B inside each outer fold D_{-k}."""
    n = len(y)
    outer_cal_probs = np.zeros((n, 3), dtype=np.float64)
    outer_pred = np.zeros(n, dtype=int)
    inner_cc_cal_all: list[np.ndarray] = []
    inner_cc_y_all: list[np.ndarray] = []
    per_fold_specs: list[dict[str, Any]] = []
    fold_weights: list[list[float]] = []
    fold_lambdas: list[list[float]] = []
    fold_taus: list[float] = []
    s2_evals: list[dict[str, Any]] = []

    manifest_files = artifacts_manifest.get("files", {})

    for k in range(n_outer):
        va_mask = fold_ids == k
        # Canonical D_{-k} index order taken from the first member's inner_oof_folds.npz
        ref_npz = oof_map[member_ids[0]]["inner_npz"]
        idx_k = ref_npz[f"idx_{k}"].astype(int)
        y_k = y[idx_k]

        p_in_list: list[np.ndarray] = []
        p_out_va_list: list[np.ndarray] = []
        for mid in member_ids:
            m_npz = oof_map[mid]["inner_npz"]
            m_idx = m_npz[f"idx_{k}"].astype(int)
            if not np.array_equal(m_idx, idx_k):
                raise RuntimeError(
                    f"Misaligned inner fold indices between {member_ids[0]} and {mid} at fold {k}"
                )
            p_in_list.append(_normalize(m_npz[f"fold_{k}"].astype(np.float64)))
            p_out_va_list.append(_normalize(oof_map[mid]["outer_oof"][va_mask].astype(np.float64)))

        # 3-fold inner-inner cross-fit for clean blend -> calibration -> multiplier fitting
        skf_ii = StratifiedKFold(n_splits=3, shuffle=True, random_state=42 + k)
        p_blend_cc = np.zeros((len(y_k), 3), dtype=np.float64)
        p_cal_cc = np.zeros((len(y_k), 3), dtype=np.float64)
        for itr, iva in skf_ii.split(np.zeros((len(y_k), 1)), y_k):
            w_ii = _fit_slsqp_blend_weights([p[itr] for p in p_in_list], y_k[itr])
            pb_tr = _normalize(sum(w_ii[m] * p_in_list[m][itr] for m in range(len(member_ids))))
            pb_va = _normalize(sum(w_ii[m] * p_in_list[m][iva] for m in range(len(member_ids))))
            p_blend_cc[iva] = pb_va
            cal_ii = CumulativeLogisticPAVCalibrator().fit(pb_tr, y_k[itr])
            p_cal_cc[iva] = cal_ii.transform(pb_va)

        # Final fold-k parameters fitted strictly inside D_{-k}
        w_k = _fit_slsqp_blend_weights(p_in_list, y_k)
        cal_k = CumulativeLogisticPAVCalibrator().fit(p_blend_cc, y_k)
        lam_k = optimize_2dof_multipliers(y_k, p_cal_cc)
        s2_k = SimplexNormalizedMarginTriage(min_coverage=0.75).fit(y_k, p_cal_cc, lam_k)

        inner_cc_cal_all.append(p_cal_cc)
        inner_cc_y_all.append(y_k)
        fold_weights.append([round(float(x), 8) for x in w_k])
        fold_lambdas.append([round(float(x), 8) for x in lam_k])
        fold_taus.append(round(float(s2_k.tau_ref_), 8))

        # Predict strictly untouched outer validation fold D_k
        pb_out = _normalize(sum(w_k[m] * p_out_va_list[m] for m in range(len(member_ids))))
        pc_out = cal_k.transform(pb_out)
        outer_cal_probs[va_mask] = pc_out
        outer_pred[va_mask] = (pc_out * lam_k[None, :]).argmax(axis=1)
        s2_evals.append(
            s2_k.evaluate(y[va_mask], pc_out, lam_k, subgroup_series=subgroup_series.iloc[va_mask])
        )

        # Collect member artifact paths + per-file SHA-256 checksums for zero-refit Job 3
        member_rel_dirs: dict[str, str] = {}
        member_hashes: dict[str, dict[str, str]] = {}
        for mid in member_ids:
            rel_dir = f"{track}/{mid}/fold_{k}"
            member_rel_dirs[mid] = rel_dir
            prefix = rel_dir + "/"
            f_hashes = {
                rp: meta["sha256"] for rp, meta in manifest_files.items() if rp.startswith(prefix)
            }
            if not f_hashes and (artifacts_dir / rel_dir).is_dir():
                for p_file in sorted((artifacts_dir / rel_dir).rglob("*")):
                    if p_file.is_file():
                        rp = p_file.relative_to(artifacts_dir).as_posix()
                        f_hashes[rp] = _sha256_file(p_file)
            member_hashes[mid] = f_hashes

        per_fold_specs.append(
            {
                "fold": k,
                "weights": [round(float(x), 8) for x in w_k],
                "calibrator": cal_k.to_dict(),
                "lambda_fold": [round(float(x), 8) for x in lam_k],
                "tau_ref_fold": round(float(s2_k.tau_ref_), 8),
                "member_artifact_dirs": member_rel_dirs,
                "member_file_sha256s": member_hashes,
            }
        )

    agg_lam, agg_tau = aggregate_2dof_multipliers(fold_lambdas, fold_taus)
    inner_cal_cat = np.vstack(inner_cc_cal_all)
    inner_y_cat = np.concatenate(inner_cc_y_all)
    cal_inner = compute_calibration_metrics(inner_y_cat, inner_cal_cat)
    cal_outer = compute_calibration_metrics(y, outer_cal_probs)

    w_arr = np.asarray(fold_weights, dtype=np.float64)
    l_arr = np.asarray(fold_lambdas, dtype=np.float64)
    log_l_std = np.std(np.log(np.maximum(l_arr[:, 1:], 1e-12)), axis=0)
    ll_gap = abs(cal_outer["logloss"] - cal_inner["logloss"])
    warnings: list[str] = []
    if ll_gap > 0.02:
        warnings.append(f"logloss_gap={ll_gap:.5f}>0.02")
    if float(np.max(log_l_std)) > 0.35:
        warnings.append(f"lambda_log_std={float(np.max(log_l_std)):.4f}>0.35")

    return {
        "member_ids": member_ids,
        "has_torch_artifacts": any(
            oof_map[m]["meta"].get("has_torch_artifacts", False) for m in member_ids
        ),
        "outer_cal_probs": outer_cal_probs,
        "outer_pred": outer_pred,
        "per_fold": per_fold_specs,
        "committee_multipliers_geom": [round(float(x), 8) for x in agg_lam],
        "committee_tau_ref_median": round(float(agg_tau or 0.0), 8),
        "calibration_parity": {
            "inner_oof_crossfit": cal_inner,
            "outer_val": cal_outer,
            "logloss_abs_gap": round(float(ll_gap), 6),
            "weights_fold_std": [round(float(x), 5) for x in np.std(w_arr, axis=0)],
            "log_lambda_fold_std": [round(float(x), 5) for x in log_l_std],
            "warnings": warnings,
        },
        "s2_outer_mean": {
            "full_cohort_macro_f1": round(
                float(np.mean([e["full_cohort_macro_f1"] for e in s2_evals])), 6
            ),
            "auto_only_macro_f1": round(
                float(np.mean([e["auto_only_macro_f1"] for e in s2_evals])), 6
            ),
            "coverage": round(float(np.mean([e["coverage"] for e in s2_evals])), 5),
            "refer_rate": round(float(np.mean([e["refer_rate"] for e in s2_evals])), 5),
        },
        "s1_binary_outer": _binary_s1_metrics(y, outer_cal_probs),
    }


def _assert_dev_parquet_safe(parquet_path: Path) -> None:
    low = parquet_path.name.lower()
    for tok in FORBIDDEN_DEV_TOKENS:
        if tok in low:
            raise RuntimeError(f"Holdout/test parquet rejected in K03: {parquet_path}")


def run_k03_for_track(
    *,
    track: str,
    domain: str,
    dev_parquet: Path,
    oof_dir: Path,
    artifacts_dir: Path,
    artifacts_manifest_path: Path,
    out_dir: Path = REPORTS_DIR / "v3" / "k03_out",
    recipe_dir: Path = REPORTS_DIR / "v3",
    n_boot: int = 2000,
    max_members: int = 6,
) -> dict[str, Any]:
    """Run local K03 stacking, calibration parity, fairness gate & winning recipe lock."""
    _assert_dev_parquet_safe(dev_parquet)
    df = pd.read_parquet(dev_parquet).reset_index(drop=True)
    target_col = "Diabetes_012" if domain == "nhis" else "pure_hba1c_012"
    y = df[target_col].to_numpy(dtype=int)
    track_oof_dir = oof_dir / track
    fold_ids = np.load(track_oof_dir / "canonical_fold_ids.npy").astype(int)
    n_outer = int(fold_ids.max()) + 1
    artifacts_manifest = json.loads(artifacts_manifest_path.read_text(encoding="utf-8"))
    art_manifest_sha = _sha256_file(artifacts_manifest_path)

    # Load all completed candidate OOF packages for this track
    oof_map: dict[str, dict[str, Any]] = {}
    for sub in sorted(track_oof_dir.iterdir()):
        if not sub.is_dir():
            continue
        meta_p = sub / "candidate_meta.json"
        oo_p = sub / "outer_oof.npy"
        in_p = sub / "inner_oof_folds.npz"
        if not (meta_p.is_file() and oo_p.is_file() and in_p.is_file()):
            continue
        oof_map[sub.name] = {
            "meta": json.loads(meta_p.read_text(encoding="utf-8")),
            "outer_oof": np.load(oo_p),
            "inner_npz": np.load(in_p),
        }

    # Separate comparators vs ensemble-eligible candidates
    eligible = [cid for cid in sorted(oof_map) if cid not in COMPARATOR_CANDIDATE_IDS]
    if not eligible:
        raise RuntimeError(f"No eligible candidate OOFs found for track={track} in {track_oof_dir}")

    # Rank candidates strictly by mean INNER-OOF logloss (no outer-val selection!)
    inner_scores: dict[str, float] = {}
    for cid in eligible:
        lls = []
        for k in range(n_outer):
            npz = oof_map[cid]["inner_npz"]
            idx_k = npz[f"idx_{k}"].astype(int)
            p_k = _normalize(npz[f"fold_{k}"].astype(np.float64))
            lls.append(float(log_loss(y[idx_k], p_k, labels=[0, 1, 2])))
        inner_scores[cid] = float(np.mean(lls))

    ranked_all = sorted(eligible, key=lambda c: inner_scores[c])
    ranked_gbdt = [
        c for c in ranked_all if not oof_map[c]["meta"].get("has_torch_artifacts", False)
    ]
    if not ranked_gbdt:
        raise RuntimeError(f"No pure-GBDT candidate found for track={track}")

    top_gbdt = ranked_gbdt[:max_members]
    top_all = ranked_all[:max_members]
    group_df = build_fairness_group_df(df, domain=domain)
    sub_series = group_df["Age_Group"].astype(str) + "_" + group_df["Sex"].astype(str)

    # Fit pure-GBDT committee, optional full committee (if .pt in top_all), single best, & FPG-only
    gbdt_res = _fit_committee_nested(
        member_ids=top_gbdt,
        oof_map=oof_map,
        y=y,
        fold_ids=fold_ids,
        n_outer=n_outer,
        subgroup_series=sub_series,
        artifacts_dir=artifacts_dir,
        artifacts_manifest=artifacts_manifest,
        track=track,
    )
    single_best_id = ranked_gbdt[0]
    single_res = _fit_committee_nested(
        member_ids=[single_best_id],
        oof_map=oof_map,
        y=y,
        fold_ids=fold_ids,
        n_outer=n_outer,
        subgroup_series=sub_series,
        artifacts_dir=artifacts_dir,
        artifacts_manifest=artifacts_manifest,
        track=track,
    )
    full_res: dict[str, Any] | None = None
    if any(oof_map[c]["meta"].get("has_torch_artifacts", False) for c in top_all):
        full_res = _fit_committee_nested(
            member_ids=top_all,
            oof_map=oof_map,
            y=y,
            fold_ids=fold_ids,
            n_outer=n_outer,
            subgroup_series=sub_series,
            artifacts_dir=artifacts_dir,
            artifacts_manifest=artifacts_manifest,
            track=track,
        )

    fpg_comp_res: dict[str, Any] | None = None
    fpg_comp_id = (
        "fpg_only_lgbm_cls"
        if "fpg_only_lgbm_cls" in oof_map
        else ("fpg_only_cb_dist" if "fpg_only_cb_dist" in oof_map else None)
    )
    if fpg_comp_id is not None:
        fpg_comp_res = _fit_committee_nested(
            member_ids=[fpg_comp_id],
            oof_map=oof_map,
            y=y,
            fold_ids=fold_ids,
            n_outer=n_outer,
            subgroup_series=sub_series,
            artifacts_dir=artifacts_dir,
            artifacts_manifest=artifacts_manifest,
            track=track,
        )

    # Select winning committee strictly by INNER cross-fit Macro-F1 / LogLoss (compare pure vs full)
    candidates_for_win: list[tuple[str, dict[str, Any]]] = [
        ("pure_gbdt_committee", gbdt_res),
        (f"single_best_{single_best_id}", single_res),
    ]
    if full_res is not None:
        candidates_for_win.append(("full_committee", full_res))

    winner_name, winner = min(
        candidates_for_win,
        key=lambda item: item[1]["calibration_parity"]["inner_oof_crossfit"]["logloss"],
    )

    # Uncertainty estimates on untouched outer OOF
    strata_col = "survey_year" if domain == "nhis" else "cycle"
    strata_lbl = (
        (df[strata_col].astype(str) + "_" + y.astype(str)).to_numpy()
        if strata_col in df.columns
        else y
    )
    boot_ci = stratified_bootstrap_macro_f1(
        y,
        winner["outer_pred"],
        strata_labels=strata_lbl,
        n_boot=n_boot,
        seed=42,
        y_pred_ref=fpg_comp_res["outer_pred"] if fpg_comp_res is not None else None,
    )
    sv_cols = _survey_cols_for_track(df, domain, track)
    jk_ci = (
        survey_jackknife_weighted_macro_f1(
            y,
            winner["outer_pred"],
            weights=df[sv_cols[0]].to_numpy(dtype=np.float64),
            strata=df[sv_cols[1]].to_numpy(),
            psu=df[sv_cols[2]].to_numpy(),
        )
        if sv_cols is not None
        else None
    )

    # 4-State Fairness Gate comparing winner against AB-0 anchor (if present)
    fairness_gate: dict[str, Any] = {}
    ab0_anchors = [c for c in ranked_gbdt if oof_map[c]["meta"].get("ab_strategy", "") == "AB-0"]
    if ab0_anchors:
        ab0_pred = oof_map[ab0_anchors[0]]["outer_oof"].argmax(axis=1)
        for gcol in ("Age_Group", "Sex", "PIR_Tier", "Race"):
            fairness_gate[gcol] = evaluate_fairness_4state_gate(
                y,
                winner["outer_pred"],
                ab0_pred,
                group_df[gcol],
                target_classes=(1, 2),
                n_boot=min(500, n_boot),
            )

    # Write calibration parity report (Rev 4 #20)
    parity_path = recipe_dir / f"calibration_parity_{track.lower().replace('-', '_')}.json"
    parity_payload = {
        "track": track,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "winner_name": winner_name,
        "inner_logloss_ranking_top10": [
            {"candidate_id": c, "inner_logloss": round(inner_scores[c], 6)} for c in ranked_all[:10]
        ],
        "committees": {
            "pure_gbdt_committee": gbdt_res["calibration_parity"],
            f"single_best_{single_best_id}": single_res["calibration_parity"],
            **({"full_committee": full_res["calibration_parity"]} if full_res is not None else {}),
        },
        "outer_bootstrap_ci": boot_ci,
        "outer_survey_jackknife_ci": jk_ci,
        "fairness_gate_vs_ab0": fairness_gate,
    }
    _write_json_atomic(parity_path, parity_payload)

    # Lock winning recipe + SHA-256 sidecar
    def _recipe_body(name: str, obj: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema_version": "1.0.0",
            "track": track,
            "domain": domain,
            "target_col": target_col,
            "winner_name": name,
            "has_torch_artifacts": bool(obj["has_torch_artifacts"]),
            "created_at_utc": datetime.now(UTC).isoformat(),
            "git_commit_sha": _git_head_sha(),
            "dev_parquet_rel": dev_parquet.as_posix(),
            "dev_data_sha256": _sha256_file(dev_parquet),
            "artifacts_manifest_sha256": art_manifest_sha,
            "member_ids": obj["member_ids"],
            "committee_multipliers_geom": obj["committee_multipliers_geom"],
            "committee_tau_ref_median": obj["committee_tau_ref_median"],
            "per_fold": obj["per_fold"],
            "dev_outer_summary": {
                "macro_f1_2dof": round(
                    float(f1_score(y, obj["outer_pred"], average="macro", zero_division=0)), 6
                ),
                "s1_binary_outer": obj["s1_binary_outer"],
                "s2_outer_mean": obj["s2_outer_mean"],
                "calibration_parity": obj["calibration_parity"],
            },
        }

    recipe = _recipe_body(winner_name, winner)
    if recipe["has_torch_artifacts"]:
        recipe["pure_gbdt_fallback_recipe"] = _recipe_body("pure_gbdt_committee", gbdt_res)
    if fpg_comp_res is not None:
        recipe["fpg_comparator_recipe"] = _recipe_body(fpg_comp_id or "fpg_only", fpg_comp_res)

    slug = track.lower().replace("-", "_")
    recipe_path = recipe_dir / f"winning_recipe_v3_{slug}.json"
    _write_json_atomic(recipe_path, recipe)
    recipe_sha = _sha256_file(recipe_path)
    recipe_sha_path = recipe_dir / f"winning_recipe_v3_{slug}.sha256"
    recipe_sha_path.write_text(f"{recipe_sha}  {recipe_path.name}\n", encoding="utf-8")

    # Emit K03 registry CSV rows
    out_dir.mkdir(parents=True, exist_ok=True)
    log_rows: list[dict[str, Any]] = []
    for name, obj in candidates_for_win:
        p = _normalize(obj["outer_cal_probs"])
        y_bin = label_binarize(y, classes=[0, 1, 2])
        yp_d = p.argmax(axis=1)
        f1s = f1_score(y, obj["outer_pred"], average=None, labels=[0, 1, 2], zero_division=0)
        recs = [
            float(np.mean(obj["outer_pred"][y == c] == c)) if (y == c).any() else 0.0
            for c in (0, 1, 2)
        ]
        cal = obj["calibration_parity"]["outer_val"]
        row = compute_dev_candidate_log_row(
            track=track,
            candidate_id=f"k03_{name}",
            family="committee_stack",
            ab_strategy="Nested3Fold_Blend_PAV_2DOF",
            alpha=0.0,
            gamma=0.0,
            tau=0.0,
            bag_k=0,
            log_target=False,
            n_features=0,
            n_rows=len(y),
            n_outer_folds=n_outer,
            n_inner_folds=3,
            n_seeds=1,
            status="ok",
            actual_device="CPU",
            y_true=None,
            outer_oof=None,
            fold_ids=None,
            ess_global=1.0,
            ess_min_class=1.0,
            ess_min_subgroup=1.0,
            ess_warnings=obj["calibration_parity"]["warnings"],
            selected_cutpoints="",
            fit_time_sec=0.0,
            source_kernel="k03_local",
            notes=f"members={','.join(obj['member_ids'])} has_torch={obj['has_torch_artifacts']}",
        )
        row.update(
            {
                "stage": "k03_nested_stack",
                "macro_f1_default": round(
                    float(f1_score(y, yp_d, average="macro", zero_division=0)), 6
                ),
                "macro_f1_2dof": round(float(np.mean(f1s)), 6),
                "f1_c0": round(float(f1s[0]), 6),
                "f1_c1": round(float(f1s[1]), 6),
                "f1_c2": round(float(f1s[2]), 6),
                "recall_c0": round(recs[0], 6),
                "recall_c1": round(recs[1], 6),
                "recall_c2": round(recs[2], 6),
                "roc_auc_ovr": round(
                    float(roc_auc_score(y, p, multi_class="ovr", average="macro")), 6
                ),
                "pr_auc_c1": round(float(average_precision_score(y_bin[:, 1], p[:, 1])), 6),
                "pr_auc_c2": round(float(average_precision_score(y_bin[:, 2], p[:, 2])), 6),
                "logloss": cal["logloss"],
                "multiclass_brier": cal["multiclass_brier"],
                "adaptive_ece_10": cal["adaptive_ece_10"],
            }
        )
        log_rows.append(row)

    k03_csv = out_dir / "log_k03.csv"
    new_df = pd.DataFrame(log_rows)[REQUIRED_COLUMNS_V3]
    if k03_csv.is_file():
        old_df = pd.read_csv(k03_csv)
        combined = pd.concat([old_df, new_df], ignore_index=True).drop_duplicates(
            subset=["experiment_id"], keep="last"
        )
        combined.to_csv(k03_csv, index=False)
    else:
        new_df.to_csv(k03_csv, index=False)

    print(
        f"[k03] {track}: winner={winner_name} "
        f"dev_outer_f1_2dof={recipe['dev_outer_summary']['macro_f1_2dof']} "
        f"recipe_sha={recipe_sha[:12]} -> {recipe_path}"
    )
    return {
        "recipe": recipe,
        "recipe_path": recipe_path,
        "recipe_sha256": recipe_sha,
        "parity_path": parity_path,
        "parity": parity_payload,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local K03 nested stacking & recipe lock.")
    parser.add_argument("--track", required=True)
    parser.add_argument("--domain", required=True, choices=["nhanes", "nhis"])
    parser.add_argument("--dev-parquet", type=Path, required=True)
    parser.add_argument("--oof-dir", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--artifacts-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=REPORTS_DIR / "v3" / "k03_out")
    parser.add_argument("--recipe-dir", type=Path, default=REPORTS_DIR / "v3")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    run_k03_for_track(
        track=args.track,
        domain=args.domain,
        dev_parquet=args.dev_parquet,
        oof_dir=args.oof_dir,
        artifacts_dir=args.artifacts_dir,
        artifacts_manifest_path=args.artifacts_manifest,
        out_dir=args.out_dir,
        recipe_dir=args.recipe_dir,
        n_boot=args.n_boot,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
