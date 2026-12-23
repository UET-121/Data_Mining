"""Job 3 (--final-locked-holdout): One-shot locked holdout evaluation + Custody Ledger.

Strict chain-of-custody contract (PLAN_v3 Rev 4 §1.2, §5.1, §6 #18/#36/#37):
- ZERO training / ZERO refitting / ZERO hyperparameter or threshold tuning.
- Hard pre-checks: clean Git tree, verified recipe SHA-256 sidecar, verified SHA-256 of EVERY
  native fold artifact file, and verified hash-chained append-only holdout_custody_ledger.json.
- Refuses duplicate ``(track, holdout_data_sha256)`` reruns unless explicit
  ``--override-audit-trail --reason "..."`` (logged as ``contaminated_rerun: true``).
- Evaluates 3-Tier Verdict (Tier 1 / Tier 2 / Tier 3), Stratified Bootstrap 95% CI,
  domain-preserving Unequal-PSU Delete-1 Jackknife 95% CI + Taylor cross-check,
  3-part HbA1c assay shift sensitivity, raw vs bridged TRIGLY_L, auxiliary slices, S1/S2,
  and 4-state fairness gate.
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
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize

from data_mining.antibias_v3 import (
    evaluate_fairness_4state_gate,
    stratified_bootstrap_macro_f1,
    survey_jackknife_weighted_macro_f1,
)
from data_mining.config import REPORTS_DIR
from data_mining.distributional_v3 import (
    SimplexNormalizedMarginTriage,
    aggregate_5fold_committee_probs,
    compute_calibration_metrics,
)
from data_mining.training_v3 import (
    REQUIRED_COLUMNS_V3,
    build_fairness_group_df,
    compute_dev_candidate_log_row,
    evaluate_ada_fpg_rule,
    predict_native_model,
)

DEFAULT_LEDGER_PATH: Path = REPORTS_DIR / "v3" / "holdout_custody_ledger.json"


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _sha256_json(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _git_status_and_sha() -> tuple[str, str]:
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    st = subprocess.run(["git", "status", "--short"], capture_output=True, text=True, check=True)
    return sha.stdout.strip(), st.stdout.strip()


def compute_3tier_verdict(
    point_f1: float,
    ci_low: float,
    paired_delta_ci_low: float | None = None,
) -> dict[str, Any]:
    """Rev 4 #37: distinguish point >= 0.80 from statistically confirmed generalization."""
    if point_f1 < 0.80:
        return {
            "tier": "Tier 3",
            "label": "Below 0.80 (Failure Branch Triggered Unconditionally)",
            "point_f1": round(point_f1, 6),
            "ci_low": round(ci_low, 6),
            "gap_to_080": round(0.80 - point_f1, 6),
        }
    beats_fpg = paired_delta_ci_low is None or paired_delta_ci_low > 0.0
    if ci_low >= 0.80 and beats_fpg:
        return {
            "tier": "Tier 1",
            "label": "Statistically Confirmed >= 0.80",
            "point_f1": round(point_f1, 6),
            "ci_low": round(ci_low, 6),
            "gap_to_080": 0.0,
        }
    return {
        "tier": "Tier 2",
        "label": "Point >= 0.80 / Underpowered Generalization Evidence",
        "point_f1": round(point_f1, 6),
        "ci_low": round(ci_low, 6),
        "gap_to_080": 0.0,
    }


def _verify_and_load_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.is_file():
        return []
    payload = json.loads(ledger_path.read_text(encoding="utf-8"))
    entries = list(payload.get("entries", []))
    prev = "GENESIS"
    for entry in entries:
        if entry.get("prev_entry_sha256") != prev:
            raise RuntimeError("Holdout custody ledger hash chain is broken (prev mismatch)!")
        recorded = entry.get("entry_sha256")
        body = {k: v for k, v in entry.items() if k != "entry_sha256"}
        if _sha256_json(body) != recorded:
            raise RuntimeError("Holdout custody ledger entry integrity check failed!")
        prev = recorded
    return entries


def _infer_5fold_committee(
    recipe_body: dict[str, Any],
    X_df: pd.DataFrame,
    artifacts_dir: Path,
    artifacts_manifest: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Zero-refit exact 5-Fold Calibrated Committee inference per PLAN_v3 §5.1."""
    from data_mining.distributional_v3 import CumulativeLogisticPAVCalibrator

    manifest_files = artifacts_manifest.get("files", {})
    member_ids = list(recipe_body["member_ids"])
    fold_cal_probs: list[np.ndarray] = []

    for fspec in recipe_body["per_fold"]:
        w = np.asarray(fspec["weights"], dtype=np.float64)
        w = w / np.maximum(w.sum(), 1e-12)
        p_members: list[np.ndarray] = []
        for mid in member_ids:
            rel_dir = fspec["member_artifact_dirs"][mid]
            # Verify SHA-256 of EVERY native file in this member directory
            expected_map: dict[str, str] = fspec["member_file_sha256s"][mid]
            if not expected_map:
                raise RuntimeError(f"Missing file checksums in recipe for {rel_dir}")
            for rp, exp_sha in expected_map.items():
                if rp in manifest_files and manifest_files[rp]["sha256"] != exp_sha:
                    raise RuntimeError(f"Manifest checksum mismatch on {rp}")
                fp = artifacts_dir / rp
                if not fp.is_file() or _sha256_file(fp) != exp_sha:
                    raise RuntimeError(f"Native artifact checksum mismatch or missing: {fp}")
            p_members.append(predict_native_model(artifacts_dir / rel_dir, X_df))

        pb = sum(w[i] * p_members[i] for i in range(len(member_ids)))
        cal = CumulativeLogisticPAVCalibrator.from_dict(fspec["calibrator"])
        fold_cal_probs.append(cal.transform(pb))

    p_bar = aggregate_5fold_committee_probs(fold_cal_probs)
    lam_bar = np.asarray(recipe_body["committee_multipliers_geom"], dtype=np.float64)
    y_pred = (p_bar * lam_bar[None, :]).argmax(axis=1)
    return p_bar, y_pred, fold_cal_probs


def _survey_cols(df: pd.DataFrame, domain: str, track: str) -> tuple[str, str, str] | None:
    if domain == "nhis":
        cols = ("w_pooled" if "w_pooled" in df.columns else "WTFA_A", "strat_year", "psu_year")
    elif track == "V3-C-OGTT":
        cols = ("w_pooled_ogtt", "strat_cycle", "psu_cycle")
    elif track == "V3-B1a":
        cols = ("w_pooled_b1a", "strat_cycle", "psu_cycle")
    else:
        cols = ("w_pooled_saf", "strat_cycle", "psu_cycle")
    return cols if all(c in df.columns for c in cols) else None


def run_locked_holdout(
    *,
    track: str,
    recipe_path: Path,
    holdout_parquet: Path,
    artifacts_dir: Path,
    artifacts_manifest_path: Path,
    out_report_path: Path,
    ledger_path: Path = DEFAULT_LEDGER_PATH,
    env_manifest_path: Path | None = None,
    aux_toldpre_parquet: Path | None = None,
    aux_borderline_parquet: Path | None = None,
    use_pure_gbdt_fallback: bool = False,
    override_audit_trail: bool = False,
    override_reason: str = "",
    n_boot: int = 2000,
    _enforce_clean_git: bool = True,
) -> dict[str, Any]:
    """Execute one-shot locked holdout inference with full hash-chained custody logging."""
    git_sha, dirty = _git_status_and_sha()
    if _enforce_clean_git and dirty:
        raise RuntimeError(
            f"Refusing locked holdout on dirty working tree! Commit or clean first:\n{dirty}"
        )

    sha_sidecar = recipe_path.with_suffix(".sha256")
    if not sha_sidecar.is_file():
        raise FileNotFoundError(f"Missing recipe SHA-256 sidecar: {sha_sidecar}")
    expected_recipe_sha = sha_sidecar.read_text(encoding="utf-8").strip().split()[0]
    actual_recipe_sha = _sha256_file(recipe_path)
    if actual_recipe_sha != expected_recipe_sha:
        raise RuntimeError(
            f"Recipe SHA-256 tampered! expected={expected_recipe_sha} actual={actual_recipe_sha}"
        )

    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if recipe["track"] != track:
        raise ValueError(f"Recipe track {recipe['track']!r} != requested track {track!r}")
    domain = str(recipe["domain"])
    target_col = str(recipe["target_col"])

    active_body = (
        recipe["pure_gbdt_fallback_recipe"]
        if (use_pure_gbdt_fallback and "pure_gbdt_fallback_recipe" in recipe)
        else recipe
    )
    if active_body.get("has_torch_artifacts", False):
        try:
            __import__("torch")
        except ImportError as exc:
            raise RuntimeError(
                "Recipe contains PyTorch (.pt) artifacts and local env has no torch. "
                "Run on Kaggle kernel_v3_03_locked_holdout or pass --use-pure-gbdt-fallback."
            ) from exc

    holdout_sha = _sha256_file(holdout_parquet)
    entries = _verify_and_load_ledger(ledger_path)
    prior_same = [
        e for e in entries if e["track"] == track and e["holdout_data_sha256"] == holdout_sha
    ]
    if prior_same and not (override_audit_trail and override_reason.strip()):
        raise RuntimeError(
            f"ONE-SHOT VIOLATION: track={track} holdout_sha={holdout_sha[:12]} was already "
            f"evaluated {len(prior_same)} time(s). Pass --override-audit-trail --reason '...' "
            "only if a contaminated rerun is explicitly authorized."
        )

    art_manifest = json.loads(artifacts_manifest_path.read_text(encoding="utf-8"))
    art_manifest_sha = _sha256_file(artifacts_manifest_path)
    env_sha = (
        _sha256_file(env_manifest_path)
        if (env_manifest_path and env_manifest_path.is_file())
        else "none"
    )

    df_h = pd.read_parquet(holdout_parquet).reset_index(drop=True)
    y_h = df_h[target_col].to_numpy(dtype=int)
    p_bar, y_pred, _ = _infer_5fold_committee(active_body, df_h, artifacts_dir, art_manifest)
    f1_point = float(f1_score(y_h, y_pred, average="macro", zero_division=0))

    # Optional FPG-only calibrated comparator embedded inside recipe
    fpg_ref_pred: np.ndarray | None = None
    fpg_ref_summary: dict[str, Any] | None = None
    if "fpg_comparator_recipe" in recipe:
        fp_p, fp_pred, _ = _infer_5fold_committee(
            recipe["fpg_comparator_recipe"], df_h, artifacts_dir, art_manifest
        )
        fpg_ref_pred = fp_pred
        fpg_ref_summary = {
            "macro_f1_2dof": round(
                float(f1_score(y_h, fp_pred, average="macro", zero_division=0)), 6
            ),
            "calibration": compute_calibration_metrics(y_h, fp_p),
        }

    ada_summary: dict[str, Any] | None = None
    if "FPG_bridged" in df_h.columns:
        ada_pred = evaluate_ada_fpg_rule(df_h["FPG_bridged"].to_numpy(dtype=np.float64))
        ada_summary = {
            "macro_f1": round(float(f1_score(y_h, ada_pred, average="macro", zero_division=0)), 6),
            "boot_paired_vs_ada": stratified_bootstrap_macro_f1(
                y_h,
                y_pred,
                strata_labels=y_h,
                n_boot=min(500, n_boot),
                seed=42,
                y_pred_ref=ada_pred,
            )["paired_delta"],
        }

    boot_ci = stratified_bootstrap_macro_f1(
        y_h, y_pred, strata_labels=y_h, n_boot=n_boot, seed=42, y_pred_ref=fpg_ref_pred
    )
    sv_cols = _survey_cols(df_h, domain, track)
    jk_ci = (
        survey_jackknife_weighted_macro_f1(
            y_h,
            y_pred,
            weights=df_h[sv_cols[0]].to_numpy(dtype=np.float64),
            strata=df_h[sv_cols[1]].to_numpy(),
            psu=df_h[sv_cols[2]].to_numpy(),
        )
        if sv_cols is not None
        else None
    )

    # 3-Tier Verdict (explicitly on primary V3-C; recorded transparently on other tracks too)
    paired_lo = boot_ci.get("paired_delta", {}).get("ci_low") if "paired_delta" in boot_ci else None
    verdict = compute_3tier_verdict(f1_point, float(boot_ci["ci_pct_low"]), paired_lo)

    # Secondary S1 / S2
    yb = (y_h > 0).astype(int)
    pb = np.clip(p_bar[:, 1] + p_bar[:, 2], 1e-6, 1.0 - 1e-6)
    s1 = {
        "binary_macro_f1": round(
            float(f1_score(yb, (pb >= 0.5).astype(int), average="macro", zero_division=0)), 6
        ),
        "binary_roc_auc": round(float(roc_auc_score(yb, pb)), 6)
        if len(np.unique(yb)) == 2
        else None,
    }
    group_df = build_fairness_group_df(df_h, domain=domain)
    s2_obj = SimplexNormalizedMarginTriage(min_coverage=0.75)
    s2_obj.tau_ref_ = float(active_body["committee_tau_ref_median"])
    s2 = s2_obj.evaluate(
        y_h,
        p_bar,
        np.asarray(active_body["committee_multipliers_geom"], dtype=np.float64),
        subgroup_series=group_df["Age_Group"].astype(str) + "_" + group_df["Sex"].astype(str),
    )

    # 3-Part HbA1c Assay Shift Sensitivity (NHANES)
    hba1c_sens: dict[str, Any] = {}
    for scol in (
        "pure_hba1c_012_minus01",
        "pure_hba1c_012_plus01",
        "pure_hba1c_012_biorad_2p3pct",
        "pure_hba1c_012_biorad_asym",
    ):
        if scol in df_h.columns:
            ys = df_h[scol].to_numpy(dtype=int)
            hba1c_sens[scol] = {
                "macro_f1": round(float(f1_score(ys, y_pred, average="macro", zero_division=0)), 6),
                "c2_count": int(np.sum(ys == 2)),
                "recall_c2": round(
                    float(np.mean(y_pred[ys == 2] == 2)) if (ys == 2).any() else 0.0, 5
                ),
            }
    if "is_hba1c_boundary_band" in df_h.columns:
        bnd = df_h["is_hba1c_boundary_band"].to_numpy(dtype=int) == 1
        hba1c_sens["boundary_band_audit"] = {
            "in_band_n": int(bnd.sum()),
            "in_band_macro_f1": round(
                float(f1_score(y_h[bnd], y_pred[bnd], average="macro", zero_division=0)), 6
            )
            if bnd.any()
            else None,
            "out_of_band_n": int((~bnd).sum()),
            "out_of_band_macro_f1": round(
                float(f1_score(y_h[~bnd], y_pred[~bnd], average="macro", zero_division=0)), 6
            )
            if (~bnd).any()
            else None,
        }

    # Raw vs Bridged TRIGLY_L sensitivity
    raw_tg_sens: dict[str, Any] | None = None
    if domain == "nhanes" and "TG_raw" in df_h.columns and "TG_bridged" in df_h.columns:
        df_raw = df_h.copy()
        tg_r = df_raw["TG_raw"].to_numpy(dtype=np.float64)
        df_raw["TG_bridged"] = tg_r
        df_raw["LBDTRSI"] = 0.01129 * tg_r
        hdl = df_raw["LBDHDD"].to_numpy(dtype=np.float64)
        df_raw["TG_HDL_ratio"] = np.where(hdl > 0, tg_r / hdl, np.nan)
        df_raw["AIP"] = np.where((tg_r > 0) & (hdl > 0), np.log10((0.01129 * tg_r) / hdl), np.nan)
        if "FPG_bridged" in df_raw.columns:
            fpg = df_raw["FPG_bridged"].to_numpy(dtype=np.float64)
            tyg = np.where((tg_r > 0) & (fpg > 0), np.log((tg_r * fpg) / 2.0), np.nan)
            df_raw["TyG"] = tyg
            df_raw["TyG_BMI"] = tyg * df_raw["BMXBMI"].to_numpy(dtype=np.float64)
            df_raw["TyG_WHtR"] = tyg * df_raw["WHtR"].to_numpy(dtype=np.float64)
        p_raw, pred_raw, _ = _infer_5fold_committee(
            active_body, df_raw, artifacts_dir, art_manifest
        )
        raw_tg_sens = {
            "raw_tg_macro_f1": round(
                float(f1_score(y_h, pred_raw, average="macro", zero_division=0)), 6
            ),
            "bridged_tg_macro_f1": round(f1_point, 6),
            "prediction_flip_rate": round(float(np.mean(pred_raw != y_pred)), 5),
            "max_prob_abs_diff": round(float(np.max(np.abs(p_raw - p_bar))), 6),
        }

    # Auxiliary slices (reported separately from headline V3-C!)
    aux_results: dict[str, Any] = {}
    for label, ap in (
        ("aux_toldpre", aux_toldpre_parquet),
        ("aux_borderline", aux_borderline_parquet),
    ):
        if ap is not None and ap.is_file():
            df_a = pd.read_parquet(ap).reset_index(drop=True)
            ya = df_a[target_col].to_numpy(dtype=int)
            pa, preda, _ = _infer_5fold_committee(active_body, df_a, artifacts_dir, art_manifest)
            aux_results[label] = {
                "n_rows": len(df_a),
                "c2_count": int(np.sum(ya == 2)),
                "macro_f1": round(float(f1_score(ya, preda, average="macro", zero_division=0)), 6),
                "calibration": compute_calibration_metrics(ya, pa),
            }

    # Subgroup fairness report (vs FPG-only if available, else self-support breakdown)
    fairness_report: dict[str, Any] = {}
    if fpg_ref_pred is not None:
        for gcol in ("Age_Group", "Sex", "PIR_Tier", "Race"):
            fairness_report[gcol] = evaluate_fairness_4state_gate(
                y_h,
                y_pred,
                fpg_ref_pred,
                group_df[gcol],
                target_classes=(1, 2),
                n_boot=min(500, n_boot),
            )

    y_bin = label_binarize(y_h, classes=[0, 1, 2])
    f1s = f1_score(y_h, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    recs = [float(np.mean(y_pred[y_h == c] == c)) if (y_h == c).any() else 0.0 for c in (0, 1, 2)]
    cal_hold = compute_calibration_metrics(y_h, p_bar)
    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "track": track,
        "holdout_status": "semi_blind_locked_from_rev1",
        "winner_name": active_body["winner_name"],
        "used_pure_gbdt_fallback": bool(use_pure_gbdt_fallback),
        "contaminated_rerun": bool(prior_same),
        "override_reason": override_reason if prior_same else "",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "n_rows": len(y_h),
        "class_counts": {str(c): int(np.sum(y_h == c)) for c in (0, 1, 2)},
        "headline_unweighted_macro_f1": round(f1_point, 6),
        "per_class_f1": [round(float(x), 6) for x in f1s],
        "per_class_recall": [round(float(x), 6) for x in recs],
        "roc_auc_ovr": round(
            float(roc_auc_score(y_h, p_bar, multi_class="ovr", average="macro")), 6
        ),
        "pr_auc_c1": round(float(average_precision_score(y_bin[:, 1], p_bar[:, 1])), 6),
        "pr_auc_c2": round(float(average_precision_score(y_bin[:, 2], p_bar[:, 2])), 6),
        "three_tier_verdict": verdict,
        "bootstrap_ci_95": boot_ci,
        "survey_jackknife_ci_95": jk_ci,
        "calibration_holdout": cal_hold,
        "calibration_dev_outer_ref": active_body["dev_outer_summary"]["calibration_parity"][
            "outer_val"
        ],
        "ada_fpg_comparator": ada_summary,
        "fpg_only_calibrated_comparator": fpg_ref_summary,
        "secondary_s1_binary": s1,
        "secondary_s2_triage": s2,
        "hba1c_assay_shift_sensitivity": hba1c_sens,
        "raw_vs_bridged_trigly_sensitivity": raw_tg_sens,
        "auxiliary_slices": aux_results,
        "fairness_vs_fpg_only": fairness_report,
    }
    _write_json_atomic(out_report_path, report)
    out_report_sha = _sha256_file(out_report_path)

    # Also write holdout registry CSV row
    log_row = compute_dev_candidate_log_row(
        track=track,
        candidate_id=f"holdout_{active_body['winner_name']}",
        family="committee_stack",
        ab_strategy="LOCKED_HOLDOUT_1SHOT",
        alpha=0.0,
        gamma=0.0,
        tau=0.0,
        bag_k=0,
        log_target=False,
        n_features=0,
        n_rows=len(y_h),
        n_outer_folds=5,
        n_inner_folds=0,
        n_seeds=1,
        status="ok",
        actual_device="CPU",
        y_true=None,
        outer_oof=None,
        fold_ids=None,
        ess_global=1.0,
        ess_min_class=1.0,
        ess_min_subgroup=1.0,
        ess_warnings=(),
        selected_cutpoints="",
        fit_time_sec=0.0,
        source_kernel="job3_locked_holdout",
        notes=f"verdict={verdict['tier']} contaminated={bool(prior_same)}",
    )
    log_row.update(
        {
            "stage": "locked_holdout",
            "macro_f1_default": round(
                float(f1_score(y_h, p_bar.argmax(axis=1), average="macro", zero_division=0)), 6
            ),
            "macro_f1_2dof": round(f1_point, 6),
            "f1_c0": round(float(f1s[0]), 6),
            "f1_c1": round(float(f1s[1]), 6),
            "f1_c2": round(float(f1s[2]), 6),
            "recall_c0": round(recs[0], 6),
            "recall_c1": round(recs[1], 6),
            "recall_c2": round(recs[2], 6),
            "roc_auc_ovr": report["roc_auc_ovr"],
            "pr_auc_c1": report["pr_auc_c1"],
            "pr_auc_c2": report["pr_auc_c2"],
            "logloss": cal_hold["logloss"],
            "multiclass_brier": cal_hold["multiclass_brier"],
            "adaptive_ece_10": cal_hold["adaptive_ece_10"],
        }
    )
    slug = track.lower().replace("-", "_")
    log_csv = out_report_path.parent / f"holdout_{slug}_log.csv"
    pd.DataFrame([log_row])[REQUIRED_COLUMNS_V3].to_csv(log_csv, index=False)

    # Append hash-chained entry to immutable custody ledger
    prev_sha = entries[-1]["entry_sha256"] if entries else "GENESIS"
    entry_body = {
        "execution_count": len(entries) + 1,
        "track": track,
        "contaminated_rerun": bool(prior_same),
        "override_reason": override_reason if prior_same else "",
        "recipe_sha256": actual_recipe_sha,
        "git_commit_sha": git_sha,
        "dev_data_sha256": str(recipe["dev_data_sha256"]),
        "holdout_data_sha256": holdout_sha,
        "native_artifacts_manifest_sha256": art_manifest_sha,
        "env_manifest_sha256": env_sha,
        "output_report_sha256": out_report_sha,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "prev_entry_sha256": prev_sha,
    }
    entry = {**entry_body, "entry_sha256": _sha256_json(entry_body)}
    entries.append(entry)
    _write_json_atomic(ledger_path, {"schema_version": "1.0.0", "entries": entries})
    print(
        f"[job3] {track} LOCKED HOLDOUT COMPLETE: Macro-F1={f1_point:.6f} "
        f"CI=[{boot_ci['ci_pct_low']:.4f}, {boot_ci['ci_pct_high']:.4f}] "
        f"Verdict={verdict['tier']} LedgerEntry={entry['execution_count']}"
    )
    return {"report": report, "ledger_entry": entry}


def main() -> int:
    parser = argparse.ArgumentParser(description="Job 3: One-shot locked holdout evaluator.")
    parser.add_argument("--final-locked-holdout", action="store_true", required=True)
    parser.add_argument("--track", required=True)
    parser.add_argument("--recipe-path", type=Path, required=True)
    parser.add_argument("--holdout-parquet", type=Path, required=True)
    parser.add_argument("--artifacts-dir", type=Path, required=True)
    parser.add_argument("--artifacts-manifest", type=Path, required=True)
    parser.add_argument("--out-report", type=Path, required=True)
    parser.add_argument("--ledger-path", type=Path, default=DEFAULT_LEDGER_PATH)
    parser.add_argument("--env-manifest", type=Path, default=None)
    parser.add_argument("--aux-toldpre-parquet", type=Path, default=None)
    parser.add_argument("--aux-borderline-parquet", type=Path, default=None)
    parser.add_argument("--use-pure-gbdt-fallback", action="store_true")
    parser.add_argument("--override-audit-trail", action="store_true")
    parser.add_argument("--reason", default="")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    run_locked_holdout(
        track=args.track,
        recipe_path=args.recipe_path,
        holdout_parquet=args.holdout_parquet,
        artifacts_dir=args.artifacts_dir,
        artifacts_manifest_path=args.artifacts_manifest,
        out_report_path=args.out_report,
        ledger_path=args.ledger_path,
        env_manifest_path=args.env_manifest,
        aux_toldpre_parquet=args.aux_toldpre_parquet,
        aux_borderline_parquet=args.aux_borderline_parquet,
        use_pure_gbdt_fallback=args.use_pure_gbdt_fallback,
        override_audit_trail=args.override_audit_trail,
        override_reason=args.reason,
        n_boot=args.n_boot,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
