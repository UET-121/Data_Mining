"""TDD tests for local K03 stacking, registry merge, locked holdout & custody ledger."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_mining.nhanes_clinical_v3 import ALLOWED_FEATURES_V3_C
from data_mining.training_v3 import (
    REQUIRED_COLUMNS_V3,
    make_outer_splits,
    pack_track_artifacts_zip,
    run_nested_candidate,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import merge_experiments_v3 as merge_v3
import run_v3_locked_holdout as hold_v3
import run_v3_stack_triage as k03_v3


def _synth_nhanes_df(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fpg = rng.normal(102.0, 22.0, size=n)
    bmi = rng.normal(28.0, 5.0, size=n)
    hba1c = np.clip(3.9 + 0.017 * fpg + 0.015 * bmi + rng.normal(0, 0.35, n), 4.2, 10.5)
    y = np.where(hba1c >= 6.5, 2, np.where(hba1c >= 5.7, 1, 0)).astype(int)
    if (y == 2).sum() < 20:
        idx = np.argsort(hba1c)[-24:]
        hba1c[idx] = np.maximum(hba1c[idx], 6.6)
        y[idx] = 2
    df = pd.DataFrame(
        {
            "SEQN": np.arange(seed * 1000, seed * 1000 + n),
            "cycle": rng.choice(["2013-2014", "2015-2016"], size=n),
            "strat_cycle": rng.choice(["S1", "S2", "S3"], size=n),
            "psu_cycle": rng.choice(["P1", "P2"], size=n),
            "w_pooled_saf": rng.uniform(0.7, 1.3, size=n),
            "HbA1c_pct": hba1c,
            "pure_hba1c_012": y,
            "pure_hba1c_012_minus01": np.where(hba1c >= 6.4, 2, np.where(hba1c >= 5.6, 1, 0)),
            "pure_hba1c_012_plus01": np.where(hba1c >= 6.6, 2, np.where(hba1c >= 5.8, 1, 0)),
            "pure_hba1c_012_biorad_2p3pct": np.where(
                hba1c * 1.023 >= 6.5, 2, np.where(hba1c * 1.023 >= 5.7, 1, 0)
            ),
            "pure_hba1c_012_biorad_asym": np.where(hba1c >= 6.35, 2, np.where(hba1c >= 5.57, 1, 0)),
            "is_hba1c_boundary_band": (
                ((hba1c >= 5.6) & (hba1c <= 5.8)) | ((hba1c >= 6.4) & (hba1c <= 6.6))
            ).astype(int),
            "RIDAGEYR": rng.uniform(20, 78, size=n),
            "RIAGENDR": rng.choice([1.0, 2.0], size=n),
            "INDFMPIR": rng.uniform(0.5, 5.0, size=n),
            "RIDRETH1": rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=n),
            "BMXBMI": bmi,
            "WHtR": bmi / 50.0,
            "LBDHDD": rng.uniform(35.0, 80.0, size=n),
            "FPG_bridged": fpg,
            "TG_raw": rng.uniform(60.0, 220.0, size=n),
            "TG_bridged": rng.uniform(60.0, 220.0, size=n),
        }
    )
    for col in ALLOWED_FEATURES_V3_C:
        if col not in df.columns:
            df[col] = rng.normal(size=n)
    return df


def test_3tier_verdict_exact_boundaries() -> None:
    assert hold_v3.compute_3tier_verdict(0.799, 0.75)["tier"] == "Tier 3"
    assert hold_v3.compute_3tier_verdict(0.81, 0.78)["tier"] == "Tier 2"
    assert hold_v3.compute_3tier_verdict(0.83, 0.801, 0.01)["tier"] == "Tier 1"
    assert hold_v3.compute_3tier_verdict(0.83, 0.801, -0.005)["tier"] == "Tier 2"


def test_k03_merge_and_locked_holdout_custody_end_to_end(tmp_path: Path) -> None:
    dev_df = _synth_nhanes_df(n=150, seed=1)
    hold_df = _synth_nhanes_df(n=90, seed=2)
    dev_pq = tmp_path / "v3_c_dev.parquet"
    hold_pq = tmp_path / "v3_c_eval_slice.parquet"
    dev_df.to_parquet(dev_pq, index=False)
    hold_df.to_parquet(hold_pq, index=False)

    art_root = tmp_path / "art"
    oof_root = tmp_path / "oof"
    feats = list(ALLOWED_FEATURES_V3_C[:6])
    y_dev = dev_df["pure_hba1c_012"].to_numpy(dtype=int)
    splits = make_outer_splits(dev_df, y_dev, domain="nhanes", n_splits=2, seed=42)
    fids = np.full(len(dev_df), -1, dtype=np.int32)
    for k, (_tr, va) in enumerate(splits):
        fids[va] = k
    (oof_root / "V3-C").mkdir(parents=True, exist_ok=True)
    np.save(oof_root / "V3-C" / "canonical_fold_ids.npy", fids)

    log_rows = []
    for cid, fam, cols, comp in (
        ("lgbm_cls_ab0", "lgbm_cls", feats, False),
        ("cb_dist_lin", "cb_dist", feats, False),
        ("fpg_only_lgbm_cls", "lgbm_cls", ["FPG_bridged"], True),
    ):
        kw = (
            {
                "params": {
                    "n_estimators": 12,
                    "learning_rate": 0.1,
                    "num_leaves": 7,
                    "min_child_samples": 10,
                }
            }
            if fam == "lgbm_cls"
            else {
                "params": {"iterations": 12, "learning_rate": 0.1, "depth": 3, "task_type": "CPU"}
            }
        )
        res = run_nested_candidate(
            df=dev_df,
            feature_cols=cols,
            target_col="pure_hba1c_012",
            domain="nhanes",
            track="V3-C",
            candidate_id=cid,
            family=fam,
            artifacts_root=art_root,
            oof_root=oof_root,
            outer_splits=splits,
            allow_comparator_features=comp,
            n_outer=2,
            n_inner=2,
            max_iterations=12,
            **kw,
        )
        assert res["status"] == "ok"
        log_rows.append(res["log_row"])

    kdir = tmp_path / "v3_reports" / "kernel_v3_02_nhanes_s1_out"
    kdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log_rows)[REQUIRED_COLUMNS_V3].to_csv(kdir / "log_job1b1.csv", index=False)

    art_zip = tmp_path / "art.zip"
    art_manifest = pack_track_artifacts_zip(art_root, art_zip)
    art_m_path = tmp_path / "artifacts_manifest.json"
    art_m_path.write_text(json.dumps(art_manifest, indent=2), encoding="utf-8")
    unzip_art = tmp_path / "art_unzip"
    with zipfile.ZipFile(art_zip) as zf:
        zf.extractall(unzip_art)

    # K03 rejects holdout parquet name!
    bad_pq = tmp_path / "v3_c_holdout_2021_2023.parquet"
    dev_df.to_parquet(bad_pq, index=False)
    with pytest.raises(RuntimeError):
        k03_v3.run_k03_for_track(
            track="V3-C",
            domain="nhanes",
            dev_parquet=bad_pq,
            oof_dir=oof_root,
            artifacts_dir=unzip_art,
            artifacts_manifest_path=art_m_path,
            out_dir=tmp_path / "v3_reports" / "k03_out",
            recipe_dir=tmp_path / "v3_reports",
            n_boot=50,
        )

    # Valid K03 run
    k03_out = k03_v3.run_k03_for_track(
        track="V3-C",
        domain="nhanes",
        dev_parquet=dev_pq,
        oof_dir=oof_root,
        artifacts_dir=unzip_art,
        artifacts_manifest_path=art_m_path,
        out_dir=tmp_path / "v3_reports" / "k03_out",
        recipe_dir=tmp_path / "v3_reports",
        n_boot=80,
    )
    assert k03_out["parity_path"].is_file()
    assert k03_out["recipe_path"].is_file()

    # Locked holdout refuses dirty git when _enforce_clean_git=True
    ledger_p = tmp_path / "v3_reports" / "holdout_custody_ledger.json"
    report_p = tmp_path / "v3_reports" / "holdout_v3_c_results.json"

    # Tampered recipe SHA-256 rejected
    orig_txt = k03_out["recipe_path"].read_text(encoding="utf-8")
    k03_out["recipe_path"].write_text(orig_txt + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="tampered"):
        hold_v3.run_locked_holdout(
            track="V3-C",
            recipe_path=k03_out["recipe_path"],
            holdout_parquet=hold_pq,
            artifacts_dir=unzip_art,
            artifacts_manifest_path=art_m_path,
            out_report_path=report_p,
            ledger_path=ledger_p,
            n_boot=50,
            _enforce_clean_git=False,
        )
    k03_out["recipe_path"].write_text(orig_txt, encoding="utf-8")

    # First valid one-shot run succeeds and appends GENESIS ledger entry
    h1 = hold_v3.run_locked_holdout(
        track="V3-C",
        recipe_path=k03_out["recipe_path"],
        holdout_parquet=hold_pq,
        artifacts_dir=unzip_art,
        artifacts_manifest_path=art_m_path,
        out_report_path=report_p,
        ledger_path=ledger_p,
        n_boot=60,
        _enforce_clean_git=False,
    )
    assert h1["report"]["three_tier_verdict"]["tier"] in {"Tier 1", "Tier 2", "Tier 3"}
    assert "pure_hba1c_012_biorad_2p3pct" in h1["report"]["hba1c_assay_shift_sensitivity"]
    assert h1["report"]["raw_vs_bridged_trigly_sensitivity"] is not None
    assert h1["ledger_entry"]["execution_count"] == 1
    assert h1["ledger_entry"]["prev_entry_sha256"] == "GENESIS"

    # Second run blocked without --override-audit-trail
    with pytest.raises(RuntimeError, match="ONE-SHOT VIOLATION"):
        hold_v3.run_locked_holdout(
            track="V3-C",
            recipe_path=k03_out["recipe_path"],
            holdout_parquet=hold_pq,
            artifacts_dir=unzip_art,
            artifacts_manifest_path=art_m_path,
            out_report_path=report_p,
            ledger_path=ledger_p,
            n_boot=60,
            _enforce_clean_git=False,
        )

    # Authorized contaminated rerun appends chained entry #2
    h2 = hold_v3.run_locked_holdout(
        track="V3-C",
        recipe_path=k03_out["recipe_path"],
        holdout_parquet=hold_pq,
        artifacts_dir=unzip_art,
        artifacts_manifest_path=art_m_path,
        out_report_path=report_p,
        ledger_path=ledger_p,
        override_audit_trail=True,
        override_reason="unit test rerun check",
        n_boot=50,
        _enforce_clean_git=False,
    )
    assert h2["ledger_entry"]["execution_count"] == 2
    assert h2["ledger_entry"]["contaminated_rerun"] is True
    assert h2["ledger_entry"]["prev_entry_sha256"] == h1["ledger_entry"]["entry_sha256"]

    # Merge V3 registry validates cleanly
    merged = merge_v3.merge_v3_logs(
        v3_dir=tmp_path / "v3_reports",
        out_csv=tmp_path / "v3_reports" / "experiments_v3.csv",
    )
    assert merged["experiment_id"].is_unique
    assert list(merged.columns) == REQUIRED_COLUMNS_V3
