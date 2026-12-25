"""TDD tests for pure-GBDT V3 serving bundle, integrity guards, routing & E2E SHAP."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_mining.bundle_v2 import BundleIntegrityError, load_model_bundle_checked
from data_mining.bundle_v3 import (
    build_and_save_v3_bundle,
    download_v3_bundle_from_hf,
    ensure_v3_bundle_local,
    explain_v3_end_to_end,
    is_v3_bundle_complete,
    load_v3_bundle_checked,
)
from data_mining.nhanes_clinical_v3 import ALLOWED_FEATURES_V3_C
from data_mining.training_v3 import (
    make_outer_splits,
    pack_track_artifacts_zip,
    run_nested_candidate,
)


def _make_synth_v3_bundle(tmp_path: Path) -> tuple[Path, pd.DataFrame, dict]:
    rng = np.random.default_rng(42)
    n = 120
    fpg = rng.normal(102.0, 22.0, size=n)
    bmi = rng.normal(28.0, 5.0, size=n)
    hba1c = np.clip(3.9 + 0.017 * fpg + 0.015 * bmi + rng.normal(0, 0.35, n), 4.2, 10.5)
    y = np.where(hba1c >= 6.5, 2, np.where(hba1c >= 5.7, 1, 0)).astype(int)
    if (y == 2).sum() < 16:
        idx = np.argsort(hba1c)[-18:]
        hba1c[idx] = np.maximum(hba1c[idx], 6.6)
        y[idx] = 2
    feats = list(ALLOWED_FEATURES_V3_C[:6])
    df = pd.DataFrame(
        {
            "cycle": rng.choice(["2013-2014", "2015-2016"], size=n),
            "RIDAGEYR": rng.uniform(20, 75, size=n),
            "RIAGENDR": rng.choice([1.0, 2.0], size=n),
            "INDFMPIR": rng.uniform(0.5, 5.0, size=n),
            "RIDRETH1": rng.choice([1.0, 2.0, 3.0], size=n),
            "BMXBMI": bmi,
            "pure_hba1c_012": y,
        }
    )
    for c in feats:
        if c not in df.columns:
            df[c] = rng.normal(size=n)

    art_root = tmp_path / "art"
    oof_root = tmp_path / "oof"
    splits = make_outer_splits(df, y, domain="nhanes", n_splits=2, seed=42)
    res_l = run_nested_candidate(
        df=df,
        feature_cols=feats,
        target_col="pure_hba1c_012",
        domain="nhanes",
        track="V3-C",
        candidate_id="lgbm_ab0",
        family="lgbm_cls",
        artifacts_root=art_root,
        oof_root=oof_root,
        outer_splits=splits,
        n_outer=2,
        n_inner=2,
        params={"n_estimators": 10, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 10},
    )
    res_x = run_nested_candidate(
        df=df,
        feature_cols=feats,
        target_col="pure_hba1c_012",
        domain="nhanes",
        track="V3-C",
        candidate_id="xgb_ab0",
        family="xgb_cls",
        artifacts_root=art_root,
        oof_root=oof_root,
        outer_splits=splits,
        n_outer=2,
        n_inner=2,
        params={"n_estimators": 10, "learning_rate": 0.1, "max_depth": 3, "device": "cpu"},
    )
    assert res_l["status"] == "ok" and res_x["status"] == "ok"

    art_zip = tmp_path / "art.zip"
    art_manifest = pack_track_artifacts_zip(art_root, art_zip)
    art_m_path = tmp_path / "artifacts_manifest.json"
    art_m_path.write_text(json.dumps(art_manifest, indent=2), encoding="utf-8")
    unzip_dir = tmp_path / "art_unzip"
    with zipfile.ZipFile(art_zip) as zf:
        zf.extractall(unzip_dir)

    per_fold = []
    for k in (0, 1):
        m_dirs = {m: f"V3-C/{m}/fold_{k}" for m in ("lgbm_ab0", "xgb_ab0")}
        m_hashes = {
            m: {
                rp: meta["sha256"]
                for rp, meta in art_manifest["files"].items()
                if rp.startswith(m_dirs[m] + "/")
            }
            for m in ("lgbm_ab0", "xgb_ab0")
        }
        per_fold.append(
            {
                "fold": k,
                "weights": [0.6, 0.4],
                "calibrator": {
                    "coef_0": 1.0,
                    "intercept_0": 0.0,
                    "coef_1": 1.0,
                    "intercept_1": 0.0,
                },
                "member_artifact_dirs": m_dirs,
                "member_file_sha256s": m_hashes,
            }
        )
    recipe = {
        "schema_version": "1.0.0",
        "track": "V3-C",
        "domain": "nhanes",
        "winner_name": "pure_gbdt_committee",
        "has_torch_artifacts": False,
        "dev_data_sha256": "abc123",
        "member_ids": ["lgbm_ab0", "xgb_ab0"],
        "committee_multipliers_geom": [1.0, 1.5, 1.4],
        "committee_tau_ref_median": 0.5,
        "per_fold": per_fold,
    }
    recipe_path = tmp_path / "recipe.json"
    recipe_path.write_text(json.dumps(recipe, indent=2), encoding="utf-8")
    return (
        recipe_path,
        df,
        {"art_dir": unzip_dir, "art_m_path": art_m_path, "feats": feats, "recipe": recipe},
    )


def test_v3_bundle_roundtrip_routing_tamper_and_e2e_shap(tmp_path: Path) -> None:
    recipe_path, df, ctx = _make_synth_v3_bundle(tmp_path)
    out_dir = tmp_path / "v3_bundle"
    manifest_p = build_and_save_v3_bundle(
        recipe_path=recipe_path,
        artifacts_dir=ctx["art_dir"],
        artifacts_manifest_path=ctx["art_m_path"],
        shap_background_df=df.iloc[:15],
        out_dir=out_dir,
    )
    assert manifest_p.is_file()

    # Load via bundle_v2 routing facade
    b = load_model_bundle_checked(manifest_p, expected_version="v3")
    assert b["model_version"] == "v3"
    assert b["schema_version"] == "3.0.0"
    assert b["pipeline"].n_active_boosters == 4

    # Direct vs routed consistency + triage output
    b2 = load_v3_bundle_checked(out_dir)
    try:
        p1 = b["pipeline"].predict_proba(df.iloc[:10])
        p2 = b2["pipeline"].predict_proba(df.iloc[:10])
        np.testing.assert_allclose(p1, p2, atol=1e-7)
        tri = b["pipeline"].predict_with_triage(df.iloc[:10])
        assert tri["refer_flag"].shape == (10,)

        # Exact end-to-end probability-space SHAP additivity < 1e-4
        ex = explain_v3_end_to_end(b, df.iloc[[0]], bg_n=8, nsamples=64)
        assert ex["shap_values"].shape == (len(ctx["feats"]), 3)
        assert ex["additivity_error"] < 1e-4
    finally:
        b["pipeline"].close()
        b2["pipeline"].close()

    # Torch recipe rejected
    torch_rec = dict(ctx["recipe"], has_torch_artifacts=True)
    torch_p = tmp_path / "torch_recipe.json"
    torch_p.write_text(json.dumps(torch_rec, indent=2), encoding="utf-8")
    with pytest.raises(BundleIntegrityError, match="PyTorch"):
        build_and_save_v3_bundle(
            recipe_path=torch_p,
            artifacts_dir=ctx["art_dir"],
            artifacts_manifest_path=ctx["art_m_path"],
            shap_background_df=df.iloc[:10],
            out_dir=tmp_path / "bad_torch_bundle",
        )

    # Tampered schema_version rejected
    m_data = json.loads(manifest_p.read_text(encoding="utf-8"))
    orig_ver = m_data["schema_version"]
    m_data["schema_version"] = "9.9.9"
    manifest_p.write_text(json.dumps(m_data, indent=2), encoding="utf-8")
    with pytest.raises(BundleIntegrityError, match="schema_version"):
        load_v3_bundle_checked(manifest_p)
    m_data["schema_version"] = orig_ver
    manifest_p.write_text(json.dumps(m_data, indent=2), encoding="utf-8")

    # Tampered booster file SHA-256 rejected
    any_rel = next(k for k in m_data["files"] if k.endswith(".txt"))
    (out_dir / any_rel).write_bytes(b"corrupted")
    with pytest.raises(BundleIntegrityError, match="SHA-256 mismatch"):
        load_v3_bundle_checked(manifest_p)


def test_v3_bundle_completeness_and_auto_download_mocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil

    import huggingface_hub

    recipe_path, df, ctx = _make_synth_v3_bundle(tmp_path)
    src_bundle = tmp_path / "src_bundle"
    build_and_save_v3_bundle(
        recipe_path=recipe_path,
        artifacts_dir=ctx["art_dir"],
        artifacts_manifest_path=ctx["art_m_path"],
        shap_background_df=df.iloc[:15],
        out_dir=src_bundle,
    )
    assert is_v3_bundle_complete(src_bundle) is True

    partial_dir = tmp_path / "partial_bundle"
    partial_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_bundle / "bundle_manifest.json", partial_dir / "bundle_manifest.json")
    assert is_v3_bundle_complete(partial_dir) is False

    # Auto-download disabled -> fail fast without calling Hub
    monkeypatch.setenv("GLUCOLENS_V3_AUTO_DOWNLOAD", "0")
    with pytest.raises(FileNotFoundError, match="auto-download is disabled"):
        ensure_v3_bundle_local(partial_dir, repo_id="Dante1802/GlucoLens")

    # Auto-download enabled -> downloads once and caches locally
    monkeypatch.setenv("GLUCOLENS_V3_AUTO_DOWNLOAD", "1")
    calls: list[dict] = []

    def _fake_snapshot_download(**kwargs):
        calls.append(kwargs)
        dest = Path(kwargs["local_dir"])
        shutil.copytree(src_bundle, dest, dirs_exist_ok=True)
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_snapshot_download)

    manifest_out = ensure_v3_bundle_local(partial_dir, repo_id="Dante1802/GlucoLens")
    assert manifest_out.is_file()
    assert is_v3_bundle_complete(partial_dir) is True
    assert len(calls) == 1
    assert calls[0]["repo_id"] == "Dante1802/GlucoLens"
    assert calls[0]["repo_type"] == "model"

    loaded = load_v3_bundle_checked(partial_dir, verify_checksums=True)
    loaded["pipeline"].close()

    # Second call sees complete local bundle -> zero redundant Hub calls
    ensure_v3_bundle_local(partial_dir, repo_id="Dante1802/GlucoLens")
    assert len(calls) == 1

    # Tampered downloaded file fails SHA-256 verification immediately
    bad_dir = tmp_path / "tampered_download"

    def _fake_corrupt_download(**kwargs):
        dest = Path(kwargs["local_dir"])
        shutil.copytree(src_bundle, dest, dirs_exist_ok=True)
        bg = dest / "shap_background.parquet"
        bg.write_bytes(bg.read_bytes() + b"corrupt")
        return str(dest)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", _fake_corrupt_download)
    with pytest.raises(BundleIntegrityError, match="SHA-256 mismatch"):
        download_v3_bundle_from_hf(bad_dir, repo_id="Dante1802/GlucoLens")
