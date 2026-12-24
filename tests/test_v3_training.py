"""TDD tests for PLAN_v3 nested 5x4 training engine, native loaders & ESS skip-and-log."""

from __future__ import annotations

import ast
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_mining.config import PROJECT_ROOT
from data_mining.nhanes_clinical_v3 import ALLOWED_FEATURES_V3_C
from data_mining.nhis_v3 import ALLOWED_FEATURES_V3_A
from data_mining.training_v3 import (
    REQUIRED_COLUMNS_V3,
    evaluate_ada_fpg_rule,
    pack_track_artifacts_zip,
    predict_native_model,
    run_nested_candidate,
    run_optuna_hpo_inside_fold,
)


def _synth_nhanes(n: int = 180, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    fpg = rng.normal(102.0, 22.0, size=n)
    bmi = rng.normal(28.0, 5.0, size=n)
    hba1c = np.clip(3.9 + 0.017 * fpg + 0.015 * bmi + rng.normal(0, 0.35, n), 4.2, 10.5)
    y = np.where(hba1c >= 6.5, 2, np.where(hba1c >= 5.7, 1, 0)).astype(int)
    # Ensure enough Class 2 rows for 3-fold synthetic CV
    if (y == 2).sum() < 20:
        top_idx = np.argsort(hba1c)[-25:]
        hba1c[top_idx] = np.maximum(hba1c[top_idx], 6.6)
        y[top_idx] = 2
    df = pd.DataFrame(
        {
            "SEQN": np.arange(1000, 1000 + n),
            "cycle": rng.choice(["2009-2010", "2011-2012"], size=n),
            "HbA1c_pct": hba1c,
            "pure_hba1c_012": y,
            "RIDAGEYR": rng.uniform(20, 78, size=n),
            "RIAGENDR": rng.choice([1.0, 2.0], size=n),
            "INDFMPIR": rng.uniform(0.5, 5.0, size=n),
            "RIDRETH1": rng.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=n),
            "BMXBMI": bmi,
            "BMXWAIST": bmi * 3.1,
            "FPG_bridged": fpg,
            "INS_bridged": rng.uniform(3.0, 25.0, size=n),
            "TG_bridged": rng.uniform(60.0, 260.0, size=n),
        }
    )
    for col in ALLOWED_FEATURES_V3_C:
        if col not in df.columns:
            df[col] = rng.normal(size=n)
    return df


def _synth_nhis(n: int = 240, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.uniform(20, 82, size=n)
    bmi = rng.normal(28.0, 5.5, size=n)
    latent = 0.03 * age + 0.08 * bmi + rng.normal(0, 1.0, size=n)
    y = np.where(latent > 4.2, 2, np.where(latent > 3.5, 1, 0)).astype(int)
    df = pd.DataFrame(
        {
            "survey_year": rng.choice([2019, 2021], size=n),
            "record_group_id": [f"2021_{i // 2}" for i in range(n)],
            "Diabetes_012": y,
            "Age": age,
            "Sex": rng.choice([0.0, 1.0], size=n),
            "IncomePIR": rng.uniform(0.4, 6.0, size=n),
            "RaceHisp": rng.choice([1.0, 2.0, 3.0], size=n),
            "BMI": bmi,
        }
    )
    for col in ALLOWED_FEATURES_V3_A:
        if col not in df.columns:
            df[col] = rng.normal(size=n)
    return df


def test_training_v3_zero_forbidden_top_level_imports() -> None:
    path = PROJECT_ROOT / "src" / "data_mining" / "training_v3.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    forbidden = {"torch", "onnxruntime", "cleanlab"}
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert alias.name.split(".")[0] not in forbidden
        elif isinstance(node, ast.ImportFrom) and node.module:
            assert node.module.split(".")[0] not in forbidden


def test_ada_fpg_rule_and_ab0_guard(tmp_path: Path) -> None:
    np.testing.assert_array_equal(
        evaluate_ada_fpg_rule(np.array([99.9, 100.0, 125.9, 126.0])),
        np.array([0, 1, 1, 2]),
    )
    df = _synth_nhanes(n=90)
    with pytest.raises(ValueError):
        run_nested_candidate(
            df=df,
            feature_cols=ALLOWED_FEATURES_V3_C[:5],
            target_col="pure_hba1c_012",
            domain="nhanes",
            track="V3-C",
            candidate_id="bad_dist",
            family="cb_dist",
            artifacts_root=tmp_path / "art",
            oof_root=tmp_path / "oof",
            alpha=0.25,
            n_outer=2,
            n_inner=2,
            max_iterations=10,
        )


def test_nested_cv_all_gbdt_families_zip_parity_and_ess_skip(tmp_path: Path) -> None:
    df_n = _synth_nhanes(n=150)
    feats = list(ALLOWED_FEATURES_V3_C[:8])
    art_root = tmp_path / "art"
    oof_root = tmp_path / "oof"

    for cid, fam, kwargs in (
        (
            "lgbm_ab0",
            "lgbm_cls",
            {
                "params": {
                    "n_estimators": 15,
                    "learning_rate": 0.1,
                    "num_leaves": 7,
                    "min_child_samples": 10,
                }
            },
        ),
        (
            "xgb_ab0",
            "xgb_cls",
            {"params": {"n_estimators": 15, "learning_rate": 0.1, "max_depth": 3, "device": "cpu"}},
        ),
        (
            "cb_ab0",
            "cb_cls",
            {"params": {"iterations": 15, "learning_rate": 0.1, "depth": 3, "task_type": "CPU"}},
        ),
        (
            "cb_dist_lin",
            "cb_dist",
            {"params": {"iterations": 15, "learning_rate": 0.1, "depth": 3, "task_type": "CPU"}},
        ),
        (
            "q13_lin",
            "lgbm_q13",
            {
                "params": {
                    "n_estimators": 15,
                    "learning_rate": 0.1,
                    "num_leaves": 7,
                    "min_child_samples": 10,
                }
            },
        ),
    ):
        res = run_nested_candidate(
            df=df_n,
            feature_cols=feats,
            target_col="pure_hba1c_012",
            domain="nhanes",
            track="V3-C",
            candidate_id=cid,
            family=fam,
            artifacts_root=art_root,
            oof_root=oof_root,
            n_outer=2,
            n_inner=2,
            max_iterations=15,
            early_stopping_rounds=5,
            seeds=(42, 142) if cid == "lgbm_ab0" else (42,),
            **kwargs,
        )
        assert res["status"] == "ok"
        assert set(REQUIRED_COLUMNS_V3).issubset(res["log_row"].keys())
        oof = res["outer_oof"]
        assert oof.shape == (len(df_n), 3)
        np.testing.assert_allclose(oof.sum(axis=1), 1.0, atol=1e-5)

        # Native save/zip/unzip parity check on fold_0
        f0 = art_root / "V3-C" / cid / "fold_0"
        p_direct = predict_native_model(f0, df_n.iloc[:20])
        np.testing.assert_allclose(p_direct.sum(axis=1), 1.0, atol=1e-5)

    # Zip pack & unzip roundtrip parity
    zip_path = tmp_path / "bundle.zip"
    manifest = pack_track_artifacts_zip(art_root / "V3-C", zip_path)
    assert manifest["n_files"] > 0
    unzip_dir = tmp_path / "unzipped"
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(unzip_dir)
    for cid in ("lgbm_ab0", "cb_dist_lin", "q13_lin"):
        p_orig = predict_native_model(art_root / "V3-C" / cid / "fold_0", df_n.iloc[:20])
        p_rt = predict_native_model(unzip_dir / cid / "fold_0", df_n.iloc[:20])
        np.testing.assert_allclose(p_rt, p_orig, atol=1e-6)

    # NHIS AB-2 K=4 disjoint bags
    df_h = _synth_nhis(n=220)
    res_bag = run_nested_candidate(
        df=df_h,
        feature_cols=list(ALLOWED_FEATURES_V3_A[:6]),
        target_col="Diabetes_012",
        domain="nhis",
        track="V3-A",
        candidate_id="lgbm_bag4",
        family="lgbm_cls",
        artifacts_root=art_root,
        oof_root=oof_root,
        bag_k=4,
        n_outer=2,
        n_inner=2,
        params={"n_estimators": 10, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 10},
    )
    assert res_bag["status"] == "ok"
    p_bag = predict_native_model(art_root / "V3-A" / "lgbm_bag4" / "fold_0", df_h.iloc[:15])
    np.testing.assert_allclose(p_bag.sum(axis=1), 1.0, atol=1e-5)

    # ESS skip-and-log triggers cleanly without crash when floor is unreachable
    res_skip = run_nested_candidate(
        df=df_n,
        feature_cols=feats,
        target_col="pure_hba1c_012",
        domain="nhanes",
        track="V3-C",
        candidate_id="ess_skip_test",
        family="lgbm_cls",
        artifacts_root=art_root,
        oof_root=oof_root,
        alpha=0.5,
        gamma=0.5,
        ess_global_min=0.9999,
        n_outer=2,
        n_inner=2,
    )
    assert res_skip["status"].startswith("skipped_low_ess")


def test_optuna_hpo_inside_fold() -> None:
    pytest.importorskip("optuna")
    df_n = _synth_nhanes(n=150)
    feats = list(ALLOWED_FEATURES_V3_C[:6])
    best = run_optuna_hpo_inside_fold(
        df_n[feats],
        df_n["pure_hba1c_012"].to_numpy(dtype=int),
        df_n["HbA1c_pct"].to_numpy(dtype=np.float64),
        family="lgbm_cls",
        fold_k=0,
        n_trials=2,
        max_iterations=25,
    )
    assert "num_leaves" in best and "learning_rate" in best
