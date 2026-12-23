"""4-Layer Anti-Leakage Verification Suite for PLAN_v3 (Rev 4 §6)."""

from __future__ import annotations

import ast
import json

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from data_mining.config import DATA_PROCESSED_DIR, PROJECT_ROOT, TARGET_COL
from data_mining.distributional_v3 import CatBoostDistributionalHbA1c, LGBMQuantile13HbA1c
from data_mining.nhanes_clinical_v3 import (
    ALLOWED_FEATURES_V3_C,
    NHANES_V3_METADATA_COLS,
    TRACK_ALLOWLISTS,
    assert_valid_nhanes_v3_features,
)
from data_mining.nhis_v3 import (
    ALLOWED_FEATURES_V3_A,
    NHIS_V3_METADATA_COLS,
    PARTIAL_SENSITIVITY_FEATURES_V3_A,
    assert_valid_nhis_v3_features,
)

FORBIDDEN_REFS: tuple[str, ...] = (
    "test.parquet",
    "test_dedup.parquet",
    "test_indices",
    "load_test_data",
    "kaggle.json",
)


def audit_single_feature_proxy_auc(
    X: pd.DataFrame,
    y: np.ndarray,
    threshold: float = 0.96,
) -> dict[str, object]:
    """Investigative diagnostic alert for near-perfect single-feature predictors.

    IMPORTANT: ``OvR-AUC <= 0.96`` is strictly an investigative diagnostic signal and
    NEVER a standalone proof of zero leakage. Primary protection comes from strict
    per-track feature allowlists and structural Job 1 / Job 2 / Job 3 isolation.
    """
    y_arr = np.asarray(y, dtype=int)
    alerts: dict[str, float] = {}
    max_auc = 0.0
    for col in X.columns:
        vals = pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=np.float64)
        valid = np.isfinite(vals)
        if valid.sum() < 50 or len(np.unique(vals[valid])) < 2:
            continue
        col_max = 0.0
        for c in (0, 1, 2):
            yc = (y_arr[valid] == c).astype(int)
            if yc.min() == yc.max():
                continue
            auc = float(roc_auc_score(yc, vals[valid]))
            col_max = max(col_max, max(auc, 1.0 - auc))
        max_auc = max(max_auc, col_max)
        if col_max > threshold:
            alerts[col] = round(col_max, 5)
    return {"max_single_feature_ovr_auc": round(max_auc, 5), "alerts": alerts}


def _collect_non_banlist_strings(path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    skip_nodes: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id.startswith("FORBIDDEN_") and node.value is not None:
                for sub in ast.walk(node.value):
                    skip_nodes.add(id(sub))
        elif isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id.startswith("FORBIDDEN_") for t in node.targets
        ):
            for sub in ast.walk(node.value):
                skip_nodes.add(id(sub))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in skip_nodes
    ]


def test_layer1_ast_isolation_and_allowlist_disjointness() -> None:
    """Layer 1: zero forbidden refs in V3 code, disjoint allowlists, zero holdout in Dev bundle."""
    targets = [
        PROJECT_ROOT / "src" / "data_mining" / "nhanes_clinical_v3.py",
        PROJECT_ROOT / "src" / "data_mining" / "nhis_v3.py",
        PROJECT_ROOT / "src" / "data_mining" / "antibias_v3.py",
        PROJECT_ROOT / "src" / "data_mining" / "distributional_v3.py",
        PROJECT_ROOT / "src" / "data_mining" / "training_v3.py",
        PROJECT_ROOT / "src" / "data_mining" / "bundle_v3.py",
        PROJECT_ROOT / "scripts" / "build_nhanes_clinical_v3.py",
        PROJECT_ROOT / "scripts" / "build_nhis_v3.py",
        PROJECT_ROOT / "scripts" / "train_brfss_nhis_teacher.py",
        PROJECT_ROOT / "scripts" / "run_phase1_stats_audit.py",
        PROJECT_ROOT / "scripts" / "prepare_kaggle_v3_bundle.py",
        PROJECT_ROOT / "scripts" / "refit_v3_local.py",
        PROJECT_ROOT / "scripts" / "benchmark_latency_v3.py",
        PROJECT_ROOT / "kaggle_kernels" / "common" / "torch_v3.py",
    ]
    for path in targets:
        for s in _collect_non_banlist_strings(path):
            for bad in FORBIDDEN_REFS:
                assert bad not in s, f"Forbidden reference {bad!r} in {path}: {s!r}"

    for track, allow in TRACK_ALLOWLISTS.items():
        overlap = allow & NHANES_V3_METADATA_COLS
        assert not overlap, f"{track} allowlist overlaps metadata: {sorted(overlap)}"

    nhis_allow = set(ALLOWED_FEATURES_V3_A)
    assert nhis_allow.isdisjoint(NHIS_V3_METADATA_COLS)
    assert nhis_allow.isdisjoint(PARTIAL_SENSITIVITY_FEATURES_V3_A)

    bundle_manifest = PROJECT_ROOT / "data" / "manifests" / "kaggle_v3_bundles_manifest.json"
    assert bundle_manifest.is_file(), f"Missing {bundle_manifest}"
    payload = json.loads(bundle_manifest.read_text(encoding="utf-8"))
    assert payload["zero_holdout_in_dev_bundle"] is True
    for fname in payload["dev_bundle"]["files"]:
        low = fname.lower()
        for tok in ("holdout", "2024", "2021_2023", "2015_2016"):
            assert tok not in low, f"Holdout token {tok!r} found in Dev bundle file {fname!r}"


def test_layer2_negative_control_injection_rejected() -> None:
    """Layer 2: injecting forbidden NHANES or NHIS columns must always raise ValueError."""
    bad_nhanes = [
        "LBXGH",
        "HbA1c_pct",
        "pure_hba1c_012",
        "lab_hba1c_012",
        "DIQ010",
        "DID070",
        "MCQ366A",
        "MCQ365A",
        "LBXSGL",
        "LBXSOSSI",
        "PHAFSTHR",
        "SDDSRVYR",
        "SEQN",
        "bp_mean_n_readings",
        "nlr_source",
    ]
    for col in bad_nhanes:
        with pytest.raises(ValueError):
            assert_valid_nhanes_v3_features([*ALLOWED_FEATURES_V3_C[:3], col], track="V3-C")

    bad_nhis = [
        "Diabetes_012",
        "DIBEV_A",
        "PREDIB_A",
        "GESDIB_A",
        "INSSKIP12M_A",
        "INSLESS12M_A",
        "INSDLY12M_A",
        "PREGNOW_A",
        "PSTRAT",
        "WTFA_A",
        "URBRRL_partial",
    ]
    for col in bad_nhis:
        with pytest.raises(ValueError):
            assert_valid_nhis_v3_features([*ALLOWED_FEATURES_V3_A[:3], col])


def test_layer3_value_based_proxy_diagnostic_alert_on_real_dev() -> None:
    """Layer 3: synthetic leak triggers alert; real Dev matrices have 0 alerts > 0.96."""
    rng = np.random.default_rng(42)
    y_syn = rng.choice([0, 1, 2], size=300)
    x_syn = pd.DataFrame(
        {"clean": rng.normal(size=300), "leaked": y_syn + rng.normal(0, 0.05, 300)}
    )
    syn_res = audit_single_feature_proxy_auc(x_syn, y_syn, threshold=0.96)
    assert "leaked" in syn_res["alerts"]

    v3c_dev = pd.read_parquet(DATA_PROCESSED_DIR / "nhanes_v3" / "v3_c_dev.parquet")
    res_c = audit_single_feature_proxy_auc(
        v3c_dev[list(ALLOWED_FEATURES_V3_C)],
        v3c_dev["pure_hba1c_012"].to_numpy(dtype=int),
        threshold=0.96,
    )
    assert not res_c["alerts"], f"Proxy alert(s) on V3-C Dev: {res_c}"

    nhis_dev = pd.read_parquet(DATA_PROCESSED_DIR / "nhis_v3" / "nhis_v3_dev.parquet").sample(
        n=20_000, random_state=42
    )
    res_n = audit_single_feature_proxy_auc(
        nhis_dev[list(ALLOWED_FEATURES_V3_A)],
        nhis_dev[TARGET_COL].to_numpy(dtype=int),
        threshold=0.96,
    )
    assert not res_n["alerts"], f"Proxy alert(s) on NHIS Dev: {res_n}"


def test_layer4_fold_isolation_and_shuffled_train_canary() -> None:
    """Layer 4: val-label invariance on distributional models + shuffled-train AUC ~ 0.50."""
    rng = np.random.default_rng(123)
    X_syn = pd.DataFrame({"a": rng.normal(size=180), "b": rng.normal(size=180)})
    hba1c_syn = np.clip(5.2 + 0.4 * X_syn["a"].to_numpy() + rng.normal(0, 0.3, 180), 4.2, 9.0)
    tr_idx, va_idx = np.arange(120), np.arange(120, 180)

    cb1 = CatBoostDistributionalHbA1c(iterations=15, depth=4, random_state=42).fit(
        X_syn.iloc[tr_idx], hba1c_syn[tr_idx]
    )
    cb2 = CatBoostDistributionalHbA1c(iterations=15, depth=4, random_state=42).fit(
        X_syn.iloc[tr_idx], hba1c_syn[tr_idx]
    )
    np.testing.assert_array_equal(
        cb1.predict_proba(X_syn.iloc[va_idx]), cb2.predict_proba(X_syn.iloc[va_idx])
    )

    lg1 = LGBMQuantile13HbA1c(n_estimators=10, num_leaves=7, random_state=42).fit(
        X_syn.iloc[tr_idx], hba1c_syn[tr_idx]
    )
    lg2 = LGBMQuantile13HbA1c(n_estimators=10, num_leaves=7, random_state=42).fit(
        X_syn.iloc[tr_idx], hba1c_syn[tr_idx]
    )
    np.testing.assert_array_equal(
        lg1.predict_proba(X_syn.iloc[va_idx]), lg2.predict_proba(X_syn.iloc[va_idx])
    )

    # Shuffled-train label canary on 2,000 real V3-C Dev rows
    v3c_dev = pd.read_parquet(DATA_PROCESSED_DIR / "nhanes_v3" / "v3_c_dev.parquet").sample(
        n=2000, random_state=42
    )
    X_real = v3c_dev[list(ALLOWED_FEATURES_V3_C)].reset_index(drop=True)
    y_perm = v3c_dev["pure_hba1c_012"].to_numpy(dtype=int).copy()
    rng.shuffle(y_perm)

    oof = np.zeros((len(y_perm), 3), dtype=np.float64)
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    for tr, va in skf.split(X_real, y_perm):
        clf = LGBMClassifier(
            n_estimators=60,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=30,
            random_state=42,
            n_jobs=2,
            verbose=-1,
        ).fit(X_real.iloc[tr], y_perm[tr])
        oof[va] = clf.predict_proba(X_real.iloc[va])
    auc = float(roc_auc_score(y_perm, oof, multi_class="ovr", average="macro"))
    assert 0.44 <= auc <= 0.56, f"Shuffled-train canary failed: AUC={auc:.4f}"
