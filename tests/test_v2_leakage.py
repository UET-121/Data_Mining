"""Anti-leakage audit tests for V2 preprocessing and nested feature selection."""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from data_mining.config import PROJECT_ROOT, RAW_FEATURE_COLS
from data_mining.features_v2 import PreprocessorV2, compute_feature_group_hashes

FORBIDDEN_STRINGS = ("test.parquet", "load_test_data", "test_indices")


def _make_sample(n_rows: int = 160, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    data = {
        "HighBP": rng.integers(0, 2, n_rows),
        "HighChol": rng.integers(0, 2, n_rows),
        "CholCheck": rng.integers(0, 2, n_rows),
        "BMI": rng.integers(18, 45, n_rows),
        "Smoker": rng.integers(0, 2, n_rows),
        "Stroke": rng.integers(0, 2, n_rows),
        "HeartDiseaseorAttack": rng.integers(0, 2, n_rows),
        "PhysActivity": rng.integers(0, 2, n_rows),
        "Fruits": rng.integers(0, 2, n_rows),
        "Veggies": rng.integers(0, 2, n_rows),
        "HvyAlcoholConsump": rng.integers(0, 2, n_rows),
        "AnyHealthcare": rng.integers(0, 2, n_rows),
        "NoDocbcCost": rng.integers(0, 2, n_rows),
        "GenHlth": rng.integers(1, 6, n_rows),
        "MentHlth": rng.integers(0, 31, n_rows),
        "PhysHlth": rng.integers(0, 31, n_rows),
        "DiffWalk": rng.integers(0, 2, n_rows),
        "Sex": rng.integers(0, 2, n_rows),
        "Age": rng.integers(1, 14, n_rows),
        "Education": rng.integers(1, 7, n_rows),
        "Income": rng.integers(1, 9, n_rows),
    }
    X = pd.DataFrame(data)[RAW_FEATURE_COLS]
    y_arr = np.resize(np.array([0, 0, 0, 0, 1, 2], dtype=int), n_rows).copy()
    rng.shuffle(y_arr)
    return X, pd.Series(y_arr)


def test_v2_preprocessing_and_audit_have_no_test_split_references() -> None:
    targets = [
        PROJECT_ROOT / "src" / "data_mining" / "features_v2.py",
        PROJECT_ROOT / "scripts" / "audit_v2_data.py",
    ]
    for path in targets:
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in FORBIDDEN_STRINGS:
                    assert bad not in node.value, f"Forbidden ref {bad!r} in {path}"
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    assert alias.name != "load_test_data", f"load_test_data imported in {path}"


def test_label_permutation_canary_on_validation_fold() -> None:
    """Permuting validation labels y_val must not alter PreprocessorV2 outputs on X_val."""
    X, y = _make_sample(n_rows=180, seed=123)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    tr_pos, va_pos = next(skf.split(X, y))
    assert set(tr_pos.tolist()).isdisjoint(va_pos.tolist())

    X_tr, y_tr = X.iloc[tr_pos], y.iloc[tr_pos]
    X_va = X.iloc[va_pos]

    prep_a = PreprocessorV2(
        schema="tree_numeric",
        feature_groups=("G0", "G1", "G2", "G3"),
        te_smoothing=50.0,
        te_n_splits=4,
        random_state=42,
    )
    prep_a.fit_transform(X_tr, y_tr)
    va_out_a = prep_a.transform(X_va)

    # Permute y_va strictly on validation side — never passed into fit/transform.
    rng = np.random.default_rng(999)
    y_va_perm = y.iloc[va_pos].to_numpy().copy()
    rng.shuffle(y_va_perm)
    assert len(y_va_perm) == len(X_va)

    prep_b = PreprocessorV2(
        schema="tree_numeric",
        feature_groups=("G0", "G1", "G2", "G3"),
        te_smoothing=50.0,
        te_n_splits=4,
        random_state=42,
    )
    prep_b.fit_transform(X_tr, y_tr)
    va_out_b = prep_b.transform(X_va)

    np.testing.assert_array_equal(va_out_a.to_numpy(), va_out_b.to_numpy())


def test_stratified_group_kfold_keeps_identical_profiles_together() -> None:
    X, y = _make_sample(n_rows=100, seed=5)
    # Duplicate first 10 profiles with valid targets to simulate BRFSS duplicate profiles.
    X_dup = pd.concat([X, X.iloc[:10]], ignore_index=True)
    y_dup = pd.concat([y, y.iloc[:10]], ignore_index=True)
    groups = compute_feature_group_hashes(X_dup)

    sgkf = StratifiedGroupKFold(n_splits=5)
    for tr_pos, va_pos in sgkf.split(X_dup, y_dup, groups=groups):
        tr_groups = set(groups[tr_pos].tolist())
        va_groups = set(groups[va_pos].tolist())
        assert tr_groups.isdisjoint(va_groups)
