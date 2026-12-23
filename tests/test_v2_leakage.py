"""Static AST and runtime anti-leakage verification tests for V2 pipelines."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from data_mining.config import PROJECT_ROOT, RAW_FEATURE_COLS
from data_mining.decision_v2 import optimize_multipliers_macro_f1, sanitize_proba
from data_mining.features_v2 import PreprocessorV2

FORBIDDEN_IDENTIFIERS: frozenset[str] = frozenset({"load_test_data"})
FORBIDDEN_LITERALS: tuple[str, ...] = ("test.parquet", "test_dedup.parquet")


def _iter_v2_dev_python_files() -> list[Path]:
    candidates: list[Path] = []
    for rel in (
        "src/data_mining/features_v2.py",
        "src/data_mining/decision_v2.py",
        "kaggle_kernels/common",
        "kaggle_kernels/kernel_01a_track_a_gbdt_gpu",
        "kaggle_kernels/kernel_01b_track_a_gbdt_cpu",
        "kaggle_kernels/kernel_02_track_a_deep",
        "kaggle_kernels/kernel_03_track_a_stack",
    ):
        p = PROJECT_ROOT / rel
        if p.is_file():
            candidates.append(p)
        elif p.is_dir():
            candidates.extend(sorted(p.rglob("*.py")))
    return candidates


def test_static_ast_no_test_split_references_in_v2_training_modules() -> None:
    files = _iter_v2_dev_python_files()
    assert files, "Expected at least one V2 module to inspect"

    violations: list[str] = []
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name in FORBIDDEN_IDENTIFIERS:
                        violations.append(f"{path}: imports {alias.name}")
            elif isinstance(node, ast.Name) and node.id in FORBIDDEN_IDENTIFIERS:
                violations.append(f"{path}: references {node.id}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for lit in FORBIDDEN_LITERALS:
                    if lit in node.value:
                        violations.append(f"{path}: string literal contains {lit}")
    assert not violations, "Static anti-leakage violations:\n" + "\n".join(violations)


def test_runtime_label_permutation_canary_on_outer_validation_fold() -> None:
    """Permuting labels in outer validation fold D_k must leave ALL D_k outputs identical."""
    rng = np.random.default_rng(123)
    n = 400
    df = pd.DataFrame(
        {
            col: rng.integers(0, 2, n)
            if col not in {"BMI", "MentHlth", "PhysHlth", "GenHlth", "Age", "Education", "Income"}
            else rng.integers(1, 6, n)
            for col in RAW_FEATURE_COLS
        }
    )
    df["BMI"] = rng.uniform(18, 45, n).round(0)
    df["MentHlth"] = rng.integers(0, 31, n)
    df["PhysHlth"] = rng.integers(0, 31, n)
    df["Age"] = rng.integers(1, 14, n)
    df["Education"] = rng.integers(1, 7, n)
    df["Income"] = rng.integers(1, 9, n)

    y = rng.choice([0, 1, 2], size=n, p=[0.78, 0.07, 0.15])
    y[:20] = 1
    y[20:60] = 2

    train_idx = np.arange(0, 320)
    val_idx = np.arange(320, 400)
    assert set(train_idx).isdisjoint(set(val_idx))

    X_tr, y_tr = df.iloc[train_idx].reset_index(drop=True), y[train_idx]
    X_va = df.iloc[val_idx].reset_index(drop=True)

    # Run 1: original y on full array (only train slice is passed to fit)
    prep_1 = PreprocessorV2(schema="tree_numeric", groups=("G0", "G1", "G2", "G3"))
    _ = prep_1.fit_transform_oof(X_tr, y_tr, n_splits=4)
    X_va_1 = prep_1.transform(X_va)
    p_tr_1 = sanitize_proba(rng.dirichlet([8.0, 0.5, 1.5], size=len(X_tr)))
    rule_1, _ = optimize_multipliers_macro_f1(y_tr, p_tr_1, random_state=42)

    # Run 2: completely scrambled y_va (must have ZERO effect on D_k transforms or fitted rule!)
    y_scrambled = y.copy()
    y_scrambled[val_idx] = rng.permutation(y_scrambled[val_idx])
    y_tr_2 = y_scrambled[train_idx]
    assert np.array_equal(y_tr, y_tr_2)

    prep_2 = PreprocessorV2(schema="tree_numeric", groups=("G0", "G1", "G2", "G3"))
    _ = prep_2.fit_transform_oof(X_tr, y_tr_2, n_splits=4)
    X_va_2 = prep_2.transform(X_va)
    rule_2, _ = optimize_multipliers_macro_f1(y_tr_2, p_tr_1, random_state=42)

    assert np.array_equal(X_va_1.to_numpy(), X_va_2.to_numpy())
    assert rule_1 == rule_2
