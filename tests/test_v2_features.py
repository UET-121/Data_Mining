"""Unit tests for PreprocessorV2, CrossFittedTargetEncoderV2, and schema parity."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from data_mining.config import BINARY_COLS, ENGINEERED_COLS, RAW_FEATURE_COLS
from data_mining.features import DiabetesFeatureEngineer
from data_mining.features_v2 import (
    CATBOOST_CAT_COLS,
    G1_COLS,
    G2_COLS,
    LOG1P_COLS,
    MISSING_TOKEN,
    UNKNOWN_TOKEN,
    CrossFittedTargetEncoderV2,
    PreprocessorV2,
    compute_feature_group_hashes,
    te_output_cols,
)


def _make_synthetic_brfss(n_rows: int = 120, seed: int = 42) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    data = {
        "HighBP": rng.integers(0, 2, n_rows),
        "HighChol": rng.integers(0, 2, n_rows),
        "CholCheck": rng.integers(0, 2, n_rows),
        "BMI": rng.integers(16, 48, n_rows),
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
    df = pd.DataFrame(data)[RAW_FEATURE_COLS]
    # Ensure sufficient samples per class for 4-fold stratified CV.
    y_arr = np.resize(np.array([0, 0, 0, 0, 1, 2], dtype=int), n_rows).copy()
    rng.shuffle(y_arr)
    y = pd.Series(y_arr)
    return df, y


def test_preserves_exact_v1_g0_columns_and_v2_formulas() -> None:
    X, y = _make_synthetic_brfss(80)
    X.loc[0, "BMI"] = 95  # verify clipping to 70

    v1_out = DiabetesFeatureEngineer(clip_bmi=True, add_engineered=True).fit_transform(X)
    prep = PreprocessorV2(schema="tree_numeric", feature_groups=("G0", "G1", "G2"))
    v2_out = prep.fit_transform(X, y)

    for col in [*RAW_FEATURE_COLS, *ENGINEERED_COLS]:
        np.testing.assert_allclose(
            v2_out[col].to_numpy(dtype=np.float64),
            v1_out[col].to_numpy(dtype=np.float64),
            atol=1e-12,
        )

    assert all(c in v2_out.columns for c in [*G1_COLS, *G2_COLS])
    np.testing.assert_allclose(
        v2_out["BP_Chol_State"].to_numpy(),
        2.0 * v1_out["HighBP"].to_numpy() + v1_out["HighChol"].to_numpy(),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        v2_out["HasUnmetNeed"].to_numpy(),
        v1_out["NoDocbcCost"].to_numpy() * (1.0 - v1_out["AnyHealthcare"].to_numpy()),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        v2_out["NoDocbcCost_x_LowIncome"].to_numpy(),
        v1_out["NoDocbcCost"].to_numpy() * (v1_out["Income"].to_numpy() <= 3.0),
        atol=1e-12,
    )


def test_catboost_cat_schema_blocks_te_and_handles_unseen_missing() -> None:
    X, y = _make_synthetic_brfss(90)
    with pytest.raises(ValueError, match="forbids G3"):
        PreprocessorV2(schema="tree_catboost_cat", feature_groups=("G0", "G1", "G2", "G3")).fit(
            X, y
        )

    prep = PreprocessorV2(schema="tree_catboost_cat", feature_groups=("G0", "G1", "G2"))
    prep.fit_transform(X, y)
    cat_cols = prep.get_cat_feature_names()
    assert cat_cols == CATBOOST_CAT_COLS
    assert all(c not in cat_cols for c in BINARY_COLS)

    X_serve = X.iloc[[0, 1]].copy().astype(np.float64)
    X_serve.loc[X_serve.index[0], "GenHlth"] = 99.0  # unseen token
    X_serve.loc[X_serve.index[1], "GenHlth"] = np.nan  # missing token
    out = prep.transform(X_serve)
    assert out["GenHlth_cat"].iloc[0] == UNKNOWN_TOKEN
    assert out["GenHlth_cat"].iloc[1] == MISSING_TOKEN


def test_cross_fitted_te_is_strictly_out_of_fold_and_falls_back_to_prior() -> None:
    X, y = _make_synthetic_brfss(120, seed=7)
    base = PreprocessorV2(schema="tree_numeric", feature_groups=("G0", "G1")).fit_transform(X, y)

    enc = CrossFittedTargetEncoderV2(smoothing=50.0, n_splits=4, random_state=42)
    oof = enc.fit_transform(base, y)
    assert list(oof.columns) == te_output_cols()
    assert not oof.isna().any().any()

    # Manually check fold 0 matches exact m-estimate from ~fold 0 only (no self-target).
    skf = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    tr_pos, va_pos = next(skf.split(base, y))
    manual = CrossFittedTargetEncoderV2(smoothing=50.0, n_splits=4, random_state=42).fit(
        base.iloc[tr_pos], y.iloc[tr_pos]
    )
    manual_va = manual.transform(base.iloc[va_pos])
    np.testing.assert_allclose(oof.iloc[va_pos].to_numpy(), manual_va.to_numpy(), atol=1e-12)

    # Unseen/missing key falls back exactly to frozen global priors.
    X_unseen = base.iloc[[0]].copy()
    X_unseen["Age_Group"] = np.nan
    X_unseen["BMI_Category"] = 999.0
    out_unseen = enc.transform(X_unseen)
    assert out_unseen["TE_c1_Age_Group__BMI_Category"].iloc[0] == pytest.approx(
        enc.priors_["1"], abs=1e-12
    )
    assert out_unseen["TE_c2_Age_Group__BMI_Category"].iloc[0] == pytest.approx(
        enc.priors_["2"], abs=1e-12
    )


def test_float_bmi_integerization_for_te_keys() -> None:
    X, y = _make_synthetic_brfss(96, seed=11)
    prep = PreprocessorV2(
        schema="tree_numeric",
        feature_groups=("G0", "G1", "G2", "G3"),
        te_smoothing=50.0,
        te_n_splits=4,
    )
    prep.fit_transform(X, y)

    row_int = X.iloc[[0]].copy().astype(np.float64)
    row_int["BMI"] = 25.0
    row_float = row_int.copy()
    row_float["BMI"] = 24.7  # np.rint(24.7) == 25.0 -> same BMI_Category key as 25

    out_int = prep.transform(row_int)
    out_float = prep.transform(row_float)
    for col in te_output_cols():
        assert out_float[col].iloc[0] == pytest.approx(out_int[col].iloc[0], abs=1e-12)


@pytest.mark.parametrize(
    ("schema", "groups"),
    [
        ("tree_numeric", ("G0", "G1", "G2", "G3")),
        ("tree_catboost_cat", ("G0", "G1", "G2")),
        ("neural_linear", ("G0", "G1", "G2")),
    ],
)
def test_json_spec_roundtrip_parity(schema: str, groups: tuple[str, ...]) -> None:
    X, y = _make_synthetic_brfss(120, seed=99)
    prep = PreprocessorV2(schema=schema, feature_groups=groups, te_smoothing=100.0, te_n_splits=4)
    prep.fit_transform(X, y)

    spec_json = json.dumps(prep.to_spec())
    restored = PreprocessorV2.from_spec(json.loads(spec_json))

    X_eval = X.iloc[:15].copy().astype(np.float64)
    out_orig = prep.transform(X_eval)
    out_rest = restored.transform(X_eval)

    assert list(out_orig.columns) == list(out_rest.columns)
    for col in out_orig.columns:
        if pd.api.types.is_numeric_dtype(out_orig[col]):
            np.testing.assert_allclose(
                out_orig[col].to_numpy(dtype=np.float64),
                out_rest[col].to_numpy(dtype=np.float64),
                atol=1e-12,
            )
        else:
            assert out_orig[col].tolist() == out_rest[col].tolist()

    if schema == "neural_linear":
        assert all(c in out_orig.columns for c in LOG1P_COLS)
        # Verify StandardScaler was fitted only on training set (mean ~ 0, std ~ 1 on train).
        out_train = prep.transform(X)
        assert abs(out_train["BMI"].mean()) < 1e-10


def test_compute_feature_group_hashes_identifies_exact_duplicates() -> None:
    X, _ = _make_synthetic_brfss(10, seed=3)
    X_dup = pd.concat([X, X.iloc[[0]]], ignore_index=True)
    hashes = compute_feature_group_hashes(X_dup)
    assert len(hashes) == 11
    assert hashes[0] == hashes[10]
