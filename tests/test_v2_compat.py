"""Backward-compatibility and fault-injection tests for V1/V2 bundle loading and integrity."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pytest

from data_mining.bundle_v2 import (
    V1_BUNDLE_PATH,
    BundleIntegrityError,
    load_model_bundle_checked,
    save_v2_model_bundle,
)


def test_real_v1_bundle_loads_through_checked_adapter() -> None:
    if not V1_BUNDLE_PATH.is_file():
        pytest.skip("V1 bundle artifact not present on disk")
    loaded = load_model_bundle_checked(V1_BUNDLE_PATH)
    assert loaded["model_version"] == "v1"
    assert loaded["decision_rule"]["type"] == "multiplier"
    assert len(loaded["decision_rule"]["multipliers"]) == 3
    assert loaded["shap_space"] == "probability"

    with pytest.raises(BundleIntegrityError, match="Expected V2 bundle"):
        load_model_bundle_checked(V1_BUNDLE_PATH, expected_version="v2")


def test_v2_bundle_round_trip_and_tamper_detection(tmp_path: Path) -> None:
    bundle_path = tmp_path / "test_bundle_v2.joblib"
    payload = {
        "feature_names": ["HighBP", "BMI", "Age"],
        "decision_rule": {
            "type": "affine",
            "class_order": [0, 1, 2],
            "alpha": [1.0, 8.0, 2.0],
            "beta": [0.0, 0.05, 0.0],
        },
        "shap_space": "probability",
        "cv_label": "True Nested 5x4 CV (v2)",
    }
    sidecar_path = save_v2_model_bundle(
        payload,
        bundle_path=bundle_path,
        training_data_manifest_sha256="a971809d0786d2d7",
        feature_schema_hash="deadbeef12345678",
    )
    assert sidecar_path.is_file()

    loaded = load_model_bundle_checked(bundle_path, expected_version="v2")
    assert loaded["model_version"] == "v2"
    assert loaded["schema_version"] == "2.0.0"
    assert loaded["decision_rule"]["type"] == "affine"

    # Fault injection 1: corrupt sidecar checksum -> must fail fast!
    sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
    sc["bundle_sha256"] = "0" * 64
    sidecar_path.write_text(json.dumps(sc), encoding="utf-8")
    with pytest.raises(BundleIntegrityError, match="SHA-256 mismatch"):
        load_model_bundle_checked(bundle_path)


def test_v2_bundle_rejects_bad_schema_class_order_and_feature_mismatch(tmp_path: Path) -> None:
    # Bad schema version
    bad_ver = tmp_path / "bad_ver.joblib"
    joblib.dump(
        {
            "feature_names": ["a", "b"],
            "decision_rule": {
                "type": "multiplier",
                "class_order": [0, 1, 2],
                "multipliers": [1.0, 2.0, 1.5],
            },
            "bundle_manifest": {
                "schema_version": "9.9.9",
                "class_order": [0, 1, 2],
                "n_features": 2,
            },
        },
        bad_ver,
    )
    with pytest.raises(BundleIntegrityError, match="Unsupported bundle schema_version"):
        load_model_bundle_checked(bad_ver, verify_sidecar=False)

    # Wrong class order
    bad_cls = tmp_path / "bad_cls.joblib"
    joblib.dump(
        {
            "feature_names": ["a", "b"],
            "decision_rule": {
                "type": "multiplier",
                "class_order": [0, 2, 1],
                "multipliers": [1.0, 2.0, 1.5],
            },
            "bundle_manifest": {
                "schema_version": "2.0.0",
                "class_order": [0, 2, 1],
                "n_features": 2,
            },
        },
        bad_cls,
    )
    with pytest.raises(BundleIntegrityError, match="Invalid class_order"):
        load_model_bundle_checked(bad_cls, verify_sidecar=False)

    # Feature count mismatch
    bad_cnt = tmp_path / "bad_cnt.joblib"
    joblib.dump(
        {
            "feature_names": ["a"],
            "decision_rule": {
                "type": "multiplier",
                "class_order": [0, 1, 2],
                "multipliers": [1.0, 2.0, 1.5],
            },
            "bundle_manifest": {
                "schema_version": "2.0.0",
                "class_order": [0, 1, 2],
                "n_features": 26,
            },
        },
        bad_cnt,
    )
    with pytest.raises(BundleIntegrityError, match="Feature count mismatch"):
        load_model_bundle_checked(bad_cnt, verify_sidecar=False)

    # Non-dict malformed bundle
    bad_type = tmp_path / "bad_type.joblib"
    joblib.dump(["not", "a", "dict"], bad_type)
    with pytest.raises(BundleIntegrityError, match="Malformed model bundle"):
        load_model_bundle_checked(bad_type, verify_sidecar=False)
