"""Versioned V2 model bundle manifest, sidecar integrity check, and fail-fast loader.

Supports both:
- V2 bundles (``schema_version == "2.0.0"``) with strict SHA-256 sidecar verification,
  class-order check ``[0, 1, 2]``, feature schema hash validation, and polymorphic ``decision_rule``.
- Legacy V1 bundles (``models/final_model_bundle.joblib``) via a read-only backward-compatibility
  adapter without modifying any v1 artifact on disk.
"""

from __future__ import annotations

import hashlib
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from data_mining.config import CLASS_IDS, MODELS_DIR, PROJECT_ROOT, RAW_FEATURE_COLS, REPORTS_DIR
from data_mining.decision_v2 import (
    ProbabilityCalibrator,
    apply_decision_rule,
    project_ordinal_probabilities,
    sanitize_proba,
)
from data_mining.features_v2 import CATBOOST_CAT_COLS, PreprocessorV2

SUPPORTED_V2_SCHEMA = "2.0.0"
V1_BUNDLE_PATH: Path = MODELS_DIR / "final_model_bundle.joblib"
V2_BUNDLE_PATH: Path = MODELS_DIR / "final_model_bundle_v2.joblib"


class V2BaseMember:
    """Wrapper for one locally refitted V2 base model (Flat, Ordinal PAV, or Hierarchical)."""

    def __init__(
        self,
        name: str,
        strategy: str,
        preprocessor: PreprocessorV2,
        estimators: list[Any],
        cat_cols: list[str] | None = None,
    ) -> None:
        self.name = name
        self.strategy = strategy
        self.preprocessor = preprocessor
        self.estimators = estimators
        self.cat_cols = list(cat_cols) if cat_cols else []

    def predict_proba(self, X_raw: pd.DataFrame | np.ndarray) -> np.ndarray:
        X_t = self.preprocessor.transform(X_raw)
        if self.strategy == "flat":
            if self.cat_cols:
                from catboost import Pool

                pool = Pool(X_t, cat_features=self.cat_cols)
                preds = [sanitize_proba(est.predict_proba(pool)) for est in self.estimators]
            else:
                preds = [sanitize_proba(est.predict_proba(X_t)) for est in self.estimators]
            return sanitize_proba(np.mean(preds, axis=0))

        if self.strategy in ("ordinal_pav", "ordinal_pav_ctr3"):
            # Estimators stored as pairs [(c0, c1), ...] across seeds
            preds = []
            for c0, c1 in self.estimators:
                if self.cat_cols:
                    from catboost import Pool

                    pool = Pool(X_t, cat_features=self.cat_cols)
                    p0 = c0.predict_proba(pool)[:, 1]
                    p1 = c1.predict_proba(pool)[:, 1]
                else:
                    p0 = c0.predict_proba(X_t)[:, 1]
                    p1 = c1.predict_proba(X_t)[:, 1]
                preds.append(project_ordinal_probabilities(p0, p1, method="pav"))
            return sanitize_proba(np.mean(preds, axis=0))

        if self.strategy == "hierarchical":
            preds = []
            for c0, c1 in self.estimators:
                p_pos = c0.predict_proba(X_t)[:, 1]
                p_c2 = c1.predict_proba(X_t)[:, 1]
                preds.append(
                    sanitize_proba(
                        np.column_stack([1.0 - p_pos, p_pos * (1.0 - p_c2), p_pos * p_c2])
                    )
                )
            return sanitize_proba(np.mean(preds, axis=0))

        raise ValueError(f"Unsupported V2BaseMember strategy: {self.strategy}")


class V2ServingPipeline:
    """Authoritative local V2 serving pipeline (raw 21 features -> calibrated 3-class proba & pred)."""

    classes_ = np.asarray(CLASS_IDS, dtype=int)

    def __init__(
        self,
        members: list[V2BaseMember],
        weights: list[float],
        calibrator: ProbabilityCalibrator,
        decision_rule: dict[str, Any],
    ) -> None:
        if len(members) != len(weights) or not members:
            raise ValueError("members and weights must be non-empty and have identical lengths.")
        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr = np.clip(w_arr, 0.0, None)
        if w_arr.sum() <= 0:
            raise ValueError("Sum of member weights must be positive.")
        self.members = members
        self.weights = (w_arr / w_arr.sum()).tolist()
        self.calibrator = calibrator
        self.decision_rule = dict(decision_rule)

    def _ensure_df(self, X_raw: pd.DataFrame | np.ndarray) -> pd.DataFrame:
        if isinstance(X_raw, pd.DataFrame):
            return X_raw[RAW_FEATURE_COLS].copy()
        arr = np.asarray(X_raw)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return pd.DataFrame(arr, columns=RAW_FEATURE_COLS)

    def predict_proba(self, X_raw: pd.DataFrame | np.ndarray) -> np.ndarray:
        df = self._ensure_df(X_raw)
        member_probs = [m.predict_proba(df) for m in self.members]
        blended = np.zeros_like(member_probs[0], dtype=np.float64)
        for w, p in zip(self.weights, member_probs):
            blended += float(w) * p
        return self.calibrator.predict_proba(sanitize_proba(blended))

    def predict(self, X_raw: pd.DataFrame | np.ndarray) -> np.ndarray:
        return apply_decision_rule(self.predict_proba(X_raw), self.decision_rule)


_CATBOOST_CAT_REF = CATBOOST_CAT_COLS


class BundleIntegrityError(ValueError):
    """Raised when a model bundle fails checksum, schema, or compatibility checks."""


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _collect_library_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for mod_name in (
        "numpy",
        "pandas",
        "sklearn",
        "catboost",
        "xgboost",
        "lightgbm",
        "shap",
        "joblib",
    ):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[mod_name] = "not_installed"
    return versions


def save_v2_model_bundle(
    bundle: dict[str, Any],
    bundle_path: Path = V2_BUNDLE_PATH,
    training_data_manifest_sha256: str = "",
    feature_schema_hash: str = "",
    fairness_relpath: str = "reports/v2/fairness_analysis_v2.csv",
) -> Path:
    """Persist a V2 bundle with embedded bundle_manifest and SHA-256 sidecar .manifest.json."""
    bundle_path = Path(bundle_path)
    bundle_path.parent.mkdir(parents=True, exist_ok=True)

    if "decision_rule" not in bundle:
        raise BundleIntegrityError("V2 bundle must define polymorphic 'decision_rule'.")
    if "feature_names" not in bundle or not bundle["feature_names"]:
        raise BundleIntegrityError("V2 bundle must define non-empty 'feature_names'.")

    fairness_abs = PROJECT_ROOT / fairness_relpath
    fairness_sha = sha256_file(fairness_abs) if fairness_abs.is_file() else ""

    manifest: dict[str, Any] = {
        "schema_version": SUPPORTED_V2_SCHEMA,
        "model_version": "v2",
        "class_order": list(CLASS_IDS),
        "n_features": len(bundle["feature_names"]),
        "feature_schema_hash": feature_schema_hash,
        "training_data_manifest_sha256": training_data_manifest_sha256,
        "library_versions": _collect_library_versions(),
        "calibration_spec": bundle.get("calibration_spec", {"method": "identity"}),
        "decision_rule_spec": bundle["decision_rule"],
        "shap_space": bundle.get("shap_space", "probability"),
        "fairness_artifact_relpath": fairness_relpath,
        "fairness_artifact_sha256": fairness_sha,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    bundle_out = dict(bundle)
    bundle_out["bundle_manifest"] = manifest
    bundle_out["fairness_path"] = fairness_relpath

    joblib.dump(bundle_out, bundle_path, compress=3)
    bundle_sha = sha256_file(bundle_path)

    sidecar = {
        "bundle_filename": bundle_path.name,
        "bundle_sha256": bundle_sha,
        "bundle_size_bytes": bundle_path.stat().st_size,
        **manifest,
    }
    sidecar_path = bundle_path.with_suffix(".manifest.json")
    sidecar_path.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return sidecar_path


def _adapt_legacy_v1_bundle(raw: dict[str, Any]) -> dict[str, Any]:
    """Read-only adapter normalizing a legacy V1 bundle into the unified V2 runtime contract."""
    adapted = dict(raw)
    if "decision_rule" not in adapted:
        mults = adapted.get("multipliers", [1.0, 1.0, 1.0])
        adapted["decision_rule"] = {
            "type": "multiplier",
            "class_order": list(CLASS_IDS),
            "multipliers": [float(x) for x in mults],
        }
    adapted.setdefault("model_version", "v1")
    adapted.setdefault("schema_version", "1.0.0")
    adapted.setdefault("shap_space", "probability")
    adapted.setdefault("fairness_path", str(REPORTS_DIR / "fairness_analysis.csv"))
    adapted.setdefault("cv_label", "Nested 5-Fold CV (v1)")
    return adapted


def load_model_bundle_checked(
    bundle_path: Path,
    expected_version: str | None = None,
    verify_sidecar: bool = True,
) -> dict[str, Any]:
    """Load and validate a v1, v2, or v3 model bundle with fail-fast integrity checks."""
    bundle_path = Path(bundle_path)
    if (
        expected_version == "v3"
        or bundle_path.is_dir()
        or bundle_path.name == "bundle_manifest.json"
    ):
        from data_mining.bundle_v3 import load_v3_bundle_checked

        return load_v3_bundle_checked(bundle_path, verify_checksums=verify_sidecar)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Model bundle not found: {bundle_path}")

    sidecar_path = bundle_path.with_suffix(".manifest.json")
    sidecar: dict[str, Any] | None = None
    if verify_sidecar and sidecar_path.is_file():
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        actual_sha = sha256_file(bundle_path)
        expected_sha = str(sidecar.get("bundle_sha256", ""))
        if expected_sha and actual_sha != expected_sha:
            raise BundleIntegrityError(
                f"Bundle SHA-256 mismatch for {bundle_path.name}: "
                f"actual={actual_sha[:16]} != manifest={expected_sha[:16]}"
            )

    raw = joblib.load(bundle_path)
    if not isinstance(raw, dict):
        raise BundleIntegrityError(
            f"Malformed model bundle: expected dict, got {type(raw).__name__}"
        )

    # Legacy v1 bundle path (no bundle_manifest)
    if "bundle_manifest" not in raw:
        if expected_version == "v2":
            raise BundleIntegrityError(
                "Expected V2 bundle with bundle_manifest, got legacy V1 bundle."
            )
        if "estimator" not in raw and "pipeline" not in raw:
            raise BundleIntegrityError("Malformed V1 bundle: missing estimator/pipeline.")
        return _adapt_legacy_v1_bundle(raw)

    # Strict V2 manifest checks
    manifest = raw["bundle_manifest"]
    schema_ver = str(manifest.get("schema_version", ""))
    if schema_ver != SUPPORTED_V2_SCHEMA:
        raise BundleIntegrityError(
            f"Unsupported bundle schema_version '{schema_ver}'; expected '{SUPPORTED_V2_SCHEMA}'."
        )
    class_order = tuple(int(c) for c in manifest.get("class_order", []))
    if class_order != CLASS_IDS:
        raise BundleIntegrityError(
            f"Invalid class_order {list(class_order)}; expected {list(CLASS_IDS)}."
        )

    feat_names = raw.get("feature_names")
    if not isinstance(feat_names, (list, tuple)) or len(feat_names) != int(
        manifest.get("n_features", -1)
    ):
        raise BundleIntegrityError(
            f"Feature count mismatch: bundle has {len(feat_names or [])}, manifest expects {manifest.get('n_features')}."
        )

    rule = raw.get("decision_rule")
    if not isinstance(rule, dict) or rule.get("type") not in ("multiplier", "affine", "utility"):
        raise BundleIntegrityError(f"Malformed or missing decision_rule in V2 bundle: {rule}")

    if "class_order" in rule and tuple(int(c) for c in rule["class_order"]) != CLASS_IDS:
        raise BundleIntegrityError(f"decision_rule class_order mismatch: {rule['class_order']}")

    if sidecar is not None and sidecar.get("feature_schema_hash") != manifest.get(
        "feature_schema_hash"
    ):
        raise BundleIntegrityError(
            "Sidecar manifest feature_schema_hash does not match embedded bundle_manifest."
        )

    out = dict(raw)
    out["model_version"] = str(manifest.get("model_version", "v2"))
    out["schema_version"] = schema_ver
    out["shap_space"] = str(manifest.get("shap_space", "probability"))
    out["bundle_sha256"] = sha256_file(bundle_path)
    return out
