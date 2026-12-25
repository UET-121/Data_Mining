"""Self-contained pure-GBDT V3 serving bundle, fail-fast integrity check & E2E SHAP wrapper.

Implements PLAN_v3 (Rev 4) §1.5, §6 #32/#33, and Task 9:
- ``schema_version == "3.0.0"``, pure CPU (ZERO ``torch``/``onnxruntime``/``cleanlab`` imports).
- Rejects any recipe with ``has_torch_artifacts == True`` (Windows Research-Only policy).
- Pre-loads all active native boosters (``.cbm``, ``.ubj``, ``.txt``) once and evaluates folds
  in parallel via a thread pool using exact 5-Fold Calibrated Committee aggregation.
- Verifies SHA-256 of EVERY native file + ``shap_background.parquet`` + ``feature_schema_hash``.
- Exposes exact end-to-end probability-space ``KernelExplainer`` SHAP wrapper measuring
  additivity over the FULL pipeline (blending + PAV calibration + 5-fold aggregation).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Self

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostClassifier
from lightgbm import Booster

from data_mining.bundle_v2 import BundleIntegrityError
from data_mining.config import CLASS_IDS, MODELS_DIR
from data_mining.distributional_v3 import (
    CatBoostDistributionalHbA1c,
    CumulativeLogisticPAVCalibrator,
    LGBMQuantile13HbA1c,
    aggregate_5fold_committee_probs,
)
from data_mining.paths import join_relative_posix

SUPPORTED_V3_SCHEMA = "3.0.0"
V3_MANIFEST_FILENAME = "bundle_manifest.json"
V3_BUNDLE_DIR: Path = MODELS_DIR / "v3" / "v3_c_bundle"
DEFAULT_HF_V3_REPO_ID = "Dante1802/GlucoLens"
V3_HF_ALLOW_PATTERNS: tuple[str, ...] = (
    "bundle_manifest.json",
    "shap_background.parquet",
    "artifacts/**",
)

_V3_EXPLAINER_CACHE: list[dict[str, Any]] = []
_MAX_CACHE = 4


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def compute_feature_schema_hash(feature_names: list[str] | tuple[str, ...]) -> str:
    raw = json.dumps(list(feature_names), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _collect_library_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for mod_name in (
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "catboost",
        "xgboost",
        "lightgbm",
        "shap",
        "pyarrow",
    ):
        try:
            mod = __import__(mod_name)
            versions[mod_name] = str(getattr(mod, "__version__", "unknown"))
        except ImportError:
            versions[mod_name] = "not_installed"
    return versions


def _load_native_fast(model_dir: Path, n_threads: int = 2) -> tuple[str, Any]:
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    mt = str(meta["model_type"])
    if mt in ("tabm_cls", "student_t_dist"):
        raise BundleIntegrityError(
            f"PyTorch model_type {mt!r} is Research-Only on Windows and blocked in bundle_v3."
        )
    if mt in ("seed_ensemble", "bag_ensemble"):
        members = [
            _load_native_fast(p, n_threads=n_threads)
            for p in sorted((model_dir / "members").iterdir())
            if p.is_dir()
        ]
        if not members:
            raise BundleIntegrityError(f"Empty members dir in {model_dir}")
        return ("ens", members)
    if mt == "lgbm_cls":
        return ("lgb", Booster(model_file=str(model_dir / "model.txt")))
    if mt == "xgb_cls":
        bst = xgb.Booster()
        bst.load_model(str(model_dir / "model.ubj"))
        bst.set_param({"nthread": n_threads})
        return ("xgb", bst)
    if mt == "cb_cls":
        clf = CatBoostClassifier()
        clf.load_model(str(model_dir / "model.cbm"))
        return ("cb", clf)
    if mt == "cb_dist":
        return ("cb_dist", CatBoostDistributionalHbA1c.load_native(model_dir))
    if mt == "lgbm_q13":
        return ("lgbm_q13", LGBMQuantile13HbA1c.load_native(model_dir))
    raise BundleIntegrityError(f"Unsupported native model_type in bundle_v3: {mt!r}")


def _predict_loaded(obj: tuple[str, Any], X_arr: np.ndarray, n_threads: int = 2) -> np.ndarray:
    kind, model = obj
    if kind == "ens":
        return np.mean([_predict_loaded(sub, X_arr, n_threads=n_threads) for sub in model], axis=0)
    if kind == "lgb":
        return np.asarray(model.predict(X_arr, num_threads=n_threads), dtype=np.float64)
    if kind == "xgb":
        return np.asarray(model.inplace_predict(X_arr.astype(np.float32)), dtype=np.float64)
    if kind == "cb":
        return np.asarray(model.predict_proba(X_arr, thread_count=n_threads), dtype=np.float64)
    if kind in ("cb_dist", "lgbm_q13"):
        return np.asarray(model.predict_proba(X_arr), dtype=np.float64)
    raise ValueError(f"Unknown loaded object kind: {kind!r}")


def _extract_feature_cols_from_dir(model_dir: Path) -> list[str]:
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    if meta.get("model_type") in ("seed_ensemble", "bag_ensemble"):
        first_member = min(p for p in (model_dir / "members").iterdir() if p.is_dir())
        return _extract_feature_cols_from_dir(first_member)
    return list(meta.get("feature_cols", []))


class V3CommitteeServingPipeline:
    """Authoritative pure-GBDT 5-Fold Calibrated Committee serving pipeline."""

    classes_ = np.asarray(CLASS_IDS, dtype=int)

    def __init__(
        self,
        bundle_dir: Path,
        manifest: dict[str, Any],
        n_threads_per_fold: int = 2,
    ) -> None:
        self.bundle_dir = Path(bundle_dir)
        self.manifest = manifest
        self.feature_names = list(manifest["feature_names"])
        self.multipliers = np.asarray(
            manifest["decision_rule_spec"]["multipliers"], dtype=np.float64
        )
        self.tau_ref = float(manifest.get("s2_tau_ref_median", 0.0))
        self.n_threads_per_fold = int(n_threads_per_fold)

        member_ids = list(manifest["member_ids"])
        self.folds: list[
            tuple[list[tuple[float, tuple[str, Any]]], CumulativeLogisticPAVCalibrator]
        ] = []
        n_boosters = 0
        for fspec in manifest["per_fold"]:
            w_arr = np.asarray(fspec["weights"], dtype=np.float64)
            w_arr = w_arr / np.maximum(w_arr.sum(), 1e-12)
            active: list[tuple[float, tuple[str, Any]]] = []
            for mid, w in zip(member_ids, w_arr):
                if float(w) <= 1e-6:
                    continue
                rel_dir = fspec["bundle_member_dirs"][mid]
                obj = _load_native_fast(
                    join_relative_posix(self.bundle_dir, rel_dir),
                    n_threads=self.n_threads_per_fold,
                )
                active.append((float(w), obj))
                n_boosters += len(obj[1]) if obj[0] == "ens" else 1
            cal = CumulativeLogisticPAVCalibrator.from_dict(fspec["calibrator"])
            self.folds.append((active, cal))
        self.n_active_boosters = n_boosters
        self._executor = ThreadPoolExecutor(max_workers=max(1, len(self.folds)))

    def close(self) -> None:
        self._executor.shutdown(wait=True)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _to_matrix(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            missing = [c for c in self.feature_names if c not in X.columns]
            if missing:
                raise ValueError(f"Missing required V3 features: {missing}")
            return np.ascontiguousarray(X[self.feature_names].to_numpy(dtype=np.float64))
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {arr.shape[1]}")
        return np.ascontiguousarray(arr)

    def _eval_fold(
        self,
        item: tuple[
            list[tuple[float, tuple[str, Any]]],
            CumulativeLogisticPAVCalibrator,
            np.ndarray,
        ],
    ) -> np.ndarray:
        active, cal, x_arr = item
        pb = sum(
            w * _predict_loaded(obj, x_arr, n_threads=self.n_threads_per_fold) for w, obj in active
        )
        return cal.transform(pb)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        x_arr = self._to_matrix(X)
        if len(self.folds) > 1:
            f_probs = list(
                self._executor.map(self._eval_fold, [(a, c, x_arr) for a, c in self.folds])
            )
        else:
            a, c = self.folds[0]
            f_probs = [self._eval_fold((a, c, x_arr))]
        return aggregate_5fold_committee_probs(f_probs)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        p = self.predict_proba(X)
        return (p * self.multipliers[None, :]).argmax(axis=1).astype(int)

    def predict_with_triage(self, X: pd.DataFrame | np.ndarray) -> dict[str, Any]:
        p = self.predict_proba(X)
        p_tilde = np.clip(p * self.multipliers[None, :], 1e-9, None)
        p_tilde /= p_tilde.sum(axis=1, keepdims=True)
        part = np.sort(p_tilde, axis=1)
        margin = np.log(np.maximum(part[:, -1], 1e-9) / np.maximum(part[:, -2], 1e-9))
        return {
            "probabilities": p,
            "predicted_class": p_tilde.argmax(axis=1).astype(int),
            "simplex_margin": margin,
            "refer_flag": margin < self.tau_ref,
            "tau_ref": self.tau_ref,
        }


def build_and_save_v3_bundle(
    *,
    recipe_path: Path,
    artifacts_dir: Path,
    artifacts_manifest_path: Path,
    shap_background_df: pd.DataFrame,
    out_dir: Path = V3_BUNDLE_DIR,
) -> Path:
    """Package a pure-GBDT locked V3 recipe into a self-contained checksum-verified bundle."""
    recipe = json.loads(Path(recipe_path).read_text(encoding="utf-8"))
    if bool(recipe.get("has_torch_artifacts", False)):
        raise BundleIntegrityError(
            "Cannot build Windows serving bundle from a recipe containing PyTorch (.pt) artifacts."
        )

    art_manifest = json.loads(Path(artifacts_manifest_path).read_text(encoding="utf-8"))
    manifest_files = art_manifest.get("files", {})

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    member_ids = list(recipe["member_ids"])
    bundled_file_hashes: dict[str, dict[str, Any]] = {}
    feature_names: list[str] | None = None
    per_fold_out: list[dict[str, Any]] = []

    for fspec in recipe["per_fold"]:
        k = int(fspec["fold"])
        w_arr = np.asarray(fspec["weights"], dtype=np.float64)
        w_arr = w_arr / np.maximum(w_arr.sum(), 1e-12)
        bundle_member_dirs: dict[str, str] = {}
        for mid, w in zip(member_ids, w_arr):
            if float(w) <= 1e-6:
                continue
            src_rel_dir = fspec["member_artifact_dirs"][mid]
            exp_hashes: dict[str, str] = fspec["member_file_sha256s"][mid]
            dst_rel_dir = f"artifacts/fold_{k}/{mid}"
            dst_dir = out_dir / dst_rel_dir
            for rp, exp_sha in sorted(exp_hashes.items()):
                if rp in manifest_files and manifest_files[rp]["sha256"] != exp_sha:
                    raise BundleIntegrityError(f"Artifacts manifest mismatch on {rp}")
                src_fp = Path(artifacts_dir) / rp
                if not src_fp.is_file() or _sha256_file(src_fp) != exp_sha:
                    raise BundleIntegrityError(f"Source native artifact checksum failed: {src_fp}")
                inner_rel = Path(rp).relative_to(src_rel_dir).as_posix()
                dst_fp = dst_dir / inner_rel
                dst_fp.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_fp, dst_fp)
                b_rel = dst_fp.relative_to(out_dir).as_posix()
                bundled_file_hashes[b_rel] = {
                    "sha256": exp_sha,
                    "size_bytes": dst_fp.stat().st_size,
                }
            cols = _extract_feature_cols_from_dir(dst_dir)
            if feature_names is None:
                feature_names = cols
            elif cols != feature_names:
                raise BundleIntegrityError(
                    f"Feature ordering mismatch across members: {mid} fold_{k}"
                )
            bundle_member_dirs[mid] = dst_rel_dir

        per_fold_out.append(
            {
                "fold": k,
                "weights": [float(x) for x in fspec["weights"]],
                "calibrator": fspec["calibrator"],
                "bundle_member_dirs": bundle_member_dirs,
            }
        )

    if not feature_names:
        raise BundleIntegrityError("Failed to discover feature_names from bundled artifacts.")

    bg_out = out_dir / "shap_background.parquet"
    shap_background_df[feature_names].reset_index(drop=True).to_parquet(bg_out, index=False)
    bundled_file_hashes["shap_background.parquet"] = {
        "sha256": _sha256_file(bg_out),
        "size_bytes": bg_out.stat().st_size,
    }

    feat_hash = compute_feature_schema_hash(feature_names)
    manifest: dict[str, Any] = {
        "schema_version": SUPPORTED_V3_SCHEMA,
        "model_version": "v3",
        "track": str(recipe["track"]),
        "domain": str(recipe["domain"]),
        "winner_name": str(recipe["winner_name"]),
        "has_torch_artifacts": False,
        "class_order": list(CLASS_IDS),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "feature_schema_hash": feat_hash,
        "recipe_sha256": _sha256_file(Path(recipe_path)),
        "dev_data_sha256": str(recipe.get("dev_data_sha256", "")),
        "artifacts_manifest_sha256": _sha256_file(Path(artifacts_manifest_path)),
        "member_ids": member_ids,
        "decision_rule_spec": {
            "type": "multiplier",
            "class_order": list(CLASS_IDS),
            "multipliers": [float(x) for x in recipe["committee_multipliers_geom"]],
        },
        "s2_tau_ref_median": float(recipe.get("committee_tau_ref_median", 0.0)),
        "per_fold": per_fold_out,
        "shap_space": "probability",
        "library_versions": _collect_library_versions(),
        "safety_contract": {
            "fasting_hours_required": 8,
            "units": {"FPG_bridged": "mg/dL", "TG_bridged": "mg/dL", "INS_bridged": "uU/mL"},
            "population_scope": (
                "US NHANES Fasting Never-Clinician-Told Adults"
                if recipe["track"] == "V3-C"
                else str(recipe["track"])
            ),
            "educational_research_only": True,
            "not_medical_diagnosis": True,
        },
        "files": bundled_file_hashes,
        "created_utc": datetime.now(UTC).isoformat(),
    }
    manifest_path = out_dir / V3_MANIFEST_FILENAME
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def get_v3_hf_repo_id(repo_id: str | None = None) -> str:
    """Resolve the Hugging Face Hub repository ID hosting the V3-C bundle."""
    if repo_id is not None:
        return repo_id.strip()
    return os.environ.get("GLUCOLENS_V3_HF_REPO_ID", DEFAULT_HF_V3_REPO_ID).strip()


def is_v3_auto_download_enabled() -> bool:
    """Return True when Hugging Face auto-download is enabled and configured."""
    flag = os.environ.get("GLUCOLENS_V3_AUTO_DOWNLOAD", "1").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    return bool(get_v3_hf_repo_id())


def is_v3_bundle_complete(bundle_dir: Path = V3_BUNDLE_DIR) -> bool:
    """Return True only if manifest parses cleanly and every listed file exists locally."""
    bdir = Path(bundle_dir)
    manifest_path = bdir / V3_MANIFEST_FILENAME
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if str(manifest.get("schema_version", "")) != SUPPORTED_V3_SCHEMA:
            return False
        files = manifest.get("files")
        if not isinstance(files, dict) or not files:
            return False
        return all(join_relative_posix(bdir, rel_path).is_file() for rel_path in files)
    except (OSError, json.JSONDecodeError, TypeError, KeyError):
        return False


def verify_v3_bundle_checksums(bundle_dir: Path = V3_BUNDLE_DIR) -> dict[str, Any]:
    """Validate V3 manifest contract and SHA-256 checksums for every bundled file."""
    p = Path(bundle_dir)
    manifest_path = p / V3_MANIFEST_FILENAME if p.is_dir() else p
    bdir = manifest_path.parent
    if not manifest_path.is_file():
        raise FileNotFoundError(f"V3 bundle manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    schema_ver = str(manifest.get("schema_version", ""))
    if schema_ver != SUPPORTED_V3_SCHEMA:
        raise BundleIntegrityError(
            f"Unsupported V3 schema_version {schema_ver!r}; expected {SUPPORTED_V3_SCHEMA!r}."
        )
    if bool(manifest.get("has_torch_artifacts", False)):
        raise BundleIntegrityError(
            "V3 bundle contains PyTorch artifacts (Research-Only on Windows)."
        )
    class_order = tuple(int(c) for c in manifest.get("class_order", []))
    if class_order != CLASS_IDS:
        raise BundleIntegrityError(f"Invalid class_order {list(class_order)}; expected [0, 1, 2].")

    feat_names = list(manifest.get("feature_names", []))
    if len(feat_names) != int(manifest.get("n_features", -1)):
        raise BundleIntegrityError("V3 bundle feature count mismatch.")
    if compute_feature_schema_hash(feat_names) != str(manifest.get("feature_schema_hash", "")):
        raise BundleIntegrityError("V3 bundle feature_schema_hash mismatch.")

    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise BundleIntegrityError("V3 bundle manifest contains no file checksums.")
    for rel_path, meta in files.items():
        fp = join_relative_posix(bdir, rel_path)
        if not fp.is_file():
            raise BundleIntegrityError(f"Missing V3 bundle file: {fp}")
        actual_sha = _sha256_file(fp)
        if actual_sha != str(meta.get("sha256", "")):
            raise BundleIntegrityError(
                f"V3 bundle SHA-256 mismatch on {rel_path}: "
                f"actual={actual_sha[:12]} != expected={str(meta.get('sha256', ''))[:12]}"
            )
    return manifest


def download_v3_bundle_from_hf(
    dest_dir: Path = V3_BUNDLE_DIR,
    *,
    repo_id: str | None = None,
    revision: str | None = None,
    token: str | bool | None = None,
    force_download: bool = False,
) -> Path:
    """Download the V3-C bundle from Hugging Face Hub and verify every SHA-256 checksum."""
    from huggingface_hub import snapshot_download

    target_repo = get_v3_hf_repo_id(repo_id)
    if not target_repo:
        raise ValueError("Hugging Face repo_id for GlucoLens V3-C bundle cannot be empty.")
    target_rev = revision or os.environ.get("GLUCOLENS_V3_HF_REVISION") or None

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=target_repo,
        repo_type="model",
        revision=target_rev,
        local_dir=str(dest),
        allow_patterns=list(V3_HF_ALLOW_PATTERNS),
        token=token,
        force_download=force_download,
    )
    verify_v3_bundle_checksums(dest)
    return dest / V3_MANIFEST_FILENAME


def ensure_v3_bundle_local(
    bundle_dir: Path = V3_BUNDLE_DIR,
    *,
    repo_id: str | None = None,
    revision: str | None = None,
    allow_download: bool | None = None,
    token: str | bool | None = None,
) -> Path:
    """Return local V3 manifest path, auto-downloading from Hugging Face only if incomplete."""
    bdir = Path(bundle_dir)
    if is_v3_bundle_complete(bdir):
        return bdir / V3_MANIFEST_FILENAME
    can_dl = is_v3_auto_download_enabled() if allow_download is None else bool(allow_download)
    if can_dl:
        return download_v3_bundle_from_hf(bdir, repo_id=repo_id, revision=revision, token=token)
    raise FileNotFoundError(
        f"V3 bundle incomplete or missing at {bdir} and auto-download is disabled."
    )


def load_v3_bundle_checked(
    bundle_path: Path,
    verify_checksums: bool = True,
    n_threads_per_fold: int = 2,
) -> dict[str, Any]:
    """Fail-fast loader for V3 pure-GBDT bundles (directory or bundle_manifest.json)."""
    p = Path(bundle_path)
    manifest_path = p / V3_MANIFEST_FILENAME if p.is_dir() else p
    bundle_dir = manifest_path.parent
    if verify_checksums:
        manifest = verify_v3_bundle_checksums(manifest_path)
        schema_ver = str(manifest["schema_version"])
        feat_names = list(manifest["feature_names"])
    else:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"V3 bundle manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        schema_ver = str(manifest.get("schema_version", ""))
        if schema_ver != SUPPORTED_V3_SCHEMA:
            raise BundleIntegrityError(
                f"Unsupported V3 schema_version {schema_ver!r}; expected {SUPPORTED_V3_SCHEMA!r}."
            )
        if bool(manifest.get("has_torch_artifacts", False)):
            raise BundleIntegrityError(
                "V3 bundle contains PyTorch artifacts (Research-Only on Windows)."
            )
        class_order = tuple(int(c) for c in manifest.get("class_order", []))
        if class_order != CLASS_IDS:
            raise BundleIntegrityError(
                f"Invalid class_order {list(class_order)}; expected [0, 1, 2]."
            )
        feat_names = list(manifest.get("feature_names", []))
        if len(feat_names) != int(manifest.get("n_features", -1)):
            raise BundleIntegrityError("V3 bundle feature count mismatch.")
        if compute_feature_schema_hash(feat_names) != str(manifest.get("feature_schema_hash", "")):
            raise BundleIntegrityError("V3 bundle feature_schema_hash mismatch.")

    pipeline = V3CommitteeServingPipeline(
        bundle_dir=bundle_dir, manifest=manifest, n_threads_per_fold=n_threads_per_fold
    )
    bg_df = pd.read_parquet(bundle_dir / "shap_background.parquet")
    return {
        "model_version": "v3",
        "schema_version": schema_ver,
        "track": manifest["track"],
        "pipeline": pipeline,
        "feature_names": feat_names,
        "raw_feature_cols": feat_names,
        "decision_rule": manifest["decision_rule_spec"],
        "shap_background_raw": bg_df,
        "shap_space": "probability",
        "safety_contract": manifest["safety_contract"],
        "bundle_manifest": manifest,
        "manifest_sha256": _sha256_file(manifest_path),
    }


def _get_cached_v3_kernel_explainer(
    pipeline: V3CommitteeServingPipeline,
    bg_arr: np.ndarray,
) -> shap.KernelExplainer:
    sig = (bg_arr.shape, float(bg_arr[0, 0]), float(bg_arr[-1, -1]))
    for entry in _V3_EXPLAINER_CACHE:
        if entry["pipeline"] is pipeline and entry["sig"] == sig:
            return entry["explainer"]
    ke = shap.KernelExplainer(pipeline.predict_proba, bg_arr, link="identity")
    if len(_V3_EXPLAINER_CACHE) >= _MAX_CACHE:
        _V3_EXPLAINER_CACHE.pop(0)
    _V3_EXPLAINER_CACHE.append({"pipeline": pipeline, "sig": sig, "explainer": ke})
    return ke


def explain_v3_end_to_end(
    bundle: dict[str, Any],
    X_row: pd.DataFrame | np.ndarray,
    bg_n: int = 25,
    nsamples: int = 140,
) -> dict[str, Any]:
    """Exact probability-space SHAP over the FULL 5-fold calibrated committee pipeline."""
    pipeline: V3CommitteeServingPipeline = bundle["pipeline"]
    feat_names = list(bundle["feature_names"])
    if isinstance(X_row, pd.DataFrame):
        row_arr = np.ascontiguousarray(X_row[feat_names].iloc[[0]].to_numpy(dtype=np.float64))
    else:
        arr = np.asarray(X_row, dtype=np.float64)
        row_arr = np.ascontiguousarray(arr.reshape(1, -1) if arr.ndim == 1 else arr[:1])

    bg_df: pd.DataFrame = bundle["shap_background_raw"]
    bg_arr = np.ascontiguousarray(bg_df[feat_names].iloc[:bg_n].to_numpy(dtype=np.float64))
    ke = _get_cached_v3_kernel_explainer(pipeline, bg_arr)

    sv = ke.shap_values(row_arr, nsamples=nsamples, l1_reg=False, silent=True)
    sv_arr = np.asarray(sv, dtype=np.float64)
    if sv_arr.ndim == 3 and sv_arr.shape[0] == 1:
        shap_row = sv_arr[0]
    elif isinstance(sv, list) and len(sv) == 3:
        shap_row = np.stack([np.asarray(a, dtype=np.float64)[0] for a in sv], axis=-1)
    else:
        raise ValueError(f"Unexpected SHAP output shape: {sv_arr.shape}")

    ev = np.asarray(ke.expected_value, dtype=np.float64).reshape(3)
    proba = pipeline.predict_proba(row_arr)[0]
    pred_class = int((proba * pipeline.multipliers).argmax())
    add_err = float(np.max(np.abs(proba - (ev + shap_row.sum(axis=0)))))
    return {
        "probabilities": proba.tolist(),
        "predicted_class": pred_class,
        "expected_values": ev.tolist(),
        "shap_values": shap_row,
        "feature_names": feat_names,
        "additivity_error": add_err,
        "shap_space": "probability",
    }
