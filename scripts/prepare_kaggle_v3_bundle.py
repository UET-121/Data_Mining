"""Build physically separated Kaggle V3 Dev & Holdout dataset bundles + offline preflight.

Strict contract (PLAN_v3 Rev 4 §2, §5.1, §6):
- Reads ``KAGGLE_USERNAME`` from env (default ``"datuet"``); NEVER reads credential files.
- ``kaggle_kernels/v3_dev_bundle/`` contains ONLY Dev parquets (ZERO holdout files!).
- ``kaggle_kernels/v3_holdout_bundle/`` contains ONLY Semi-Blind Locked Holdout parquets.
- Packs ``v3_code_bundle.bin`` (zip archive preserving ``src/data_mining`` & ``common`` layout).
- Emits lightweight committed manifest ``data/manifests/kaggle_v3_bundles_manifest.json``.
- ``--verify-offline-preflight`` checks SHA-256 hashes, unpacks ``v3_code_bundle.bin`` into a temp
  directory, imports all pure modules cleanly, and verifies zero holdout/test leaks.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from data_mining.config import DATA_PROCESSED_DIR, PROJECT_ROOT

DEV_BUNDLE_DIR: Path = PROJECT_ROOT / "kaggle_kernels" / "v3_dev_bundle"
HOLDOUT_BUNDLE_DIR: Path = PROJECT_ROOT / "kaggle_kernels" / "v3_holdout_bundle"
COMMITTED_MANIFEST_PATH: Path = (
    PROJECT_ROOT / "data" / "manifests" / "kaggle_v3_bundles_manifest.json"
)

DEV_PARQUETS: tuple[tuple[str, str], ...] = (
    ("nhanes_v3", "v3_c_dev.parquet"),
    ("nhanes_v3", "v3_c_aux_toldpre_dev.parquet"),
    ("nhanes_v3", "v3_c_aux_borderline_dev.parquet"),
    ("nhanes_v3", "v3_c_ogtt_dev_2005_2014.parquet"),
    ("nhanes_v3", "v3_b2_dev.parquet"),
    ("nhanes_v3", "v3_b1a_dev.parquet"),
    ("nhis_v3", "nhis_v3_dev.parquet"),
    ("nhis_v3", "nhis_v3_teacher_probs_dev.parquet"),
)

HOLDOUT_PARQUETS: tuple[tuple[str, str], ...] = (
    ("nhanes_v3", "v3_c_holdout_2021_2023.parquet"),
    ("nhanes_v3", "v3_c_aux_toldpre_holdout.parquet"),
    ("nhanes_v3", "v3_c_aux_borderline_holdout.parquet"),
    ("nhanes_v3", "v3_c_ogtt_holdout_2015_2016.parquet"),
    ("nhanes_v3", "v3_b2_holdout_2021_2023.parquet"),
    ("nhanes_v3", "v3_b1a_holdout_2021_2023.parquet"),
    ("nhis_v3", "nhis_v3_holdout_2024.parquet"),
    ("nhis_v3", "nhis_v3_teacher_probs_holdout_2024.parquet"),
)

SRC_MODULES_TO_PACK: tuple[str, ...] = (
    "__init__.py",
    "config.py",
    "nhanes_clinical_v3.py",
    "nhis_v3.py",
    "antibias_v3.py",
    "distributional_v3.py",
    "training_v3.py",
)

COMMON_MODULES_TO_PACK: tuple[str, ...] = (
    "__init__.py",
    "torch_v3.py",
)

FORBIDDEN_DEV_FILENAMES: tuple[str, ...] = (
    "holdout",
    "2024",
    "2021_2023",
    "2015_2016",
    "test.parquet",
    "test_dedup.parquet",
    "test_indices",
    "kaggle.json",
)

FORBIDDEN_CODE_STRINGS: tuple[str, ...] = (
    "test.parquet",
    "test_dedup.parquet",
    "test_indices",
    "load_test_data",
    "kaggle.json",
)


def _sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _git_output(args: list[str]) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _env_lockfile() -> dict[str, str]:
    versions: dict[str, str] = {"python": platform.python_version()}
    for mod_name in (
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "lightgbm",
        "xgboost",
        "catboost",
        "shap",
        "pyarrow",
    ):
        mod = __import__(mod_name)
        versions[mod_name] = str(getattr(mod, "__version__", "unknown"))
    return versions


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _assert_zero_holdout_in_dev(filenames: list[str]) -> None:
    bad: list[str] = []
    for name in filenames:
        low = name.lower()
        for tok in FORBIDDEN_DEV_FILENAMES:
            if tok in low:
                bad.append(f"{name} matched {tok!r}")
    if bad:
        raise RuntimeError(f"Holdout/test contamination blocked in v3_dev_bundle: {bad}")


def _copy_parquets_with_meta(
    specs: tuple[tuple[str, str], ...],
    dest_dir: Path,
) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    for subdir, fname in specs:
        src = DATA_PROCESSED_DIR / subdir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Required V3 parquet missing: {src}")
        dst = dest_dir / fname
        shutil.copy2(src, dst)
        df_shape_cols = pd.read_parquet(dst)
        meta[fname] = {
            "source_rel": f"data/processed/{subdir}/{fname}",
            "sha256": _sha256_file(dst),
            "size_bytes": dst.stat().st_size,
            "n_rows": len(df_shape_cols),
            "n_cols": len(df_shape_cols.columns),
        }
    return meta


def _pack_code_bundle(dest_zip: Path) -> dict[str, Any]:
    with zipfile.ZipFile(dest_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fn in SRC_MODULES_TO_PACK:
            zf.write(
                PROJECT_ROOT / "src" / "data_mining" / fn,
                arcname=f"src/data_mining/{fn}",
            )
        for fn in COMMON_MODULES_TO_PACK:
            zf.write(
                PROJECT_ROOT / "kaggle_kernels" / "common" / fn,
                arcname=f"common/{fn}",
            )
    return {
        "sha256": _sha256_file(dest_zip),
        "size_bytes": dest_zip.stat().st_size,
        "packed_src_modules": list(SRC_MODULES_TO_PACK),
        "packed_common_modules": list(COMMON_MODULES_TO_PACK),
    }


def build_v3_bundles() -> dict[str, Any]:
    """Create separate Dev and Holdout Kaggle bundles plus committed summary manifest."""
    username = os.environ.get("KAGGLE_USERNAME", "datuet").strip() or "datuet"
    git_sha = _git_output(["rev-parse", "HEAD"])
    env_lock = _env_lockfile()
    created_at = datetime.now(UTC).isoformat()

    for d in (DEV_BUNDLE_DIR, HOLDOUT_BUNDLE_DIR):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Dev Bundle (ZERO holdout files!)
    dev_files = _copy_parquets_with_meta(DEV_PARQUETS, DEV_BUNDLE_DIR)
    code_meta = _pack_code_bundle(DEV_BUNDLE_DIR / "v3_code_bundle.bin")
    _assert_zero_holdout_in_dev([*dev_files.keys(), "v3_code_bundle.bin"])
    dev_manifest = {
        "schema_version": "1.0.0",
        "bundle_role": "dev_only_no_holdout",
        "created_at_utc": created_at,
        "git_commit_sha": git_sha,
        "env_lockfile": env_lock,
        "zero_holdout_in_dev_bundle": True,
        "code_bundle": {"filename": "v3_code_bundle.bin", **code_meta},
        "files": dev_files,
    }
    _write_json_atomic(DEV_BUNDLE_DIR / "v3_dev_manifest.json", dev_manifest)
    _write_json_atomic(
        DEV_BUNDLE_DIR / "dataset-metadata.json",
        {
            "title": "Diabetes V3 Dev-Only Training & Code Bundle",
            "id": f"{username}/diabetes-v3-dev-bundle",
            "licenses": [{"name": "CC0-1.0"}],
        },
    )

    # 2. Holdout Bundle (Semi-Blind Locked Holdouts ONLY — mounted strictly in Job 3!)
    hold_files = _copy_parquets_with_meta(HOLDOUT_PARQUETS, HOLDOUT_BUNDLE_DIR)
    hold_manifest = {
        "schema_version": "1.0.0",
        "bundle_role": "semi_blind_locked_holdout_job3_only",
        "created_at_utc": created_at,
        "git_commit_sha": git_sha,
        "env_lockfile": env_lock,
        "files": hold_files,
    }
    _write_json_atomic(HOLDOUT_BUNDLE_DIR / "v3_holdout_manifest.json", hold_manifest)
    _write_json_atomic(
        HOLDOUT_BUNDLE_DIR / "dataset-metadata.json",
        {
            "title": "Diabetes V3 Semi-Blind Locked Holdout Bundle (Job 3 Only)",
            "id": f"{username}/diabetes-v3-holdout-bundle",
            "licenses": [{"name": "CC0-1.0"}],
        },
    )

    committed = {
        "schema_version": "1.0.0",
        "created_at_utc": created_at,
        "git_commit_sha": git_sha,
        "env_lockfile": env_lock,
        "zero_holdout_in_dev_bundle": True,
        "dev_bundle": {
            "id": f"{username}/diabetes-v3-dev-bundle",
            "code_bundle": dev_manifest["code_bundle"],
            "files": dev_files,
        },
        "holdout_bundle": {
            "id": f"{username}/diabetes-v3-holdout-bundle",
            "files": hold_files,
        },
    }
    _write_json_atomic(COMMITTED_MANIFEST_PATH, committed)
    print(f"[v3_bundle] Dev bundle ({len(dev_files)} parquets + code) -> {DEV_BUNDLE_DIR}")
    print(f"[v3_bundle] Holdout bundle ({len(hold_files)} parquets) -> {HOLDOUT_BUNDLE_DIR}")
    print(f"[v3_bundle] Committed manifest -> {COMMITTED_MANIFEST_PATH}")
    return committed


def verify_offline_preflight() -> int:
    """Verify SHA-256 hashes, zero holdout leakage in Dev bundle, and isolated code imports."""
    for req in (
        DEV_BUNDLE_DIR / "v3_dev_manifest.json",
        DEV_BUNDLE_DIR / "v3_code_bundle.bin",
        HOLDOUT_BUNDLE_DIR / "v3_holdout_manifest.json",
        COMMITTED_MANIFEST_PATH,
    ):
        if not req.is_file():
            print(f"ERROR: missing bundle artifact: {req}", file=sys.stderr)
            return 2

    dev_m = json.loads((DEV_BUNDLE_DIR / "v3_dev_manifest.json").read_text(encoding="utf-8"))
    hold_m = json.loads(
        (HOLDOUT_BUNDLE_DIR / "v3_holdout_manifest.json").read_text(encoding="utf-8")
    )

    # 1. Verify zero holdout files in actual Dev bundle directory
    actual_dev_names = sorted(p.name for p in DEV_BUNDLE_DIR.iterdir() if p.is_file())
    _assert_zero_holdout_in_dev(actual_dev_names)

    # 2. Verify SHA-256 + sizes for all Dev & Holdout parquets and code bundle
    for fname, meta in dev_m["files"].items():
        p = DEV_BUNDLE_DIR / fname
        if (
            not p.is_file()
            or p.stat().st_size != meta["size_bytes"]
            or _sha256_file(p) != meta["sha256"]
        ):
            print(f"ERROR: dev bundle integrity failed on {fname}", file=sys.stderr)
            return 1
    cb_path = DEV_BUNDLE_DIR / dev_m["code_bundle"]["filename"]
    if _sha256_file(cb_path) != dev_m["code_bundle"]["sha256"]:
        print("ERROR: v3_code_bundle.bin SHA-256 mismatch", file=sys.stderr)
        return 1
    for fname, meta in hold_m["files"].items():
        p = HOLDOUT_BUNDLE_DIR / fname
        if (
            not p.is_file()
            or p.stat().st_size != meta["size_bytes"]
            or _sha256_file(p) != meta["sha256"]
        ):
            print(f"ERROR: holdout bundle integrity failed on {fname}", file=sys.stderr)
            return 1

    # 3. Unpack code bundle into isolated temp dir, AST-scan & test clean offline import
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp = Path(tmp_dir)
        with zipfile.ZipFile(cb_path) as zf:
            zf.extractall(tmp)
        for py_file in tmp.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for bad in FORBIDDEN_CODE_STRINGS:
                        if bad in node.value:
                            print(
                                f"ERROR: forbidden string {bad!r} inside packed {py_file.name}",
                                file=sys.stderr,
                            )
                            return 1
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{tmp / 'src'}{os.pathsep}{tmp}"
        cmd = [
            sys.executable,
            "-c",
            (
                "import data_mining.nhanes_clinical_v3, data_mining.nhis_v3, "
                "data_mining.antibias_v3, data_mining.distributional_v3, "
                "data_mining.training_v3; "
                "print('ISOLATED_IMPORT_OK')"
            ),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0 or "ISOLATED_IMPORT_OK" not in res.stdout:
            print(f"ERROR: isolated import failed: {res.stderr}", file=sys.stderr)
            return 1

    print(
        f"[v3_bundle] preflight OK: {len(dev_m['files'])} dev + {len(hold_m['files'])} holdout "
        "verified, zero holdout in dev, isolated offline import OK"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build or verify Kaggle V3 Dev & Holdout bundles.")
    parser.add_argument(
        "--verify-offline-preflight",
        action="store_true",
        help="Verify SHA-256, dev isolation, AST scan, and isolated offline import.",
    )
    args = parser.parse_args(argv)
    if args.verify_offline_preflight:
        return verify_offline_preflight()
    build_v3_bundles()
    return verify_offline_preflight()


if __name__ == "__main__":
    raise SystemExit(main())
