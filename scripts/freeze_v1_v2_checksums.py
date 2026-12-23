"""Freeze SHA-256 checksums for V1/V2 artifacts and record the 79 baseline pytest node IDs.

Excludes BRFSS Track A test splits (``test*.parquet``, ``test_indices*.npy``) and UI/explain
files that may be updated in later V3 tasks (protected instead by exact baseline node IDs).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
MANIFEST_PATH: Path = PROJECT_ROOT / "data" / "manifests" / "v1_v2_frozen_checksums.json"
NODEIDS_PATH: Path = PROJECT_ROOT / "tests" / "v1_v2_baseline_nodeids.txt"

FROZEN_RELATIVE_PATHS: tuple[str, ...] = (
    "models/final_model_bundle.joblib",
    "models/final_model_bundle_v2.joblib",
    "models/final_model_bundle_v2.manifest.json",
    "models/cluster_model.joblib",
    "reports/final_test_results.json",
    "reports/experiments.csv",
    "reports/selected_model_config.json",
    "reports/threshold_tuning.json",
    "reports/v2/experiments_v2.csv",
    "reports/v2/kernel_03_out/stacking_results.json",
    "reports/v2/track_b2_external_2021.json",
    "data/manifests/track_a.json",
    "data/manifests/track_b1.json",
    "data/manifests/track_b2.json",
    "data/manifests/nhanes.json",
    "data/manifests/nhis.json",
    "data/manifests/brfss_years.json",
    "src/data_mining/config.py",
    "src/data_mining/features.py",
    "docs/PLAN.md",
    "docs/PLAN_v2.md",
)

EXCLUDED_PATHS: tuple[str, ...] = (
    "data/processed/test.parquet",
    "data/processed/test_dedup.parquet",
    "data/processed/test_indices.npy",
    "data/processed/test_indices_dedup.npy",
    "src/data_mining/explain.py",
    "app/ui/*",
)

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "test.parquet",
    "test_dedup.parquet",
    "test_indices",
    "kaggle.json",
)


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def _git_output(args: list[str]) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _collect_baseline_nodeids() -> list[str]:
    res = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "--ignore-glob=tests/test_v3_*.py",
        ],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    nodeids = sorted(
        line.strip()
        for line in res.stdout.splitlines()
        if line.strip().startswith("tests/") and "::" in line
    )
    return nodeids


def _write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(content, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_freeze_manifest(write_nodeids: bool = False, expected_nodeids: int = 79) -> int:
    """Create the Git-bound V1/V2 frozen checksum manifest (and optionally baseline node IDs)."""
    files: dict[str, dict[str, Any]] = {}
    missing: list[str] = []
    for rel in FROZEN_RELATIVE_PATHS:
        rel_lower = rel.lower()
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in rel_lower:
                raise ValueError(f"Forbidden path {rel!r} matched {bad!r}")
        full = PROJECT_ROOT / rel
        if not full.is_file():
            missing.append(rel)
            continue
        files[rel] = {
            "sha256": _sha256_file(full),
            "size_bytes": full.stat().st_size,
        }
    if missing:
        raise FileNotFoundError(f"Missing frozen V1/V2 artifact(s): {missing}")

    dirty_raw = _git_output(["status", "--short"])
    dirty_files = [
        line.strip()
        for line in dirty_raw.splitlines()
        if line.strip() and "data/manifests/v1_v2_frozen_checksums.json" not in line
    ]
    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "git_commit_sha": _git_output(["rev-parse", "HEAD"]),
        "git_branch": _git_output(["rev-parse", "--abbrev-ref", "HEAD"]),
        "working_tree_status": "dirty" if dirty_files else "clean",
        "dirty_files": dirty_files,
        "excluded_paths": list(EXCLUDED_PATHS),
        "files": files,
    }
    _write_text_atomic(MANIFEST_PATH, json.dumps(payload, indent=2) + "\n")
    print(f"[freeze] wrote {len(files)} file checksums -> {MANIFEST_PATH}")

    if write_nodeids:
        nodeids = _collect_baseline_nodeids()
        if len(nodeids) != expected_nodeids:
            raise RuntimeError(
                f"Expected {expected_nodeids} baseline pytest node IDs, collected {len(nodeids)}"
            )
        _write_text_atomic(NODEIDS_PATH, "\n".join(nodeids) + "\n")
        print(f"[freeze] wrote {len(nodeids)} baseline node IDs -> {NODEIDS_PATH}")
    return 0


def verify_freeze_manifest() -> int:
    """Verify every frozen V1/V2 file exists and matches its recorded SHA-256 and byte size."""
    if not MANIFEST_PATH.is_file():
        print(f"ERROR: freeze manifest missing: {MANIFEST_PATH}", file=sys.stderr)
        return 2
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = payload.get("files", {})
    problems: list[str] = []
    for rel, meta in files.items():
        rel_lower = rel.lower()
        for bad in FORBIDDEN_SUBSTRINGS:
            if bad in rel_lower:
                problems.append(f"forbidden path in manifest: {rel}")
        full = PROJECT_ROOT / rel
        if not full.is_file():
            problems.append(f"missing: {rel}")
            continue
        actual_size = full.stat().st_size
        if actual_size != meta["size_bytes"]:
            problems.append(f"size mismatch: {rel} ({actual_size} != {meta['size_bytes']})")
            continue
        actual_hash = _sha256_file(full)
        if actual_hash != meta["sha256"]:
            problems.append(f"sha256 mismatch: {rel} ({actual_hash[:12]} != {meta['sha256'][:12]})")
    if problems:
        for p in problems:
            print(f"ERROR: {p}", file=sys.stderr)
        return 1
    print(f"[freeze] verified {len(files)} frozen V1/V2 artifacts OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Freeze or verify V1/V2 checksum manifests.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--verify", action="store_true", help="Verify existing freeze manifest.")
    mode.add_argument(
        "--write",
        action="store_true",
        help="Write data/manifests/v1_v2_frozen_checksums.json.",
    )
    parser.add_argument(
        "--write-nodeids",
        action="store_true",
        help="Also collect and write the 79 baseline pytest node IDs.",
    )
    args = parser.parse_args(argv)
    if args.verify:
        return verify_freeze_manifest()
    return write_freeze_manifest(write_nodeids=args.write_nodeids)


if __name__ == "__main__":
    raise SystemExit(main())
