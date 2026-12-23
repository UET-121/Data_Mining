"""Compatibility and freeze-integrity tests protecting V1/V2 artifacts and baseline test IDs."""

from __future__ import annotations

import ast
import hashlib
import json

from data_mining.config import PROJECT_ROOT

MANIFEST_PATH = PROJECT_ROOT / "data" / "manifests" / "v1_v2_frozen_checksums.json"
NODEIDS_PATH = PROJECT_ROOT / "tests" / "v1_v2_baseline_nodeids.txt"
FORBIDDEN_FROZEN_SUBSTRINGS = (
    "test.parquet",
    "test_dedup.parquet",
    "test_indices",
    "kaggle.json",
)


def _sha256_file(path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def test_v1_v2_frozen_checksums_manifest_valid() -> None:
    """Every frozen V1/V2 model, report, and config must remain byte-for-byte unchanged."""
    assert MANIFEST_PATH.is_file(), f"Missing freeze manifest: {MANIFEST_PATH}"
    payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    for key in (
        "git_commit_sha",
        "git_branch",
        "working_tree_status",
        "excluded_paths",
        "files",
    ):
        assert key in payload, f"Missing manifest key: {key}"

    assert len(payload["git_commit_sha"]) == 40
    assert payload["working_tree_status"] in {"clean", "dirty"}
    assert "data/processed/test.parquet" in payload["excluded_paths"]

    files = payload["files"]
    assert len(files) >= 15
    for rel, meta in files.items():
        for bad in FORBIDDEN_FROZEN_SUBSTRINGS:
            assert bad not in rel.lower(), f"Forbidden path {rel!r} entered freeze manifest"
        full = PROJECT_ROOT / rel
        assert full.is_file(), f"Frozen artifact missing: {rel}"
        assert full.stat().st_size == meta["size_bytes"], f"Size drift on {rel}"
        assert _sha256_file(full) == meta["sha256"], f"SHA-256 drift on {rel}"


def test_v1_v2_baseline_nodeids_preserved() -> None:
    """All 79 baseline pytest node IDs must continue to exist in tests/."""
    assert NODEIDS_PATH.is_file(), f"Missing baseline node ID manifest: {NODEIDS_PATH}"
    nodeids = [
        line.strip()
        for line in NODEIDS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(nodeids) == 79, f"Expected 79 baseline node IDs, found {len(nodeids)}"
    assert len(set(nodeids)) == 79

    ast_funcs_cache: dict[str, set[str]] = {}
    for nodeid in nodeids:
        rel_file, rest = nodeid.split("::", 1)
        func_name = rest.split("[", 1)[0].split("::", 1)[0]
        if rel_file not in ast_funcs_cache:
            path = PROJECT_ROOT / rel_file
            assert path.is_file(), f"Baseline test file removed: {rel_file}"
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            names = {
                node.name
                for node in ast.walk(tree)
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            ast_funcs_cache[rel_file] = names
        assert func_name in ast_funcs_cache[rel_file], f"Baseline test missing: {nodeid}"
