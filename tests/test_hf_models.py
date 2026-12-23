"""Unit tests for Hugging Face push/download model scripts (offline, zero real network calls)."""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from typing import Any

import pytest

from data_mining.bundle_v2 import save_v2_model_bundle
from data_mining.config import MEDICAL_DISCLAIMER, PROJECT_ROOT


def _load_script_module(name: str, rel_path: str) -> Any:
    path = PROJECT_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_no_hardcoded_hf_tokens_in_scripts() -> None:
    token_re = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")
    for rel in ("scripts/push_models_hf.py", "scripts/download_models_hf.py"):
        text = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert not token_re.search(text), f"Found hardcoded HF token in {rel}"


def test_push_script_blocks_secret_and_raw_files() -> None:
    push_mod = _load_script_module("push_models_hf_test", "scripts/push_models_hf.py")
    for bad in (
        Path("Write_token.txt"),
        Path("kaggle.json"),
        Path(".env"),
        Path("data/raw/2015.csv"),
        Path("data/raw/brfss/2011/LLCP2011.XPT"),
    ):
        with pytest.raises(ValueError, match="Refusing to upload"):
            push_mod.assert_safe_upload_path(bad)


def test_push_collect_and_model_card_on_synthetic_v2_bundle(tmp_path: Path) -> None:
    push_mod = _load_script_module("push_models_hf_test2", "scripts/push_models_hf.py")
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    (reports_dir / "v2").mkdir(parents=True, exist_ok=True)
    (reports_dir / "v2" / "fairness_analysis_v2.csv").write_text(
        "group,recall\nA,0.5\n", encoding="utf-8"
    )

    bundle_path = models_dir / "final_model_bundle_v2.joblib"
    save_v2_model_bundle(
        {
            "feature_names": ["HighBP", "BMI", "Age"],
            "decision_rule": {
                "type": "multiplier",
                "class_order": [0, 1, 2],
                "multipliers": [1.0, 10.0, 2.0],
            },
            "shap_space": "probability",
        },
        bundle_path=bundle_path,
        training_data_manifest_sha256="a971809d0786d2d7",
        feature_schema_hash="1234567890abcdef",
    )

    items = push_mod.collect_upload_items(
        version="v2",
        include_cluster=False,
        include_native_refs=False,
        models_dir=models_dir,
        reports_dir=reports_dir,
    )
    repo_paths = {it.repo_path for it in items}
    assert "models/final_model_bundle_v2.joblib" in repo_paths
    assert "models/final_model_bundle_v2.manifest.json" in repo_paths
    assert "reports/v2/fairness_analysis_v2.csv" in repo_paths

    card = push_mod.render_model_card("Dante1802/GlucoLens", items, models_dir=models_dir)
    assert "Dante1802/GlucoLens" in card
    assert MEDICAL_DISCLAIMER in card
    assert "Không mắc bệnh" in card
    assert "Có nguy cơ mắc bệnh" in card
    assert "Bị bệnh" in card


def test_download_models_round_trip_idempotent_and_checksum_enforced(tmp_path: Path) -> None:
    push_mod = _load_script_module("push_models_hf_test3", "scripts/push_models_hf.py")
    dl_mod = _load_script_module("download_models_hf_test", "scripts/download_models_hf.py")

    # Prepare fake remote HF repo on disk
    src_models = tmp_path / "src_models"
    src_reports = tmp_path / "src_reports"
    (src_reports / "v2").mkdir(parents=True, exist_ok=True)
    (src_reports / "v2" / "fairness_analysis_v2.csv").write_text(
        "group,recall\nM,0.4\n", encoding="utf-8"
    )

    save_v2_model_bundle(
        {
            "feature_names": ["HighBP", "BMI"],
            "decision_rule": {
                "type": "affine",
                "class_order": [0, 1, 2],
                "alpha": [1.0, 5.0, 2.0],
                "beta": [0.0, 0.1, 0.0],
            },
            "shap_space": "probability",
        },
        bundle_path=src_models / "final_model_bundle_v2.joblib",
        training_data_manifest_sha256="a971809d0786d2d7",
        feature_schema_hash="abcdef1234567890",
    )

    items = push_mod.collect_upload_items(
        version="v2",
        include_cluster=False,
        include_native_refs=False,
        models_dir=src_models,
        reports_dir=src_reports,
    )
    manifest = push_mod.build_hf_manifest(items, repo_id="Dante1802/GlucoLens", version="v2")

    remote_files: dict[str, bytes] = {
        "hf_artifacts_manifest.json": json.dumps(manifest).encode("utf-8"),
        **{it.repo_path: it.local_path.read_bytes() for it in items},
    }

    def _fake_fetcher(
        repo_id: str, revision: str, repo_path: str, dest: Path, token: str | None
    ) -> None:
        dest.write_bytes(remote_files[repo_path])

    local_root = tmp_path / "teammate_workspace"
    local_root.mkdir()

    # First run downloads & verifies bundle integrity
    st1 = dl_mod.download_models(
        repo_id="Dante1802/GlucoLens",
        version="v2",
        project_root=local_root,
        fetcher=_fake_fetcher,
    )
    assert all(v == "downloaded" for v in st1.values())
    assert (local_root / "models" / "final_model_bundle_v2.joblib").is_file()

    # Second run is idempotent -> skips all verified files
    st2 = dl_mod.download_models(
        repo_id="Dante1802/GlucoLens",
        version="v2",
        project_root=local_root,
        fetcher=_fake_fetcher,
    )
    assert all(v == "skipped" for v in st2.values())

    # Corrupted payload must fail checksum verification atomically
    remote_files["reports/v2/fairness_analysis_v2.csv"] = b"corrupted!"
    with pytest.raises(dl_mod.ModelDownloadError, match="Checksum mismatch"):
        dl_mod.download_models(
            repo_id="Dante1802/GlucoLens",
            version="v2",
            project_root=local_root,
            force=True,
            fetcher=_fake_fetcher,
        )
