"""Upload verified GlucoLens model artifacts and Model Card to Hugging Face Hub.

Target default repository: ``Dante1802/GlucoLens`` (private by default).

Authentication is read strictly at runtime from:
1. ``--token-file`` (default: ``~/.cache/huggingface/Write_token.txt``)
2. ``HF_WRITE_TOKEN`` or ``HF_TOKEN`` environment variables
3. ``~/.cache/huggingface/token``

Secret token values are NEVER printed, logged, or embedded into uploaded files.

Usage (no pyproject.toml changes required):
    # Dry-run preview (verifies files, checksums, and Model Card locally)
    uv run python scripts/push_models_hf.py --version all --dry-run

    # Actual upload (creates private repo Dante1802/GlucoLens if missing)
    uv run --with huggingface-hub python scripts/push_models_hf.py --version v2 --tag v2.0.0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from data_mining.bundle_v2 import load_model_bundle_checked
from data_mining.config import MEDICAL_DISCLAIMER, MODELS_DIR, PROJECT_ROOT, REPORTS_DIR

DEFAULT_REPO_ID: str = "Dante1802/GlucoLens"
DEFAULT_WRITE_TOKEN_FILE: Path = Path.home() / ".cache" / "huggingface" / "Write_token.txt"

FORBIDDEN_SUFFIXES: frozenset[str] = frozenset({".xpt", ".env", ".pem", ".key"})
FORBIDDEN_NAME_TOKENS: tuple[str, ...] = ("kaggle.json", "token", "secret", "access_token", ".env")


@dataclass(frozen=True)
class UploadItem:
    """One verified local file mapped to its path inside the HF model repo."""

    local_path: Path
    repo_path: str
    required: bool = True


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def assert_safe_upload_path(path: Path) -> None:
    """Block accidental upload of credentials, tokens, or raw survey datasets."""
    name_lower = path.name.lower()
    if path.suffix.lower() in FORBIDDEN_SUFFIXES:
        raise ValueError(f"Refusing to upload forbidden file type: {path.name}")
    for tok in FORBIDDEN_NAME_TOKENS:
        if tok in name_lower:
            raise ValueError(f"Refusing to upload potential secret file: {path.name}")
    parts_lower = {p.lower() for p in path.parts}
    if "raw" in parts_lower and path.suffix.lower() in {".csv", ".parquet", ".zip"}:
        raise ValueError(f"Refusing to upload raw dataset file: {path}")


def resolve_write_token(token_file: Path | None = DEFAULT_WRITE_TOKEN_FILE) -> str:
    """Read HF write token from file or environment without ever echoing its value."""
    if token_file is not None and token_file.is_file():
        tok = token_file.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    for env_key in ("HF_WRITE_TOKEN", "HF_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    std_token = Path.home() / ".cache" / "huggingface" / "token"
    if std_token.is_file():
        tok = std_token.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    raise RuntimeError(
        "No Hugging Face Write token found. Provide --token-file, set HF_WRITE_TOKEN / HF_TOKEN, "
        f"or place your token in {DEFAULT_WRITE_TOKEN_FILE}."
    )


def collect_upload_items(
    version: str = "v2",
    include_cluster: bool = True,
    include_native_refs: bool = True,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
) -> list[UploadItem]:
    """Build the exact list of model, manifest, and report artifacts to upload."""
    items: list[UploadItem] = []

    if version in ("v1", "all"):
        items.append(
            UploadItem(
                local_path=models_dir / "final_model_bundle.joblib",
                repo_path="models/final_model_bundle.joblib",
                required=(version == "v1"),
            )
        )
        items.append(
            UploadItem(
                local_path=reports_dir / "fairness_analysis.csv",
                repo_path="reports/fairness_analysis.csv",
                required=False,
            )
        )
        items.append(
            UploadItem(
                local_path=reports_dir / "final_test_results.json",
                repo_path="reports/final_test_results.json",
                required=False,
            )
        )

    if version in ("v2", "all"):
        items.append(
            UploadItem(
                local_path=models_dir / "final_model_bundle_v2.joblib",
                repo_path="models/final_model_bundle_v2.joblib",
                required=True,
            )
        )
        items.append(
            UploadItem(
                local_path=models_dir / "final_model_bundle_v2.manifest.json",
                repo_path="models/final_model_bundle_v2.manifest.json",
                required=True,
            )
        )
        for rel in (
            "v2/fairness_analysis_v2.csv",
            "v2/error_analysis_v2.json",
            "v2/latency_benchmark.json",
            "v2/experiments_v2.csv",
            "v2/track_b2_external_2021.json",
            "v2/kernel_03_out/winning_recipe_v2.json",
            "v2/winning_recipe_v2.json",
        ):
            p = reports_dir / rel
            if p.is_file():
                repo_rel = f"reports/v2/{p.name}"
                if not any(existing.repo_path == repo_rel for existing in items):
                    items.append(UploadItem(local_path=p, repo_path=repo_rel, required=False))

        if include_native_refs:
            native_dir = reports_dir / "v2" / "kaggle_native_refs"
            if native_dir.is_dir():
                for p in sorted(native_dir.iterdir()):
                    if p.is_file() and p.suffix.lower() in {".cbm", ".ubj", ".txt", ".json"}:
                        items.append(
                            UploadItem(
                                local_path=p,
                                repo_path=f"native_refs/{p.name}",
                                required=False,
                            )
                        )

    if include_cluster:
        items.append(
            UploadItem(
                local_path=models_dir / "cluster_model.joblib",
                repo_path="models/cluster_model.joblib",
                required=False,
            )
        )

    resolved: list[UploadItem] = []
    missing_required: list[str] = []
    for item in items:
        assert_safe_upload_path(item.local_path)
        if item.local_path.is_file():
            resolved.append(item)
        elif item.required:
            missing_required.append(str(item.local_path))

    if missing_required:
        raise FileNotFoundError(
            "Required artifact(s) missing before upload:\n  - " + "\n  - ".join(missing_required)
        )

    # Run fail-fast integrity check on every included model bundle before uploading
    for item in resolved:
        if item.local_path.name in ("final_model_bundle.joblib", "final_model_bundle_v2.joblib"):
            expected_ver = "v2" if item.local_path.name.endswith("_v2.joblib") else "v1"
            load_model_bundle_checked(item.local_path, expected_version=expected_ver)

    return resolved


def build_hf_manifest(items: Sequence[UploadItem], repo_id: str, version: str) -> dict[str, object]:
    """Generate a top-level checksum manifest so teammates can verify every downloaded file."""
    files_meta: dict[str, dict[str, object]] = {}
    for item in items:
        files_meta[item.repo_path] = {
            "size_bytes": item.local_path.stat().st_size,
            "sha256": sha256_file(item.local_path),
        }
    return {
        "repo_id": repo_id,
        "release_scope": version,
        "generated_utc": datetime.now(UTC).isoformat(),
        "files": files_meta,
    }


def render_model_card(
    repo_id: str,
    items: Sequence[UploadItem],
    models_dir: Path = MODELS_DIR,
) -> str:
    """Render a Hugging Face Model Card (README.md) with metadata and medical disclaimer."""
    v2_manifest_path = models_dir / "final_model_bundle_v2.manifest.json"
    lib_section = ""
    if v2_manifest_path.is_file():
        m = json.loads(v2_manifest_path.read_text(encoding="utf-8"))
        libs = m.get("library_versions", {})
        if libs:
            rows = "\n".join(f"| `{k}` | `{v}` |" for k, v in libs.items())
            lib_section = f"\n## Verified Runtime Versions (V2 Bundle)\n\n| Package | Version |\n|---|---|\n{rows}\n"

    file_rows = "\n".join(
        f"| `{it.repo_path}` | `{it.local_path.stat().st_size:,}` B | `{sha256_file(it.local_path)[:16]}` |"
        for it in items
    )

    return f"""---
language:
  - en
  - vi
tags:
  - tabular-classification
  - diabetes
  - brfss
  - scikit-learn
  - lightgbm
  - catboost
  - xgboost
  - shap
---

# GlucoLens — Three-Class Diabetes Prediction Models (BRFSS)

Pretrained model bundles and evaluation metadata for **GlucoLens** (Three-Class Diabetes Prediction Using CDC BRFSS Survey Indicators).

> **Medical Disclaimer:** {MEDICAL_DISCLAIMER}

## Target Classes (3-Class Output)

| Class ID | Vietnamese Label | English Label |
|---:|---|---|
| `0` | Không mắc bệnh | No Diabetes |
| `1` | Có nguy cơ mắc bệnh (Tiền tiểu đường) | Prediabetes |
| `2` | Bị bệnh (Tiểu đường) | Diabetes |

## Intended Use & Limitations

- Trained on **self-reported survey data** (CDC BRFSS `DIABETE3`/`DIABETE4`), **not** clinical laboratory diagnoses (`HbA1c` / fasting plasma glucose).
- Output probabilities represent survey-model posterior estimates, not clinically validated individual medical risk.
- `.joblib` bundles require the matching Python/library environment managed by `uv sync` (`uv.lock`). Native model exports (if included under `native_refs/`) are provided for cross-OS reproducibility audits.

## Included Artifacts

| Repo Path | Size | SHA-256 (prefix) |
|---|---:|---|
{file_rows}
{lib_section}
## Quick Download for Team Members

```bash
# Authenticate once (for private repos)
export HF_TOKEN="<your_read_token>"   # PowerShell: $env:HF_TOKEN = "<your_read_token>"

# Download & verify SHA-256 checksums automatically into models/ and reports/
uv run python scripts/download_models_hf.py --repo-id {repo_id} --version all

# Launch GlucoLens
uv run streamlit run app/streamlit_app.py
```
"""


def push_to_hub(
    repo_id: str,
    version: str,
    private: bool,
    token_file: Path | None,
    commit_message: str,
    tag: str | None,
    include_cluster: bool,
    include_native_refs: bool,
    dry_run: bool,
) -> int:
    items = collect_upload_items(
        version=version,
        include_cluster=include_cluster,
        include_native_refs=include_native_refs,
    )
    hf_manifest = build_hf_manifest(items, repo_id=repo_id, version=version)
    model_card = render_model_card(repo_id=repo_id, items=items)

    total_bytes = sum(it.local_path.stat().st_size for it in items)
    print(f"[hf-push] Repo: {repo_id} (private={private}) | Scope: {version}")
    print(f"[hf-push] Prepared {len(items)} artifact(s) ({total_bytes / (1024 * 1024):.2f} MB):")
    for it in items:
        print(
            f"  - {it.repo_path} <- {it.local_path.relative_to(PROJECT_ROOT)} ({it.local_path.stat().st_size:,} B)"
        )

    if dry_run:
        print("[hf-push] DRY RUN complete (no network calls made).")
        return 0

    try:
        from huggingface_hub import CommitOperationAdd, HfApi
    except ImportError as exc:
        raise RuntimeError(
            "huggingface_hub is not installed in the active environment. "
            "Run with: uv run --with huggingface-hub python scripts/push_models_hf.py ..."
        ) from exc

    token = resolve_write_token(token_file)
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="glucolens_hf_") as tmpdir:
        tmp = Path(tmpdir)
        readme_path = tmp / "README.md"
        manifest_path = tmp / "hf_artifacts_manifest.json"
        readme_path.write_text(model_card, encoding="utf-8")
        manifest_path.write_text(json.dumps(hf_manifest, indent=2) + "\n", encoding="utf-8")

        operations = [
            CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=str(readme_path)),
            CommitOperationAdd(
                path_in_repo="hf_artifacts_manifest.json",
                path_or_fileobj=str(manifest_path),
            ),
            *(
                CommitOperationAdd(
                    path_in_repo=it.repo_path,
                    path_or_fileobj=str(it.local_path),
                )
                for it in items
            ),
        ]

        commit_info = api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=operations,
            commit_message=commit_message,
        )
        print(f"[hf-push] Uploaded cleanly! Commit URL: {commit_info.commit_url}")

        if tag:
            api.create_tag(
                repo_id=repo_id,
                repo_type="model",
                tag=tag,
                exist_ok=True,
            )
            print(f"[hf-push] Tagged revision: {tag}")

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Push verified GlucoLens model bundles and Model Card to Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id", default=DEFAULT_REPO_ID, help=f"HF model repo (default: {DEFAULT_REPO_ID})"
    )
    parser.add_argument(
        "--version",
        choices=["v1", "v2", "all"],
        default="v2",
        help="Which model bundle version(s) to upload (default: v2)",
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Create repo as public (default: private)",
    )
    parser.add_argument(
        "--token-file",
        type=Path,
        default=DEFAULT_WRITE_TOKEN_FILE,
        help=f"Path to HF Write token file (default: {DEFAULT_WRITE_TOKEN_FILE})",
    )
    parser.add_argument(
        "--commit-message",
        default="Upload verified GlucoLens model artifacts and manifest",
        help="Commit message on Hugging Face Hub",
    )
    parser.add_argument("--tag", default=None, help="Optional git tag on HF repo (e.g. v2.0.0)")
    parser.add_argument("--no-cluster", action="store_true", help="Exclude cluster_model.joblib")
    parser.add_argument(
        "--no-native-refs",
        action="store_true",
        help="Exclude native_refs/ (.cbm/.ubj/.txt) exports",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate files, checksums, and Model Card locally without uploading",
    )
    args = parser.parse_args(argv)
    return push_to_hub(
        repo_id=args.repo_id,
        version=args.version,
        private=not args.public,
        token_file=args.token_file,
        commit_message=args.commit_message,
        tag=args.tag,
        include_cluster=not args.no_cluster,
        include_native_refs=not args.no_native_refs,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())
