"""Idempotent, zero-extra-dependency downloader for GlucoLens models from Hugging Face Hub.

Default repository: ``Dante1802/GlucoLens``.

Security & integrity guarantees:
- Pure Python stdlib HTTP client (no extra dependency required for teammates).
- Reads authentication strictly at runtime from ``HF_TOKEN`` env var, ``--token-file``,
  or ``~/.cache/huggingface/token``. Never hardcodes, logs, or prints secret tokens.
- Uses a non-redirecting opener so the Bearer token is NEVER sent to signed LFS/CDN hosts.
- Writes atomically via ``.tmp`` -> SHA-256 verification against ``hf_artifacts_manifest.json``
  -> ``os.replace()``, and runs ``load_model_bundle_checked()`` on downloaded bundles.

Usage:
    # Set your Read token once (required if repo is private)
    $env:HF_TOKEN = "<your_read_token>"
    uv run python scripts/download_models_hf.py --version all
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from data_mining.bundle_v2 import load_model_bundle_checked
from data_mining.config import PROJECT_ROOT

DEFAULT_REPO_ID: str = "Dante1802/GlucoLens"
HF_RESOLVE_BASE: str = "https://huggingface.co"
USER_AGENT: str = "Mozilla/5.0 (compatible; GlucoLensModelDownloader/1.0)"

Fetcher = Callable[[str, str, str, Path, str | None], None]


class ModelDownloadError(RuntimeError):
    """Raised when downloading or verifying a Hugging Face model artifact fails."""


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def resolve_read_token(token_file: Path | None = None) -> str | None:
    """Resolve optional Read token from --token-file, HF_TOKEN, or ~/.cache/huggingface/token."""
    if token_file is not None and token_file.is_file():
        tok = token_file.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    for candidate in (
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".cache" / "huggingface" / "Read_token.txt",
    ):
        if candidate.is_file():
            tok = candidate.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return None


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Never forward Authorization header automatically to signed CDN/LFS redirect URLs."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: object,
        code: int,
        msg: str,
        headers: object,
        newurl: str,
    ) -> None:
        return None


def hf_http_fetch(
    repo_id: str,
    revision: str,
    repo_path: str,
    dest: Path,
    token: str | None = None,
    timeout: int = 300,
) -> None:
    """Download one file from Hugging Face resolve endpoint without leaking Bearer tokens."""
    quoted_path = urllib.parse.quote(repo_path, safe="/")
    quoted_rev = urllib.parse.quote(revision, safe="")
    url = f"{HF_RESOLVE_BASE}/{repo_id}/resolve/{quoted_rev}/{quoted_path}"
    headers = {"User-Agent": USER_AGENT}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    opener = urllib.request.build_opener(_NoRedirect)
    try:
        try:
            response = opener.open(urllib.request.Request(url, headers=headers), timeout=timeout)
        except urllib.error.HTTPError as err:
            if err.code not in (301, 302, 303, 307, 308) or not err.headers.get("Location"):
                raise
            redirect_url = urllib.parse.urljoin(url, err.headers["Location"])
            parsed = urllib.parse.urlparse(redirect_url)
            # Only forward Authorization if redirect stays strictly on huggingface.co
            redir_headers = {"User-Agent": USER_AGENT}
            if token and parsed.netloc.lower() == "huggingface.co":
                redir_headers["Authorization"] = f"Bearer {token}"
            response = urllib.request.urlopen(
                urllib.request.Request(redirect_url, headers=redir_headers),
                timeout=timeout,
            )

        with response, dest.open("wb") as out:
            shutil.copyfileobj(response, out)
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            raise ModelDownloadError(
                f"Hugging Face returned HTTP {err.code} for {repo_id}/{repo_path}. "
                "If this repository is private, set HF_TOKEN to your team Read token."
            ) from err
        if err.code == 404:
            raise ModelDownloadError(
                f"File not found on Hugging Face: {repo_id}@{revision}/{repo_path}"
            ) from err
        raise ModelDownloadError(f"HTTP {err.code} fetching {repo_id}/{repo_path}") from err
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        raise ModelDownloadError(f"Network error fetching {repo_id}/{repo_path}: {err}") from err


def _matches_version_filter(repo_path: str, version: str) -> bool:
    if version == "all":
        return True
    if repo_path == "models/cluster_model.joblib":
        return True
    if version == "v1":
        return repo_path in (
            "models/final_model_bundle.joblib",
            "reports/fairness_analysis.csv",
            "reports/final_test_results.json",
        )
    # version == "v2"
    return repo_path.startswith(("models/final_model_bundle_v2.", "reports/v2/", "native_refs/"))


def _target_local_path(repo_path: str, project_root: Path) -> Path:
    rel = Path(repo_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ModelDownloadError(f"Unsafe repo_path in manifest: {repo_path}")
    if rel.parts[0] == "native_refs":
        return project_root / "reports" / "v2" / "kaggle_native_refs" / Path(*rel.parts[1:])
    return project_root / rel


def download_models(
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = "main",
    version: str = "v2",
    project_root: Path = PROJECT_ROOT,
    token_file: Path | None = None,
    force: bool = False,
    verify_bundles: bool = True,
    fetcher: Fetcher = hf_http_fetch,
) -> dict[str, str]:
    """Fetch hf_artifacts_manifest.json, download requested files atomically, and verify SHA-256."""
    token = resolve_read_token(token_file)
    project_root = Path(project_root)

    manifest_tmp = project_root / "models" / ".hf_artifacts_manifest.json.tmp"
    manifest_tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        fetcher(repo_id, revision, "hf_artifacts_manifest.json", manifest_tmp, token)
        manifest: dict[str, Any] = json.loads(manifest_tmp.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelDownloadError(f"Invalid JSON in hf_artifacts_manifest.json: {exc}") from exc
    finally:
        manifest_tmp.unlink(missing_ok=True)

    files_spec: dict[str, dict[str, Any]] = manifest.get("files", {})
    selected = [rp for rp in files_spec if _matches_version_filter(rp, version)]
    if not selected:
        raise ModelDownloadError(
            f"No files in {repo_id}@{revision} matched --version {version}. "
            f"Available: {sorted(files_spec.keys())}"
        )

    print(f"[hf-download] Repo: {repo_id}@{revision} | Scope: {version} ({len(selected)} files)")
    statuses: dict[str, str] = {}
    downloaded_bundles: list[Path] = []

    for repo_path in selected:
        spec = files_spec[repo_path]
        want_size = int(spec["size_bytes"])
        want_sha = str(spec["sha256"])
        dest = _target_local_path(repo_path, project_root)
        dest.parent.mkdir(parents=True, exist_ok=True)

        if (
            dest.is_file()
            and not force
            and dest.stat().st_size == want_size
            and sha256_file(dest) == want_sha
        ):
            statuses[repo_path] = "skipped"
            print(f"  {repo_path}: skipped (verified SHA-256)")
            if dest.name in ("final_model_bundle.joblib", "final_model_bundle_v2.joblib"):
                downloaded_bundles.append(dest)
            continue

        tmp = dest.with_name(dest.name + ".tmp")
        try:
            fetcher(repo_id, revision, repo_path, tmp, token)
            actual_size = tmp.stat().st_size
            actual_sha = sha256_file(tmp)
            if actual_size != want_size or actual_sha != want_sha:
                raise ModelDownloadError(
                    f"Checksum mismatch for {repo_path}: "
                    f"size={actual_size} (want {want_size}), sha={actual_sha[:16]} (want {want_sha[:16]})"
                )
            os.replace(tmp, dest)
            statuses[repo_path] = "downloaded"
            print(f"  {repo_path}: downloaded & verified ({actual_size:,} B)")
            if dest.name in ("final_model_bundle.joblib", "final_model_bundle_v2.joblib"):
                downloaded_bundles.append(dest)
        finally:
            tmp.unlink(missing_ok=True)

    if verify_bundles:
        for bpath in downloaded_bundles:
            expected_ver = "v2" if bpath.name.endswith("_v2.joblib") else "v1"
            load_model_bundle_checked(bpath, expected_version=expected_ver)
            print(f"  [bundle-check] {bpath.name}: integrity OK ({expected_ver})")

    return statuses


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download and verify GlucoLens model bundles from Hugging Face Hub."
    )
    parser.add_argument(
        "--repo-id", default=DEFAULT_REPO_ID, help=f"HF model repo (default: {DEFAULT_REPO_ID})"
    )
    parser.add_argument(
        "--revision", default="main", help="Git branch, tag, or commit SHA (default: main)"
    )
    parser.add_argument(
        "--version",
        choices=["v1", "v2", "all"],
        default="v2",
        help="Which model bundle version(s) to download (default: v2)",
    )
    parser.add_argument(
        "--token-file", type=Path, default=None, help="Optional path to Read token file"
    )
    parser.add_argument(
        "--force", action="store_true", help="Re-download even if local checksum matches"
    )
    args = parser.parse_args(argv)
    try:
        download_models(
            repo_id=args.repo_id,
            revision=args.revision,
            version=args.version,
            token_file=args.token_file,
            force=args.force,
        )
        return 0
    except ModelDownloadError as exc:
        print(f"ERROR [hf-download]: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
