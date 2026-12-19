"""Idempotent download + verification of the Kaggle data sources (Tracks A, B1, B2).

Raw data is never committed to Git. Members share this reproducible logic plus the
lightweight manifests in ``data/manifests/`` (sizes, SHA-256, column counts) instead.

Authentication is read only from standard locations (``KAGGLE_API_TOKEN``,
``KAGGLE_USERNAME``/``KAGGLE_KEY``, ``~/.kaggle/access_token`` or
``~/.kaggle/kaggle.json``). Secret values are never printed or logged.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import os
import shutil
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from data_mining.config import DATA_RAW_DIR, PROJECT_ROOT

MANIFEST_DIR: Path = PROJECT_ROOT / "data" / "manifests"
KAGGLE_DOWNLOAD_URL: str = "https://www.kaggle.com/api/v1/datasets/download"

MANUAL_HINT: str = (
    "Manual fallback (see README 'Pulling Data When Sources Block Automatic curl / wget'):\n"
    "  Option A: kaggle datasets download -d {slug} -f {file} -p {dest} --unzip\n"
    "  Option B: download in the browser (https://www.kaggle.com/datasets/{slug}),\n"
    "            then place '{file}' in {dest} and re-run this script to verify it."
)


class DownloadError(RuntimeError):
    """Raised for any actionable download or verification failure."""


@dataclass(frozen=True)
class FileSpec:
    """Expected properties of one raw file."""

    name: str
    size: int
    sha256_prefix: str | None = None
    n_cols: int | None = None


@dataclass(frozen=True)
class SourceSpec:
    """One Kaggle data source (a row of the README Data Source Registry)."""

    key: str
    title: str
    slug: str
    files: tuple[FileSpec, ...]


SOURCES: dict[str, SourceSpec] = {
    "track_a": SourceSpec(
        key="track_a",
        title="Track A - BRFSS 2015, 21 features, 3-class (Teboul)",
        slug="alexteboul/diabetes-health-indicators-dataset",
        files=(
            FileSpec(
                "diabetes_012_health_indicators_BRFSS2015.csv",
                size=22_738_151,
                sha256_prefix="a971809d0786d2d7",
                n_cols=22,
            ),
        ),
    ),
    "track_b1": SourceSpec(
        key="track_b1",
        title="Track B1 - CDC BRFSS 2015 full raw",
        slug="cdc/behavioral-risk-factor-surveillance-system",
        files=(
            FileSpec("2015.csv", size=541_280_489),
            FileSpec("2015_formats.json", size=80_516),
        ),
    ),
    "track_b2": SourceSpec(
        key="track_b2",
        title="Track B2 - BRFSS 2021 temporal validation",
        slug="julnazz/diabetes-health-indicators-dataset",
        files=(
            FileSpec(
                "diabetes_012_health_indicators_BRFSS2021.csv",
                size=16_968_928,
                n_cols=22,
            ),
        ),
    ),
}

Fetcher = Callable[[str, str, Path], None]


# --------------------------------------------------------------------------- verification
def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Return the full SHA-256 hex digest of a file (streamed)."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def header_column_count(path: Path) -> int:
    """Number of columns in the CSV header (reads only the first row)."""
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return len(next(csv.reader(fh)))


def verify_file(path: Path, spec: FileSpec) -> list[str]:
    """Return a list of problems (empty list means the file passes)."""
    problems: list[str] = []
    if not path.is_file():
        return [f"{spec.name}: file not found"]

    size = path.stat().st_size
    if size != spec.size:
        problems.append(f"{spec.name}: size {size:,} B, expected {spec.size:,} B")
        return problems  # a wrong size makes further checks pointless

    if path.suffix == ".json":
        try:
            json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            problems.append(f"{spec.name}: not valid JSON ({exc})")
    if spec.n_cols is not None:
        try:
            n_cols = header_column_count(path)
        except (StopIteration, UnicodeDecodeError, csv.Error) as exc:
            problems.append(f"{spec.name}: unreadable CSV header ({exc})")
        else:
            if n_cols != spec.n_cols:
                problems.append(f"{spec.name}: {n_cols} columns, expected {spec.n_cols}")
    if spec.sha256_prefix is not None:
        digest = sha256_file(path)
        if not digest.startswith(spec.sha256_prefix):
            problems.append(
                f"{spec.name}: sha256 starts with {digest[:16]}, expected {spec.sha256_prefix}"
            )
    return problems


# --------------------------------------------------------------------------- kaggle access
def _auth_header() -> dict[str, str]:
    """Build an auth header from standard locations without ever exposing the secret."""
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        return {"Authorization": f"Bearer {token.strip()}"}

    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    kaggle_dir = Path.home() / ".kaggle"
    if not (user and key):
        token_file = kaggle_dir / "access_token"
        if token_file.is_file():
            return {"Authorization": f"Bearer {token_file.read_text(encoding='utf-8').strip()}"}
        creds_file = kaggle_dir / "kaggle.json"
        if creds_file.is_file():
            try:
                creds = json.loads(creds_file.read_text(encoding="utf-8"))
                user, key = creds.get("username"), creds.get("key")
            except (OSError, json.JSONDecodeError):
                user = key = None
    if user and key:
        raw = base64.b64encode(f"{user}:{key}".encode()).decode("ascii")
        return {"Authorization": f"Basic {raw}"}
    return {}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Do not follow redirects automatically so credentials never reach the storage host."""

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


def kaggle_fetch(slug: str, filename: str, dest: Path, timeout: int = 300) -> None:
    """Download ``filename`` of dataset ``slug`` into ``dest`` (raw payload, may be a zip)."""
    query = urllib.parse.urlencode({"fileName": filename})
    url = f"{KAGGLE_DOWNLOAD_URL}/{slug}?{query}"
    headers = {"User-Agent": "Mozilla/5.0 (compatible; DataMiningProject/1.0)", **_auth_header()}
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        try:
            response = opener.open(urllib.request.Request(url, headers=headers), timeout=timeout)
        except urllib.error.HTTPError as err:
            if err.code not in (301, 302, 303, 307, 308) or not err.headers.get("Location"):
                raise
            # Signed storage URL: fetch it WITHOUT the Kaggle credentials.
            plain = urllib.request.Request(
                err.headers["Location"], headers={"User-Agent": headers["User-Agent"]}
            )
            response = urllib.request.urlopen(plain, timeout=timeout)
        with response, dest.open("wb") as out:
            shutil.copyfileobj(response, out)
    except urllib.error.HTTPError as err:
        if err.code in (401, 403):
            raise DownloadError(
                f"Kaggle answered HTTP {err.code} for {slug}. Check your Kaggle credentials "
                "and accept the dataset terms in the browser first."
            ) from err
        raise DownloadError(f"Kaggle answered HTTP {err.code} for {slug}.") from err
    except (urllib.error.URLError, TimeoutError, OSError) as err:
        raise DownloadError(f"Network error while downloading {slug}: {err}") from err


# --------------------------------------------------------------------------- orchestration
def _materialize(payload: Path, final: Path, spec: FileSpec) -> None:
    """Turn the raw payload (zip or plain file) into a verified file at ``final`` atomically."""
    part = final.with_name(final.name + ".part")
    try:
        if zipfile.is_zipfile(payload):
            with zipfile.ZipFile(payload) as zf:
                members = [m for m in zf.namelist() if Path(m).name == spec.name]
                if not members:
                    raise DownloadError(f"{spec.name} not found in archive: {zf.namelist()}")
                with zf.open(members[0]) as src, part.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        else:
            head = payload.read_bytes()[:64].lstrip().lower()
            if head.startswith((b"<!doctype", b"<html", b"<")):
                raise DownloadError(
                    "Received an HTML page instead of data (login or anti-bot challenge)."
                )
            shutil.copyfile(payload, part)

        problems = verify_file(part, spec)
        if problems:
            raise DownloadError("Downloaded file failed verification: " + "; ".join(problems))
        os.replace(part, final)
    finally:
        part.unlink(missing_ok=True)


def ensure_file(
    source: SourceSpec,
    spec: FileSpec,
    dest_dir: Path,
    force: bool = False,
    fetcher: Fetcher = kaggle_fetch,
) -> str:
    """Make sure one raw file exists and is valid. Returns 'skipped' or 'downloaded'."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    final = dest_dir / spec.name

    if final.exists() and not force:
        problems = verify_file(final, spec)
        if problems:
            raise DownloadError(
                "Existing file does not match the registry: "
                + "; ".join(problems)
                + ". Re-run with --force to replace it, or fix it manually."
            )
        return "skipped"

    tmp = final.with_name(final.name + ".tmp")
    try:
        fetcher(source.slug, spec.name, tmp)
        _materialize(tmp, final, spec)
    except DownloadError as err:
        hint = MANUAL_HINT.format(slug=source.slug, file=spec.name, dest=dest_dir)
        raise DownloadError(f"{err}\n{hint}") from err
    finally:
        tmp.unlink(missing_ok=True)
    return "downloaded"


def build_manifest(source: SourceSpec, dest_dir: Path) -> dict[str, object]:
    """Lightweight, committable description of the raw files (no data inside)."""
    files: dict[str, dict[str, object]] = {}
    for spec in source.files:
        path = dest_dir / spec.name
        entry: dict[str, object] = {"size": path.stat().st_size, "sha256": sha256_file(path)}
        if path.suffix == ".csv":
            entry["n_cols"] = header_column_count(path)
        files[spec.name] = entry
    return {"source": source.key, "title": source.title, "kaggle_slug": source.slug, "files": files}


def check_manifest(source: SourceSpec, dest_dir: Path, manifest_dir: Path = MANIFEST_DIR) -> bool:
    """Compare raw files with the committed manifest. Returns False if no manifest exists."""
    manifest_path = manifest_dir / f"{source.key}.json"
    if not manifest_path.is_file():
        return False
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    for spec in source.files:
        want = expected.get(spec.name)
        if want is None:
            raise DownloadError(f"Manifest {manifest_path.name} has no entry for {spec.name}.")
        path = dest_dir / spec.name
        if path.stat().st_size != want["size"] or sha256_file(path) != want["sha256"]:
            raise DownloadError(
                f"{spec.name} does not match the committed manifest {manifest_path.name}."
            )
    return True


def run(
    key: str,
    dest_dir: Path = DATA_RAW_DIR,
    force: bool = False,
    write_manifest: bool = False,
    fetcher: Fetcher = kaggle_fetch,
    manifest_dir: Path = MANIFEST_DIR,
) -> int:
    """Download/verify one source. Returns a process exit code."""
    source = SOURCES[key]
    try:
        print(f"[{source.key}] {source.title}")
        for spec in source.files:
            status = ensure_file(source, spec, dest_dir, force=force, fetcher=fetcher)
            print(f"  {spec.name}: {status}, verified")

        if write_manifest:
            manifest_dir.mkdir(parents=True, exist_ok=True)
            out = manifest_dir / f"{source.key}.json"
            out.write_text(
                json.dumps(build_manifest(source, dest_dir), indent=2) + "\n", encoding="utf-8"
            )
            print(f"  manifest written: {out} (safe to commit)")
        elif check_manifest(source, dest_dir, manifest_dir):
            print("  matches committed manifest")
        else:
            print("  no committed manifest yet (use --write-manifest to create one)")
        return 0
    except DownloadError as err:
        print(f"ERROR [{source.key}]: {err}", file=sys.stderr)
        return 2


def main(key: str, argv: Sequence[str] | None = None) -> int:
    """CLI used by the thin ``scripts/download_<source>.py`` wrappers."""
    parser = argparse.ArgumentParser(description=SOURCES[key].title)
    parser.add_argument("--dest-dir", type=Path, default=DATA_RAW_DIR, help="raw data directory")
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="write data/manifests/<source>.json (sizes + SHA-256, no data) after verifying",
    )
    args = parser.parse_args(argv)
    return run(key, args.dest_dir, args.force, args.write_manifest)
