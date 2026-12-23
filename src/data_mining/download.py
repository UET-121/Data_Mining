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
from typing import Any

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


# --------------------------------------------------------------------------- extended CDC sources
XPT_MAGIC: bytes = b"HEADER RECORD*******LIBRARY HEADER RECORD"
BRFSS_DEFAULT_YEARS: tuple[int, ...] = (2011, 2013, 2017, 2019, 2023)
BRFSS_OVERLAP_YEARS: frozenset[int] = frozenset({2015, 2021})
BRFSS_SUPPORTED_YEARS: frozenset[int] = frozenset(
    {2011, 2012, 2013, 2014, 2016, 2017, 2018, 2019, 2020, 2022, 2023, 2024}
)

NHANES_CYCLES: dict[str, tuple[str, tuple[str, ...]]] = {
    "2005-2006": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2005/DataFiles",
        (
            "DEMO_D.xpt",
            "DIQ_D.xpt",
            "GHB_D.xpt",
            "GLU_D.xpt",
            "BMX_D.xpt",
            "BPQ_D.xpt",
            "OGTT_D.xpt",
        ),
    ),
    "2007-2008": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2007/DataFiles",
        (
            "DEMO_E.xpt",
            "DIQ_E.xpt",
            "GHB_E.xpt",
            "GLU_E.xpt",
            "BMX_E.xpt",
            "BPQ_E.xpt",
            "OGTT_E.xpt",
        ),
    ),
    "2009-2010": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2009/DataFiles",
        (
            "DEMO_F.xpt",
            "DIQ_F.xpt",
            "GHB_F.xpt",
            "GLU_F.xpt",
            "BMX_F.xpt",
            "BPQ_F.xpt",
            "OGTT_F.xpt",
        ),
    ),
    "2011-2012": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2011/DataFiles",
        (
            "DEMO_G.xpt",
            "DIQ_G.xpt",
            "GHB_G.xpt",
            "GLU_G.xpt",
            "BMX_G.xpt",
            "BPQ_G.xpt",
            "OGTT_G.xpt",
        ),
    ),
    "2013-2014": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2013/DataFiles",
        (
            "DEMO_H.xpt",
            "DIQ_H.xpt",
            "GHB_H.xpt",
            "GLU_H.xpt",
            "BMX_H.xpt",
            "BPQ_H.xpt",
            "OGTT_H.xpt",
        ),
    ),
    "2015-2016": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2015/DataFiles",
        (
            "DEMO_I.xpt",
            "DIQ_I.xpt",
            "GHB_I.xpt",
            "GLU_I.xpt",
            "BMX_I.xpt",
            "BPQ_I.xpt",
            "OGTT_I.xpt",
        ),
    ),
    "2017-2020": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles",
        ("P_DEMO.xpt", "P_DIQ.xpt", "P_GHB.xpt", "P_GLU.xpt", "P_BMX.xpt", "P_BPQ.xpt"),
    ),
    "2021-2023": (
        "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2021/DataFiles",
        ("DEMO_L.xpt", "DIQ_L.xpt", "GHB_L.xpt", "GLU_L.xpt", "BMX_L.xpt", "BPQ_L.xpt"),
    ),
}

NHIS_DEFAULT_YEARS: tuple[int, ...] = (2019, 2020, 2021, 2022, 2023, 2024)

USER_AGENT: str = "Mozilla/5.0 (compatible; DataMiningProject/1.0)"
UrlFetcher = Callable[[Sequence[str], Path], str]


def brfss_candidate_urls(year: int) -> tuple[str, ...]:
    """Return candidate CDC BRFSS XPT ZIP URLs (.ZIP/.zip) ordered by historical convention."""
    upper = f"https://www.cdc.gov/brfss/annual_data/{year}/files/LLCP{year}XPT.ZIP"
    lower = f"https://www.cdc.gov/brfss/annual_data/{year}/files/LLCP{year}XPT.zip"
    return (upper, lower) if year <= 2016 else (lower, upper)


def nhanes_candidate_urls(cycle: str, filename: str) -> tuple[str, ...]:
    """Return candidate CDC NHANES XPT URLs (.xpt/.XPT) for a cycle file."""
    base_url, _ = NHANES_CYCLES[cycle]
    stem = Path(filename).stem
    lower = f"{base_url}/{stem}.xpt"
    upper = f"{base_url}/{stem}.XPT"
    return (lower, upper) if filename.endswith(".xpt") else (upper, lower)


def _is_html_payload(path: Path) -> bool:
    head = path.read_bytes()[:128].lstrip().lower()
    return head.startswith((b"<!doctype", b"<html", b"<"))


def verify_xpt_file(
    path: Path,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
) -> list[str]:
    """Validate that a file exists, is non-empty, has SAS XPT magic bytes, and matches metadata."""
    problems: list[str] = []
    if not path.is_file():
        return [f"{path.name}: file not found"]

    size = path.stat().st_size
    if size <= 0:
        return [f"{path.name}: file is empty"]
    if expected_size is not None and size != expected_size:
        problems.append(f"{path.name}: size {size:,} B, expected {expected_size:,} B")
        return problems

    with path.open("rb") as fh:
        header = fh.read(len(XPT_MAGIC))
    if header != XPT_MAGIC:
        problems.append(f"{path.name}: invalid SAS XPT header")
        return problems

    if expected_sha256 is not None:
        digest = sha256_file(path)
        if digest != expected_sha256:
            problems.append(f"{path.name}: sha256 {digest[:16]}, expected {expected_sha256[:16]}")
    return problems


def http_fetch_urls(urls: Sequence[str], dest: Path, timeout: int = 600) -> str:
    """Download from the first working candidate URL into ``dest`` and return the URL used."""
    last_error: str | None = None
    for idx, url in enumerate(urls):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response, dest.open("wb") as out:
                shutil.copyfileobj(response, out)
            return url
        except urllib.error.HTTPError as err:
            dest.unlink(missing_ok=True)
            last_error = f"HTTP {err.code} for {url}"
            if err.code == 404 and idx + 1 < len(urls):
                continue
            raise DownloadError(
                f"Download failed ({last_error}). Try downloading manually from {url}."
            ) from err
        except (urllib.error.URLError, TimeoutError, OSError) as err:
            dest.unlink(missing_ok=True)
            last_error = f"Network error for {url}: {err}"
            raise DownloadError(
                f"{last_error}. Check network access or download manually from {url}."
            ) from err
    raise DownloadError(f"All candidate URLs failed ({last_error}). Tried: {list(urls)}")


def _materialize_xpt_from_zip(payload: Path, final: Path) -> None:
    """Extract the SAS XPT member from a CDC ZIP archive and verify atomically."""
    if _is_html_payload(payload):
        raise DownloadError("Received an HTML page instead of a ZIP archive.")
    if not zipfile.is_zipfile(payload):
        raise DownloadError(f"Downloaded payload for {final.name} is not a valid ZIP archive.")

    part = final.with_name(final.name + ".part")
    try:
        with zipfile.ZipFile(payload) as zf:
            # CDC BRFSS ZIP member names frequently include trailing whitespace (e.g. "LLCP2017.XPT ").
            xpt_members = [m for m in zf.namelist() if m.strip().lower().endswith(".xpt")]
            if not xpt_members:
                raise DownloadError(
                    f"No .XPT file found in archive for {final.name}: {zf.namelist()}"
                )
            with zf.open(xpt_members[0]) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst)

        problems = verify_xpt_file(part)
        if problems:
            raise DownloadError("Extracted XPT failed verification: " + "; ".join(problems))
        os.replace(part, final)
    finally:
        part.unlink(missing_ok=True)


def _materialize_plain_xpt(payload: Path, final: Path) -> None:
    """Verify a directly downloaded SAS XPT file and move into place atomically."""
    if _is_html_payload(payload):
        raise DownloadError("Received an HTML page instead of an XPT data file.")

    part = final.with_name(final.name + ".part")
    try:
        shutil.copyfile(payload, part)
        problems = verify_xpt_file(part)
        if problems:
            raise DownloadError("Downloaded XPT failed verification: " + "; ".join(problems))
        os.replace(part, final)
    finally:
        part.unlink(missing_ok=True)


def _load_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        return {}
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def run_brfss_years(
    years: Sequence[int] = BRFSS_DEFAULT_YEARS,
    dest_dir: Path = DATA_RAW_DIR / "brfss",
    force: bool = False,
    write_manifest: bool = False,
    fetcher: UrlFetcher = http_fetch_urls,
    manifest_dir: Path = MANIFEST_DIR,
) -> int:
    """Download and verify non-overlapping CDC BRFSS LLCP annual XPT archives."""
    manifest_path = manifest_dir / "brfss_years.json"
    try:
        requested = [int(y) for y in years]
        for year in requested:
            if year in BRFSS_OVERLAP_YEARS:
                raise DownloadError(
                    f"Year {year} overlaps existing repo tracks "
                    "(2015 is Track A/B1, 2021 is Track B2) and must not be re-downloaded."
                )
            if year not in BRFSS_SUPPORTED_YEARS:
                raise DownloadError(
                    f"Unsupported BRFSS year {year}. Supported: {sorted(BRFSS_SUPPORTED_YEARS)}"
                )

        existing_manifest = _load_manifest(manifest_path)
        manifest_years: dict[str, dict[str, Any]] = dict(existing_manifest.get("years", {}))

        print(f"[brfss_years] CDC BRFSS LLCP years={requested}")
        for year in requested:
            y_key = str(year)
            year_dir = dest_dir / y_key
            year_dir.mkdir(parents=True, exist_ok=True)
            final = year_dir / f"LLCP{year}.XPT"
            expected = manifest_years.get(y_key) if not write_manifest else None

            if final.exists() and not force:
                problems = verify_xpt_file(
                    final,
                    expected_size=expected.get("size") if expected else None,
                    expected_sha256=expected.get("sha256") if expected else None,
                )
                if problems:
                    raise DownloadError(
                        "Existing file failed verification: "
                        + "; ".join(problems)
                        + ". Re-run with --force to replace it."
                    )
                source_url = (
                    manifest_years.get(y_key, {}).get("source_url") or brfss_candidate_urls(year)[0]
                )
                print(f"  {year} ({final.name}): skipped, verified ({final.stat().st_size:,} B)")
            else:
                tmp = final.with_name(final.name + ".tmp")
                try:
                    source_url = fetcher(brfss_candidate_urls(year), tmp)
                    _materialize_xpt_from_zip(tmp, final)
                finally:
                    tmp.unlink(missing_ok=True)

                if expected is not None:
                    problems = verify_xpt_file(
                        final,
                        expected_size=expected.get("size"),
                        expected_sha256=expected.get("sha256"),
                    )
                    if problems:
                        raise DownloadError(
                            "Downloaded file does not match committed manifest: "
                            + "; ".join(problems)
                        )
                print(f"  {year} ({final.name}): downloaded, verified ({final.stat().st_size:,} B)")

            if write_manifest:
                manifest_years[y_key] = {
                    "file": f"{y_key}/{final.name}",
                    "source_url": source_url,
                    "size": final.stat().st_size,
                    "sha256": sha256_file(final),
                }

        if write_manifest:
            payload = {
                "source": "brfss_years",
                "title": "CDC BRFSS LLCP extended annual XPT files (non-overlapping years)",
                "excluded_overlap_years": sorted(BRFSS_OVERLAP_YEARS),
                "years": dict(sorted(manifest_years.items())),
            }
            _write_json_atomic(manifest_path, payload)
            print(f"  manifest written: {manifest_path} (safe to commit)")
        elif existing_manifest:
            print("  matches committed manifest")
        else:
            print("  no committed manifest yet (use --write-manifest to create one)")
        return 0
    except DownloadError as err:
        print(f"ERROR [brfss_years]: {err}", file=sys.stderr)
        return 2


def run_nhanes(
    cycles: Sequence[str] = tuple(NHANES_CYCLES.keys()),
    dest_dir: Path = DATA_RAW_DIR / "nhanes",
    force: bool = False,
    write_manifest: bool = False,
    fetcher: UrlFetcher = http_fetch_urls,
    manifest_dir: Path = MANIFEST_DIR,
) -> int:
    """Download and verify CDC/NCHS NHANES lab-validated diabetes XPT files."""
    manifest_path = manifest_dir / "nhanes.json"
    try:
        for cycle in cycles:
            if cycle not in NHANES_CYCLES:
                raise DownloadError(
                    f"Unsupported NHANES cycle '{cycle}'. Supported: {sorted(NHANES_CYCLES)}"
                )

        existing_manifest = _load_manifest(manifest_path)
        manifest_cycles: dict[str, dict[str, dict[str, Any]]] = {
            k: dict(v) for k, v in existing_manifest.get("cycles", {}).items()
        }

        print(f"[nhanes] CDC/NCHS NHANES cycles={list(cycles)}")
        for cycle in cycles:
            _, files = NHANES_CYCLES[cycle]
            cycle_dir = dest_dir / cycle
            cycle_dir.mkdir(parents=True, exist_ok=True)
            cycle_manifest = manifest_cycles.setdefault(cycle, {})

            for filename in files:
                final = cycle_dir / filename
                expected = cycle_manifest.get(filename) if not write_manifest else None

                if final.exists() and not force:
                    problems = verify_xpt_file(
                        final,
                        expected_size=expected.get("size") if expected else None,
                        expected_sha256=expected.get("sha256") if expected else None,
                    )
                    if problems:
                        raise DownloadError(
                            "Existing file failed verification: "
                            + "; ".join(problems)
                            + ". Re-run with --force to replace it."
                        )
                    source_url = (
                        cycle_manifest.get(filename, {}).get("source_url")
                        or nhanes_candidate_urls(cycle, filename)[0]
                    )
                    print(f"  {cycle}/{filename}: skipped, verified ({final.stat().st_size:,} B)")
                else:
                    tmp = final.with_name(final.name + ".tmp")
                    try:
                        source_url = fetcher(nhanes_candidate_urls(cycle, filename), tmp)
                        _materialize_plain_xpt(tmp, final)
                    finally:
                        tmp.unlink(missing_ok=True)

                    if expected is not None:
                        problems = verify_xpt_file(
                            final,
                            expected_size=expected.get("size"),
                            expected_sha256=expected.get("sha256"),
                        )
                        if problems:
                            raise DownloadError(
                                "Downloaded file does not match committed manifest: "
                                + "; ".join(problems)
                            )
                    print(
                        f"  {cycle}/{filename}: downloaded, verified ({final.stat().st_size:,} B)"
                    )

                if write_manifest:
                    cycle_manifest[filename] = {
                        "file": f"{cycle}/{filename}",
                        "source_url": source_url,
                        "size": final.stat().st_size,
                        "sha256": sha256_file(final),
                    }

        if write_manifest:
            payload = {
                "source": "nhanes",
                "title": "CDC/NCHS NHANES lab-validated diabetes XPT files",
                "cycles": dict(sorted(manifest_cycles.items())),
            }
            _write_json_atomic(manifest_path, payload)
            print(f"  manifest written: {manifest_path} (safe to commit)")
        elif existing_manifest:
            print("  matches committed manifest")
        else:
            print("  no committed manifest yet (use --write-manifest to create one)")
        return 0
    except DownloadError as err:
        print(f"ERROR [nhanes]: {err}", file=sys.stderr)
        return 2


def main_brfss_years(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/download_brfss_years.py``."""
    parser = argparse.ArgumentParser(
        description="Download and verify non-overlapping CDC BRFSS LLCP annual XPT files."
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=list(BRFSS_DEFAULT_YEARS),
        help="BRFSS years to download (default: 2011 2013 2017 2019 2023; excludes 2015 and 2021)",
    )
    parser.add_argument(
        "--dest-dir",
        type=Path,
        default=DATA_RAW_DIR / "brfss",
        help="destination directory for <year>/LLCP<year>.XPT",
    )
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="update data/manifests/brfss_years.json (sizes + SHA-256, no data)",
    )
    args = parser.parse_args(argv)
    return run_brfss_years(args.years, args.dest_dir, args.force, args.write_manifest)


def nhis_candidate_urls(year: int) -> tuple[str, ...]:
    """Return official CDC/NCHS NHIS Sample Adult CSV ZIP URL for ``year``."""
    yy = year % 100
    return (
        f"https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/{year}/adult{yy:02d}csv.zip",
    )


def _verify_csv_file(
    path: Path,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
) -> list[str]:
    """Validate that a CSV file exists, is non-empty, has a readable header, and matches hash."""
    problems: list[str] = []
    if not path.is_file():
        return [f"{path.name}: file not found"]
    size = path.stat().st_size
    if size <= 0:
        return [f"{path.name}: file is empty"]
    if expected_size is not None and size != expected_size:
        problems.append(f"{path.name}: size {size:,} B, expected {expected_size:,} B")
        return problems
    try:
        n_cols = header_column_count(path)
    except (StopIteration, UnicodeDecodeError, csv.Error) as exc:
        problems.append(f"{path.name}: unreadable CSV header ({exc})")
        return problems
    if n_cols <= 1:
        problems.append(f"{path.name}: expected multiple CSV columns, found {n_cols}")
        return problems
    if expected_sha256 is not None:
        digest = sha256_file(path)
        if digest != expected_sha256:
            problems.append(f"{path.name}: sha256 {digest[:16]}, expected {expected_sha256[:16]}")
    return problems


def _materialize_csv_from_zip(payload: Path, final: Path) -> None:
    """Extract the target CSV member from a CDC ZIP archive and verify atomically."""
    if _is_html_payload(payload):
        raise DownloadError("Received an HTML page instead of a ZIP archive.")
    if not zipfile.is_zipfile(payload):
        raise DownloadError(f"Downloaded payload for {final.name} is not a valid ZIP archive.")

    part = final.with_name(final.name + ".part")
    try:
        with zipfile.ZipFile(payload) as zf:
            target_lower = final.name.lower()
            csv_members = [m for m in zf.namelist() if Path(m.strip()).name.lower() == target_lower]
            if not csv_members:
                csv_members = [m for m in zf.namelist() if m.strip().lower().endswith(".csv")]
            if not csv_members:
                raise DownloadError(
                    f"No CSV file found in archive for {final.name}: {zf.namelist()}"
                )
            with zf.open(csv_members[0]) as src, part.open("wb") as dst:
                shutil.copyfileobj(src, dst)

        problems = _verify_csv_file(part)
        if problems:
            raise DownloadError("Extracted CSV failed verification: " + "; ".join(problems))
        os.replace(part, final)
    finally:
        part.unlink(missing_ok=True)


def run_nhis(
    years: Sequence[int] = NHIS_DEFAULT_YEARS,
    dest_dir: Path = DATA_RAW_DIR / "nhis",
    force: bool = False,
    write_manifest: bool = False,
    fetcher: UrlFetcher = http_fetch_urls,
    manifest_dir: Path = MANIFEST_DIR,
) -> int:
    """Download and verify CDC/NCHS NHIS Sample Adult CSV files (2019–2024)."""
    manifest_path = manifest_dir / "nhis.json"
    try:
        requested = sorted(dict.fromkeys(int(y) for y in years))
        for year in requested:
            if year not in NHIS_DEFAULT_YEARS:
                raise DownloadError(
                    f"Unsupported NHIS year {year}. Supported: {list(NHIS_DEFAULT_YEARS)}"
                )

        existing_manifest = _load_manifest(manifest_path)
        manifest_years: dict[str, dict[str, Any]] = dict(existing_manifest.get("years", {}))

        print(f"[nhis] CDC/NCHS NHIS Sample Adult years={requested}")
        for year in requested:
            y_key = str(year)
            yy = year % 100
            year_dir = dest_dir / y_key
            year_dir.mkdir(parents=True, exist_ok=True)
            final = year_dir / f"adult{yy:02d}.csv"
            expected = manifest_years.get(y_key) if not write_manifest else None

            if final.exists() and not force:
                problems = _verify_csv_file(
                    final,
                    expected_size=expected.get("size") if expected else None,
                    expected_sha256=expected.get("sha256") if expected else None,
                )
                if problems:
                    raise DownloadError(
                        "Existing file failed verification: "
                        + "; ".join(problems)
                        + ". Re-run with --force to replace it."
                    )
                source_url = (
                    manifest_years.get(y_key, {}).get("source_url") or nhis_candidate_urls(year)[0]
                )
                print(f"  {year} ({final.name}): skipped, verified ({final.stat().st_size:,} B)")
            else:
                tmp = final.with_name(final.name + ".tmp")
                try:
                    source_url = fetcher(nhis_candidate_urls(year), tmp)
                    _materialize_csv_from_zip(tmp, final)
                finally:
                    tmp.unlink(missing_ok=True)

                if expected is not None:
                    problems = _verify_csv_file(
                        final,
                        expected_size=expected.get("size"),
                        expected_sha256=expected.get("sha256"),
                    )
                    if problems:
                        raise DownloadError(
                            "Downloaded file does not match committed manifest: "
                            + "; ".join(problems)
                        )
                print(f"  {year} ({final.name}): downloaded, verified ({final.stat().st_size:,} B)")

            if write_manifest:
                manifest_years[y_key] = {
                    "file": f"{y_key}/{final.name}",
                    "source_url": source_url,
                    "size": final.stat().st_size,
                    "sha256": sha256_file(final),
                    "n_cols": header_column_count(final),
                }

        if write_manifest:
            payload = {
                "source": "nhis",
                "title": "CDC/NCHS NHIS Sample Adult annual CSV files (external validation)",
                "years": dict(sorted(manifest_years.items())),
            }
            _write_json_atomic(manifest_path, payload)
            print(f"  manifest written: {manifest_path} (safe to commit)")
        elif existing_manifest:
            print("  matches committed manifest")
        else:
            print("  no committed manifest yet (use --write-manifest to create one)")
        return 0
    except DownloadError as err:
        print(f"ERROR [nhis]: {err}", file=sys.stderr)
        return 2


def main_nhanes(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/download_nhanes.py``."""
    parser = argparse.ArgumentParser(
        description="Download and verify CDC/NCHS NHANES lab-validated diabetes XPT files."
    )
    parser.add_argument(
        "--cycles",
        nargs="+",
        default=list(NHANES_CYCLES.keys()),
        help=f"NHANES cycles to download (default: {' '.join(NHANES_CYCLES.keys())})",
    )
    parser.add_argument(
        "--dest-dir",
        type=Path,
        default=DATA_RAW_DIR / "nhanes",
        help="destination directory for <cycle>/<file>.xpt",
    )
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="update data/manifests/nhanes.json (sizes + SHA-256, no data)",
    )
    args = parser.parse_args(argv)
    return run_nhanes(args.cycles, args.dest_dir, args.force, args.write_manifest)


def main_nhis(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``scripts/download_nhis.py``."""
    parser = argparse.ArgumentParser(
        description="Download and verify CDC/NCHS NHIS Sample Adult CSV files (2019–2024)."
    )
    parser.add_argument(
        "--years",
        nargs="+",
        type=int,
        default=list(NHIS_DEFAULT_YEARS),
        help="NHIS years to download (default: 2019 2020 2021 2022 2023 2024)",
    )
    parser.add_argument(
        "--dest-dir",
        type=Path,
        default=DATA_RAW_DIR / "nhis",
        help="destination directory for <year>/adult<yy>.csv",
    )
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="update data/manifests/nhis.json (sizes + SHA-256, no data)",
    )
    args = parser.parse_args(argv)
    return run_nhis(args.years, args.dest_dir, args.force, args.write_manifest)
