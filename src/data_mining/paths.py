"""Cross-platform path and URI helpers for portable Windows + Linux execution.

All committed JSON reports and manifests should store repository-relative POSIX paths
(forward slashes) while preserving remote URIs (``hdfs://``, ``s3a://``, ``gs://``,
``http://``, ``https://``).
"""

from __future__ import annotations

import re
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from data_mining.config import PROJECT_ROOT

REMOTE_URI_PREFIXES: tuple[str, ...] = (
    "hdfs://",
    "s3a://",
    "s3://",
    "gs://",
    "http://",
    "https://",
)

KNOWN_REPO_TOP_DIRS: frozenset[str] = frozenset(
    {"data", "models", "reports", "docs", "scripts", "src", "app", "tests"}
)

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:/")
_FOREIGN_ABS_RE = re.compile(r"^(?:[A-Za-z]:/|/)")


def _is_remote_uri(value: str) -> bool:
    return value.lower().startswith(REMOTE_URI_PREFIXES)


def _decode_file_uri(uri: str) -> str:
    """Decode a ``file://`` URI into a native path string on both Windows and Linux."""
    parsed = urlparse(uri)
    raw_path = unquote(parsed.path)
    # Windows drive URI on POSIX host (e.g. file:///C:/Users/...) has a leading '/C:/'
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        return f"//{parsed.netloc}{raw_path}"
    if len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
        return raw_path[1:]
    # On Windows, url2pathname converts '/C:/foo' -> 'C:\\foo'; on POSIX keeps '/home/foo'
    return url2pathname(raw_path)


def join_relative_posix(base: Path, rel_path: str) -> Path:
    """Join a relative path containing either ``/`` or ``\\`` onto ``base`` safely."""
    normalized = rel_path.strip().replace("\\", "/")
    parts = [part for part in PurePosixPath(normalized).parts if part not in ("", ".")]
    return base.joinpath(*parts)


def resolve_repo_path(path_or_uri: str | Path, root: Path = PROJECT_ROOT) -> Path:
    """Resolve a path, backslash relative path, or ``file://`` URI against ``root``.

    If ``path_or_uri`` is a foreign-machine absolute path referencing a known repository
    subtree (e.g. ``C:\\...\\Data_Mining\\reports\\v2\\x.json`` on Linux), it maps cleanly
    onto ``root / "reports/v2/x.json"`` when the raw path does not exist locally.
    """
    if isinstance(path_or_uri, Path):
        if path_or_uri.is_absolute():
            return path_or_uri
        return join_relative_posix(root, str(path_or_uri))

    raw = path_or_uri.strip()
    if raw.lower().startswith("file://"):
        raw = _decode_file_uri(raw)

    slash_norm = raw.replace("\\", "/")
    candidate = Path(raw)

    # Check native absolute path first
    if candidate.is_absolute():
        if candidate.exists():
            return candidate
        rel = _extract_repo_relative_from_foreign_abs(slash_norm)
        if rel is not None:
            return join_relative_posix(root, rel)
        return candidate

    # Windows absolute path inspected on Linux (Path("C:/...").is_absolute() is False on POSIX)
    if _WINDOWS_DRIVE_RE.match(slash_norm):
        rel = _extract_repo_relative_from_foreign_abs(slash_norm)
        if rel is not None:
            return join_relative_posix(root, rel)
        return Path(slash_norm)

    return join_relative_posix(root, slash_norm)


def _extract_repo_relative_from_foreign_abs(slash_path: str) -> str | None:
    """Extract a repo-relative POSIX path from a foreign absolute path if possible."""
    parts = [p for p in slash_path.split("/") if p]
    # Prefer the segment immediately after a directory named like the repo root
    root_name_lower = PROJECT_ROOT.name.lower()
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx].lower() == root_name_lower and idx + 1 < len(parts):
            candidate_rel = "/".join(parts[idx + 1 :])
            if parts[idx + 1] in KNOWN_REPO_TOP_DIRS:
                return candidate_rel
    # Fallback: first occurrence of a known top-level repo directory
    for idx, part in enumerate(parts):
        if part in KNOWN_REPO_TOP_DIRS and idx + 1 < len(parts):
            return "/".join(parts[idx:])
    return None


def to_repo_relative(path_or_uri: str | Path, root: Path = PROJECT_ROOT) -> str:
    """Convert a local path or ``file://`` URI into a repo-relative POSIX string.

    Remote URIs (``hdfs://``, ``s3a://``, ``gs://``, ``http://``, ``https://``) are
    preserved verbatim. Paths genuinely outside ``root`` fall back to POSIX format.
    """
    raw = str(path_or_uri).strip()
    if _is_remote_uri(raw):
        return raw

    if raw.lower().startswith("file://"):
        raw = _decode_file_uri(raw)

    slash_norm = raw.replace("\\", "/")
    root_resolved = root.resolve()

    # Exact relative_to check on resolved local paths (native OS)
    if not (_WINDOWS_DRIVE_RE.match(slash_norm) and not Path(raw).is_absolute()):
        try:
            candidate = Path(raw)
            resolved = candidate.resolve() if candidate.is_absolute() else (root_resolved / candidate).resolve()
            return resolved.relative_to(root_resolved).as_posix()
        except (ValueError, OSError):
            pass

    # Cross-OS / foreign-machine absolute path normalization (e.g. Windows path on Linux)
    if _FOREIGN_ABS_RE.match(slash_norm):
        extracted = _extract_repo_relative_from_foreign_abs(slash_norm)
        if extracted is not None:
            return extracted
        return slash_norm.rstrip("/")

    # Already relative: normalize separators and collapse redundant './'
    posix = PurePosixPath(slash_norm)
    return posix.as_posix()
