"""Offline tests for the download/verify logic (tiny synthetic fixtures, no network)."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Sequence
from pathlib import Path

import pytest

from data_mining import download
from data_mining.download import DownloadError, FileSpec, SourceSpec

CSV_BYTES = b"a,b,c\n1,2,3\n4,5,6\n"


def _source() -> SourceSpec:
    spec = FileSpec(
        "tiny.csv",
        size=len(CSV_BYTES),
        sha256_prefix=hashlib.sha256(CSV_BYTES).hexdigest()[:16],
        n_cols=3,
    )
    return SourceSpec("tiny", "Tiny synthetic source", "owner/tiny", (spec,))


def _zip_fetcher(slug: str, filename: str, dest: Path) -> None:
    with zipfile.ZipFile(dest, "w") as zf:
        zf.writestr(filename, CSV_BYTES)


def _boom_fetcher(slug: str, filename: str, dest: Path) -> None:
    raise AssertionError("network must not be used")


def test_verify_file_reports_size_and_column_problems(tmp_path: Path) -> None:
    spec = _source().files[0]
    path = tmp_path / spec.name
    path.write_bytes(CSV_BYTES)
    assert download.verify_file(path, spec) == []

    path.write_bytes(CSV_BYTES + b"7,8,9\n")
    assert "size" in download.verify_file(path, spec)[0]
    assert "not found" in download.verify_file(tmp_path / "missing.csv", spec)[0]


def test_zip_payload_is_extracted_verified_and_tmp_cleaned(tmp_path: Path) -> None:
    source = _source()
    status = download.ensure_file(source, source.files[0], tmp_path, fetcher=_zip_fetcher)
    assert status == "downloaded"
    assert (tmp_path / "tiny.csv").read_bytes() == CSV_BYTES
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tiny.csv"]


def test_existing_valid_file_is_skipped_without_network(tmp_path: Path) -> None:
    source = _source()
    (tmp_path / "tiny.csv").write_bytes(CSV_BYTES)
    assert (
        download.ensure_file(source, source.files[0], tmp_path, fetcher=_boom_fetcher) == "skipped"
    )


def test_existing_invalid_file_is_not_overwritten_without_force(tmp_path: Path) -> None:
    source = _source()
    (tmp_path / "tiny.csv").write_bytes(b"garbage")
    with pytest.raises(DownloadError, match="--force"):
        download.ensure_file(source, source.files[0], tmp_path, fetcher=_boom_fetcher)
    download.ensure_file(source, source.files[0], tmp_path, force=True, fetcher=_zip_fetcher)
    assert (tmp_path / "tiny.csv").read_bytes() == CSV_BYTES


def test_html_payload_is_rejected_with_manual_hint(tmp_path: Path) -> None:
    def html_fetcher(slug: str, filename: str, dest: Path) -> None:
        dest.write_bytes(b"<!DOCTYPE html><html>login</html>")

    source = _source()
    with pytest.raises(DownloadError, match="Option B"):
        download.ensure_file(source, source.files[0], tmp_path, fetcher=html_fetcher)
    assert list(tmp_path.iterdir()) == []


def test_tampered_download_is_rejected(tmp_path: Path) -> None:
    def bad_fetcher(slug: str, filename: str, dest: Path) -> None:
        with zipfile.ZipFile(dest, "w") as zf:
            zf.writestr(filename, b"a,b,c\n9,9,9\n9,9,9\n")  # same size, different content

    source = _source()
    with pytest.raises(DownloadError, match="sha256"):
        download.ensure_file(source, source.files[0], tmp_path, fetcher=bad_fetcher)
    assert list(tmp_path.iterdir()) == []


def test_manifest_roundtrip_detects_tampering(tmp_path: Path, monkeypatch) -> None:
    source = _source()
    monkeypatch.setitem(download.SOURCES, "tiny", source)
    raw, manifests = tmp_path / "raw", tmp_path / "manifests"
    raw.mkdir()
    (raw / "tiny.csv").write_bytes(CSV_BYTES)

    assert download.run("tiny", raw, write_manifest=True, manifest_dir=manifests) == 0
    data = json.loads((manifests / "tiny.json").read_text())
    assert data["files"]["tiny.csv"]["sha256"] == hashlib.sha256(CSV_BYTES).hexdigest()
    assert download.run("tiny", raw, manifest_dir=manifests) == 0

    # same size / header / sha-prefix is impossible to fake, so tamper via the manifest itself
    data["files"]["tiny.csv"]["sha256"] = "0" * 64
    (manifests / "tiny.json").write_text(json.dumps(data))
    assert download.run("tiny", raw, manifest_dir=manifests) == 2


def test_registry_matches_readme() -> None:
    a = download.SOURCES["track_a"].files[0]
    assert (a.name, a.size, a.sha256_prefix) == (
        "diabetes_012_health_indicators_BRFSS2015.csv",
        22_738_151,
        "a971809d0786d2d7",
    )
    assert download.SOURCES["track_b2"].files[0].size == 16_968_928
    assert {f.name for f in download.SOURCES["track_b1"].files} == {"2015.csv", "2015_formats.json"}


# --------------------------------------------------------------------------- extended CDC tests
SYNTH_XPT = download.XPT_MAGIC + b" " * 120


def _brfss_zip_fetcher(member_name: str = "LLCP2017.XPT ", payload: bytes = SYNTH_XPT):
    def _fetch(urls: Sequence[str], dest: Path) -> str:
        with zipfile.ZipFile(dest, "w") as zf:
            zf.writestr(member_name, payload)
        return urls[0]

    return _fetch


def _plain_fetcher(payload: bytes = SYNTH_XPT):
    def _fetch(urls: Sequence[str], dest: Path) -> str:
        dest.write_bytes(payload)
        return urls[0]

    return _fetch


def _boom_url_fetcher(urls: Sequence[str], dest: Path) -> str:
    raise AssertionError("network must not be used")


def test_brfss_trailing_space_zip_skip_force_and_manifest(tmp_path: Path) -> None:
    raw = tmp_path / "brfss"
    manifests = tmp_path / "manifests"

    rc = download.run_brfss_years(
        years=[2017],
        dest_dir=raw,
        write_manifest=True,
        fetcher=_brfss_zip_fetcher("LLCP2017.XPT "),
        manifest_dir=manifests,
    )
    assert rc == 0
    xpt_path = raw / "2017" / "LLCP2017.XPT"
    assert xpt_path.read_bytes() == SYNTH_XPT
    assert sorted(p.name for p in (raw / "2017").iterdir()) == ["LLCP2017.XPT"]

    assert (
        download.run_brfss_years(
            years=[2017], dest_dir=raw, fetcher=_boom_url_fetcher, manifest_dir=manifests
        )
        == 0
    )

    m_path = manifests / "brfss_years.json"
    data = json.loads(m_path.read_text(encoding="utf-8"))
    data["years"]["2017"]["sha256"] = "0" * 64
    m_path.write_text(json.dumps(data), encoding="utf-8")
    assert (
        download.run_brfss_years(
            years=[2017], dest_dir=raw, fetcher=_boom_url_fetcher, manifest_dir=manifests
        )
        == 2
    )

    assert (
        download.run_brfss_years(
            years=[2017],
            dest_dir=raw,
            force=True,
            write_manifest=True,
            fetcher=_brfss_zip_fetcher("llcp2017.xpt "),
            manifest_dir=manifests,
        )
        == 0
    )


def test_brfss_rejects_overlap_html_and_bad_xpt(tmp_path: Path) -> None:
    raw = tmp_path / "brfss"
    manifests = tmp_path / "manifests"

    assert download.run_brfss_years(years=[2015], dest_dir=raw, manifest_dir=manifests) == 2
    assert download.run_brfss_years(years=[2021], dest_dir=raw, manifest_dir=manifests) == 2

    assert (
        download.run_brfss_years(
            years=[2019],
            dest_dir=raw,
            fetcher=_plain_fetcher(b"<!DOCTYPE html><html>blocked</html>"),
            manifest_dir=manifests,
        )
        == 2
    )
    assert list((raw / "2019").iterdir()) == []

    assert (
        download.run_brfss_years(
            years=[2019],
            dest_dir=raw,
            fetcher=_brfss_zip_fetcher("LLCP2019.XPT", b"NOT_AN_XPT_FILE"),
            manifest_dir=manifests,
        )
        == 2
    )
    assert list((raw / "2019").iterdir()) == []


def test_nhanes_download_verify_html_and_manifest(tmp_path: Path) -> None:
    raw = tmp_path / "nhanes"
    manifests = tmp_path / "manifests"

    assert (
        download.run_nhanes(
            cycles=["2021-2023"],
            dest_dir=raw,
            write_manifest=True,
            fetcher=_plain_fetcher(SYNTH_XPT),
            manifest_dir=manifests,
        )
        == 0
    )
    assert (raw / "2021-2023" / "DEMO_L.xpt").read_bytes() == SYNTH_XPT

    assert (
        download.run_nhanes(
            cycles=["2021-2023"], dest_dir=raw, fetcher=_boom_url_fetcher, manifest_dir=manifests
        )
        == 0
    )

    m_path = manifests / "nhanes.json"
    data = json.loads(m_path.read_text(encoding="utf-8"))
    data["cycles"]["2021-2023"]["DEMO_L.xpt"]["sha256"] = "f" * 64
    m_path.write_text(json.dumps(data), encoding="utf-8")
    assert (
        download.run_nhanes(
            cycles=["2021-2023"], dest_dir=raw, fetcher=_boom_url_fetcher, manifest_dir=manifests
        )
        == 2
    )

    assert (
        download.run_nhanes(
            cycles=["2017-2020"],
            dest_dir=raw,
            fetcher=_plain_fetcher(b"<html>denied</html>"),
            manifest_dir=manifests,
        )
        == 2
    )
    assert list((raw / "2017-2020").iterdir()) == []


def test_nhanes_extended_cycles_registered() -> None:
    for cycle in ("2005-2006", "2007-2008", "2009-2010", "2011-2012", "2013-2014", "2015-2016"):
        assert cycle in download.NHANES_CYCLES
        _, files = download.NHANES_CYCLES[cycle]
        assert any(f.startswith("OGTT_") for f in files)
        assert len(files) == 7


def _nhis_zip_fetcher(member: str, body: bytes = b"HHX,DIBEV_A,PREDIB_A\nH1,2,1\n"):
    def _fetch(urls: tuple[str, ...], dest: Path) -> str:
        with zipfile.ZipFile(dest, "w") as zf:
            zf.writestr(member, body)
        return urls[0]

    return _fetch


def test_nhis_download_verify_html_and_manifest(tmp_path: Path) -> None:
    raw = tmp_path / "nhis"
    manifests = tmp_path / "manifests"

    assert (
        download.run_nhis(
            years=[2023],
            dest_dir=raw,
            write_manifest=True,
            fetcher=_nhis_zip_fetcher("adult23.csv"),
            manifest_dir=manifests,
        )
        == 0
    )
    assert (raw / "2023" / "adult23.csv").is_file()

    # Re-run skips network using manifest
    assert (
        download.run_nhis(
            years=[2023], dest_dir=raw, fetcher=_boom_url_fetcher, manifest_dir=manifests
        )
        == 0
    )

    # Rejects HTML payloads cleanly
    assert (
        download.run_nhis(
            years=[2024],
            dest_dir=raw,
            fetcher=_plain_fetcher(b"<!DOCTYPE html>blocked</html>"),
            manifest_dir=manifests,
        )
        == 2
    )
    assert list((raw / "2024").iterdir()) == []

    # Rejects tampered manifest
    m_path = manifests / "nhis.json"
    data = json.loads(m_path.read_text(encoding="utf-8"))
    data["years"]["2023"]["sha256"] = "0" * 64
    m_path.write_text(json.dumps(data), encoding="utf-8")
    assert (
        download.run_nhis(
            years=[2023], dest_dir=raw, fetcher=_boom_url_fetcher, manifest_dir=manifests
        )
        == 2
    )
