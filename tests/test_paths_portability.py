"""Cross-platform Windows + Linux path portability and regression tests."""

from __future__ import annotations

import json
import re
from pathlib import Path

from data_mining.config import PROJECT_ROOT
from data_mining.paths import join_relative_posix, resolve_repo_path, to_repo_relative

FROZEN_V2_JSONS = frozenset({"track_b2_external_2021.json"})
BAD_PATH_RE = re.compile(r"(/home/|(?<![A-Za-z])[A-Za-z]:\\|(?<![A-Za-z])[A-Za-z]:/|/Users/|file:///)")


def test_to_repo_relative_handles_windows_linux_and_remote_uris() -> None:
    # Remote URIs preserved verbatim
    assert (
        to_repo_relative("hdfs://localhost:9000/data/brfss/gold")
        == "hdfs://localhost:9000/data/brfss/gold"
    )
    assert to_repo_relative("https://example.com/model.bin") == "https://example.com/model.bin"

    # Linux foreign absolute path
    assert (
        to_repo_relative("/home/alice/Data_Mining/reports/v2/nhis/nhis_validation_summary.json")
        == "reports/v2/nhis/nhis_validation_summary.json"
    )
    # Windows absolute path (backslashes)
    assert (
        to_repo_relative(r"C:\Study\DataMining\Big_Project\Data_Mining\models\v3\v3_c_bundle")
        == "models/v3/v3_c_bundle"
    )
    # Windows file:/// URI
    assert (
        to_repo_relative("file:///C:/Study/DataMining/Big_Project/Data_Mining/data/processed")
        == "data/processed"
    )
    # Linux file:/// URI
    assert (
        to_repo_relative("file:///home/bob/Data_Mining/reports/v2/figures/plot.png")
        == "reports/v2/figures/plot.png"
    )
    # Local real path inside repo
    assert (
        to_repo_relative(PROJECT_ROOT / "reports" / "v3" / "experiments_v3.csv")
        == "reports/v3/experiments_v3.csv"
    )


def test_resolve_repo_path_and_join_relative_posix(tmp_path: Path) -> None:
    # Windows backslash relative path resolves cleanly on Linux and Windows
    p_rel = resolve_repo_path(r"reports\v2\eda\label_distance_corr_summary.json")
    assert p_rel == PROJECT_ROOT / "reports" / "v2" / "eda" / "label_distance_corr_summary.json"

    # Windows file:/// URI maps cleanly without leading '/C:' bug
    p_win_uri = resolve_repo_path(
        "file:///C:/Study/DataMining/Big_Project/Data_Mining/reports/v3/experiments_v3.csv"
    )
    assert p_win_uri == PROJECT_ROOT / "reports" / "v3" / "experiments_v3.csv"

    # Foreign absolute path maps cleanly onto local repo root
    p_foreign = resolve_repo_path("/home/someone/Data_Mining/docs/extended_data_sources.md")
    assert p_foreign == PROJECT_ROOT / "docs" / "extended_data_sources.md"

    # join_relative_posix accepts both separators
    assert join_relative_posix(tmp_path, r"artifacts\fold_0\model.cbm") == (
        tmp_path / "artifacts" / "fold_0" / "model.cbm"
    )
    assert join_relative_posix(tmp_path, "artifacts/fold_0/model.cbm") == (
        tmp_path / "artifacts" / "fold_0" / "model.cbm"
    )


def test_non_frozen_reports_and_docs_have_no_hardcoded_abs_paths() -> None:
    checked = 0
    for base in (PROJECT_ROOT / "reports" / "v2", PROJECT_ROOT / "reports" / "v3"):
        for p in sorted(base.rglob("*.json")):
            if p.name in FROZEN_V2_JSONS:
                continue
            txt = p.read_text(encoding="utf-8")
            m = BAD_PATH_RE.search(txt)
            assert m is None, f"Absolute/OS-specific path found in {p.relative_to(PROJECT_ROOT)}: {m.group(0)}"
            checked += 1
    assert checked >= 12

    # Sanity-check V3 bundle manifest uses pure POSIX relative keys
    bm_path = PROJECT_ROOT / "models" / "v3" / "v3_c_bundle" / "bundle_manifest.json"
    bm = json.loads(bm_path.read_text(encoding="utf-8"))
    for rel_key in bm.get("files", {}):
        assert "\\" not in rel_key
        assert BAD_PATH_RE.search(rel_key) is None

    # Docs files updated to relative Markdown links
    for doc_name in (
        "data_diagnostics_and_model_selection.md",
        "FINAL_SYNTHESIS_REPORT.md",
        "HF_MODEL_CARD_V3_C.md",
        "extended_data_sources.md",
    ):
        doc = (PROJECT_ROOT / "docs" / doc_name).read_text(encoding="utf-8")
        assert BAD_PATH_RE.search(doc) is None, f"Absolute/OS path found in docs/{doc_name}"

    # Verify final synthesis PNG figures exist and are non-trivial when generated
    fig_dir = PROJECT_ROOT / "reports" / "v2" / "figures"
    for fname in (
        "final_synthesis_progression.png",
        "final_synthesis_data_vs_signal.png",
        "final_synthesis_triage_frontier.png",
    ):
        fp = fig_dir / fname
        assert fp.exists() and fp.stat().st_size > 10_000, f"Missing or empty figure: {fname}"

    # Verify V3 evaluation PNG figures and LaTeX source portability
    v3_fig_dir = PROJECT_ROOT / "reports" / "v3" / "figures"
    for fname in (
        "v3_model_family_and_ab_audit.png",
        "v3_holdout_calibration_and_shift.png",
        "v3_fairness_vs_fpg_only.png",
        "v3_serving_latency_and_triage_profile.png",
    ):
        fp = v3_fig_dir / fname
        assert fp.exists() and fp.stat().st_size > 10_000, f"Missing or empty V3 figure: {fname}"

    tex_path = PROJECT_ROOT / "docs" / "latex" / "bao_cao_tieu_duong.tex"
    tex_txt = tex_path.read_text(encoding="utf-8")
    assert BAD_PATH_RE.search(tex_txt) is None, "Absolute/OS path found in LaTeX report"
