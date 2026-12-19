"""GlucoLens — BRFSS 2015 Three-Class Diabetes Risk Explorer (Streamlit Entrypoint)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.ui.components import open_quick_guide_dialog, render_footer
from app.ui.content import APP_NAME, EXAMPLE_PROFILES
from app.ui.state import (
    compute_cohort_cluster_baselines,
    init_state,
    load_artifacts,
    load_fairness_table,
    validate_raw_inputs,
)
from app.ui.theme import inject_global_styles
from app.ui.views import (
    render_about_view,
    render_assessment_view,
    render_home_view,
    render_results_view,
)

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_LOGO_PATH = _ASSETS_DIR / "logo.svg"
_ICON_PATH = _ASSETS_DIR / "icon.svg"

# Re-exported for compatibility with existing tests and integrations.
PRESETS = EXAMPLE_PROFILES
__all__ = [
    "PRESETS",
    "compute_cohort_cluster_baselines",
    "load_artifacts",
    "load_fairness_table",
    "main",
    "validate_raw_inputs",
]


def main() -> None:
    """Configure GlucoLens navigation, design tokens, artifacts, and multi-page routes."""
    st.set_page_config(
        page_title=f"{APP_NAME} — Diabetes Risk Explorer",
        page_icon=str(_ICON_PATH) if _ICON_PATH.exists() else "🩺",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    if _LOGO_PATH.exists() and _ICON_PATH.exists():
        st.logo(str(_LOGO_PATH), icon_image=str(_ICON_PATH), size="medium")

    inject_global_styles()
    init_state()

    try:
        bundle, cluster_model = load_artifacts()
    except FileNotFoundError as exc:
        st.error(f"Missing required model file: {exc}")
        st.stop()
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        st.error(f"Unable to load model artifacts: {exc}")
        st.stop()

    cohort_baselines = compute_cohort_cluster_baselines(cluster_model)
    fairness_df = load_fairness_table()

    pages: dict[str, st.Page] = {}

    def _home() -> None:
        render_home_view(pages, cohort_baselines, bundle, cluster_model)

    def _assessment() -> None:
        render_assessment_view(pages, bundle, cluster_model)

    def _results() -> None:
        render_results_view(pages, bundle, cluster_model, cohort_baselines, fairness_df)

    def _about() -> None:
        render_about_view(pages, bundle, fairness_df)

    pages["home"] = st.Page(
        _home,
        title="Home",
        icon=":material/home:",
        url_path="home",
        default=True,
    )
    pages["assessment"] = st.Page(
        _assessment,
        title="Health Assessment",
        icon=":material/assignment:",
        url_path="assessment",
    )
    pages["results"] = st.Page(
        _results,
        title="Results",
        icon=":material/analytics:",
        url_path="results",
    )
    pages["about"] = st.Page(
        _about,
        title="About & Guide",
        icon=":material/info:",
        url_path="about",
    )

    pg = st.navigation(list(pages.values()), position="top")
    pg.run()

    # Compact utility link & consistent footer shared across every route.
    _, guide_col = st.columns([5.2, 1.0])
    with guide_col:
        if st.button(
            "User Guide",
            key="global_quick_guide_btn",
            type="tertiary",
            icon=":material/help_outline:",
            width="stretch",
        ):
            open_quick_guide_dialog()

    render_footer()


if __name__ == "__main__":
    main()
