"""GlucoLens — Ứng dụng Khám phá Nguy cơ Tiểu đường BRFSS 2015."""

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
    toggle_theme_mode,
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
_LOGO_DARK_PATH = _ASSETS_DIR / "logo_dark.svg"
_ICON_PATH = _ASSETS_DIR / "icon.svg"

# Xuất lại để tương thích với các kiểm thử và tích hợp hiện có.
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
    """Cấu hình điều hướng đa trang, giao diện Sáng/Tối IAI và nạp mô hình cho GlucoLens."""
    st.set_page_config(
        page_title=f"{APP_NAME} — Khám phá Nguy cơ Tiểu đường",
        page_icon=str(_ICON_PATH) if _ICON_PATH.exists() else "🩺",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    init_state()
    theme_mode = str(st.session_state.get("theme_mode", "light")).lower()

    active_logo = (
        _LOGO_DARK_PATH if (theme_mode == "dark" and _LOGO_DARK_PATH.exists()) else _LOGO_PATH
    )
    if active_logo.exists() and _ICON_PATH.exists():
        st.logo(str(active_logo), icon_image=str(_ICON_PATH), size="medium")

    inject_global_styles(theme_mode)

    try:
        bundle, cluster_model = load_artifacts()
    except FileNotFoundError as exc:
        st.error(f"Thiếu tệp mô hình bắt buộc: {exc}")
        st.stop()
    except (OSError, ValueError, RuntimeError, TypeError) as exc:
        st.error(f"Không thể nạp tệp mô hình: {exc}")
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
        title="Trang chủ",
        icon=":material/home:",
        url_path="home",
        default=True,
    )
    pages["assessment"] = st.Page(
        _assessment,
        title="Đánh giá sức khỏe",
        icon=":material/assignment:",
        url_path="assessment",
    )
    pages["results"] = st.Page(
        _results,
        title="Kết quả",
        icon=":material/analytics:",
        url_path="results",
    )
    pages["about"] = st.Page(
        _about,
        title="Giới thiệu & Hướng dẫn",
        icon=":material/info:",
        url_path="about",
    )

    pg = st.navigation(list(pages.values()), position="top")

    # Nút chuyển Sáng/Tối cố định góc trên bên phải thanh điều hướng (hình vuông bo góc).
    is_dark = theme_mode == "dark"
    with st.container(key="theme_toggle_fab"):
        if st.button(
            "",
            key="global_theme_toggle_btn",
            type="secondary",
            icon=":material/dark_mode:" if is_dark else ":material/light_mode:",
            help="Chuyển sang Chế độ sáng" if is_dark else "Chuyển sang Chế độ tối",
        ):
            toggle_theme_mode()
            st.rerun()

    pg.run()

    _, guide_col = st.columns([5.2, 1.0])
    with guide_col:
        if st.button(
            "Hướng dẫn",
            key="global_quick_guide_btn",
            type="tertiary",
            icon=":material/help_outline:",
            width="stretch",
        ):
            open_quick_guide_dialog()

    render_footer()


if __name__ == "__main__":
    main()
