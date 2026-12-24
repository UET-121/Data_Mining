"""Dual-theme IAI UET–VNU design tokens and stylesheet for GlucoLens (WCAG 2.2 AA/AAA).

Tokens are derived directly from the Institute of Artificial Intelligence (IAI, UET–VNU)
emblem (#02336E Navy and #83B309 Lime) and exposed as CSS custom properties for both
Light and Dark modes. Native Streamlit palettes mirror these values in
``.streamlit/config.toml``.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

import streamlit as st

_GLUCOLENS_ICON_SVG = Path(__file__).resolve().parents[1] / "assets" / "icon.svg"

LIGHT_TOKENS: dict[str, str] = {
    # IAI brand palette
    "brand-navy": "#02336E",
    "brand-lime": "#83B309",
    "brand-lime-ui": "#5C8200",
    "brand-lime-text": "#3F5C00",
    "brand-lime-soft": "#F1F8DF",
    # Semantic brand roles
    "primary": "#02336E",
    "primary-strong": "#012552",
    "primary-soft": "#E6EEF8",
    "on-primary": "#FFFFFF",
    "secondary": "#5C8200",
    "secondary-soft": "#F1F8DF",
    "focus": "#02336E",
    # Neutral surfaces & borders
    "bg": "#F3F6FA",
    "surface": "#FFFFFF",
    "surface-muted": "#EDF2F7",
    "surface-elevated": "#FFFFFF",
    "border": "#B8C7DA",
    "border-soft": "#D5DFEC",
    "border-control": "#647D9B",
    # Text (WCAG AAA on primary text, AA+ on muted)
    "text": "#091B33",
    "text-muted": "#334B68",
    "text-subtle": "#334B68",
    # Status (bright vivid fills + decoupled WCAG 2.2 AA text/on-fill tokens)
    "success": "#16A34A",
    "success-soft": "#DCFCE7",
    "success-text": "#15803D",
    "on-success": "#091B33",
    "warning": "#F59E0B",
    "warning-soft": "#FEF3C7",
    "warning-text": "#A14A00",
    "on-warning": "#091B33",
    "danger": "#DC2626",
    "danger-soft": "#FEE2E2",
    "danger-text": "#B91C1C",
    "on-danger": "#FFFFFF",
    "info": "#02336E",
    "info-soft": "#E6EEF8",
    "info-text": "#02336E",
    "on-info": "#FFFFFF",
    "on-accent": "#FFFFFF",
    # Shape & elevation (flat architectural precision)
    "radius-sm": "6px",
    "radius": "8px",
    "radius-lg": "12px",
    "radius-pill": "999px",
    "shadow-sm": "none",
    "shadow": "0 1px 2px rgba(2, 51, 110, 0.06)",
    # Spacing scale (4px base)
    "space-1": "4px",
    "space-2": "8px",
    "space-3": "12px",
    "space-4": "16px",
    "space-5": "20px",
    "space-6": "24px",
    "space-8": "32px",
    "space-10": "40px",
}

DARK_TOKENS: dict[str, str] = {
    # IAI brand palette adapted for dark navy surfaces
    "brand-navy": "#02336E",
    "brand-lime": "#A6DF1D",
    "brand-lime-ui": "#A6DF1D",
    "brand-lime-text": "#B7EC38",
    "brand-lime-soft": "#1D2E0B",
    # Semantic brand roles
    "primary": "#6CB2FF",
    "primary-strong": "#99CAFF",
    "primary-soft": "#12294A",
    "on-primary": "#071120",
    "secondary": "#A6DF1D",
    "secondary-soft": "#1D2E0B",
    "focus": "#A6DF1D",
    # Neutral surfaces & borders
    "bg": "#071120",
    "surface": "#0D1B30",
    "surface-muted": "#13243E",
    "surface-elevated": "#172B4A",
    "border": "#355075",
    "border-soft": "#223754",
    "border-control": "#4C6D99",
    # Text
    "text": "#F4F8FC",
    "text-muted": "#B8C9DF",
    "text-subtle": "#B8C9DF",
    # Status (WCAG 2.2 AA/AAA verified on soft dark & dark-on-accent)
    "success": "#67E28D",
    "success-soft": "#0F2E1E",
    "success-text": "#67E28D",
    "on-success": "#071120",
    "warning": "#FBBF49",
    "warning-soft": "#332409",
    "warning-text": "#FBBF49",
    "on-warning": "#071120",
    "danger": "#FF857A",
    "danger-soft": "#381517",
    "danger-text": "#FF857A",
    "on-danger": "#071120",
    "info": "#74BAFF",
    "info-soft": "#12294A",
    "info-text": "#74BAFF",
    "on-info": "#071120",
    "on-accent": "#071120",
    # Shape & elevation
    "radius-sm": "6px",
    "radius": "8px",
    "radius-lg": "12px",
    "radius-pill": "999px",
    "shadow-sm": "none",
    "shadow": "0 1px 3px rgba(0, 0, 0, 0.35)",
    # Spacing scale (4px base)
    "space-1": "4px",
    "space-2": "8px",
    "space-3": "12px",
    "space-4": "16px",
    "space-5": "20px",
    "space-6": "24px",
    "space-8": "32px",
    "space-10": "40px",
}

# Backward-compatible export for default light tokens.
TOKENS: dict[str, str] = LIGHT_TOKENS

DISPLAY_FONT = "'Plus Jakarta Sans', 'Be Vietnam Pro', 'Segoe UI', system-ui, sans-serif"
FONT_STACK = "'Be Vietnam Pro', 'Segoe UI', system-ui, -apple-system, Roboto, Arial, sans-serif"

_GOOGLE_FONTS_IMPORT = (
    "@import url('https://fonts.googleapis.com/css2?"
    "family=Be+Vietnam+Pro:wght@400;500;600;700&"
    "family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');"
)


def normalize_theme_mode(theme_mode: str | None) -> str:
    """Normalize a theme mode string to 'light' or 'dark'."""
    return "dark" if str(theme_mode or "").strip().lower() == "dark" else "light"


def get_tokens(theme_mode: str = "light") -> dict[str, str]:
    """Return the verified token dictionary for the requested theme mode."""
    return DARK_TOKENS if normalize_theme_mode(theme_mode) == "dark" else LIGHT_TOKENS


def get_class_colors(theme_mode: str = "light") -> dict[int, tuple[str, str]]:
    """Return (accent_color, soft_bg) per diabetes class id for the active theme mode."""
    t = get_tokens(theme_mode)
    return {
        0: (t["success"], t["success-soft"]),
        1: (t["warning"], t["warning-soft"]),
        2: (t["danger"], t["danger-soft"]),
    }


def get_active_theme_mode() -> str:
    """Read the active theme mode from Streamlit session state safely."""
    return normalize_theme_mode(st.session_state.get("theme_mode", "light"))


@lru_cache(maxsize=1)
def get_glucolens_icon_data_uri() -> str:
    """Return base64 data URI for the GlucoLens icon SVG (restored lens + droplet emblem)."""
    if not _GLUCOLENS_ICON_SVG.is_file():
        return ""
    b64 = base64.b64encode(_GLUCOLENS_ICON_SVG.read_bytes()).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def build_css(theme_mode: str = "light") -> str:
    """Build the complete Light or Dark stylesheet using unified IAI CSS variables."""
    mode = normalize_theme_mode(theme_mode)
    tokens = get_tokens(mode)
    root_vars = "\n".join(f"  --gl-{name}: {value};" for name, value in tokens.items())
    split_navy = "#1A5BB5" if mode == "dark" else "#02336E"
    skel_a = "#13243E" if mode == "dark" else "#E6ECF3"
    skel_b = "#1C3254" if mode == "dark" else "#D5DFEC"
    bar_hover = "#1A3254" if mode == "dark" else "#DCE6F2"
    toggle_bg = tokens["surface-muted"] if mode == "dark" else tokens["surface"]
    toggle_fg = tokens["brand-lime"] if mode == "dark" else tokens["brand-navy"]
    toggle_border = tokens["border-control"]
    toggle_hover_bg = "#1A3254" if mode == "dark" else tokens["primary-soft"]
    toggle_hover_border = tokens["brand-lime"] if mode == "dark" else tokens["brand-navy"]
    tooltip_bg = "#1B3154" if mode == "dark" else "#091B33"
    tooltip_fg = "#F4F8FC" if mode == "dark" else "#FFFFFF"
    tooltip_border = "#4C6D99" if mode == "dark" else "#1E3A5F"

    return f"""
{_GOOGLE_FONTS_IMPORT}

:root {{
  color-scheme: {mode};
{root_vars}
  --gl-font: {FONT_STACK};
  --gl-display-font: {DISPLAY_FONT};
  --gl-iai-split-navy: {split_navy};
}}

/* ---------- Global Streamlit & BaseWeb Theme Surfaces ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
  background-color: var(--gl-bg) !important;
  color: var(--gl-text) !important;
  font-family: var(--gl-font);
  overflow-x: hidden;
}}
.block-container, [data-testid="stMainBlockContainer"] {{
  max-width: 1160px;
  padding-top: 1.4rem;
  padding-bottom: 3rem;
}}
[data-testid="stHeader"] {{
  background-color: var(--gl-surface) !important;
  border-bottom: 1px solid var(--gl-border-soft) !important;
  padding-right: 104px !important;
  z-index: 999990 !important;
}}
[data-testid="stHeader"] *, [data-testid="stToolbar"] * {{
  color: var(--gl-text);
}}
[data-testid="stHeader"] a, [data-testid="stTopNavLink"] {{
  color: var(--gl-text-muted) !important;
  font-weight: 600;
  font-family: var(--gl-font);
}}
[data-testid="stHeader"] a:hover, [data-testid="stTopNavLink"]:hover {{
  color: var(--gl-primary) !important;
}}
[data-testid="stHeader"] a[aria-current="page"],
[data-testid="stTopNavLink"][aria-current="page"],
[data-testid="stTopNavLink"] span[aria-current="page"] {{
  color: var(--gl-primary) !important;
  border-bottom-color: var(--gl-primary) !important;
}}
[data-testid="stBottom"], [data-testid="stDecoration"] {{
  background: var(--gl-bg) !important;
}}
[data-testid="stDecoration"] {{
  display: none !important;
}}

/* ---------- Typography ---------- */
h1, h2, h3, h4, .gl-h1, .gl-h2, .gl-h3 {{
  font-family: var(--gl-display-font);
  letter-spacing: -0.02em;
  color: var(--gl-text) !important;
}}
p, li, label, span, div {{
  font-family: var(--gl-font);
}}
p, li {{
  line-height: 1.62;
  color: var(--gl-text);
}}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
.stCaption, [data-testid="stMarkdownContainer"] .gl-muted {{
  color: var(--gl-text-muted) !important;
}}
a {{
  color: var(--gl-primary) !important;
}}
code {{
  background: var(--gl-surface-muted) !important;
  color: var(--gl-primary-strong) !important;
  border: 1px solid var(--gl-border-soft);
  border-radius: var(--gl-radius-sm);
  padding: 0.08rem 0.35rem;
}}

/* ---------- Fixed Top-Right Rounded-Square Sun/Moon Toggle ---------- */
[data-testid="stVerticalBlock"]:has(> .stElementContainer .st-key-theme_toggle_fab),
.stElementContainer:has(.st-key-theme_toggle_fab) {{
  margin: 0 !important;
  padding: 0 !important;
  height: 0 !important;
  min-height: 0 !important;
  overflow: visible !important;
}}
.st-key-theme_toggle_fab {{
  position: fixed !important;
  top: 10px !important;
  left: auto !important;
  right: 54px !important;
  z-index: 999995 !important;
  width: 40px !important;
  height: 40px !important;
  margin: 0 !important;
  padding: 0 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
}}
.st-key-theme_toggle_fab > div,
.st-key-theme_toggle_fab .stButton {{
  width: 40px !important;
  height: 40px !important;
  margin: 0 !important;
  padding: 0 !important;
}}
.st-key-theme_toggle_fab button {{
  width: 40px !important;
  height: 40px !important;
  min-width: 40px !important;
  min-height: 40px !important;
  padding: 0 !important;
  margin: 0 !important;
  border-radius: 10px !important;
  border: 1.5px solid {toggle_border} !important;
  background: {toggle_bg} !important;
  color: {toggle_fg} !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 0 !important;
  box-shadow: var(--gl-shadow) !important;
  transition: background-color .14s ease, border-color .14s ease, color .14s ease !important;
}}
.st-key-theme_toggle_fab button * {{
  color: {toggle_fg} !important;
  fill: {toggle_fg} !important;
  margin: 0 !important;
}}
.st-key-theme_toggle_fab button [data-testid="stIconMaterial"],
.st-key-theme_toggle_fab button span[translate="no"] {{
  font-size: 20px !important;
  line-height: 1 !important;
}}
.st-key-theme_toggle_fab button [data-testid="stMarkdownContainer"],
.st-key-theme_toggle_fab button p:empty {{
  display: none !important;
}}
.st-key-theme_toggle_fab button:hover {{
  background: {toggle_hover_bg} !important;
  border-color: {toggle_hover_border} !important;
}}
.st-key-theme_toggle_fab button:focus-visible {{
  border-radius: 10px !important;
}}

/* ---------- Signature IAI Split-Arc Top Trim ---------- */
.gl-iai-band {{
  position: relative;
  overflow: hidden;
}}
.gl-iai-band::before {{
  content: "";
  display: block;
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 4px;
  background: linear-gradient(
    90deg,
    var(--gl-iai-split-navy) 0%,
    var(--gl-iai-split-navy) 78%,
    var(--gl-brand-lime-ui) 78%,
    var(--gl-brand-lime-ui) 100%
  );
  pointer-events: none;
}}

/* ---------- Cards (containers created with key="card-...") ---------- */
[class*="st-key-card"] {{
  background: var(--gl-surface) !important;
  border: 1px solid var(--gl-border-soft) !important;
  border-radius: var(--gl-radius-lg) !important;
  box-shadow: var(--gl-shadow) !important;
  padding: var(--gl-space-6) !important;
}}
[class*="st-key-card-muted"] {{
  background: var(--gl-surface-muted) !important;
  border-color: var(--gl-border) !important;
  box-shadow: none !important;
}}
[class*="st-key-card-flat"] {{
  box-shadow: none !important;
  border-color: var(--gl-border) !important;
}}
[class*="st-key-card-iai-hero"], [class*="st-key-card-verdict"] {{
  position: relative;
  overflow: hidden;
  border: 1px solid var(--gl-border) !important;
}}
[class*="st-key-card-iai-hero"]::before, [class*="st-key-card-verdict"]::before {{
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 4px;
  background: linear-gradient(
    90deg,
    var(--gl-iai-split-navy) 0%,
    var(--gl-iai-split-navy) 78%,
    var(--gl-brand-lime-ui) 78%,
    var(--gl-brand-lime-ui) 100%
  );
  pointer-events: none;
}}
[class*="st-key-card-shortcut"] {{
  background: var(--gl-brand-lime-soft) !important;
  border: 1px solid color-mix(in srgb, var(--gl-brand-lime-ui) 45%, var(--gl-border)) !important;
  border-radius: var(--gl-radius) !important;
  padding: var(--gl-space-3) var(--gl-space-4) !important;
  box-shadow: none !important;
}}

/* ---------- Buttons & Focus ---------- */
.stButton > button, .stFormSubmitButton > button, .stLinkButton > a {{
  font-weight: 600 !important;
  font-family: var(--gl-font) !important;
  min-height: 42px;
  border-radius: var(--gl-radius) !important;
  padding: 0.45rem 1.05rem;
  transition: background-color .14s ease, border-color .14s ease, color .14s ease;
}}
.stButton > button[kind="primary"],
[data-testid="stBaseButton-primary"],
.stFormSubmitButton > button[kind="primary"] {{
  background: var(--gl-primary) !important;
  border: 1px solid var(--gl-primary) !important;
  color: var(--gl-on-primary) !important;
}}
.stButton > button[kind="primary"] *,
[data-testid="stBaseButton-primary"] *,
.stFormSubmitButton > button[kind="primary"] * {{
  color: var(--gl-on-primary) !important;
}}
.stButton > button[kind="primary"]:hover,
[data-testid="stBaseButton-primary"]:hover {{
  background: var(--gl-primary-strong) !important;
  border-color: var(--gl-primary-strong) !important;
}}
.stButton > button[kind="secondary"],
[data-testid="stBaseButton-secondary"],
[data-testid="stPopover"] > div > button {{
  background: var(--gl-surface) !important;
  border: 1px solid var(--gl-border-control) !important;
  color: var(--gl-text) !important;
}}
.stButton > button[kind="secondary"] *,
[data-testid="stBaseButton-secondary"] *,
[data-testid="stPopover"] > div > button * {{
  color: var(--gl-text) !important;
}}
.stButton > button[kind="secondary"]:hover,
[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stPopover"] > div > button:hover {{
  background: var(--gl-primary-soft) !important;
  border-color: var(--gl-primary) !important;
  color: var(--gl-primary-strong) !important;
}}
.stButton > button[kind="secondary"]:hover *,
[data-testid="stBaseButton-secondary"]:hover * {{
  color: var(--gl-primary-strong) !important;
}}
.stButton > button[kind="tertiary"],
[data-testid="stBaseButton-tertiary"] {{
  background: transparent !important;
  border: 1px solid transparent !important;
  color: var(--gl-primary) !important;
}}
.stButton > button[kind="tertiary"] *,
[data-testid="stBaseButton-tertiary"] * {{
  color: var(--gl-primary) !important;
}}
.stButton > button[kind="tertiary"]:hover,
[data-testid="stBaseButton-tertiary"]:hover {{
  background: var(--gl-primary-soft) !important;
  color: var(--gl-primary-strong) !important;
}}
.stButton > button:disabled {{
  opacity: 0.5 !important;
  cursor: not-allowed !important;
}}
[data-testid="stBaseButton-segmented_control"],
[data-testid="stButtonGroup"] button {{
  background: var(--gl-surface) !important;
  border: 1px solid var(--gl-border-control) !important;
  color: var(--gl-text) !important;
  min-height: 38px;
}}
[data-testid="stBaseButton-segmented_control"] *,
[data-testid="stButtonGroup"] button * {{
  color: var(--gl-text) !important;
}}
[data-testid="stBaseButton-segmented_controlActive"],
[data-testid="stButtonGroup"] button[aria-checked="true"],
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {{
  background: var(--gl-primary) !important;
  border-color: var(--gl-primary) !important;
  color: var(--gl-on-primary) !important;
}}
[data-testid="stBaseButton-segmented_controlActive"] *,
[data-testid="stButtonGroup"] button[aria-checked="true"] *,
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] * {{
  color: var(--gl-on-primary) !important;
}}

button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible,
[role="radio"]:focus-visible, [role="option"]:focus-visible, [role="tab"]:focus-visible,
[role="combobox"]:focus-visible, [tabindex]:focus-visible, summary:focus-visible {{
  outline: 3px solid var(--gl-focus) !important;
  outline-offset: 2px !important;
  border-radius: var(--gl-radius-sm);
}}

/* ---------- Form Controls & BaseWeb Portals ---------- */
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] span {{
  font-weight: 600 !important;
  color: var(--gl-text) !important;
  font-size: 0.94rem !important;
}}
.stRadio [role="radiogroup"] {{
  gap: 0.45rem 0.6rem;
}}
.stRadio [role="radiogroup"] > label {{
  border: 1px solid var(--gl-border-control) !important;
  border-radius: var(--gl-radius-pill) !important;
  padding: 0.35rem 0.95rem 0.35rem 0.6rem;
  background: var(--gl-surface) !important;
  min-height: 40px;
  transition: border-color .14s ease, background-color .14s ease;
}}
.stRadio [role="radiogroup"] > label * {{
  color: var(--gl-text) !important;
}}
.stRadio [role="radiogroup"] > label:hover {{
  border-color: var(--gl-primary) !important;
  background: var(--gl-primary-soft) !important;
}}
.stRadio [role="radiogroup"] > label:has(input:checked) {{
  border-color: var(--gl-primary) !important;
  background: var(--gl-primary-soft) !important;
  box-shadow: inset 0 0 0 1px var(--gl-primary);
}}
.stRadio [role="radiogroup"] > label:has(input:checked) * {{
  color: var(--gl-primary-strong) !important;
  font-weight: 600 !important;
}}

/* Inputs & Selectboxes */
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
[data-baseweb="input"],
[data-baseweb="input"] input,
[data-baseweb="select"] > div {{
  background-color: var(--gl-surface) !important;
  color: var(--gl-text) !important;
  border-color: var(--gl-border-control) !important;
}}
[data-testid="stNumberInput"] input::placeholder,
[data-testid="stTextInput"] input::placeholder,
[data-baseweb="select"] input::placeholder {{
  color: var(--gl-text-muted) !important;
  opacity: 0.85 !important;
}}
[data-testid="stNumberInput"] button,
[data-testid="stNumberInputStepDown"],
[data-testid="stNumberInputStepUp"] {{
  background-color: var(--gl-surface-muted) !important;
  color: var(--gl-text) !important;
  border-color: var(--gl-border-control) !important;
}}
[data-testid="stNumberInput"] button svg,
[data-baseweb="select"] svg {{
  fill: var(--gl-text) !important;
  color: var(--gl-text) !important;
}}
[data-baseweb="select"] span,
[data-baseweb="select"] div {{
  color: var(--gl-text) !important;
}}

/* BaseWeb dropdown portals, popovers & dialogs */
[data-baseweb="popover"]:not(:has([data-testid="stTooltipContent"])),
[data-baseweb="popover"]:not(:has([data-testid="stTooltipContent"])) > div,
[data-baseweb="menu"],
[data-testid="stPopoverBody"],
[data-testid="stDialog"] [role="dialog"],
[role="listbox"] {{
  background-color: var(--gl-surface-elevated) !important;
  color: var(--gl-text) !important;
  border-color: var(--gl-border) !important;
}}
[data-baseweb="popover"]:not(:has([data-testid="stTooltipContent"])) *,
[data-testid="stPopoverBody"] *,
[data-testid="stDialog"] [role="dialog"] * {{
  color: var(--gl-text);
}}
[data-baseweb="tooltip"],
[data-baseweb="tooltip"] > div,
[data-testid="stTooltipContent"],
[role="tooltip"],
[data-baseweb="popover"]:has([data-testid="stTooltipContent"]),
[data-baseweb="popover"]:has([data-testid="stTooltipContent"]) > div {{
  background-color: {tooltip_bg} !important;
  color: {tooltip_fg} !important;
  border-color: {tooltip_border} !important;
}}
[data-baseweb="tooltip"] *,
[data-testid="stTooltipContent"] *,
[role="tooltip"] * {{
  color: {tooltip_fg} !important;
}}
[role="option"] {{
  background-color: var(--gl-surface-elevated) !important;
  color: var(--gl-text) !important;
}}
[role="option"]:hover,
[role="option"][aria-selected="true"] {{
  background-color: var(--gl-primary-soft) !important;
  color: var(--gl-primary-strong) !important;
}}

/* Expanders, tabs, alerts, metrics, progress, toast */
[data-testid="stExpander"] details {{
  border-radius: var(--gl-radius) !important;
  border: 1px solid var(--gl-border) !important;
  background: var(--gl-surface) !important;
}}
[data-testid="stExpander"] summary {{
  background: var(--gl-surface-muted) !important;
  color: var(--gl-text) !important;
  border-radius: var(--gl-radius) !important;
}}
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary svg {{
  font-weight: 600;
  color: var(--gl-text) !important;
  fill: var(--gl-text) !important;
}}
[data-testid="stTabs"] [data-baseweb="tab-list"] {{
  border-bottom: 1px solid var(--gl-border) !important;
  gap: 8px;
}}
[data-testid="stTabs"] [data-baseweb="tab"] {{
  background: transparent !important;
  color: var(--gl-text-muted) !important;
  font-weight: 600 !important;
  padding: 10px 14px !important;
}}
[data-testid="stTabs"] [data-baseweb="tab"][aria-selected="true"] {{
  color: var(--gl-primary) !important;
}}
[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
  background-color: var(--gl-primary) !important;
  height: 3px !important;
}}
[data-testid="stAlert"] {{
  background: var(--gl-info-soft) !important;
  border: 1px solid var(--gl-border) !important;
  border-left: 4px solid var(--gl-info) !important;
  color: var(--gl-text) !important;
}}
[data-testid="stAlert"] * {{
  color: var(--gl-text) !important;
}}
[data-testid="stMetric"] {{
  background: var(--gl-surface-muted);
  border: 1px solid var(--gl-border-soft);
  border-radius: var(--gl-radius);
  padding: 12px 14px;
}}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {{
  color: var(--gl-text-muted) !important;
  font-weight: 600;
}}
[data-testid="stMetricValue"] {{
  color: var(--gl-text) !important;
  font-variant-numeric: tabular-nums;
}}
[data-testid="stProgressBar"] > div > div > div {{
  background: var(--gl-border-soft) !important;
}}
[data-testid="stProgressBar"] > div > div > div > div {{
  background: var(--gl-primary) !important;
}}
[data-testid="stToast"] {{
  background: var(--gl-surface-elevated) !important;
  color: var(--gl-text) !important;
  border: 1px solid var(--gl-border) !important;
}}
[data-testid="stToast"] * {{
  color: var(--gl-text) !important;
}}

/* ---------- Typography Helpers ---------- */
.gl-context-label {{
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-size: 0.9rem;
  font-weight: 600;
  color: var(--gl-brand-lime-text);
  margin-bottom: var(--gl-space-2);
}}
.gl-h1 {{
  font-family: var(--gl-display-font);
  font-size: clamp(1.7rem, 2.8vw, 2.25rem);
  line-height: 1.18;
  font-weight: 800;
  margin: 0 0 var(--gl-space-3);
  color: var(--gl-text);
}}
.gl-h2 {{
  font-family: var(--gl-display-font);
  font-size: 1.32rem;
  line-height: 1.3;
  font-weight: 700;
  margin: 0 0 var(--gl-space-2);
  color: var(--gl-text);
}}
.gl-h3 {{
  font-family: var(--gl-display-font);
  font-size: 1.04rem;
  font-weight: 700;
  margin: 0 0 var(--gl-space-1);
  color: var(--gl-text);
}}
.gl-lead {{
  font-size: 1.02rem;
  color: var(--gl-text-muted);
  max-width: 64ch;
  margin: 0;
  line-height: 1.65;
}}
.gl-muted {{ color: var(--gl-text-muted); }}
.gl-small {{ font-size: 0.86rem; color: var(--gl-text-subtle); }}
.gl-page-header {{ margin-bottom: var(--gl-space-5); }}

/* ---------- Home Brand Hero ---------- */
.gl-hero-brand {{
  display: flex;
  align-items: center;
  gap: 14px;
  margin-bottom: 16px;
}}
.gl-hero-brand img {{
  width: 46px;
  height: 46px;
  border-radius: 11px;
  flex: 0 0 auto;
  background: transparent;
  border: none;
}}
.gl-hero-brand-name {{
  font-family: var(--gl-display-font);
  font-weight: 800;
  font-size: 1.05rem;
  color: var(--gl-text);
  line-height: 1.25;
}}
.gl-hero-brand-sub {{
  font-size: 0.86rem;
  color: var(--gl-text-muted);
  font-weight: 500;
}}
.gl-stats {{
  display: flex;
  flex-wrap: wrap;
  gap: 18px 28px;
  margin-top: 22px;
  padding-top: 18px;
  border-top: 1px solid var(--gl-border-soft);
}}
.gl-stat strong {{
  display: block;
  font-family: var(--gl-display-font);
  font-size: 1.22rem;
  color: var(--gl-text);
  font-weight: 800;
  font-variant-numeric: tabular-nums;
}}
.gl-stat span {{
  font-size: 0.84rem;
  color: var(--gl-text-muted);
}}

/* ---------- Tiles & Grids ---------- */
.gl-tile {{
  background: var(--gl-surface);
  border: 1px solid var(--gl-border-soft);
  border-radius: var(--gl-radius-lg);
  padding: var(--gl-space-5);
  height: 100%;
}}
.gl-tile p {{
  margin: 6px 0 0;
  color: var(--gl-text-muted);
  font-size: 0.93rem;
}}
.gl-tile-accent {{
  border: 1px solid var(--gl-border);
  border-top: 5px solid var(--gl-accent, var(--gl-primary));
}}
.gl-step-num {{
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 32px;
  height: 32px;
  border-radius: 50%;
  background: var(--gl-primary);
  color: var(--gl-on-primary);
  font-family: var(--gl-display-font);
  font-weight: 800;
  font-size: 0.92rem;
  margin-bottom: 10px;
}}

/* ---------- Badges & Semantic Tones ---------- */
.gl-badge {{
  display: inline-flex;
  align-items: center;
  gap: 6px;
  font-size: 0.8rem;
  font-weight: 700;
  padding: 3px 10px;
  border-radius: var(--gl-radius-pill);
  background: var(--gl-primary-soft);
  color: var(--gl-primary-strong);
}}
.gl-tone-success {{
  --gl-accent: var(--gl-success);
  --gl-accent-soft: var(--gl-success-soft);
  --gl-accent-text: var(--gl-success-text);
  --gl-accent-on: var(--gl-on-success);
}}
.gl-tone-warning {{
  --gl-accent: var(--gl-warning);
  --gl-accent-soft: var(--gl-warning-soft);
  --gl-accent-text: var(--gl-warning-text);
  --gl-accent-on: var(--gl-on-warning);
}}
.gl-tone-danger {{
  --gl-accent: var(--gl-danger);
  --gl-accent-soft: var(--gl-danger-soft);
  --gl-accent-text: var(--gl-danger-text);
  --gl-accent-on: var(--gl-on-danger);
}}
.gl-tone-info {{
  --gl-accent: var(--gl-info);
  --gl-accent-soft: var(--gl-info-soft);
  --gl-accent-text: var(--gl-info-text);
  --gl-accent-on: var(--gl-on-info);
}}
.gl-badge.gl-tone {{
  background: var(--gl-accent-soft);
  color: var(--gl-accent-text);
  border: 1px solid color-mix(in srgb, var(--gl-accent) 45%, transparent);
}}

/* ---------- Callouts ---------- */
.gl-callout {{
  display: flex;
  gap: 12px;
  align-items: flex-start;
  background: var(--gl-accent-soft, var(--gl-info-soft));
  border: 1px solid color-mix(in srgb, var(--gl-accent, var(--gl-info)) 35%, transparent);
  border-left: 4px solid var(--gl-accent, var(--gl-info));
  border-radius: var(--gl-radius);
  padding: 13px 16px;
  color: var(--gl-text);
}}
.gl-callout svg {{
  flex: 0 0 auto;
  margin-top: 2px;
  color: var(--gl-accent-text, var(--gl-accent, var(--gl-info)));
}}
.gl-callout p {{
  margin: 0;
  font-size: 0.93rem;
  color: var(--gl-text);
}}
.gl-callout strong {{
  display: block;
  margin-bottom: 2px;
  color: var(--gl-text);
}}

/* ---------- Step Progress Indicator ---------- */
.gl-steps {{
  list-style: none;
  display: flex;
  gap: 6px;
  padding: 0;
  margin: 0 0 6px;
}}
.gl-steps li {{ flex: 1 1 0; min-width: 0; }}
.gl-steps .bar {{
  height: 6px;
  border-radius: 999px;
  background: var(--gl-border-soft);
}}
.gl-steps li.done .bar {{ background: var(--gl-brand-lime-ui); }}
.gl-steps li.current .bar {{ background: var(--gl-primary); }}
.gl-steps .lbl {{
  display: block;
  font-size: 0.78rem;
  margin-top: 6px;
  color: var(--gl-text-muted);
  white-space: nowrap;
  overflow: hidden;
  text-overflow: ellipsis;
}}
.gl-steps li.current .lbl {{ color: var(--gl-text); font-weight: 700; }}
.gl-steps li.done .lbl {{ color: var(--gl-brand-lime-text); font-weight: 600; }}
.gl-step-meta {{
  font-size: 0.88rem;
  color: var(--gl-text-muted);
  margin-bottom: 14px;
}}

/* ---------- Result Verdict & Probability Bars ---------- */
.gl-result {{
  border-radius: var(--gl-radius);
  padding: 20px;
  background: var(--gl-accent-soft);
  border: 1px solid color-mix(in srgb, var(--gl-accent) 40%, transparent);
  height: 100%;
}}
.gl-result .gl-result-top {{
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 6px 0 10px;
}}
.gl-result .gl-result-icon {{
  width: 44px;
  height: 44px;
  border-radius: var(--gl-radius);
  background: var(--gl-accent);
  color: var(--gl-accent-on, var(--gl-on-accent));
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex: 0 0 auto;
  font-family: var(--gl-display-font);
  font-size: 1.25rem;
  font-weight: 800;
}}
.gl-result .gl-result-label {{
  font-family: var(--gl-display-font);
  font-size: 1.55rem;
  font-weight: 800;
  color: var(--gl-text);
  line-height: 1.18;
}}
.gl-result .gl-kicker {{
  font-size: 0.84rem;
  font-weight: 700;
  color: var(--gl-accent-text);
}}
.gl-result p {{
  margin: 6px 0 0;
  color: var(--gl-text);
  font-size: 0.94rem;
}}

.gl-prob {{
  display: flex;
  flex-direction: column;
  gap: 16px;
  margin: 8px 0 0;
  padding: 0;
  list-style: none;
}}
.gl-prob-row .gl-prob-head {{
  display: flex;
  justify-content: space-between;
  align-items: baseline;
  gap: 8px;
  font-size: 0.95rem;
}}
.gl-prob-row .gl-prob-name {{ font-weight: 600; color: var(--gl-text); }}
.gl-prob-row .gl-prob-val {{
  font-variant-numeric: tabular-nums;
  font-weight: 700;
  color: var(--gl-text);
}}
.gl-prob-track {{
  height: 14px;
  background: var(--gl-surface-muted);
  border: 1px solid var(--gl-border);
  border-radius: 999px;
  overflow: hidden;
  margin-top: 6px;
}}
.gl-prob-fill {{
  height: 100%;
  border-radius: 999px;
  background: var(--gl-accent);
  min-width: 4px;
  transition: width .45s ease;
}}
.gl-tag {{
  font-size: 0.72rem;
  font-weight: 700;
  padding: 2px 8px;
  border-radius: 999px;
  background: var(--gl-accent);
  color: var(--gl-accent-on, var(--gl-on-accent));
  margin-left: 8px;
  vertical-align: middle;
}}

/* ---------- Factor Lists ---------- */
.gl-factors {{
  list-style: none;
  margin: 0;
  padding: 0;
  display: flex;
  flex-direction: column;
  gap: 8px;
}}
.gl-factor {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  padding: 10px 12px;
  border-radius: var(--gl-radius);
  background: var(--gl-surface-muted);
  border: 1px solid var(--gl-border-soft);
}}
.gl-factor .name {{ font-weight: 600; color: var(--gl-text); font-size: 0.93rem; }}
.gl-factor .val {{ display: block; font-size: 0.82rem; color: var(--gl-text-muted); }}
.gl-factor .eff {{
  font-variant-numeric: tabular-nums;
  font-weight: 700;
  font-size: 0.88rem;
  white-space: nowrap;
}}
.gl-factor.up .eff {{ color: var(--gl-primary); }}
.gl-factor.down .eff {{ color: var(--gl-text-muted); }}
.gl-empty-note {{ color: var(--gl-text-muted); font-size: 0.92rem; }}

/* ---------- KPI Snapshot Grid ---------- */
.gl-kpis {{
  display: grid;
  gap: 12px;
  grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
}}
.gl-kpi {{
  background: var(--gl-surface);
  border: 1px solid var(--gl-border);
  border-radius: var(--gl-radius);
  padding: 14px 16px;
}}
.gl-kpi .k {{ font-size: 0.82rem; color: var(--gl-text-muted); font-weight: 600; }}
.gl-kpi .v {{
  font-family: var(--gl-display-font);
  font-size: 1.25rem;
  font-weight: 800;
  color: var(--gl-text);
  margin-top: 2px;
  font-variant-numeric: tabular-nums;
}}
.gl-kpi .h {{
  font-size: 0.8rem;
  color: var(--gl-text-muted);
  margin-top: 4px;
  line-height: 1.4;
}}

/* ---------- Review List ---------- */
.gl-review {{
  margin: 0;
  padding: 0;
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 6px 16px;
}}
.gl-review dt {{ color: var(--gl-text-muted); font-size: 0.92rem; }}
.gl-review dd {{
  margin: 0;
  font-weight: 600;
  text-align: right;
  font-size: 0.92rem;
  color: var(--gl-text);
}}
.gl-review dd.missing {{ color: var(--gl-danger); }}

/* ---------- Accessible Theme-Aware HTML Data Tables ---------- */
.gl-table-wrap {{
  width: 100%;
  overflow-x: auto;
  border: 1px solid var(--gl-border);
  border-radius: var(--gl-radius);
  background: var(--gl-surface);
}}
table.gl-table {{
  width: 100%;
  border-collapse: collapse;
  font-size: 0.88rem;
  color: var(--gl-text);
}}
table.gl-table thead th {{
  position: sticky;
  top: 0;
  z-index: 1;
  background: var(--gl-surface-muted);
  color: var(--gl-text);
  font-weight: 700;
  text-align: left;
  padding: 10px 12px;
  border-bottom: 1px solid var(--gl-border);
  white-space: nowrap;
}}
table.gl-table tbody td {{
  padding: 9px 12px;
  border-bottom: 1px solid var(--gl-border-soft);
  color: var(--gl-text);
  vertical-align: top;
}}
table.gl-table tbody tr:last-child td {{
  border-bottom: none;
}}
table.gl-table tbody tr:hover td {{
  background: {bar_hover};
}}
table.gl-table td.num, table.gl-table th.num {{
  text-align: right;
  font-variant-numeric: tabular-nums;
}}

/* ---------- Field Error ---------- */
.gl-field-error {{
  color: var(--gl-danger);
  font-size: 0.86rem;
  font-weight: 600;
  margin: -4px 0 10px;
  display: flex;
  gap: 6px;
  align-items: center;
}}

/* ---------- Skeleton ---------- */
.gl-skel {{ display: flex; flex-direction: column; gap: 12px; }}
.gl-skel span {{
  display: block;
  height: 14px;
  border-radius: 8px;
  background: linear-gradient(90deg, {skel_a} 25%, {skel_b} 37%, {skel_a} 63%);
  background-size: 400% 100%;
  animation: gl-shimmer 1.4s ease infinite;
}}
.gl-skel span.lg {{ height: 120px; border-radius: 12px; }}
@keyframes gl-shimmer {{
  0% {{ background-position: 100% 50%; }}
  100% {{ background-position: 0 50%; }}
}}

/* ---------- Footer ---------- */
.gl-footer {{
  margin-top: 44px;
  padding-top: 18px;
  border-top: 1px solid var(--gl-border);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px 24px;
  font-size: 0.84rem;
  color: var(--gl-text-muted);
}}

/* ---------- Responsive ---------- */
@media (max-width: 900px) {{
  .gl-h1 {{ font-size: 1.75rem; }}
}}
@media (max-width: 640px) {{
  [data-testid="stHeader"] {{
    padding-right: 92px !important;
  }}
  .st-key-theme_toggle_fab {{
    top: 9px !important;
    left: auto !important;
    right: 48px !important;
    width: 38px !important;
    height: 38px !important;
  }}
  .st-key-theme_toggle_fab > div,
  .st-key-theme_toggle_fab .stButton,
  .st-key-theme_toggle_fab button {{
    width: 38px !important;
    height: 38px !important;
    min-width: 38px !important;
    min-height: 38px !important;
  }}
  .block-container, [data-testid="stMainBlockContainer"] {{
    padding-left: 0.9rem;
    padding-right: 0.9rem;
    padding-top: 1rem;
  }}
  .gl-h1 {{ font-size: 1.48rem; }}
  .gl-lead {{ font-size: 0.96rem; }}
  .gl-stats {{ gap: 14px 20px; }}
  [class*="st-key-card"] {{
    padding: var(--gl-space-4) !important;
    border-radius: var(--gl-radius) !important;
  }}
  .gl-steps .lbl {{ display: none; }}
  .gl-result .gl-result-label {{ font-size: 1.32rem; }}
  .gl-review {{ grid-template-columns: 1fr; }}
  .gl-review dd {{ text-align: left; margin-bottom: 6px; }}
  .st-key-step-jump-bar button {{
    min-height: 36px;
    padding: 0.25rem 0.65rem;
    font-size: 0.82rem;
  }}
}}

/* ---------- Motion Preferences ---------- */
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    animation-duration: 0.001ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.001ms !important;
    scroll-behavior: auto !important;
  }}
}}
"""


CSS = build_css("light")


def inject_global_styles(theme_mode: str | None = None) -> None:
    """Inject the stylesheet matching the requested or active session theme mode."""
    mode = normalize_theme_mode(theme_mode) if theme_mode is not None else get_active_theme_mode()
    st.html(f"<style>{build_css(mode)}</style>")
