"""Design tokens and global stylesheet for the GlucoLens interface.

Tokens are exposed as CSS custom properties so every component shares one source of truth.
Native Streamlit colours are set in ``.streamlit/config.toml`` with the same values.
"""

from __future__ import annotations

import streamlit as st

TOKENS: dict[str, str] = {
    # Brand & neutrals
    "primary": "#0F766E",
    "primary-strong": "#0B5C56",
    "primary-soft": "#E6F4F2",
    "secondary": "#0E7490",
    "secondary-soft": "#E6F6FA",
    "focus": "#0EA5B7",
    "bg": "#F5F7F9",
    "surface": "#FFFFFF",
    "surface-muted": "#F8FAFB",
    "border": "#D9E2EA",
    "border-soft": "#E8EEF3",
    "text": "#0F172A",
    "text-muted": "#4B5A6B",
    "text-subtle": "#4B5A6B",
    # Status (WCAG 2.2 AA verified >= 4.5:1 against soft/white backgrounds)
    "success": "#15803D",
    "success-soft": "#ECFDF3",
    "warning": "#92400E",
    "warning-soft": "#FFF7E6",
    "danger": "#B42318",
    "danger-soft": "#FEF3F2",
    "info": "#0E7490",
    "info-soft": "#E6F6FA",
    # Shape
    "radius-sm": "8px",
    "radius": "12px",
    "radius-lg": "16px",
    "radius-pill": "999px",
    "shadow-sm": "0 1px 2px rgba(15, 23, 42, 0.05)",
    "shadow": "0 1px 3px rgba(15, 23, 42, 0.06), 0 6px 16px rgba(15, 23, 42, 0.04)",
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

FONT_STACK = (
    "Inter, 'Segoe UI', system-ui, -apple-system, Roboto, 'Helvetica Neue', Arial, sans-serif"
)

_ROOT = "\n".join(f"  --gl-{name}: {value};" for name, value in TOKENS.items())

CSS = f"""
:root {{
{_ROOT}
  --gl-font: {FONT_STACK};
}}

/* ---------- Layout ---------- */
.block-container, [data-testid="stMainBlockContainer"] {{
  max-width: 1160px;
  padding-top: 2.25rem;
  padding-bottom: 3rem;
}}
html, body, [data-testid="stAppViewContainer"] {{
  font-family: var(--gl-font);
  overflow-x: hidden;
}}
h1, h2, h3, h4 {{ letter-spacing: -0.015em; color: var(--gl-text); }}
p, li {{ line-height: 1.6; }}

/* ---------- Cards (containers created with key="card-...") ---------- */
[class*="st-key-card"] {{
  background: var(--gl-surface);
  border: 1px solid var(--gl-border-soft);
  border-radius: var(--gl-radius-lg);
  box-shadow: var(--gl-shadow);
  padding: var(--gl-space-6);
}}
[class*="st-key-card-muted"] {{ background: var(--gl-surface-muted); box-shadow: none; }}
[class*="st-key-card-flat"] {{ box-shadow: none; }}

/* ---------- Buttons & focus ---------- */
.stButton > button, .stFormSubmitButton > button, .stLinkButton > a {{
  font-weight: 600;
  min-height: 44px;
  padding: 0.5rem 1.15rem;
  transition: background-color .15s ease, box-shadow .15s ease, transform .05s ease;
}}
.stButton > button:active {{ transform: translateY(1px); }}
.stButton > button[kind="secondary"] {{ background: var(--gl-surface); }}
.stButton > button[kind="secondary"]:hover {{
  border-color: var(--gl-primary); color: var(--gl-primary);
}}
.stButton > button[kind="tertiary"] {{ color: var(--gl-primary); font-weight: 600; }}
button:focus-visible, a:focus-visible, input:focus-visible, textarea:focus-visible,
[role="radio"]:focus-visible, [role="option"]:focus-visible, [role="tab"]:focus-visible,
[role="combobox"]:focus-visible, [tabindex]:focus-visible, summary:focus-visible {{
  outline: 3px solid var(--gl-focus) !important;
  outline-offset: 2px !important;
  border-radius: var(--gl-radius-sm);
}}

/* ---------- Form controls ---------- */
[data-testid="stWidgetLabel"] p {{ font-weight: 600; color: var(--gl-text); font-size: 0.98rem; }}
.stRadio [role="radiogroup"] {{ gap: 0.4rem 0.6rem; }}
.stRadio [role="radiogroup"] > label {{
  border: 1px solid var(--gl-border);
  border-radius: var(--gl-radius-pill);
  padding: 0.35rem 0.95rem 0.35rem 0.6rem;
  background: var(--gl-surface);
  min-height: 40px;
  transition: border-color .15s ease, background-color .15s ease;
}}
.stRadio [role="radiogroup"] > label:hover {{ border-color: var(--gl-primary); }}
.stRadio [role="radiogroup"] > label:has(input:checked) {{
  border-color: var(--gl-primary);
  background: var(--gl-primary-soft);
}}
[data-testid="stExpander"] details {{
  border-radius: var(--gl-radius); border-color: var(--gl-border-soft); background: var(--gl-surface);
}}
[data-testid="stExpander"] summary p {{ font-weight: 600; }}

/* ---------- Typography helpers ---------- */
.gl-eyebrow {{
  display: inline-flex; align-items: center; gap: 6px;
  font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
  color: var(--gl-primary); margin-bottom: var(--gl-space-2);
}}
.gl-h1 {{ font-size: 2.35rem; line-height: 1.15; font-weight: 750; margin: 0 0 var(--gl-space-3);
  color: var(--gl-text); letter-spacing: -0.02em; }}
.gl-h2 {{ font-size: 1.35rem; line-height: 1.3; font-weight: 700; margin: 0 0 var(--gl-space-2);
  color: var(--gl-text); }}
.gl-h3 {{ font-size: 1.05rem; font-weight: 700; margin: 0 0 var(--gl-space-1); color: var(--gl-text); }}
.gl-lead {{ font-size: 1.08rem; color: var(--gl-text-muted); max-width: 62ch; margin: 0; }}
.gl-muted {{ color: var(--gl-text-muted); }}
.gl-small {{ font-size: 0.86rem; color: var(--gl-text-subtle); }}
.gl-page-header {{ margin-bottom: var(--gl-space-6); }}

/* ---------- Hero ---------- */
.gl-hero {{
  background: linear-gradient(135deg, var(--gl-primary-soft) 0%, var(--gl-secondary-soft) 100%);
  border: 1px solid var(--gl-border-soft);
  border-radius: 20px; padding: 40px 40px 36px;
}}
.gl-hero .gl-lead {{ margin-bottom: 0; }}
.gl-stats {{ display: flex; flex-wrap: wrap; gap: 28px; margin-top: 26px; }}
.gl-stat strong {{ display: block; font-size: 1.45rem; color: var(--gl-text); font-weight: 750; }}
.gl-stat span {{ font-size: 0.86rem; color: var(--gl-text-muted); }}

/* ---------- Grids & tiles ---------- */
.gl-grid {{ display: grid; gap: var(--gl-space-4);
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); }}
.gl-tile {{
  background: var(--gl-surface); border: 1px solid var(--gl-border-soft);
  border-radius: var(--gl-radius-lg); padding: var(--gl-space-5); box-shadow: var(--gl-shadow-sm);
  height: 100%;
}}
.gl-tile p {{ margin: 6px 0 0; color: var(--gl-text-muted); font-size: 0.94rem; }}
.gl-tile-accent {{ border-top: 4px solid var(--gl-accent, var(--gl-primary)); }}
.gl-icon-circle {{
  width: 40px; height: 40px; border-radius: 12px; display: inline-flex; align-items: center;
  justify-content: center; background: var(--gl-primary-soft); color: var(--gl-primary);
  font-weight: 800; margin-bottom: 10px;
}}

/* ---------- Badges / status ---------- */
.gl-badge {{
  display: inline-flex; align-items: center; gap: 6px; font-size: 0.8rem; font-weight: 650;
  padding: 3px 10px; border-radius: var(--gl-radius-pill);
  background: var(--gl-primary-soft); color: var(--gl-primary-strong);
}}
.gl-tone-success {{ --gl-accent: var(--gl-success); --gl-accent-soft: var(--gl-success-soft); }}
.gl-tone-warning {{ --gl-accent: var(--gl-warning); --gl-accent-soft: var(--gl-warning-soft); }}
.gl-tone-danger  {{ --gl-accent: var(--gl-danger);  --gl-accent-soft: var(--gl-danger-soft); }}
.gl-tone-info    {{ --gl-accent: var(--gl-info);    --gl-accent-soft: var(--gl-info-soft); }}
.gl-badge.gl-tone {{ background: var(--gl-accent-soft); color: var(--gl-accent); }}

/* ---------- Callouts ---------- */
.gl-callout {{
  display: flex; gap: 12px; align-items: flex-start;
  background: var(--gl-accent-soft, var(--gl-info-soft));
  border: 1px solid color-mix(in srgb, var(--gl-accent, var(--gl-info)) 25%, transparent);
  border-left: 4px solid var(--gl-accent, var(--gl-info));
  border-radius: var(--gl-radius); padding: 14px 16px; color: var(--gl-text);
}}
.gl-callout svg {{ flex: 0 0 auto; margin-top: 2px; color: var(--gl-accent, var(--gl-info)); }}
.gl-callout p {{ margin: 0; font-size: 0.95rem; }}
.gl-callout strong {{ display: block; margin-bottom: 2px; }}

/* ---------- Step indicator ---------- */
.gl-steps {{ list-style: none; display: flex; gap: 6px; padding: 0; margin: 0 0 6px; }}
.gl-steps li {{ flex: 1 1 0; min-width: 0; }}
.gl-steps .bar {{ height: 6px; border-radius: 999px; background: var(--gl-border-soft); }}
.gl-steps li.done .bar {{ background: var(--gl-primary); }}
.gl-steps li.current .bar {{ background: var(--gl-secondary); }}
.gl-steps .lbl {{ display: block; font-size: 0.76rem; margin-top: 6px; color: var(--gl-text-subtle);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.gl-steps li.current .lbl {{ color: var(--gl-text); font-weight: 700; }}
.gl-steps li.done .lbl {{ color: var(--gl-primary-strong); }}
.gl-step-meta {{ font-size: 0.86rem; color: var(--gl-text-muted); margin-bottom: 18px; }}
.gl-step-pill-row {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 14px; }}

/* ---------- Result hero ---------- */
.gl-result {{
  border-radius: var(--gl-radius-lg); padding: 24px; background: var(--gl-accent-soft);
  border: 1px solid color-mix(in srgb, var(--gl-accent) 30%, transparent); height: 100%;
}}
.gl-result .gl-result-top {{ display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }}
.gl-result .gl-result-icon {{
  width: 48px; height: 48px; border-radius: 14px; background: var(--gl-accent); color: #fff;
  display: inline-flex; align-items: center; justify-content: center; flex: 0 0 auto;
}}
.gl-result .gl-result-label {{ font-size: 1.75rem; font-weight: 750; color: var(--gl-text);
  line-height: 1.15; }}
.gl-result .gl-kicker {{ font-size: 0.78rem; text-transform: uppercase; letter-spacing: .08em;
  font-weight: 700; color: var(--gl-accent); }}
.gl-result p {{ margin: 8px 0 0; color: var(--gl-text); }}

/* ---------- Probability bars ---------- */
.gl-prob {{ display: flex; flex-direction: column; gap: 14px; margin: 4px 0 0; padding: 0; list-style: none; }}
.gl-prob-row .gl-prob-head {{ display: flex; justify-content: space-between; align-items: baseline;
  gap: 8px; font-size: 0.95rem; }}
.gl-prob-row .gl-prob-name {{ font-weight: 600; color: var(--gl-text); }}
.gl-prob-row .gl-prob-val {{ font-variant-numeric: tabular-nums; font-weight: 700; }}
.gl-prob-track {{ height: 12px; background: var(--gl-border-soft); border-radius: 999px;
  overflow: hidden; margin-top: 6px; }}
.gl-prob-fill {{ height: 100%; border-radius: 999px; background: var(--gl-accent);
  min-width: 3px; transition: width .6s ease; }}
.gl-tag {{ font-size: 0.72rem; font-weight: 700; padding: 2px 8px; border-radius: 999px;
  background: var(--gl-accent); color: #fff; margin-left: 6px; vertical-align: middle; }}

/* ---------- Factor list ---------- */
.gl-factors {{ list-style: none; margin: 0; padding: 0; display: flex; flex-direction: column; gap: 8px; }}
.gl-factor {{ display: flex; justify-content: space-between; align-items: center; gap: 10px;
  padding: 10px 12px; border-radius: var(--gl-radius); background: var(--gl-surface-muted);
  border: 1px solid var(--gl-border-soft); }}
.gl-factor .name {{ font-weight: 600; color: var(--gl-text); font-size: 0.94rem; }}
.gl-factor .val {{ display: block; font-size: 0.82rem; color: var(--gl-text-muted); }}
.gl-factor .eff {{ font-variant-numeric: tabular-nums; font-weight: 700; font-size: 0.88rem;
  white-space: nowrap; }}
.gl-factor.up .eff {{ color: var(--gl-primary-strong); }}
.gl-factor.down .eff {{ color: var(--gl-text-subtle); }}
.gl-empty-note {{ color: var(--gl-text-subtle); font-size: 0.92rem; }}

/* ---------- KPI tiles ---------- */
.gl-kpis {{ display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); }}
.gl-kpi {{ background: var(--gl-surface-muted); border: 1px solid var(--gl-border-soft);
  border-radius: var(--gl-radius); padding: 14px 16px; }}
.gl-kpi .k {{ font-size: 0.8rem; color: var(--gl-text-muted); font-weight: 600; }}
.gl-kpi .v {{ font-size: 1.25rem; font-weight: 750; color: var(--gl-text); margin-top: 2px; }}
.gl-kpi .h {{ font-size: 0.78rem; color: var(--gl-text-subtle); margin-top: 4px; line-height: 1.4; }}

/* ---------- Review list ---------- */
.gl-review {{ margin: 0; padding: 0; display: grid; grid-template-columns: 1fr auto; gap: 6px 16px; }}
.gl-review dt {{ color: var(--gl-text-muted); font-size: 0.92rem; }}
.gl-review dd {{ margin: 0; font-weight: 600; text-align: right; font-size: 0.92rem; }}
.gl-review dd.missing {{ color: var(--gl-danger); }}

/* ---------- Field error ---------- */
.gl-field-error {{ color: var(--gl-danger); font-size: 0.86rem; font-weight: 600;
  margin: -6px 0 10px; display: flex; gap: 6px; align-items: center; }}

/* ---------- Skeleton ---------- */
.gl-skel {{ display: flex; flex-direction: column; gap: 12px; }}
.gl-skel span {{ display: block; height: 14px; border-radius: 8px;
  background: linear-gradient(90deg, #EEF2F6 25%, #E2E8EF 37%, #EEF2F6 63%);
  background-size: 400% 100%; animation: gl-shimmer 1.4s ease infinite; }}
.gl-skel span.lg {{ height: 120px; border-radius: 14px; }}
@keyframes gl-shimmer {{ 0% {{ background-position: 100% 50%; }} 100% {{ background-position: 0 50%; }} }}

/* ---------- Footer ---------- */
.gl-footer {{ margin-top: 48px; padding-top: 20px; border-top: 1px solid var(--gl-border);
  display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px 24px;
  font-size: 0.84rem; color: var(--gl-text-subtle); }}

/* ---------- Responsive ---------- */
@media (max-width: 900px) {{
  .gl-hero {{ padding: 28px 24px; }}
  .gl-h1 {{ font-size: 1.95rem; }}
}}
@media (max-width: 640px) {{
  .block-container, [data-testid="stMainBlockContainer"] {{
    padding-left: 1rem; padding-right: 1rem; padding-top: 1.25rem;
  }}
  .gl-h1 {{ font-size: 1.6rem; }}
  .gl-lead {{ font-size: 1rem; }}
  .gl-hero {{ padding: 22px 18px; border-radius: 16px; }}
  .gl-stats {{ gap: 18px; }}
  [class*="st-key-card"] {{ padding: var(--gl-space-4); border-radius: var(--gl-radius); }}
  .gl-steps .lbl {{ display: none; }}
  .gl-steps li.current .lbl {{ display: none; }}
  .gl-result .gl-result-label {{ font-size: 1.45rem; }}
  .gl-review {{ grid-template-columns: 1fr; }}
  .gl-review dd {{ text-align: left; margin-bottom: 6px; }}
  .st-key-step-jump-bar button {{
    min-height: 36px;
    padding: 0.25rem 0.65rem;
    font-size: 0.82rem;
  }}
}}

/* ---------- Motion preferences ---------- */
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    animation-duration: 0.001ms !important; animation-iteration-count: 1 !important;
    transition-duration: 0.001ms !important; scroll-behavior: auto !important;
  }}
}}
"""


def inject_global_styles() -> None:
    """Inject the global stylesheet once per script run."""
    st.html(f"<style>{CSS}</style>")
