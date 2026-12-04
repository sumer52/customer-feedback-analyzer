"""Dark, high-contrast presentation layer for the Streamlit dashboard.

Only CSS and small HTML helpers live here, so pages stay readable and consistent.
"""
from __future__ import annotations

import streamlit as st

CSS = """
<style>
:root {
  --surface: #111827;
  --surface-2: #0F1620;
  --border: #1F2A37;
  --muted: #9BA8B7;
  --text: #E6EDF3;
  --accent: #6EA8FE;
  --danger: #F87171;
  --warning: #FBBF24;
  --success: #34D399;
}
html, body, .stApp, [data-testid="stSidebar"], [data-testid="stAppViewContainer"] {
  font-family: "Inter", "Segoe UI", system-ui, sans-serif;
}
/* Streamlit draws icons as Material Symbols ligatures. A broad `[class*="st-"]`
   font rule also matched those spans, so the browser showed the raw ligature names
   ("dashboard", "upload_file", "arrow_down") instead of glyphs. Keep them out. */
[data-testid="stIconMaterial"],
[data-testid="stExpanderToggleIcon"],
span.material-symbols-rounded,
.material-symbols-rounded {
  font-family: "Material Symbols Rounded", "Material Symbols Outlined" !important;
  font-feature-settings: "liga" !important;
  letter-spacing: normal !important;
  text-transform: none !important;
  white-space: nowrap;
}
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }
h1, h2, h3 { letter-spacing: -0.02em; }
h1 { font-weight: 650; }
[data-testid="stSidebar"] {
  background: var(--surface-2);
  border-right: 1px solid var(--border);
}
[data-testid="stSidebarNav"] a { border-radius: 8px; }
[data-testid="stMetric"] {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px 12px 16px;
}
[data-testid="stMetricLabel"] p { color: var(--muted); font-size: 0.78rem; letter-spacing: 0.04em; text-transform: uppercase; }
[data-testid="stMetricValue"] { font-weight: 640; }
div[data-testid="stDataFrame"], div[data-testid="stTable"] {
  border: 1px solid var(--border);
  border-radius: 10px;
  overflow: hidden;
}
div[data-testid="stExpander"] details {
  background: var(--surface);
  border: 1px solid var(--border);
  border-radius: 10px;
}
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { border-radius: 8px 8px 0 0; padding: 8px 14px; }
.stButton > button, .stDownloadButton > button { border-radius: 8px; font-weight: 550; }
.ff-header { margin: 0 0 1.4rem 0; }
.ff-eyebrow {
  color: var(--muted); font-size: 0.74rem; letter-spacing: 0.14em;
  text-transform: uppercase; margin-bottom: 0.35rem;
}
.ff-title { font-size: 2rem; font-weight: 680; color: var(--text); margin: 0; line-height: 1.15; }
.ff-subtitle { color: var(--muted); font-size: 0.95rem; margin-top: 0.4rem; max-width: 62ch; }
.ff-section {
  font-size: 0.78rem; letter-spacing: 0.1em; text-transform: uppercase;
  color: var(--muted); margin: 1.6rem 0 0.6rem 0;
}
.ff-badge {
  display: inline-block; padding: 2px 9px; border-radius: 999px;
  font-size: 0.72rem; font-weight: 600; letter-spacing: 0.02em;
  border: 1px solid transparent; margin-right: 6px;
}
.ff-badge-neutral { background: rgba(148,163,184,0.14); color: #CBD5E1; border-color: #334155; }
.ff-badge-info { background: rgba(110,168,254,0.14); color: #93C5FD; border-color: #1D4ED8; }
.ff-badge-warn { background: rgba(251,191,36,0.13); color: #FCD34D; border-color: #92400E; }
.ff-badge-danger { background: rgba(248,113,113,0.13); color: #FCA5A5; border-color: #991B1B; }
.ff-badge-success { background: rgba(52,211,153,0.13); color: #6EE7B7; border-color: #065F46; }
.ff-callout {
  border: 1px solid var(--border); border-left: 3px solid var(--accent);
  background: var(--surface); border-radius: 10px; padding: 12px 16px;
  color: #D6E0EA; font-size: 0.9rem; margin: 0.6rem 0 1rem 0;
}
.ff-callout.warn { border-left-color: var(--warning); }
.ff-callout.danger { border-left-color: var(--danger); }
.ff-muted { color: var(--muted); font-size: 0.85rem; }
.ff-suggestion { color: var(--muted); font-size: 0.8rem; margin-top: 0.2rem; }
.ff-bar { height: 7px; border-radius: 4px; background: #1F2937; overflow: hidden; margin-top: 4px; }
.ff-bar > span { display: block; height: 100%; background: var(--accent); }
table.ff-heat { border-collapse: collapse; width: 100%; font-size: 0.82rem; }
table.ff-heat th, table.ff-heat td {
  border: 1px solid var(--border); padding: 6px 10px; text-align: right;
}
table.ff-heat thead th { color: var(--muted); background: var(--surface); text-align: left; font-weight: 560; }
table.ff-heat tbody th { color: var(--muted); text-align: left; font-weight: 560; background: var(--surface); }
table.ff-heat td { color: var(--text); }
#MainMenu, footer { visibility: hidden; }
</style>
"""


def apply_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", eyebrow: str = "") -> None:
    st.markdown(
        f"""<div class="ff-header">
        {f'<div class="ff-eyebrow">{eyebrow}</div>' if eyebrow else ''}
        <div class="ff-title">{title}</div>
        {f'<div class="ff-subtitle">{subtitle}</div>' if subtitle else ''}
        </div>""",
        unsafe_allow_html=True,
    )


def section(label: str) -> None:
    st.markdown(f'<div class="ff-section">{label}</div>', unsafe_allow_html=True)


def badge(text: str, tone: str = "neutral") -> str:
    return f'<span class="ff-badge ff-badge-{tone}">{text}</span>'


def status_badge(status: str) -> str:
    tone = {
        "new": "info",
        "open": "warn",
        "in_progress": "info",
        "resolved": "success",
        "closed": "neutral",
    }.get(status, "neutral")
    return badge(status.replace("_", " "), tone)


def callout(text: str, tone: str = "") -> None:
    st.markdown(f'<div class="ff-callout {tone}">{text}</div>', unsafe_allow_html=True)


def confidence_bar(value: float) -> str:
    percent = max(0.0, min(1.0, float(value))) * 100
    return f'<div class="ff-bar"><span style="width:{percent:.0f}%"></span></div>'


def heatmap(table, index_name: str = "") -> None:
    """Render a count matrix (crosstab, confusion matrix) as a dark HTML heatmap.

    Avoids pandas Styler, which needs matplotlib just to shade cells.
    """
    values = table.to_numpy(dtype=float)
    peak = float(values.max()) if values.size else 0.0
    peak = peak if peak > 0 else 1.0
    head = "".join(f"<th>{column}</th>" for column in table.columns)
    body = []
    for label, row in zip(table.index, values):
        cells = "".join(
            f'<td style="background:rgba(110,168,254,{0.05 + 0.55 * min(1.0, max(0.0, float(value)) / peak):.2f})">'
            f"{int(value):,}</td>"
            for value in row
        )
        body.append(f"<tr><th>{label}</th>{cells}</tr>")
    st.markdown(
        f'<table class="ff-heat"><thead><tr><th>{index_name}</th>{head}</tr></thead>'
        f'<tbody>{"".join(body)}</tbody></table>',
        unsafe_allow_html=True,
    )


def suggestion_note(text: str) -> None:
    st.markdown(f'<div class="ff-suggestion">{text}</div>', unsafe_allow_html=True)
