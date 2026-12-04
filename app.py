"""Customer Intelligence Platform — Streamlit entry point.

    streamlit run app.py

Seven pages: Overview, Single feedback, Bulk CSV, Tickets, Analytics,
Model performance, Settings. All model calls go through `src.inference`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Community Cloud exposes secrets through st.secrets, not the process environment.
# Promote the ones this app reads so src/ keeps a single configuration source.
for _key in (
    "DATABASE_URL",
    "API_KEY",
    "FEEDBACK_REVIEW_THRESHOLD",
    "FEEDBACK_MODEL_DIR",
    "FEEDBACK_CONFIG_DIR",
    "FEEDBACK_ENABLE_ANN",
):
    if os.environ.get(_key):
        continue
    try:
        _secret = st.secrets.get(_key)
    except Exception:  # no secrets.toml locally
        _secret = None
    if _secret:
        os.environ[_key] = str(_secret)

from src.config import app_config  # noqa: E402
from ui.theme import apply_theme  # noqa: E402

config = app_config()
st.set_page_config(
    page_title=str(config.get("name", "Customer Intelligence Platform")),
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)
apply_theme()

pages = {
    "Workspace": [
        st.Page(str(ROOT / "app_pages" / "overview.py"), title="Overview", icon=":material/dashboard:", default=True),
        st.Page(str(ROOT / "app_pages" / "analyze.py"), title="Single feedback", icon=":material/search:"),
        st.Page(str(ROOT / "app_pages" / "batch.py"), title="Bulk CSV", icon=":material/upload_file:"),
    ],
    "Operations": [
        st.Page(str(ROOT / "app_pages" / "tickets.py"), title="Tickets", icon=":material/confirmation_number:"),
    ],
    "Insights": [
        st.Page(str(ROOT / "app_pages" / "analytics.py"), title="Analytics", icon=":material/insights:"),
        st.Page(str(ROOT / "app_pages" / "model_performance.py"), title="Model performance", icon=":material/monitoring:"),
    ],
    "Configure": [
        st.Page(str(ROOT / "app_pages" / "settings.py"), title="Settings", icon=":material/settings:"),
    ],
}

with st.sidebar:
    st.markdown(
        f"**{config.get('name', 'Customer Intelligence Platform')}**  \n"
        f"<span class='ff-muted'>v{config.get('version', '0.0.0')} · "
        f"models {config.get('model_version', 'unknown')}</span>",
        unsafe_allow_html=True,
    )

st.navigation(pages).run()
