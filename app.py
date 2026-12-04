"""Customer Intelligence Platform — Streamlit entry point.

Run with:  streamlit run app.py

Pages live in `app_pages/` and all model calls go through `src.inference`, the same
package the FastAPI service uses.
"""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

st.set_page_config(
    page_title="Customer Intelligence Platform",
    page_icon="📊",
    layout="wide",
)

pages = [
    st.Page(str(ROOT / "app_pages" / "analyze.py"), title="Analyze", icon=":material/search:", default=True),
    st.Page(str(ROOT / "app_pages" / "batch.py"), title="Batch", icon=":material/upload_file:"),
    st.Page(str(ROOT / "app_pages" / "analytics.py"), title="Analytics", icon=":material/insights:"),
    st.Page(str(ROOT / "app_pages" / "tickets.py"), title="Tickets", icon=":material/confirmation_number:"),
    st.Page(str(ROOT / "app_pages" / "model_card.py"), title="Model card", icon=":material/description:"),
]

navigation = st.navigation(pages)
navigation.run()
