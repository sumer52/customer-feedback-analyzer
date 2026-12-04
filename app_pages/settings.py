"""Settings: model versions, review policy, display/export preferences and app info."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import app_config  # noqa: E402
from src.inference import artifacts_info, explain_policy, model_registry  # noqa: E402
from src.persistence import database_url  # noqa: E402
from ui.theme import callout, page_header, section  # noqa: E402

config = app_config()

page_header(
    "Settings",
    "Model versions, the human-review policy and the preferences this session uses.",
    eyebrow="Configure",
)

section("Model registry")
registry = model_registry()
st.dataframe(pd.DataFrame(registry), width="stretch", hide_index=True)

section("Review policy")
policy = explain_policy()
columns = st.columns(4)
columns[0].metric("Probability cut", f"{policy['probability_threshold']:.3f}")
columns[1].metric("Margin cut", f"{policy['margin_threshold']:.3f}")
columns[2].metric("High-risk cut", f"{policy['high_priority_risk_threshold']:.3f}")
columns[3].metric("Target flagged", f"{policy['target_flagged_share']:.0%}")
st.markdown("\n".join(f"- {rule}" for rule in policy["rules"]))
st.caption(f"Source: {policy['source']}. Configure in `configs/review_policy.json`; override with "
           "`FEEDBACK_REVIEW_THRESHOLD`.")

section("Preferences")
left, right = st.columns(2)
delimiter = left.selectbox(
    "CSV export delimiter",
    [",", ";", "|"],
    index=[",", ";", "|"].index(st.session_state.get("export_delimiter", ",")),
)
if delimiter != st.session_state.get("export_delimiter", ","):
    st.session_state["export_delimiter"] = delimiter
    st.success(f"Export delimiter set to {delimiter!r}.")

page_size = right.selectbox("Tickets per page", [10, 25, 50, 100],
                            index=[10, 25, 50, 100].index(st.session_state.get("ticket_page_size", 25)))
if page_size != st.session_state.get("ticket_page_size", 25):
    st.session_state["ticket_page_size"] = page_size
    st.success(f"Tickets per page set to {page_size}.")

section("Runtime")
info = artifacts_info()
left, right = st.columns(2)
with left:
    st.markdown(
        f"- App version: **{config.get('version')}**\n"
        f"- Model version: **{info['model_version']}**\n"
        f"- Model directory: `{info['model_dir']}`\n"
        f"- Artifacts loaded: {len(info['models_loaded'])}\n"
        f"- Review threshold: **{info['review_threshold']:.3f}**"
    )
with right:
    url = database_url()
    backend = url.split(":", 1)[0]
    st.markdown(
        f"- Database backend: **{backend}**\n"
        f"- Auth required: {'yes' if os.environ.get('API_KEY') else 'no'}\n"
        f"- Docs: `docs/ARCHITECTURE.md`, `docs/MODEL_CARD.md`, `docs/LIMITATIONS.md`"
    )
    st.caption("Connection strings and secrets are never displayed.")

section("Dataset")
summary = json.loads((ROOT / "reports" / "data_summary.json").read_text(encoding="utf-8"))
st.markdown(
    f"- Rows: **{summary['rows']:,}** · unique texts: **{summary['quality']['unique_feedback_texts']:,}**\n"
    f"- SHA-256: `{summary['sha256'][:16]}…`\n"
    f"- Full quality report: `reports/data_quality.md`"
)
callout(
    "This build does not retrain models, does not modify the dataset and does not promote candidates "
    "automatically. Candidate artifacts are labelled as such in the registry."
)
