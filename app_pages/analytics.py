"""Analytics: interactive composition analysis with filters and export."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.theme import callout, heatmap, page_header, section  # noqa: E402


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "customer_feedback.csv")


@st.cache_data
def load_report(name: str) -> dict | None:
    path = ROOT / "reports" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


page_header(
    "Analytics",
    "Explore the supplied dataset. Every figure is computed from data/customer_feedback.csv.",
    eyebrow="Insights",
)

frame = load_data()
evaluation = load_report("eval_v2.json")

with st.expander("Filters", expanded=True):
    columns = st.columns(4)
    sentiment_filter = columns[0].multiselect("Sentiment", sorted(frame["sentiment"].unique()))
    priority_filter = columns[1].multiselect("Priority", ["Low", "Medium", "High"])
    complaint_filter = columns[2].multiselect("Complaint type", sorted(frame["complaint_type"].unique()))
    channel_filter = columns[3].multiselect("Channel", sorted(frame["channel"].unique()))

filtered = frame
for column, selection in (
    ("sentiment", sentiment_filter),
    ("priority", priority_filter),
    ("complaint_type", complaint_filter),
    ("channel", channel_filter),
):
    if selection:
        filtered = filtered[filtered[column].isin(selection)]

if filtered.empty:
    st.warning("No rows match the selected filters.")
    st.stop()

metrics = st.columns(4)
metrics[0].metric("Rows", f"{len(filtered):,}")
metrics[1].metric("Unique texts", f"{filtered['feedback_text'].nunique():,}")
metrics[2].metric("Median order value", f"{filtered['order_value'].median():.2f}")
metrics[3].metric("Median tenure", f"{filtered['days_as_customer'].median():.0f} days")

section("Distributions")
left, right = st.columns(2)
with left:
    st.caption("Priority")
    st.bar_chart(filtered["priority"].value_counts().reindex(["Low", "Medium", "High"]).dropna())
    st.caption("Sentiment")
    st.bar_chart(filtered["sentiment"].value_counts())
with right:
    st.caption("Complaint category")
    st.bar_chart(filtered["complaint_type"].value_counts())
    st.caption("Channel")
    st.bar_chart(filtered["channel"].value_counts())

section("Cross-tabs")
tab_complaint, tab_priority, tab_channel = st.tabs(
    ["Complaint × sentiment", "Complaint × priority", "Channel × priority"]
)
with tab_complaint:
    table = pd.crosstab(filtered["complaint_type"], filtered["sentiment"])
    heatmap(table, index_name="complaint_type")
with tab_priority:
    table = pd.crosstab(filtered["complaint_type"], filtered["priority"])
    heatmap(table, index_name="complaint_type")
with tab_channel:
    table = pd.crosstab(filtered["channel"], filtered["priority"])
    heatmap(table, index_name="channel")

section("Export")
left, right = st.columns([2, 1])
delimiter = right.selectbox("Delimiter", [",", ";", "|"], index=0)
left.download_button(
    f"Download summary ({len(filtered)} rows)",
    filtered.to_csv(index=False, sep=delimiter).encode("utf-8"),
    file_name="feedback_filtered.csv",
    mime="text/csv",
    width="stretch",
)

if evaluation:
    section("What the dataset cannot tell you")
    callout(
        "There are no timestamps in this dataset, so no trends, seasonality or SLA history can be "
        "computed. Charts above describe composition only."
    )
