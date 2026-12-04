"""Batch analysis of pasted lines or an uploaded CSV."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import (  # noqa: E402
    MAX_BATCH_ROWS,
    add_ticket,
    analyze_frame,
    frame_from_csv,
    frame_from_lines,
    review_threshold,
)

st.title("Batch analysis")
st.caption(
    f"Up to {MAX_BATCH_ROWS} records per run. Required column: **feedback_text**. Optional: "
    "channel, customer_type, order_value, days_as_customer (missing values use training medians)."
)

mode = st.radio("Input", ["Paste lines", "Upload CSV"], horizontal=True)
pasted = ""
uploaded = None
if mode == "Paste lines":
    pasted = st.text_area(
        "One feedback message per line",
        height=180,
        placeholder="My order arrived late and the package was damaged.\nGreat product, love it!",
    )
else:
    uploaded = st.file_uploader("CSV file", type=["csv"])

if st.button("Analyze batch", type="primary", use_container_width=True):
    frame = None
    try:
        if mode == "Paste lines":
            frame = frame_from_lines(pasted)
        elif uploaded is None:
            st.warning("Upload a CSV file first.")
        else:
            frame = frame_from_csv(pd.read_csv(uploaded))
    except Exception as exc:
        st.error(str(exc))

    if frame is not None:
        if frame.empty:
            st.warning("No feedback messages found.")
            st.session_state.pop("batch_results", None)
        else:
            if len(frame) > MAX_BATCH_ROWS:
                st.warning(f"Only the first {MAX_BATCH_ROWS} records were analyzed.")
                frame = frame.head(MAX_BATCH_ROWS)
            with st.spinner(f"Analyzing {len(frame)} records..."):
                st.session_state["batch_results"] = analyze_frame(frame)

results = st.session_state.get("batch_results")
if results is not None:
    total = len(results)
    flagged = int(results["needs_review"].sum())
    threshold = review_threshold()

    st.divider()
    st.subheader(f"Results — {total} record{'s' if total != 1 else ''}")
    columns = st.columns(4)
    columns[0].metric("Records analyzed", total)
    columns[1].metric("Needs review", flagged, f"{flagged / total:.0%}")
    columns[2].metric("Top priority", results["priority"].value_counts().idxmax())
    columns[3].metric("Top complaint type", results["complaint_type"].value_counts().idxmax())
    st.caption(
        f"Records are flagged when priority confidence is below {threshold:.0%}. "
        "Priority is a noisy target on this dataset — review flagged records before acting."
    )

    display = results.copy()
    for column in ("sentiment_confidence", "complaint_type_confidence", "priority_confidence"):
        display[column] = (display[column] * 100).round(0).astype(int).astype(str) + "%"
    display["needs_review"] = display["needs_review"].map({True: "Yes", False: "No"})
    st.dataframe(display, use_container_width=True, hide_index=True)

    st.download_button(
        "Download results as CSV",
        results.to_csv(index=False).encode("utf-8"),
        file_name="feedback_analysis.csv",
        mime="text/csv",
    )

    if st.button(f"Create tickets for {flagged} flagged record{'s' if flagged != 1 else ''}"):
        created = 0
        for record in results[results["needs_review"]].to_dict("records"):
            add_ticket(record)
            created += 1
        st.success(f"Created {created} ticket{'s' if created != 1 else ''}.")
