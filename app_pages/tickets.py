"""Ticket triage queue backed by SQLite."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import list_tickets, ticket_summary, update_ticket  # noqa: E402

st.title("Tickets")
st.caption(
    "Tickets are created from analysis results. Corrections are stored next to the model label so "
    "disagreement can be measured later."
)

summary = ticket_summary()
metrics = st.columns(3)
metrics[0].metric("Total tickets", summary["total"])
metrics[1].metric("Open", summary["open"])
metrics[2].metric("Open + flagged for review", summary["open_needs_review"])

if summary["by_priority"]:
    st.bar_chart(pd.Series(summary["by_priority"], name="tickets"))

st.divider()
filters = st.columns(2)
status = filters[0].selectbox("Status", ["all", "open", "closed"])
only_review = filters[1].checkbox("Only flagged for review", value=False)

tickets = list_tickets(
    limit=500,
    status=None if status == "all" else status,
    needs_review=True if only_review else None,
)

if not tickets:
    st.info("No tickets yet. Analyze a record and choose “Create ticket”, or save flagged batch rows.")
else:
    frame = pd.DataFrame(tickets)
    display = frame[
        [
            "id",
            "created_at",
            "priority",
            "corrected_priority",
            "priority_confidence",
            "complaint_type",
            "sentiment",
            "needs_review",
            "suggested_team",
            "status",
            "feedback_text",
        ]
    ].copy()
    display["priority_confidence"] = (display["priority_confidence"] * 100).round(0).astype(str) + "%"
    st.dataframe(display, use_container_width=True, hide_index=True)

    st.subheader("Triage a ticket")
    with st.form("update_ticket"):
        ticket_id = st.selectbox("Ticket", [row["id"] for row in tickets])
        columns = st.columns(3)
        new_status = columns[0].selectbox("Status", ["open", "closed"])
        corrected = columns[1].selectbox("Correct priority", ["—", "Low", "Medium", "High"])
        note = columns[2].text_input("Note")
        if st.form_submit_button("Save"):
            updated = update_ticket(
                int(ticket_id),
                status=new_status,
                corrected_priority=None if corrected == "—" else corrected,
                note=note or None,
            )
            if updated:
                st.success(f"Ticket #{ticket_id} updated.")
                st.rerun()
            else:
                st.warning("Nothing to update.")
