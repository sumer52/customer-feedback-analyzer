"""Tickets: lifecycle, human review and history."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import load_artifacts  # noqa: E402
from src.persistence import (  # noqa: E402
    ALLOWED_TRANSITIONS,
    STATUSES,
    add_review,
    get_ticket,
    list_tickets,
    reviews_for_ticket,
    summary,
    ticket_events,
    transition,
)
from src.persistence.models import InvalidTransition  # noqa: E402
from ui.theme import callout, page_header, section  # noqa: E402

page_header(
    "Tickets",
    "Every analyzed record saved for follow-up, with an explicit lifecycle and reviews kept separate "
    "from the model prediction.",
    eyebrow="Operations",
)

stats = summary()
columns = st.columns(4)
columns[0].metric("Total", stats["total"])
columns[1].metric("Active", stats["open"])
columns[2].metric("Flagged", stats["open_needs_review"])
columns[3].metric("Reviewed", stats["reviewed"])

with st.expander("Filters", expanded=True):
    left, middle, right, far = st.columns(4)
    status = left.selectbox("Status", ["all", *STATUSES])
    priority = middle.selectbox("Priority", ["all", "Low", "Medium", "High"])
    review_only = right.checkbox("Only flagged", value=False)
    search = far.text_input("Search text or category")

page_size = 25
if "ticket_page" not in st.session_state:
    st.session_state["ticket_page"] = 0
offset = st.session_state["ticket_page"] * page_size
page = list_tickets(
    limit=page_size,
    offset=offset,
    status=None if status == "all" else status,
    priority=None if priority == "all" else priority,
    needs_review=True if review_only else None,
    search=search or None,
)

if page["total"] == 0:
    st.info("No tickets match. Analyze feedback and choose “Create ticket” to start the queue.")
    st.stop()

section(f"{page['total']} ticket(s)")
table = pd.DataFrame(page["items"])
display = table[
    ["id", "created_at", "status", "priority", "priority_confidence", "needs_review",
     "complaint_type", "suggested_team", "reviewed_at", "feedback_text"]
].copy()
display["priority_confidence"] = (display["priority_confidence"] * 100).round(0).astype(str) + "%"
st.dataframe(display, width="stretch", hide_index=True)

pager = st.columns([1, 1, 3])
if pager[0].button("Previous", disabled=offset == 0):
    st.session_state["ticket_page"] -= 1
    st.rerun()
if pager[1].button("Next", disabled=offset + page_size >= page["total"]):
    st.session_state["ticket_page"] += 1
    st.rerun()
pager[2].caption(
    f"Page {st.session_state['ticket_page'] + 1} of {max(1, -(-page['total'] // page_size))}"
)

section("Ticket detail")
selected = st.selectbox("Ticket", [item["id"] for item in page["items"]],
                        format_func=lambda value: f"#{value}")
ticket = get_ticket(int(selected))
if not ticket:
    st.warning("Ticket not found.")
    st.stop()

left, right = st.columns([1.2, 1])
with left:
    st.markdown(f"**#{ticket['id']}** · status `{ticket['status']}` · created {ticket['created_at']}")
    st.write(ticket["feedback_text"])
    st.caption(
        f"Predicted: {ticket['sentiment']} / {ticket['complaint_type']} / {ticket['priority']} "
        f"({ticket['priority_confidence']:.0%}) · model {ticket['model_version']}"
    )
    if ticket["review_reasons"]:
        st.caption("Review reasons: " + ", ".join(str(reason) for reason in ticket["review_reasons"]))
    st.caption(
        f"Suggested team {ticket['suggested_team']} · target {ticket['suggested_sla_hours']}h (rule-based)"
    )
    st.caption(f"Note: {ticket['note'] or '—'}")

with right:
    st.markdown("**Move status**")
    allowed = sorted(ALLOWED_TRANSITIONS.get(ticket["status"], set()))
    if allowed:
        target = st.selectbox("Next status", allowed)
        actor = st.text_input("Actor", value="streamlit")
        if st.button(f"Move to {target}", width="stretch"):
            try:
                transition(int(selected), target, actor=actor or None)
                st.success(f"Ticket #{selected} moved to {target}.")
                st.rerun()
            except InvalidTransition as exc:
                st.error(str(exc))
    else:
        st.caption("No transitions available.")

section("Human review")
artifacts = load_artifacts()
with st.form("ticket_review"):
    decision = st.radio("Decision", ["Accept prediction", "Correct prediction"], horizontal=True)
    columns = st.columns(3)
    corrected_sentiment = columns[0].selectbox("Sentiment", ["—", "Negative", "Neutral", "Positive"])
    corrected_complaint = columns[1].selectbox("Complaint", ["—", *sorted(artifacts.classes["complaint_type"])])
    corrected_priority = columns[2].selectbox("Priority", ["—", "Low", "Medium", "High"])
    note = st.text_input("Note")
    reviewer = st.text_input("Reviewer")
    submitted = st.form_submit_button("Save review", width="stretch")
if submitted:
    accepted = decision == "Accept prediction"
    add_review(
        int(selected),
        accepted=accepted,
        reviewer=reviewer or None,
        corrected_sentiment=None if accepted or corrected_sentiment == "—" else corrected_sentiment,
        corrected_complaint_type=None if accepted or corrected_complaint == "—" else corrected_complaint,
        corrected_priority=None if accepted or corrected_priority == "—" else corrected_priority,
        note=note or None,
    )
    st.success("Review saved. The original prediction was not modified.")

reviews = reviews_for_ticket(int(selected))
if reviews:
    st.caption("Review history")
    st.dataframe(pd.DataFrame(reviews), width="stretch", hide_index=True)

with st.expander("Lifecycle history"):
    events = ticket_events(int(selected))
    if events:
        st.dataframe(pd.DataFrame(events), width="stretch", hide_index=True)
    else:
        st.caption("No events recorded.")

callout(
    "Reviews are stored in their own table and are never used to retrain automatically. "
    "Feedback text in tickets is customer data: restrict access and set a retention period."
)
