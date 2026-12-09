"""Single feedback: predictions, uncertainty, explanation, routing and review."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import (  # noqa: E402
    NOT_PROVIDED,
    add_ticket,
    analyzable_text,
    analyze_text,
    explain_target,
    load_artifacts,
    load_policy,
)
from src.persistence import add_review  # noqa: E402
from ui.theme import badge, callout, page_header, section, suggestion_note  # noqa: E402

REASON_LABELS = {
    "low_confidence": "Priority probability below the review threshold",
    "ambiguous_margin": "Top-two priority probabilities are close",
    "possible_high_priority": "High priority is plausible but was not predicted",
    "missing_context": "Order/channel context is missing",
}


@st.cache_resource
def artifacts():
    return load_artifacts()


page_header(
    "Single feedback",
    "One customer message through the shipped models, with probabilities, an explanation and an explicit "
    "human-review decision.",
    eyebrow="Workspace",
)

try:
    art = artifacts()
except Exception as exc:  # pragma: no cover - environment failure
    st.error("Model artifacts are missing or incompatible. Follow the setup steps in README.md.")
    st.exception(exc)
    st.stop()

policy = load_policy()
defaults = art.defaults

with st.form("analyze_form"):
    text = st.text_area(
        "Customer feedback",
        height=140,
        max_chars=5000,
        placeholder="Example: My order arrived late and the package was damaged.",
    )
    with st.expander("Optional context for the priority model", expanded=False):
        left, right = st.columns(2)
        channel = left.selectbox("Channel", [NOT_PROVIDED] + defaults["channels"])
        customer_type = right.selectbox("Customer type", [NOT_PROVIDED] + defaults["customer_types"])
        left, right = st.columns(2)
        order_value = left.number_input(
            "Order value (dataset units)", min_value=0.0,
            value=float(defaults["order_value_median"]), step=1.0,
        )
        days_as_customer = right.number_input(
            "Days as a customer", min_value=0,
            value=int(round(defaults["days_as_customer_median"])), step=1,
        )
    submitted = st.form_submit_button("Analyze feedback", type="primary", width="stretch")

if submitted:
    if not text.strip():
        st.warning("Enter a feedback message first.")
    elif not analyzable_text(text):
        st.warning("The message needs at least one letter or digit.")
    else:
        with st.spinner("Running models..."):
            st.session_state["analysis"] = analyze_text(
                text,
                channel=channel,
                customer_type=customer_type,
                order_value=order_value,
                days_as_customer=days_as_customer,
            )
            st.session_state["analysis_text"] = text
            st.session_state["analysis_context"] = {
                "channel": channel,
                "customer_type": customer_type,
                "order_value": order_value,
                "days_as_customer": days_as_customer,
            }
            st.session_state.pop("analysis_ticket", None)

result = st.session_state.get("analysis")
if not result:
    callout(
        "The priority model is noise-limited on this dataset (97% of texts carry more than one label). "
        "Treat the label as a triage hint and read the review reasons before acting."
    )
    st.stop()

section("Prediction")
cards = st.columns(3)
for column, label, value, confidence in (
    (cards[0], "Sentiment", result["sentiment"], result["sentiment_confidence"]),
    (cards[1], "Complaint type", result["complaint_type"], result["complaint_type_confidence"]),
    (cards[2], "Priority", result["priority"], result["priority_confidence"]),
):
    column.metric(label, value)
    column.caption(f"Confidence {confidence:.0%}")

if result["needs_review"]:
    raw_reasons = result["review_reasons"]
    if isinstance(raw_reasons, str):
        raw_reasons = [item for item in raw_reasons.split(",") if item]
    reasons = [REASON_LABELS.get(reason, reason) for reason in raw_reasons]
    callout(
        "<strong>Human review recommended.</strong><br>"
        + "<br>".join(f"· {reason}" for reason in reasons),
        tone="warn",
    )
else:
    callout(
        "No review rule triggered. This is not a correctness guarantee — priority is noisy and "
        "confidence is a model probability."
    )

st.markdown(
    badge(f"margin {result['priority_margin']:.3f}", "neutral")
    + badge(f"P(High) {result['high_priority_probability']:.2f}", "info")
    + badge(f"model {result['model_version']}", "neutral"),
    unsafe_allow_html=True,
)

section("Probability distribution")
tabs = st.tabs(["Priority", "Sentiment", "Complaint type"])
for tab, key in zip(tabs, ("priority_probabilities", "sentiment_probabilities", "complaint_type_probabilities")):
    with tab:
        distribution = pd.Series(result[key]).sort_values(ascending=False)
        st.bar_chart(distribution)
        st.dataframe(
            pd.DataFrame({"Class": distribution.index, "Probability": distribution.round(4).values}),
            width="stretch",
            hide_index=True,
        )

section("Suggested routing")
left, right = st.columns(2)
left.metric("Team (rule-based)", result["suggested_team"])
right.metric("Response target", f"{result['suggested_sla_hours']} h")
suggestion_note(
    "Derived from the predicted complaint category and priority by a fixed rule table — "
    "not a learned routing model."
)

section("Explanation")
target = st.selectbox(
    "Explain which prediction?",
    ["priority", "sentiment", "complaint_type"],
    format_func=lambda value: {"priority": "Priority", "sentiment": "Sentiment",
                               "complaint_type": "Complaint type"}[value],
)
context = st.session_state.get("analysis_context", {})
explanation = explain_target(
    st.session_state.get("analysis_text", ""),
    target=target,
    channel=context.get("channel", NOT_PROVIDED),
    customer_type=context.get("customer_type", NOT_PROVIDED),
    order_value=context.get("order_value"),
    days_as_customer=context.get("days_as_customer"),
)
if explanation["positive"] or explanation["negative"]:
    st.caption(
        f"Predicted **{explanation['predicted_label']}**. Feature contributions from linear "
        "coefficients; they show what moved the score, not what caused the outcome."
    )
    left, right = st.columns(2)
    with left:
        st.markdown("**Pushes toward the prediction**")
        st.dataframe(pd.DataFrame(explanation["positive"]), width="stretch", hide_index=True)
    with right:
        st.markdown("**Pushes away**")
        st.dataframe(pd.DataFrame(explanation["negative"]), width="stretch", hide_index=True)
    st.caption(explanation["disclaimer"])
else:
    st.info("No linear attribution is available for this model.")

section("Act on this result")
left, right = st.columns(2)
with left:
    if st.button("Create ticket", width="stretch"):
        ticket_id = add_ticket(
            {**result, "feedback_text": st.session_state.get("analysis_text", "")},
            actor="streamlit",
        )
        st.session_state["analysis_ticket"] = ticket_id
        st.success(f"Ticket #{ticket_id} created in the review queue.")
with right:
    st.caption(f"Review threshold {policy.probability_threshold:.3f} · margin {policy.margin_threshold:.3f}")

ticket_id = st.session_state.get("analysis_ticket")
if ticket_id:
    with st.form("review_form"):
        decision = st.radio("Review decision", ["Accept prediction", "Correct prediction"], horizontal=True)
        columns = st.columns(3)
        corrected_sentiment = columns[0].selectbox(
            "Correct sentiment", ["—", "Negative", "Neutral", "Positive"]
        )
        corrected_complaint = columns[1].selectbox(
            "Correct complaint", ["—", *sorted(art.classes["complaint_type"])]
        )
        corrected_priority = columns[2].selectbox("Correct priority", ["—", "Low", "Medium", "High"])
        note = st.text_input("Reviewer note")
        reviewer = st.text_input("Reviewer", value="")
        if st.form_submit_button("Save review", width="stretch"):
            accepted = decision == "Accept prediction"
            add_review(
                ticket_id,
                accepted=accepted,
                reviewer=reviewer or None,
                corrected_sentiment=None if accepted or corrected_sentiment == "—" else corrected_sentiment,
                corrected_complaint_type=None if accepted or corrected_complaint == "—" else corrected_complaint,
                corrected_priority=None if accepted or corrected_priority == "—" else corrected_priority,
                note=note or None,
            )
            st.success("Review stored separately from the original prediction.")
            st.caption("Corrections are never used to retrain automatically.")
