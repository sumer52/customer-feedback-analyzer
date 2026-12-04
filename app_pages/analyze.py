"""Analyze one feedback record."""
from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import (  # noqa: E402
    NOT_PROVIDED,
    add_ticket,
    analyze_text,
    load_artifacts,
    priority_explanation,
    review_threshold,
)


@st.cache_resource
def artifacts():
    return load_artifacts()


st.title("Analyze feedback")
st.caption("Sentiment, complaint category and priority for one customer message, with an explicit review flag.")

try:
    art = artifacts()
except Exception as exc:  # pragma: no cover - environment problem, not logic
    st.error("Model artifacts are missing or incompatible. Follow the setup steps in README.md.")
    st.exception(exc)
    st.stop()

threshold = review_threshold()
defaults = art.defaults

text = st.text_area(
    "Customer feedback",
    height=140,
    placeholder="Example: My order arrived late and the package was damaged.",
    max_chars=5000,
)

with st.expander("Optional context for the priority model", expanded=False):
    st.caption(
        "Priority labels vary for identical wording in this dataset. Optional order context "
        "gives the model more to work with; numeric fields default to training medians."
    )
    left, right = st.columns(2)
    channel = left.selectbox("Channel", [NOT_PROVIDED] + defaults["channels"])
    customer_type = right.selectbox("Customer type", [NOT_PROVIDED] + defaults["customer_types"])
    left, right = st.columns(2)
    order_value = left.number_input(
        "Order value (dataset units)",
        min_value=0.0,
        value=float(defaults["order_value_median"]),
        step=1.0,
        help="Defaults to the training-set median when unknown.",
    )
    days_as_customer = right.number_input(
        "Days as a customer",
        min_value=0,
        value=int(round(defaults["days_as_customer_median"])),
        step=1,
        help="Defaults to the training-set median when unknown.",
    )

if st.button("Analyze feedback", type="primary", use_container_width=True):
    if not text.strip():
        st.warning("Enter a feedback message first.")
    else:
        with st.spinner("Analyzing feedback..."):
            result = analyze_text(
                text,
                channel=channel,
                customer_type=customer_type,
                order_value=order_value,
                days_as_customer=days_as_customer,
            )
        st.subheader("Result")
        columns = st.columns(3)
        for column, label, value, confidence in (
            (columns[0], "Sentiment", result["sentiment"], result["sentiment_confidence"]),
            (columns[1], "Complaint type", result["complaint_type"], result["complaint_type_confidence"]),
            (columns[2], "Priority", result["priority"], result["priority_confidence"]),
        ):
            column.metric(label, value)
            column.caption(f"Confidence {confidence:.0%}")

        if result["needs_review"]:
            st.warning(
                f"Human review recommended — priority confidence {result['priority_confidence']:.0%} "
                f"is below the {threshold:.0%} review threshold. Treat the label as a hint."
            )
        else:
            st.info(
                "Priority confidence is a model estimate, not a guarantee. The target itself is noisy: "
                "97% of feedback texts carry more than one priority label in this dataset."
            )

        routes = st.columns(2)
        routes[0].metric("Suggested team", result["suggested_team"])
        routes[1].metric("Suggested SLA", f"{result['suggested_sla_hours']} h")

        with st.expander("Why this priority? (top contributing terms)"):
            explanation = priority_explanation(
                text,
                channel=channel,
                customer_type=customer_type,
                order_value=order_value,
                days_as_customer=days_as_customer,
            )
            if explanation["contributions"]:
                st.caption(
                    f"Terms pushing the model toward **{explanation['predicted_label']}**. "
                    "Coefficient-based, so it explains the linear model only."
                )
                st.table(explanation["contributions"])
            else:
                st.write("No positive token contributions for the predicted class.")

        with st.expander("Compare priority models"):
            st.write(f"Text-only Logistic Regression: **{result['priority_text_only']}**")
            st.write(f"Text-only Keras ANN: **{result['priority_ann']}**")

        if st.button("Create ticket from this result"):
            ticket_id = add_ticket({**result, "feedback_text": text, "channel": channel, "customer_type": customer_type})
            st.success(f"Ticket #{ticket_id} created. Open the Tickets page to triage it.")
