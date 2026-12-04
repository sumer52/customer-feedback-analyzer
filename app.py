"""Streamlit app: analyze one customer feedback record."""
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

st.set_page_config(page_title="Customer Feedback Analyzer", page_icon="📊", layout="centered")
st.title("Customer Feedback Analyzer")
st.caption("One feedback record → sentiment, complaint category, and priority")

@st.cache_resource
def load_models():
    return {
        "sentiment": joblib.load(MODELS / "sentiment_pipeline.joblib"),
        "complaint_type": joblib.load(MODELS / "complaint_type_pipeline.joblib"),
        "priority_text": joblib.load(MODELS / "priority_pipeline.joblib"),
        "priority_context": joblib.load(MODELS / "priority_context_pipeline.joblib"),
        "priority_ann": tf.keras.models.load_model(MODELS / "priority_ann.keras", compile=False),
        "priority_classes": json.loads((MODELS / "priority_ann_classes.json").read_text(encoding="utf-8")),
        "context_defaults": json.loads((MODELS / "priority_context_defaults.json").read_text(encoding="utf-8")),
    }

try:
    models = load_models()
except Exception as exc:
    st.error("Trained model files are missing or incompatible. Follow the setup steps in README.md.")
    st.exception(exc)
    st.stop()

defaults = models["context_defaults"]
text = st.text_area("Customer feedback", height=150,
    placeholder="Example: My order arrived late and the package was damaged.")
with st.expander("Optional details for priority prediction", expanded=True):
    st.caption("Priority labels vary for identical feedback wording in this dataset. These optional fields provide additional context; numeric fields start at training medians.")
    c1, c2 = st.columns(2)
    channel = c1.selectbox("Channel", ["Not provided"] + defaults["channels"])
    customer_type = c2.selectbox("Customer type", ["Not provided"] + defaults["customer_types"])
    c3, c4 = st.columns(2)
    order_value = c3.number_input("Order value (dataset units)", min_value=0.0,
        value=float(defaults["order_value_median"]), step=1.0,
        help="Defaults to the training-set median when not known.")
    days_as_customer = c4.number_input("Days as a customer", min_value=0,
        value=int(round(defaults["days_as_customer_median"])), step=1,
        help="Defaults to the training-set median when not known.")

if st.button("Analyze feedback", type="primary", use_container_width=True):
    if not text.strip():
        st.warning("Enter a feedback message first.")
    else:
        row = pd.DataFrame([{
            "feedback_text": text,
            "channel": channel,
            "customer_type": customer_type,
            "order_value": float(order_value),
            "days_as_customer": float(days_as_customer),
        }])
        sentiment_model = models["sentiment"]
        complaint_model = models["complaint_type"]
        priority_context_model = models["priority_context"]
        sentiment = sentiment_model.predict([text])[0]
        complaint = complaint_model.predict([text])[0]
        priority = priority_context_model.predict(row)[0]
        sentiment_conf = float(np.max(sentiment_model.predict_proba([text])[0]))
        complaint_conf = float(np.max(complaint_model.predict_proba([text])[0]))
        priority_conf = float(np.max(priority_context_model.predict_proba(row)[0]))
        st.subheader("Analysis result")
        cols = st.columns(3)
        for col, label, value, confidence in [
            (cols[0], "Sentiment", sentiment, sentiment_conf),
            (cols[1], "Complaint type", complaint, complaint_conf),
            (cols[2], "Priority", priority, priority_conf),
        ]:
            col.metric(label, value)
            col.caption(f"Confidence: {confidence:.0%}")
        if priority_conf < 0.60:
            st.warning(
                "Human review recommended: the priority prediction has low confidence. "
                "Check the feedback and customer context before acting."
            )
        else:
            st.caption("Priority confidence is a model estimate, not a guarantee. Review urgent cases before acting.")
        with st.expander("Compare priority models"):
            text_priority = models["priority_text"].predict([text])[0]
            ann_probs = models["priority_ann"].predict(np.asarray([text], dtype=object), verbose=0)[0]
            ann_priority = models["priority_classes"][int(np.argmax(ann_probs))]
            st.write(f"Text-only Logistic Regression: **{text_priority}**")
            st.write(f"Text-only Keras ANN: **{ann_priority}**")
        with st.expander("How to interpret confidence"):
            st.write("Confidence is the model's largest class probability. It is not a guarantee of correctness; review high-impact cases with a person.")
