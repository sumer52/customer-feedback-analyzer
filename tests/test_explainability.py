from __future__ import annotations

import joblib
import pandas as pd

from src.explainability.linear import DISCLAIMER, explain_frame_pipeline, explain_text_pipeline

MODELS = __import__("pathlib").Path(__file__).resolve().parents[1] / "models"


def test_text_explanation_matches_the_model_prediction():
    pipeline = joblib.load(MODELS / "sentiment_pipeline.joblib")
    text = "The item arrived broken and the box was crushed."
    explanation = explain_text_pipeline(pipeline, text, model_name="sentiment")

    assert explanation["predicted_label"] == str(pipeline.predict([text])[0])
    assert explanation["method"] == "linear_coefficients"
    assert explanation["positive"], "a confident linear model should have positive contributions"
    assert all(item["weight"] > 0 for item in explanation["positive"])
    assert all(item["weight"] < 0 for item in explanation["negative"])
    assert explanation["disclaimer"] == DISCLAIMER


def test_context_explanation_uses_field_and_token_contributions():
    pipeline = joblib.load(MODELS / "priority_context_pipeline.joblib")
    row = pd.DataFrame(
        [
            {
                "feedback_text": "I was charged twice and nobody replied.",
                "channel": "Email",
                "customer_type": "Loyal",
                "order_value": 120.0,
                "days_as_customer": 900,
            }
        ]
    )
    explanation = explain_frame_pipeline(pipeline, row, model_name="priority_context")
    assert explanation["predicted_label"] in {"Low", "Medium", "High"}
    features = [item["feature"] for item in explanation["positive"] + explanation["negative"]]
    assert features
    assert all("__" not in name for name in features)
