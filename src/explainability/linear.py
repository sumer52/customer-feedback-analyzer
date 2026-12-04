"""Class-specific feature contributions for the linear TF-IDF models.

For a linear model, `x_i * coef[predicted_class, i]` is the contribution of feature i
to that class's score. Positive contributions push toward the predicted class,
negative ones push away. This is an association in the model, **not** a causal
statement about the customer or the product.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DISCLAIMER = (
    "Linear model coefficients on TF-IDF features. Contributions show what pushed the "
    "model's score, not what caused the outcome."
)


def _final_estimator(pipeline):
    step = pipeline[-1] if hasattr(pipeline, "__getitem__") else pipeline
    if not hasattr(step, "coef_"):
        raise TypeError("explanation requires a linear estimator with coef_")
    return step


def _contributions(matrix, classifier, predicted_index: int, names) -> list[tuple[str, float]]:
    row = np.asarray(matrix.todense()).ravel() if hasattr(matrix, "todense") else np.asarray(matrix).ravel()
    weights = row * classifier.coef_[predicted_index]
    order = np.argsort(weights)
    return [(str(names[i]).split("__", 1)[-1], float(weights[i])) for i in order]


def _top(contributions, top_k: int) -> tuple[list[dict], list[dict]]:
    positive = [(name, weight) for name, weight in contributions if weight > 0][::-1][:top_k]
    negative = [(name, weight) for name, weight in contributions if weight < 0][:top_k]
    return (
        [{"feature": name, "weight": round(weight, 6)} for name, weight in positive],
        [{"feature": name, "weight": round(weight, 6)} for name, weight in negative],
    )


def explain_text_pipeline(pipeline, text: str, top_k: int = 8, model_name: str = "model") -> dict:
    """Explain a text-only Pipeline(tfidf -> linear classifier)."""
    vectorizer = pipeline[:-1]
    classifier = _final_estimator(pipeline)
    matrix = vectorizer.transform([str(text)])
    names = vectorizer.get_feature_names_out()
    scores = np.atleast_2d(classifier.decision_function(matrix))[0]
    predicted_index = int(np.argmax(scores))
    positive, negative = _top(_contributions(matrix, classifier, predicted_index, names), top_k)
    return {
        "model": model_name,
        "method": "linear_coefficients",
        "predicted_label": str(classifier.classes_[predicted_index]),
        "positive": positive,
        "negative": negative,
        "disclaimer": DISCLAIMER,
    }


def explain_frame_pipeline(pipeline, row: pd.DataFrame, top_k: int = 8, model_name: str = "model") -> dict:
    """Explain a Pipeline(ColumnTransformer -> linear classifier) on one prepared row."""
    features = pipeline.named_steps["features"]
    classifier = _final_estimator(pipeline)
    matrix = features.transform(row)
    names = features.get_feature_names_out()
    scores = np.atleast_2d(classifier.decision_function(matrix))[0]
    predicted_index = int(np.argmax(scores))
    positive, negative = _top(_contributions(matrix, classifier, predicted_index, names), top_k)
    return {
        "model": model_name,
        "method": "linear_coefficients",
        "predicted_label": str(classifier.classes_[predicted_index]),
        "positive": positive,
        "negative": negative,
        "disclaimer": DISCLAIMER,
    }


def explanation_available(pipeline) -> bool:
    try:
        _final_estimator(pipeline)
        return True
    except (TypeError, IndexError):
        return False


def explain_if_possible(pipeline, inputs, top_k: int = 8, model_name: str = "model") -> dict:
    if not explanation_available(pipeline):
        return {
            "model": model_name,
            "method": "unavailable",
            "predicted_label": None,
            "positive": [],
            "negative": [],
            "disclaimer": "No attribution method is configured for this model type.",
        }
    if isinstance(inputs, pd.DataFrame):
        return explain_frame_pipeline(pipeline, inputs, top_k=top_k, model_name=model_name)
    return explain_text_pipeline(pipeline, str(inputs), top_k=top_k, model_name=model_name)


def report_path() -> Path:
    return Path(__file__).resolve().parents[2] / "reports" / "explainability_examples.json"
