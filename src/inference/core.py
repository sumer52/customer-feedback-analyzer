"""Single inference implementation shared by the Streamlit app and the API.

Keeping this logic in one place is what stops the UI and the service from drifting
apart. Nothing here writes to `models/`.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MODELS = Path(os.environ.get("FEEDBACK_MODEL_DIR", ROOT / "models"))
REPORTS = ROOT / "reports"

MAX_BATCH_ROWS = 1000
MAX_TEXT_CHARS = 5000
NOT_PROVIDED = "Not provided"
TEXT_ALIASES = ("feedback_text", "feedback", "text", "message", "comment")
CONTEXT_COLUMNS = ["feedback_text", "channel", "customer_type", "order_value", "days_as_customer"]
ANN_CHUNK = 256

ROUTING = {
    "Billing": "Billing Operations",
    "Customer Service": "Customer Support",
    "Delivery": "Logistics",
    "Packaging": "Fulfilment",
    "Pricing": "Commercial / Pricing",
    "Product Quality": "Quality Assurance",
    "Returns & Refunds": "Returns Desk",
    "Technical Issue": "Engineering",
}
SLA_HOURS = {"High": 4, "Medium": 24, "Low": 72}

LOGGER = logging.getLogger("feedback_analyzer")


@dataclass(frozen=True)
class Artifacts:
    models: dict
    classes: dict
    defaults: dict
    review_threshold: float


_LOCK = threading.Lock()
_CACHE: Artifacts | None = None


def _default_review_threshold() -> float:
    """Use the coverage-derived v2 threshold when the evaluation report exists."""
    override = os.environ.get("FEEDBACK_REVIEW_THRESHOLD")
    if override:
        return float(override)
    report = REPORTS / "eval_v2.json"
    if report.exists():
        try:
            value = json.loads(report.read_text(encoding="utf-8"))["review_threshold"]["threshold"]
            if 0.0 < float(value) < 1.0:
                return float(value)
        except (KeyError, ValueError, TypeError):
            pass
    return 0.60


def load_artifacts() -> Artifacts:
    """Load and cache every model artifact exactly once per process."""
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    with _LOCK:
        if _CACHE is not None:
            return _CACHE
        import tensorflow as tf  # slow import, so it stays inside the loader

        models = {
            "sentiment": joblib.load(MODELS / "sentiment_pipeline.joblib"),
            "complaint_type": joblib.load(MODELS / "complaint_type_pipeline.joblib"),
            "priority_text": joblib.load(MODELS / "priority_pipeline.joblib"),
            "priority_context": joblib.load(MODELS / "priority_context_pipeline.joblib"),
            "priority_ann": tf.keras.models.load_model(
                MODELS / "priority_ann.keras", compile=False
            ),
        }
        classes = {
            name: [str(label) for label in model.classes_]
            for name, model in models.items()
            if hasattr(model, "classes_")
        }
        classes["priority_ann"] = json.loads(
            (MODELS / "priority_ann_classes.json").read_text(encoding="utf-8")
        )
        defaults = json.loads(
            (MODELS / "priority_context_defaults.json").read_text(encoding="utf-8")
        )
        _CACHE = Artifacts(
            models=models,
            classes=classes,
            defaults=defaults,
            review_threshold=_default_review_threshold(),
        )
        return _CACHE


def review_threshold() -> float:
    return load_artifacts().review_threshold


def artifacts_info() -> dict:
    """Non-sensitive description of the loaded artifacts (safe for /health)."""
    artifacts = load_artifacts()
    return {
        "models_loaded": sorted(artifacts.models),
        "classes": artifacts.classes,
        "review_threshold": artifacts.review_threshold,
        "model_dir": str(MODELS),
        "artifacts": {
            path.name: {"bytes": path.stat().st_size}
            for path in sorted(MODELS.glob("*"))
            if path.is_file()
        },
    }


def _top_confidence(proba) -> np.ndarray:
    return np.max(np.asarray(proba), axis=1)


def _ann_priority(texts) -> list[str]:
    artifacts = load_artifacts()
    labels: list[str] = []
    for start in range(0, len(texts), ANN_CHUNK):
        chunk = np.asarray(texts[start:start + ANN_CHUNK], dtype=object)
        proba = artifacts.models["priority_ann"].predict(chunk, verbose=0)
        labels.extend(
            artifacts.classes["priority_ann"][int(index)] for index in np.argmax(proba, axis=1)
        )
    return labels


def suggest_routing(complaint_type: str, priority: str) -> dict:
    """Deterministic routing/SLA suggestion, presented as a suggestion not a decision."""
    return {
        "team": ROUTING.get(str(complaint_type), "Customer Support"),
        "sla_hours": SLA_HOURS.get(str(priority), 24),
    }


def analyze_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Add predictions, confidences, review flag and routing to a feedback frame."""
    if "feedback_text" not in frame.columns:
        raise ValueError("frame must contain a feedback_text column")
    artifacts = load_artifacts()
    prepared = prepare_frame(frame)
    texts = prepared["feedback_text"].tolist()
    result = prepared.copy()

    result["sentiment"] = artifacts.models["sentiment"].predict(texts)
    result["sentiment_confidence"] = _top_confidence(
        artifacts.models["sentiment"].predict_proba(texts)
    )
    result["complaint_type"] = artifacts.models["complaint_type"].predict(texts)
    result["complaint_type_confidence"] = _top_confidence(
        artifacts.models["complaint_type"].predict_proba(texts)
    )
    result["priority"] = artifacts.models["priority_context"].predict(prepared)
    result["priority_confidence"] = _top_confidence(
        artifacts.models["priority_context"].predict_proba(prepared)
    )
    result["priority_text_only"] = artifacts.models["priority_text"].predict(texts)
    result["priority_ann"] = _ann_priority(texts)
    result["needs_review"] = result["priority_confidence"] < artifacts.review_threshold
    routing = [
        suggest_routing(complaint, priority)
        for complaint, priority in zip(result["complaint_type"], result["priority"])
    ]
    result["suggested_team"] = [item["team"] for item in routing]
    result["suggested_sla_hours"] = [item["sla_hours"] for item in routing]
    LOGGER.info(
        "analyzed batch rows=%d flagged=%d", len(result), int(result["needs_review"].sum())
    )
    return _coerce_result(result)


def _coerce_result(result: pd.DataFrame) -> pd.DataFrame:
    """Convert NumPy scalars to native Python types so the API can serialise them."""
    coerced = result.copy()
    for column in coerced.columns:
        series = coerced[column]
        if pd.api.types.is_bool_dtype(series):
            coerced[column] = series.astype(bool)
        elif pd.api.types.is_integer_dtype(series):
            coerced[column] = series.astype(int)
        elif pd.api.types.is_float_dtype(series):
            coerced[column] = series.astype(float)
        else:
            coerced[column] = series.astype(str)
    return coerced


def analyze_text(
    text: str,
    channel: str = NOT_PROVIDED,
    customer_type: str = NOT_PROVIDED,
    order_value: float | None = None,
    days_as_customer: float | None = None,
) -> dict:
    """Analyze one record and return a plain dict."""
    artifacts = load_artifacts()
    frame = pd.DataFrame(
        [
            {
                "feedback_text": str(text),
                "channel": channel or NOT_PROVIDED,
                "customer_type": customer_type or NOT_PROVIDED,
                "order_value": artifacts.defaults["order_value_median"]
                if order_value is None
                else float(order_value),
                "days_as_customer": artifacts.defaults["days_as_customer_median"]
                if days_as_customer is None
                else float(days_as_customer),
            }
        ]
    )
    return analyze_frame(frame).iloc[0].to_dict()


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Coerce arbitrary input into the columns and dtypes the pipelines expect."""
    artifacts = load_artifacts()
    count = len(frame)
    prepared = pd.DataFrame(
        {
            "feedback_text": _text_values(frame["feedback_text"], "", count),
            "channel": _text_values(
                frame["channel"] if "channel" in frame else None, NOT_PROVIDED, count
            ),
            "customer_type": _text_values(
                frame["customer_type"] if "customer_type" in frame else None, NOT_PROVIDED, count
            ),
            "order_value": _numeric_values(
                frame["order_value"] if "order_value" in frame else None,
                artifacts.defaults["order_value_median"],
                count,
            ),
            "days_as_customer": _numeric_values(
                frame["days_as_customer"] if "days_as_customer" in frame else None,
                artifacts.defaults["days_as_customer_median"],
                count,
            ),
        }
    )
    prepared["feedback_text"] = prepared["feedback_text"].str.slice(0, MAX_TEXT_CHARS)
    return prepared


def _text_values(series, default: str, count: int) -> list[str]:
    if series is None:
        return [default] * count
    filled = series.fillna(default).astype(str).str.strip()
    return filled.replace("", default).tolist()


def _numeric_values(series, default: float, count: int) -> list[float]:
    if series is None:
        return [float(default)] * count
    numbers = pd.to_numeric(series, errors="coerce").fillna(float(default))
    return numbers.astype(float).tolist()


def frame_from_lines(text: str) -> pd.DataFrame:
    """One feedback message per non-empty line."""
    texts = [line.strip() for line in str(text).splitlines() if line.strip()]
    return pd.DataFrame({"feedback_text": texts})


def _text_column(raw: pd.DataFrame):
    for column in raw.columns:
        if str(column).strip().lower() in TEXT_ALIASES:
            return column
    return None


def frame_from_csv(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate an uploaded CSV and map its columns onto the inference schema."""
    text_column = _text_column(raw)
    if text_column is None:
        raise ValueError(
            "The CSV needs a feedback text column named one of: "
            + ", ".join(TEXT_ALIASES)
            + ". Columns found: "
            + ", ".join(str(column) for column in raw.columns)
        )
    columns = {str(column).strip().lower(): column for column in raw.columns}
    frame = pd.DataFrame({"feedback_text": raw[text_column]})
    for column in ("channel", "customer_type", "order_value", "days_as_customer"):
        if column in columns:
            frame[column] = raw[columns[column]]
    frame["feedback_text"] = frame["feedback_text"].fillna("").astype(str).str.strip()
    return frame[frame["feedback_text"] != ""].reset_index(drop=True)


def priority_explanation(
    text: str,
    channel: str = NOT_PROVIDED,
    customer_type: str = NOT_PROVIDED,
    order_value: float | None = None,
    days_as_customer: float | None = None,
    top_k: int = 8,
) -> dict:
    """Top positive token/field contributions of the context model for its own prediction."""
    artifacts = load_artifacts()
    row = pd.DataFrame(
        [
            {
                "feedback_text": str(text),
                "channel": channel or NOT_PROVIDED,
                "customer_type": customer_type or NOT_PROVIDED,
                "order_value": artifacts.defaults["order_value_median"]
                if order_value is None
                else float(order_value),
                "days_as_customer": artifacts.defaults["days_as_customer_median"]
                if days_as_customer is None
                else float(days_as_customer),
            }
        ]
    )
    pipeline = artifacts.models["priority_context"]
    features = pipeline.named_steps["features"]
    classifier = pipeline.named_steps["classifier"]
    matrix = features.transform(row)
    scores = classifier.decision_function(matrix)
    scores = np.atleast_2d(scores)[0]
    predicted = int(np.argmax(scores))
    contributions = np.asarray(matrix.toarray())[0] * classifier.coef_[predicted]
    names = features.get_feature_names_out()
    order = np.argsort(contributions)[::-1][:top_k]
    return {
        "predicted_label": str(classifier.classes_[predicted]),
        "contributions": [
            {
                "feature": str(names[i]).split("__", 1)[-1],
                "weight": float(contributions[i]),
            }
            for i in order
            if contributions[i] > 0
        ],
    }
