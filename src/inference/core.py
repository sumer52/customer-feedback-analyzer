"""Single inference implementation shared by the Streamlit app and the API.

Nothing here writes to `models/`. Explanations are computed on demand from the
linear models; review decisions come from `src.inference.policy`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import app_config
from src.explainability.linear import explain_if_possible
from src.inference.policy import load_policy, review_decision
from src.recommendations.routing import route

ROOT = Path(__file__).resolve().parents[2]
MODELS = Path(os.environ.get("FEEDBACK_MODEL_DIR", ROOT / "models"))
REPORTS = ROOT / "reports"

MAX_BATCH_ROWS = 1000
MAX_TEXT_CHARS = 5000
NOT_PROVIDED = "Not provided"
TEXT_ALIASES = ("feedback_text", "feedback", "text", "message", "comment")
CONTEXT_COLUMNS = ["feedback_text", "channel", "customer_type", "order_value", "days_as_customer"]
ANN_CHUNK = 256
MODEL_VERSION = str(app_config().get("model_version", "unknown"))
# TensorFlow adds roughly 70-230 MB RSS in practice (measured here: 198 MB -> 267 MB
# on load, 430 MB after sustained traffic). Set FEEDBACK_ENABLE_ANN=0 on small instances
# (e.g. a free 512 MB container): everything else keeps working, the Keras ANN is
# simply absent from the registry and from prediction output.
ANN_ENABLED = os.environ.get("FEEDBACK_ENABLE_ANN", "1").strip().lower() not in {
    "0", "false", "no", "off"
}

LOGGER = logging.getLogger("feedback_analyzer")

# Explicit outcome of a single analysis. `INVALID_INPUT` is raised as a ValueError,
# `MODEL_UNAVAILABLE` as ModelUnavailable, so callers can map them to UI states.
PREDICTED = "PREDICTED"
REVIEW_REQUIRED = "REVIEW_REQUIRED"
MODEL_UNAVAILABLE = "MODEL_UNAVAILABLE"
INVALID_INPUT = "INVALID_INPUT"


class ModelUnavailable(RuntimeError):
    """Model artifacts are missing, unreadable or incompatible with this code."""

    status = MODEL_UNAVAILABLE


def analyzable_text(text: str | None) -> bool:
    """True when the text holds at least one letter or digit."""
    return any(character.isalnum() for character in str(text or ""))


@dataclass(frozen=True)
class Artifacts:
    models: dict
    classes: dict
    defaults: dict
    review_threshold: float
    model_version: str
    policy: dict


_LOCK = threading.Lock()
_CACHE: Artifacts | None = None
_HASHES: dict[str, str] = {}


def _sha256(path: Path) -> str:
    key = str(path)
    if key in _HASHES:
        return _HASHES[key]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    _HASHES[key] = digest.hexdigest()
    return _HASHES[key]


def load_artifacts() -> Artifacts:
    """Load and cache every model artifact exactly once per process."""
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    with _LOCK:
        if _CACHE is not None:
            return _CACHE
        try:
            return _load_uncached()
        except ModelUnavailable:
            raise
        except Exception as exc:  # missing, corrupted or incompatible artifacts
            LOGGER.error("artifact load failed: %s: %s", type(exc).__name__, exc)
            raise ModelUnavailable(
                f"Model artifacts in {MODELS} are missing or incompatible "
                f"({type(exc).__name__}). Reinstall the saved models or run the training command."
            ) from exc


def _load_uncached() -> Artifacts:
    """Read every artifact once; called with the loader lock held."""
    global _CACHE
    models = {
        "sentiment": joblib.load(MODELS / "sentiment_pipeline.joblib"),
        "complaint_type": joblib.load(MODELS / "complaint_type_pipeline.joblib"),
        "priority_text": joblib.load(MODELS / "priority_pipeline.joblib"),
        "priority_context": joblib.load(MODELS / "priority_context_pipeline.joblib"),
    }
    classes = {
        name: [str(label) for label in model.classes_]
        for name, model in models.items()
        if hasattr(model, "classes_")
    }
    if ANN_ENABLED:
        import tensorflow as tf  # slow, memory-heavy import; only when asked for

        models["priority_ann"] = tf.keras.models.load_model(
            MODELS / "priority_ann.keras", compile=False
        )
        classes["priority_ann"] = json.loads(
            (MODELS / "priority_ann_classes.json").read_text(encoding="utf-8")
        )
    defaults = json.loads(
        (MODELS / "priority_context_defaults.json").read_text(encoding="utf-8")
    )
    policy = load_policy()
    _CACHE = Artifacts(
        models=models,
        classes=classes,
        defaults=defaults,
        review_threshold=policy.probability_threshold,
        model_version=MODEL_VERSION,
        policy=policy.as_dict(),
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
        "model_version": artifacts.model_version,
        "review_policy": artifacts.policy,
        "model_dir": str(MODELS),
        "artifacts": {
            path.name: {"bytes": path.stat().st_size}
            for path in sorted(MODELS.glob("*"))
            if path.is_file()
        },
    }


def model_registry() -> list[dict]:
    """Available model artifacts with task, classes, size, hash and version."""
    artifacts = load_artifacts()
    specs = [
        ("sentiment", "sentiment_pipeline.joblib", "sentiment", "shipped"),
        ("complaint_type", "complaint_type_pipeline.joblib", "complaint_type", "shipped"),
        ("priority_text", "priority_pipeline.joblib", "priority", "shipped (comparison)"),
        ("priority_context", "priority_context_pipeline.joblib", "priority", "shipped (default)"),
        ("priority_ann", "priority_ann.keras", "priority", "shipped (comparison)"),
    ]
    rows = []
    for model_id, filename, task, role in specs:
        path = MODELS / filename
        if model_id not in artifacts.models or not path.exists():
            continue
        rows.append(
            {
                "id": model_id,
                "task": task,
                "role": role,
                "file": str(path.relative_to(ROOT)).replace("\\", "/"),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path)[:16],
                "classes": artifacts.classes.get(model_id, []),
                "version": artifacts.model_version,
            }
        )
    candidates = MODELS / "candidates"
    if candidates.exists():
        for path in sorted(candidates.glob("*.joblib")):
            rows.append(
                {
                    "id": f"candidate:{path.stem}",
                    "task": path.stem.split("_")[0],
                    "role": "candidate (not promoted)",
                    "file": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "bytes": path.stat().st_size,
                    "sha256": _sha256(path)[:16],
                    "classes": [],
                    "version": "candidate",
                }
            )
    return rows


def _top_confidence(proba) -> np.ndarray:
    return np.max(np.asarray(proba), axis=1)


def _probability_records(proba, classes) -> list[dict]:
    proba = np.asarray(proba, dtype=float)
    return [
        {str(label): round(float(value), 6) for label, value in zip(classes, row)}
        for row in proba
    ]


def _ann_priority(texts) -> list[str]:
    if not ANN_ENABLED:
        raise RuntimeError("FEEDBACK_ENABLE_ANN is off, so the Keras ANN is not loaded")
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
    """Deterministic rule-based routing suggestion (explicitly not a model output)."""
    return route(complaint_type, priority)


def analyze_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Add predictions, probabilities, uncertainty, review reasons and routing."""
    if "feedback_text" not in frame.columns:
        raise ValueError("frame must contain a feedback_text column")
    artifacts = load_artifacts()
    prepared = prepare_frame(frame)
    texts = prepared["feedback_text"].tolist()
    result = prepared.copy()

    sentiment_proba = artifacts.models["sentiment"].predict_proba(texts)
    result["sentiment"] = artifacts.models["sentiment"].predict(texts)
    result["sentiment_confidence"] = _top_confidence(sentiment_proba)
    result["sentiment_probabilities"] = _probability_records(
        sentiment_proba, artifacts.classes["sentiment"]
    )

    complaint_proba = artifacts.models["complaint_type"].predict_proba(texts)
    result["complaint_type"] = artifacts.models["complaint_type"].predict(texts)
    result["complaint_type_confidence"] = _top_confidence(complaint_proba)
    result["complaint_type_probabilities"] = _probability_records(
        complaint_proba, artifacts.classes["complaint_type"]
    )

    priority_proba = artifacts.models["priority_context"].predict_proba(prepared)
    result["priority"] = artifacts.models["priority_context"].predict(prepared)
    result["priority_confidence"] = _top_confidence(priority_proba)
    result["priority_probabilities"] = _probability_records(
        priority_proba, artifacts.classes["priority_context"]
    )
    result["priority_text_only"] = artifacts.models["priority_text"].predict(texts)
    if ANN_ENABLED:
        result["priority_ann"] = _ann_priority(texts)

    decisions = [
        review_decision(
            row,
            artifacts.classes["priority_context"],
            channel=channel,
            customer_type=customer_type,
        )
        for row, channel, customer_type in zip(
            priority_proba, prepared["channel"], prepared["customer_type"]
        )
    ]
    result["needs_review"] = [item["needs_review"] for item in decisions]
    result["status"] = [
        REVIEW_REQUIRED if item["needs_review"] else PREDICTED for item in decisions
    ]
    result["review_reasons"] = [",".join(item["review_reasons"]) for item in decisions]
    result["priority_margin"] = [item["priority_margin"] for item in decisions]
    result["high_priority_probability"] = [item["high_priority_probability"] for item in decisions]
    result["model_version"] = artifacts.model_version

    routed = [
        route(complaint, priority)
        for complaint, priority in zip(result["complaint_type"], result["priority"])
    ]
    result["suggested_team"] = [item["team"] for item in routed]
    result["suggested_sla_hours"] = [item["sla_hours"] for item in routed]

    LOGGER.info(
        "analyzed batch rows=%d flagged=%d model_version=%s",
        len(result),
        int(sum(bool(item) for item in result["needs_review"])),
        artifacts.model_version,
    )
    return _coerce_result(result)


def _coerce_result(result: pd.DataFrame) -> pd.DataFrame:
    """Convert NumPy scalars to native Python types; leave dict/list columns alone."""
    coerced = result.copy()
    for column in coerced.columns:
        series = coerced[column]
        if pd.api.types.is_bool_dtype(series):
            coerced[column] = series.astype(bool)
        elif pd.api.types.is_integer_dtype(series):
            coerced[column] = series.astype(int)
        elif pd.api.types.is_float_dtype(series):
            coerced[column] = series.astype(float)
        elif pd.api.types.is_object_dtype(series):
            if series.map(lambda value: isinstance(value, (dict, list))).any():
                continue
            coerced[column] = series.astype(str)
    return coerced


def analyze_text(
    text: str,
    channel: str = NOT_PROVIDED,
    customer_type: str = NOT_PROVIDED,
    order_value: float | None = None,
    days_as_customer: float | None = None,
) -> dict:
    """Analyze one record and return a plain dict with an explicit `status`.

    Raises ValueError for input that holds no letter or digit (INVALID_INPUT) and
    ModelUnavailable when the artifacts cannot be loaded (MODEL_UNAVAILABLE).
    """
    if not analyzable_text(text):
        raise ValueError("feedback text must contain at least one letter or digit")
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


def map_columns(raw: pd.DataFrame, mapping: dict | None = None) -> pd.DataFrame:
    """Map an uploaded frame onto the inference schema, optionally with explicit columns."""
    mapping = mapping or {}
    text_column = mapping.get("feedback_text") or _text_column(raw)
    if text_column is None or text_column not in raw.columns:
        raise ValueError(
            "The CSV needs a feedback text column named one of: "
            + ", ".join(TEXT_ALIASES)
            + ". Columns found: "
            + ", ".join(str(column) for column in raw.columns)
        )
    lowered = {str(column).strip().lower(): column for column in raw.columns}
    frame = pd.DataFrame({"feedback_text": raw[text_column]})
    for column in ("channel", "customer_type", "order_value", "days_as_customer"):
        source = mapping.get(column)
        if source and source in raw.columns:
            frame[column] = raw[source]
        elif column in raw.columns:
            frame[column] = raw[column]
        elif column in lowered:
            frame[column] = raw[lowered[column]]
    frame["feedback_text"] = frame["feedback_text"].fillna("").astype(str).str.strip()
    return frame[frame["feedback_text"] != ""].reset_index(drop=True)


def frame_from_csv(raw: pd.DataFrame, mapping: dict | None = None) -> pd.DataFrame:
    """Backwards-compatible wrapper around `map_columns`."""
    return map_columns(raw, mapping)


def _prepared_row(
    text: str,
    channel: str,
    customer_type: str,
    order_value: float | None,
    days_as_customer: float | None,
) -> pd.DataFrame:
    artifacts = load_artifacts()
    return pd.DataFrame(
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


def priority_explanation(
    text: str,
    channel: str = NOT_PROVIDED,
    customer_type: str = NOT_PROVIDED,
    order_value: float | None = None,
    days_as_customer: float | None = None,
    top_k: int = 8,
) -> dict:
    """Class-specific contributions of the context priority model."""
    artifacts = load_artifacts()
    row = _prepared_row(text, channel, customer_type, order_value, days_as_customer)
    explanation = explain_if_possible(
        artifacts.models["priority_context"], row, top_k=top_k, model_name="priority_context"
    )
    explanation["contributions"] = explanation["positive"]
    return explanation


def explain_target(
    text: str,
    target: str = "sentiment",
    channel: str = NOT_PROVIDED,
    customer_type: str = NOT_PROVIDED,
    order_value: float | None = None,
    days_as_customer: float | None = None,
    top_k: int = 8,
) -> dict:
    """Explain a prediction for sentiment, complaint_type or priority."""
    artifacts = load_artifacts()
    if target == "priority":
        return priority_explanation(
            text, channel, customer_type, order_value, days_as_customer, top_k=top_k
        )
    model_name = "complaint_type" if target in {"complaint", "complaint_type"} else "sentiment"
    return explain_if_possible(
        artifacts.models[model_name], str(text), top_k=top_k, model_name=model_name
    )
