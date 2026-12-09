"""FastAPI service for the Customer Intelligence Platform.

    uvicorn api.main:app --host 127.0.0.1 --port 8000

Set `API_KEY` to require `X-API-Key` on data routes. Feedback text is never logged.
Legacy `/predict` routes are kept as aliases of the `/api/v1` routes.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
from sqlalchemy import text

from src.persistence import repository
from src.persistence.models import STATUSES, InvalidTransition

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import monitoring  # noqa: E402
from src.config import app_version  # noqa: E402
from src.inference import (  # noqa: E402
    MAX_TEXT_CHARS,
    ModelUnavailable,
    analyzable_text,
    analyze_frame,
    analyze_text,
    artifacts_info,
    model_registry,
    review_threshold,
)

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
LOGGER = logging.getLogger("feedback_api")

MAX_BATCH_RECORDS = 200
REPORTS = ROOT / "reports"


class FeedbackIn(BaseModel):
    text: str = Field(min_length=1, max_length=MAX_TEXT_CHARS)
    channel: str | None = Field(default=None, max_length=64)
    customer_type: str | None = Field(default=None, max_length=64)
    order_value: float | None = Field(default=None, ge=0)
    days_as_customer: float | None = Field(default=None, ge=0)

    @field_validator("text")
    @classmethod
    def text_not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("text must not be blank")
        if not analyzable_text(value):
            raise ValueError("text must contain at least one letter or digit")
        return value

    @field_validator("channel", "customer_type")
    @classmethod
    def strip_optional(cls, value: str | None) -> str | None:
        return value.strip() if isinstance(value, str) else value


class BatchIn(BaseModel):
    records: list[FeedbackIn] = Field(min_length=1, max_length=MAX_BATCH_RECORDS)


class TicketPatch(BaseModel):
    status: str | None = Field(default=None)
    note: str | None = Field(default=None, max_length=2000)
    corrected_priority: str | None = Field(default=None, pattern="^(Low|Medium|High)$")

    @field_validator("status")
    @classmethod
    def known_status(cls, value: str | None) -> str | None:
        if value is not None and value not in STATUSES:
            raise ValueError(f"status must be one of {list(STATUSES)}")
        return value


class ReviewIn(BaseModel):
    accepted: bool
    reviewer: str | None = Field(default=None, max_length=120)
    corrected_sentiment: str | None = Field(default=None, pattern="^(Negative|Neutral|Positive)$")
    corrected_complaint_type: str | None = Field(default=None, max_length=64)
    corrected_priority: str | None = Field(default=None, pattern="^(Low|Medium|High)$")
    note: str | None = Field(default=None, max_length=2000)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _read_report(name: str) -> dict | None:
    path = REPORTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@asynccontextmanager
async def lifespan(_: FastAPI):
    repository.init_db()
    LOGGER.info(
        "artifacts loaded model_version=%s review_threshold=%.3f",
        artifacts_info()["model_version"],
        review_threshold(),
    )
    yield


app = FastAPI(
    title="Customer Intelligence Platform API",
    version=app_version(),
    lifespan=lifespan,
    description=(
        "Triage assistance for e-commerce feedback. Priority is label-noise limited on this "
        "dataset; low-confidence records are flagged for human review. See /api/v1/models."
    ),
)

_allowed_origins = [origin.strip() for origin in os.environ.get("ALLOWED_ORIGINS", "").split(",") if origin.strip()]
if _allowed_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_origins,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type", "X-API-Key", "X-Request-ID"],
    )


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000
    monitoring.record_request(request.url.path, response.status_code, elapsed_ms)
    # Never log the request body: it contains raw customer feedback.
    LOGGER.info(
        "request_id=%s method=%s path=%s status=%s duration_ms=%.1f",
        request_id,
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    """Return field errors without echoing the submitted text (privacy)."""
    details = [
        {"loc": list(error.get("loc", [])), "msg": error.get("msg", ""), "type": error.get("type", "")}
        for error in exc.errors()
    ]
    return JSONResponse(status_code=422, content={"error": "validation_error", "details": details})


@app.exception_handler(ModelUnavailable)
async def model_unavailable_handler(request: Request, exc: ModelUnavailable):
    """Artifacts are absent or incompatible: report it as a service state, not a crash."""
    LOGGER.error("model unavailable: %s", exc)
    return JSONResponse(
        status_code=503,
        content={"error": "model_unavailable", "detail": str(exc)},
    )


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, exc: HTTPException):
    code = {401: "unauthorized", 404: "not_found", 409: "invalid_transition"}.get(
        exc.status_code, "error"
    )
    return JSONResponse(status_code=exc.status_code, content={"error": code, "detail": exc.detail})


def _prediction(record: FeedbackIn) -> dict:
    return analyze_text(
        record.text,
        channel=record.channel or "Not provided",
        customer_type=record.customer_type or "Not provided",
        order_value=record.order_value,
        days_as_customer=record.days_as_customer,
    )


# ---------------------------------------------------------------- health/models
@app.get("/health", tags=["health"])
def health() -> dict:
    info = artifacts_info()
    return {
        "status": "ok",
        "version": app_version(),
        "models": info["models_loaded"],
        "model_version": info["model_version"],
        "review_threshold": info["review_threshold"],
        "batch_limit": MAX_BATCH_RECORDS,
        "max_text_chars": MAX_TEXT_CHARS,
    }


@app.get("/ready", tags=["health"])
def ready() -> dict:
    """Readiness: artifacts loaded and the database answers a query."""
    try:
        with repository.session_scope() as session:
            session.execute(text("SELECT 1"))
        artifacts_info()
    except Exception as exc:  # pragma: no cover - infrastructure failure
        LOGGER.error("readiness failed: %s", type(exc).__name__)
        raise HTTPException(status_code=503, detail="dependencies not ready") from exc
    return {"status": "ready"}


@app.get("/api/v1/metrics", tags=["health"], dependencies=[Depends(require_api_key)])
def metrics() -> dict:
    """Privacy-safe operational metrics for this worker process."""
    return monitoring.snapshot()


@app.get("/api/v1/models", tags=["models"])
def models() -> dict:
    return {
        "default": "priority_context",
        "review_policy": artifacts_info()["review_policy"],
        "models": model_registry(),
    }


@app.get("/model-card", tags=["models"], include_in_schema=False)
def model_card() -> dict:
    v2 = _read_report("eval_v2.json")
    benchmark = _read_report("nlp_benchmark_v2.json")
    card = {
        "name": "Customer feedback sentiment / complaint / priority models",
        "version": app_version(),
        "intended_use": [
            "Triage assistance for English e-commerce feedback in this dataset's domain.",
            "Not for automated refund, escalation or customer-standing decisions.",
        ],
        "review_threshold": review_threshold(),
        "metrics": None,
        "priority_ceiling": None,
        "paraphrase_probe": None,
        "limitations": [
            "Priority labels are noisy: 97.2% of unique texts carry more than one priority label.",
            "The holdout remains template-saturated; paraphrase performance is much lower.",
            "Transformer candidates were not evaluated on this machine (no torch, limited disk).",
        ],
    }
    if v2:
        card["metrics"] = {
            name: {"accuracy": value["accuracy"], "macro_f1": value["f1_macro"], "ece": value["ece_10_bins"]}
            for name, value in v2["models"].items()
        }
        card["priority_ceiling"] = v2["ceiling"]["priority"]
        card["leakage_check"] = v2["leakage_check"]
    if benchmark:
        card["paraphrase_probe"] = {
            name: value["accuracy"] for name, value in benchmark["paraphrase_probe"]["models"].items()
        }
    return card


# ------------------------------------------------------------------- prediction
@app.post("/api/v1/predict", tags=["prediction"], dependencies=[Depends(require_api_key)])
def predict(record: FeedbackIn) -> dict:
    prediction = _prediction(record)
    monitoring.record_predictions([prediction])
    return {"prediction": prediction, "model_version": artifacts_info()["model_version"]}


@app.post("/api/v1/predict/batch", tags=["prediction"], dependencies=[Depends(require_api_key)])
def predict_batch(batch: BatchIn) -> dict:
    frame = pd.DataFrame(
        [
            {
                "feedback_text": record.text,
                "channel": record.channel,
                "customer_type": record.customer_type,
                "order_value": record.order_value,
                "days_as_customer": record.days_as_customer,
            }
            for record in batch.records
        ]
    )
    results = analyze_frame(frame)
    records = results.to_dict(orient="records")
    monitoring.record_predictions(records)
    return {"count": len(results), "predictions": records}


# ---------------------------------------------------------------------- tickets
@app.post("/api/v1/tickets", status_code=201, tags=["tickets"], dependencies=[Depends(require_api_key)])
def create_ticket(record: FeedbackIn) -> dict:
    prediction = _prediction(record)
    ticket = repository.create_ticket(
        {**prediction, "feedback_text": record.text}, actor="api"
    )
    return ticket


@app.get("/api/v1/tickets", tags=["tickets"], dependencies=[Depends(require_api_key)])
def get_tickets(
    limit: int = 50,
    offset: int = 0,
    status: str | None = None,
    priority: str | None = None,
    needs_review: bool | None = None,
    search: str | None = None,
) -> dict:
    if not 1 <= limit <= 200:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 200")
    if offset < 0:
        raise HTTPException(status_code=422, detail="offset must be non-negative")
    try:
        return repository.list_tickets(
            limit=limit,
            offset=offset,
            status=status,
            priority=priority,
            needs_review=needs_review,
            search=search,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/v1/tickets/{ticket_id}", tags=["tickets"], dependencies=[Depends(require_api_key)])
def get_ticket(ticket_id: int) -> dict:
    ticket = repository.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return {
        "ticket": ticket,
        "events": repository.ticket_events(ticket_id),
        "reviews": repository.reviews_for_ticket(ticket_id),
    }


@app.patch("/api/v1/tickets/{ticket_id}", tags=["tickets"], dependencies=[Depends(require_api_key)])
def patch_ticket(ticket_id: int, patch: TicketPatch) -> dict:
    if repository.get_ticket(ticket_id) is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    updated = None
    if patch.status is not None:
        try:
            updated = repository.transition(ticket_id, patch.status, actor="api", note=patch.note)
        except InvalidTransition as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    if patch.note is not None or patch.corrected_priority is not None:
        updated = repository.update_fields(
            ticket_id, note=patch.note, corrected_priority=patch.corrected_priority
        ) or updated
    if updated is None:
        raise HTTPException(status_code=422, detail="no mutable fields supplied")
    return updated


@app.post(
    "/api/v1/tickets/{ticket_id}/review", tags=["tickets"], dependencies=[Depends(require_api_key)]
)
def review_ticket(ticket_id: int, review: ReviewIn) -> dict:
    stored = repository.add_review(
        ticket_id,
        accepted=review.accepted,
        reviewer=review.reviewer,
        corrected_sentiment=review.corrected_sentiment,
        corrected_complaint_type=review.corrected_complaint_type,
        corrected_priority=review.corrected_priority,
        note=review.note,
    )
    if stored is None:
        raise HTTPException(status_code=404, detail="Ticket not found")
    return stored


# --------------------------------------------------------- legacy aliases (v0)
@app.post("/predict", tags=["legacy"], include_in_schema=False, dependencies=[Depends(require_api_key)])
def legacy_predict(record: FeedbackIn) -> dict:
    return predict(record)


@app.post("/predict/batch", tags=["legacy"], include_in_schema=False, dependencies=[Depends(require_api_key)])
def legacy_predict_batch(batch: BatchIn) -> dict:
    return predict_batch(batch)
