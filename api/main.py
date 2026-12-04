"""FastAPI service for the Customer Intelligence Platform.

Run locally:

    uvicorn api.main:app --reload --host 127.0.0.1 --port 8000

Set `API_KEY` to require an `X-API-Key` header. Feedback text is never logged.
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
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import (  # noqa: E402
    MAX_BATCH_ROWS,
    MAX_TEXT_CHARS,
    add_ticket,
    analyze_frame,
    analyze_text,
    artifacts_info,
    list_tickets,
    load_artifacts,
    review_threshold,
    ticket_summary,
    update_ticket,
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
        return value

    @field_validator("channel", "customer_type")
    @classmethod
    def strip_optional(cls, value: str | None) -> str | None:
        return value.strip() if isinstance(value, str) else value


class BatchIn(BaseModel):
    records: list[FeedbackIn] = Field(min_length=1, max_length=MAX_BATCH_RECORDS)


class TicketPatch(BaseModel):
    status: str | None = Field(default=None, pattern="^(open|closed)$")
    corrected_priority: str | None = Field(default=None, pattern="^(Low|Medium|High)$")
    note: str | None = Field(default=None, max_length=2000)


class TicketIn(FeedbackIn):
    pass


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = os.environ.get("API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


def _read_report(name: str) -> dict | None:
    path = REPORTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()  # fail fast if artifacts are missing
    LOGGER.info("artifacts loaded model_dir=%s review_threshold=%.3f", artifacts_info()["model_dir"], review_threshold())
    yield


app = FastAPI(
    title="Customer Intelligence Platform API",
    version="2.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
    started = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - started) * 1000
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
    return JSONResponse(
        status_code=422,
        content={"error": "validation_error", "details": details},
    )


def _prediction(record: FeedbackIn) -> dict:
    return analyze_text(
        record.text,
        channel=record.channel or "Not provided",
        customer_type=record.customer_type or "Not provided",
        order_value=record.order_value,
        days_as_customer=record.days_as_customer,
    )


@app.get("/health")
def health() -> dict:
    info = artifacts_info()
    return {
        "status": "ok",
        "models": info["models_loaded"],
        "review_threshold": info["review_threshold"],
        "batch_limit": MAX_BATCH_RECORDS,
        "max_text_chars": MAX_TEXT_CHARS,
    }


@app.get("/model-card")
def model_card() -> dict:
    v2 = _read_report("eval_v2.json")
    benchmark = _read_report("nlp_benchmark_v2.json")
    card = {
        "name": "Customer feedback sentiment / complaint / priority models",
        "version": "2.0.0",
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
            name: {
                "accuracy": value["accuracy"],
                "macro_f1": value["f1_macro"],
                "ece": value["ece_10_bins"],
            }
            for name, value in v2["models"].items()
        }
        card["priority_ceiling"] = v2["ceiling"]["priority"]
        card["leakage_check"] = v2["leakage_check"]
    if benchmark:
        card["paraphrase_probe"] = {
            name: value["accuracy"] for name, value in benchmark["paraphrase_probe"]["models"].items()
        }
    return card


@app.post("/predict", dependencies=[Depends(require_api_key)])
def predict(record: FeedbackIn) -> dict:
    return {"prediction": _prediction(record)}


@app.post("/predict/batch", dependencies=[Depends(require_api_key)])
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
    return {"count": len(results), "predictions": results.to_dict(orient="records")}


@app.post("/tickets", status_code=201, dependencies=[Depends(require_api_key)])
def create_ticket(record: TicketIn) -> dict:
    prediction = _prediction(record)
    ticket_id = add_ticket({**prediction, "feedback_text": record.text})
    return {"id": ticket_id, "status": "open"}


@app.get("/tickets", dependencies=[Depends(require_api_key)])
def get_tickets(limit: int = 50, status: str | None = None) -> dict:
    if not 1 <= limit <= MAX_BATCH_ROWS:
        raise HTTPException(status_code=422, detail="limit must be between 1 and 1000")
    return {"summary": ticket_summary(), "tickets": list_tickets(limit=limit, status=status)}


@app.patch("/tickets/{ticket_id}", dependencies=[Depends(require_api_key)])
def patch_ticket(ticket_id: int, patch: TicketPatch) -> dict:
    updated = update_ticket(
        ticket_id,
        status=patch.status,
        corrected_priority=patch.corrected_priority,
        note=patch.note,
    )
    if not updated:
        raise HTTPException(status_code=404, detail="Ticket not found or nothing to update")
    return {"id": ticket_id, "updated": True}
