"""Shared inference layer for the Streamlit app and the FastAPI service."""
from .core import (
    MAX_BATCH_ROWS,
    MAX_TEXT_CHARS,
    NOT_PROVIDED,
    analyze_frame,
    analyze_text,
    artifacts_info,
    frame_from_csv,
    frame_from_lines,
    load_artifacts,
    priority_explanation,
    review_threshold,
    suggest_routing,
)
from .tickets import add_ticket, init_db, list_tickets, ticket_summary, update_ticket

__all__ = [
    "MAX_BATCH_ROWS",
    "MAX_TEXT_CHARS",
    "NOT_PROVIDED",
    "analyze_frame",
    "analyze_text",
    "artifacts_info",
    "frame_from_csv",
    "frame_from_lines",
    "load_artifacts",
    "priority_explanation",
    "review_threshold",
    "suggest_routing",
    "add_ticket",
    "init_db",
    "list_tickets",
    "ticket_summary",
    "update_ticket",
]
