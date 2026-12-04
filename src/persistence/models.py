"""Database models: tickets, lifecycle events and human reviews.

Reviews are stored in their own table so a correction never overwrites the original
model prediction. Nothing here triggers retraining.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

STATUSES = ("new", "open", "in_progress", "resolved", "closed")

# new → open → in progress → resolved → closed, with explicit reopen edges.
ALLOWED_TRANSITIONS = {
    "new": {"open", "closed"},
    "open": {"in_progress", "resolved", "closed"},
    "in_progress": {"resolved", "open", "closed"},
    "resolved": {"closed", "open"},
    "closed": {"open"},
}


class InvalidTransition(ValueError):
    """Raised when a lifecycle transition is not permitted."""

    def __init__(self, current: str, target: str):
        super().__init__(f"cannot move ticket from {current!r} to {target!r}")
        self.current = current
        self.target = target


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Ticket(Base):
    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )

    feedback_text: Mapped[str] = mapped_column(Text, nullable=False)
    channel: Mapped[str | None] = mapped_column(String(64))
    customer_type: Mapped[str | None] = mapped_column(String(64))
    order_value: Mapped[float | None] = mapped_column(Float)
    days_as_customer: Mapped[float | None] = mapped_column(Float)

    sentiment: Mapped[str | None] = mapped_column(String(32))
    sentiment_confidence: Mapped[float | None] = mapped_column(Float)
    complaint_type: Mapped[str | None] = mapped_column(String(64))
    complaint_type_confidence: Mapped[float | None] = mapped_column(Float)
    priority: Mapped[str | None] = mapped_column(String(16))
    priority_confidence: Mapped[float | None] = mapped_column(Float)
    priority_margin: Mapped[float | None] = mapped_column(Float)
    high_priority_probability: Mapped[float | None] = mapped_column(Float)

    needs_review: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    review_reasons: Mapped[list | None] = mapped_column(JSON)
    suggested_team: Mapped[str | None] = mapped_column(String(64))
    suggested_sla_hours: Mapped[int | None] = mapped_column(Integer)
    model_version: Mapped[str | None] = mapped_column(String(64))

    status: Mapped[str] = mapped_column(String(16), default="new", nullable=False, index=True)
    corrected_priority: Mapped[str | None] = mapped_column(String(16))
    note: Mapped[str | None] = mapped_column(Text)

    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reviewed_by: Mapped[str | None] = mapped_column(String(120))


class TicketEvent(Base):
    __tablename__ = "ticket_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    actor: Mapped[str | None] = mapped_column(String(120))
    action: Mapped[str] = mapped_column(String(32), nullable=False)
    from_status: Mapped[str | None] = mapped_column(String(16))
    to_status: Mapped[str | None] = mapped_column(String(16))
    detail: Mapped[str | None] = mapped_column(Text)


class Review(Base):
    __tablename__ = "reviews"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_id: Mapped[int] = mapped_column(ForeignKey("tickets.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    reviewer: Mapped[str | None] = mapped_column(String(120))
    accepted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    corrected_sentiment: Mapped[str | None] = mapped_column(String(32))
    corrected_complaint_type: Mapped[str | None] = mapped_column(String(64))
    corrected_priority: Mapped[str | None] = mapped_column(String(16))
    note: Mapped[str | None] = mapped_column(Text)
