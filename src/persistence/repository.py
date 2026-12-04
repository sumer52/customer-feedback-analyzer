"""Repository functions used by the app and the API.

PostgreSQL is supported through `DATABASE_URL` (e.g.
`postgresql+psycopg://user:pass@host/db`); SQLite is the default so the project
works offline. Never log feedback text from here.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, func, inspect, or_, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from .models import (
    ALLOWED_TRANSITIONS,
    STATUSES,
    Base,
    InvalidTransition,
    Review,
    Ticket,
    TicketEvent,
    utcnow,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SQLITE = ROOT / "data" / "tickets.db"

_ENGINES: dict[str, Engine] = {}


def database_url(url: str | None = None, db_path: Path | None = None) -> str:
    """Resolve the database URL: explicit > SQLite path > DATABASE_URL > default file."""
    if url:
        return url
    if db_path:
        return f"sqlite:///{Path(db_path).as_posix()}"
    return os.environ.get("DATABASE_URL") or f"sqlite:///{DEFAULT_SQLITE.as_posix()}"


def get_engine(url: str | None = None, db_path: Path | None = None) -> Engine:
    resolved = database_url(url, db_path)
    if resolved in _ENGINES:
        return _ENGINES[resolved]
    kwargs: dict = {"future": True}
    if not resolved.startswith("sqlite"):
        # Hosted PostgreSQL (Neon/Supabase/Render) drops idle connections and suspends
        # compute after a few idle minutes, so verify a pooled connection before use.
        kwargs["pool_pre_ping"] = True
        kwargs["pool_recycle"] = 300
    if resolved.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
        if ":memory:" in resolved:
            kwargs["poolclass"] = StaticPool
        else:
            Path(resolved.replace("sqlite:///", "")).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(resolved, **kwargs)
    _ENGINES[resolved] = engine
    return engine


@contextmanager
def session_scope(url: str | None = None, db_path: Path | None = None):
    factory = sessionmaker(bind=get_engine(url, db_path), expire_on_commit=False, future=True)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def ensure_schema(url: str | None = None, db_path: Path | None = None) -> list[str]:
    """Create missing tables/columns so older ticket databases keep working.

    `create_all` never alters an existing table, so a database created by an earlier
    version would fail on insert. Missing nullable columns are added in place; rows
    are preserved. Returns the list of columns that were added.
    """
    engine = get_engine(url, db_path)
    Base.metadata.create_all(engine)
    added: list[str] = []
    inspector = inspect(engine)
    if "tickets" not in inspector.get_table_names():
        return added
    existing = {column["name"] for column in inspector.get_columns("tickets")}
    for column in Ticket.__table__.columns:
        if column.name in existing or column.primary_key:
            continue
        ddl = f"ALTER TABLE tickets ADD COLUMN {column.name} {column.type.compile(engine.dialect)}"
        with engine.begin() as connection:
            connection.execute(text(ddl))
            # SQLite rejects non-constant column defaults, so backfill afterwards.
            if column.name == "updated_at" and "created_at" in existing:
                connection.execute(
                    text("UPDATE tickets SET updated_at = created_at WHERE updated_at IS NULL")
                )
        added.append(column.name)
    return added


def init_db(url: str | None = None, db_path: Path | None = None) -> None:
    ensure_schema(url, db_path)


def _serialize(ticket: Ticket) -> dict:
    return {
        "id": ticket.id,
        "created_at": ticket.created_at,
        "updated_at": ticket.updated_at,
        "feedback_text": ticket.feedback_text,
        "channel": ticket.channel,
        "customer_type": ticket.customer_type,
        "order_value": ticket.order_value,
        "days_as_customer": ticket.days_as_customer,
        "sentiment": ticket.sentiment,
        "sentiment_confidence": ticket.sentiment_confidence,
        "complaint_type": ticket.complaint_type,
        "complaint_type_confidence": ticket.complaint_type_confidence,
        "priority": ticket.priority,
        "priority_confidence": ticket.priority_confidence,
        "priority_margin": ticket.priority_margin,
        "high_priority_probability": ticket.high_priority_probability,
        "needs_review": bool(ticket.needs_review),
        "review_reasons": ticket.review_reasons or [],
        "suggested_team": ticket.suggested_team,
        "suggested_sla_hours": ticket.suggested_sla_hours,
        "model_version": ticket.model_version,
        "status": ticket.status,
        "corrected_priority": ticket.corrected_priority,
        "note": ticket.note,
        "reviewed_at": ticket.reviewed_at,
        "reviewed_by": ticket.reviewed_by,
    }


def serialize_ticket(ticket: Ticket) -> dict:
    return _serialize(ticket)


def _as_reason_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item for item in value.split(",") if item]
    return [str(item) for item in value]


def create_ticket(record: dict, actor: str | None = None, url: str | None = None, db_path: Path | None = None) -> dict:
    init_db(url, db_path)
    with session_scope(url, db_path) as session:
        ticket = Ticket(
            feedback_text=str(record.get("feedback_text") or "")[:5000],
            channel=record.get("channel"),
            customer_type=record.get("customer_type"),
            order_value=record.get("order_value"),
            days_as_customer=record.get("days_as_customer"),
            sentiment=record.get("sentiment"),
            sentiment_confidence=record.get("sentiment_confidence"),
            complaint_type=record.get("complaint_type"),
            complaint_type_confidence=record.get("complaint_type_confidence"),
            priority=record.get("priority"),
            priority_confidence=record.get("priority_confidence"),
            priority_margin=record.get("priority_margin"),
            high_priority_probability=record.get("high_priority_probability"),
            needs_review=bool(record.get("needs_review", False)),
            review_reasons=_as_reason_list(record.get("review_reasons")),
            suggested_team=record.get("suggested_team"),
            suggested_sla_hours=record.get("suggested_sla_hours"),
            model_version=record.get("model_version"),
            status="new",
            note=record.get("note"),
        )
        session.add(ticket)
        session.flush()
        session.add(
            TicketEvent(
                ticket_id=ticket.id,
                actor=actor,
                action="created",
                from_status=None,
                to_status="new",
                detail="created from an analyzed prediction",
            )
        )
        return _serialize(ticket)


def get_ticket(ticket_id: int, url: str | None = None, db_path: Path | None = None) -> dict | None:
    init_db(url, db_path)
    with session_scope(url, db_path) as session:
        ticket = session.get(Ticket, int(ticket_id))
        return _serialize(ticket) if ticket else None


def list_tickets(
    limit: int = 50,
    offset: int = 0,
    status: str | None = None,
    priority: str | None = None,
    needs_review: bool | None = None,
    search: str | None = None,
    url: str | None = None,
    db_path: Path | None = None,
) -> dict:
    if not 1 <= limit <= 500:
        raise ValueError("limit must be between 1 and 500")
    if offset < 0:
        raise ValueError("offset must be non-negative")
    init_db(url, db_path)
    clauses = []
    if status:
        if status not in STATUSES:
            raise ValueError(f"unknown status {status!r}")
        clauses.append(Ticket.status == status)
    if priority:
        clauses.append(Ticket.priority == priority)
    if needs_review is not None:
        clauses.append(Ticket.needs_review.is_(bool(needs_review)))
    if search:
        needle = f"%{search.strip()}%"
        clauses.append(or_(Ticket.feedback_text.ilike(needle), Ticket.complaint_type.ilike(needle)))
    with session_scope(url, db_path) as session:
        count_stmt = select(func.count(Ticket.id))
        stmt = select(Ticket)
        for clause in clauses:
            count_stmt = count_stmt.where(clause)
            stmt = stmt.where(clause)
        total = int(session.execute(count_stmt).scalar_one())
        stmt = stmt.order_by(Ticket.id.desc()).limit(limit).offset(offset)
        items = [_serialize(ticket) for ticket in session.execute(stmt).scalars()]
    return {"items": items, "total": total, "limit": limit, "offset": offset}


def update_fields(
    ticket_id: int,
    note: str | None = None,
    corrected_priority: str | None = None,
    url: str | None = None,
    db_path: Path | None = None,
) -> dict | None:
    init_db(url, db_path)
    with session_scope(url, db_path) as session:
        ticket = session.get(Ticket, int(ticket_id))
        if ticket is None:
            return None
        if note is not None:
            ticket.note = note
        if corrected_priority is not None:
            ticket.corrected_priority = corrected_priority
        ticket.updated_at = utcnow()
        return _serialize(ticket)


def transition(
    ticket_id: int,
    to_status: str,
    actor: str | None = None,
    note: str | None = None,
    url: str | None = None,
    db_path: Path | None = None,
) -> dict | None:
    if to_status not in STATUSES:
        raise ValueError(f"unknown status {to_status!r}")
    init_db(url, db_path)
    with session_scope(url, db_path) as session:
        ticket = session.get(Ticket, int(ticket_id))
        if ticket is None:
            return None
        if to_status not in ALLOWED_TRANSITIONS.get(ticket.status, set()):
            raise InvalidTransition(ticket.status, to_status)
        previous = ticket.status
        ticket.status = to_status
        ticket.updated_at = utcnow()
        if note is not None:
            ticket.note = note
        session.add(
            TicketEvent(
                ticket_id=ticket.id,
                actor=actor,
                action="transition",
                from_status=previous,
                to_status=to_status,
                detail=note,
            )
        )
        return _serialize(ticket)


def add_review(
    ticket_id: int,
    accepted: bool,
    reviewer: str | None = None,
    corrected_sentiment: str | None = None,
    corrected_complaint_type: str | None = None,
    corrected_priority: str | None = None,
    note: str | None = None,
    url: str | None = None,
    db_path: Path | None = None,
) -> dict | None:
    """Store a human review separately; the original prediction columns are untouched."""
    init_db(url, db_path)
    with session_scope(url, db_path) as session:
        ticket = session.get(Ticket, int(ticket_id))
        if ticket is None:
            return None
        review = Review(
            ticket_id=ticket.id,
            reviewer=reviewer,
            accepted=bool(accepted),
            corrected_sentiment=corrected_sentiment,
            corrected_complaint_type=corrected_complaint_type,
            corrected_priority=corrected_priority,
            note=note,
        )
        session.add(review)
        ticket.reviewed_at = utcnow()
        ticket.reviewed_by = reviewer
        if corrected_priority is not None:
            ticket.corrected_priority = corrected_priority
        ticket.updated_at = utcnow()
        session.flush()
        session.add(
            TicketEvent(
                ticket_id=ticket.id,
                actor=reviewer,
                action="reviewed",
                from_status=ticket.status,
                to_status=ticket.status,
                detail="accepted" if accepted else "corrected",
            )
        )
        return {
            "id": review.id,
            "ticket_id": ticket.id,
            "created_at": review.created_at,
            "reviewer": reviewer,
            "accepted": bool(accepted),
            "corrected_sentiment": corrected_sentiment,
            "corrected_complaint_type": corrected_complaint_type,
            "corrected_priority": corrected_priority,
            "note": note,
        }


def reviews_for_ticket(ticket_id: int, url: str | None = None, db_path: Path | None = None) -> list[dict]:
    init_db(url, db_path)
    with session_scope(url, db_path) as session:
        stmt = select(Review).where(Review.ticket_id == int(ticket_id)).order_by(Review.id.desc())
        return [
            {
                "id": review.id,
                "created_at": review.created_at,
                "reviewer": review.reviewer,
                "accepted": bool(review.accepted),
                "corrected_sentiment": review.corrected_sentiment,
                "corrected_complaint_type": review.corrected_complaint_type,
                "corrected_priority": review.corrected_priority,
                "note": review.note,
            }
            for review in session.execute(stmt).scalars()
        ]


def ticket_events(ticket_id: int, url: str | None = None, db_path: Path | None = None) -> list[dict]:
    init_db(url, db_path)
    with session_scope(url, db_path) as session:
        stmt = (
            select(TicketEvent)
            .where(TicketEvent.ticket_id == int(ticket_id))
            .order_by(TicketEvent.id)
        )
        return [
            {
                "id": event.id,
                "created_at": event.created_at,
                "actor": event.actor,
                "action": event.action,
                "from_status": event.from_status,
                "to_status": event.to_status,
                "detail": event.detail,
            }
            for event in session.execute(stmt).scalars()
        ]


def summary(url: str | None = None, db_path: Path | None = None) -> dict:
    init_db(url, db_path)
    with session_scope(url, db_path) as session:
        total = int(session.execute(select(func.count(Ticket.id))).scalar_one())
        by_status = {
            status: int(
                session.execute(
                    select(func.count(Ticket.id)).where(Ticket.status == status)
                ).scalar_one()
            )
            for status in STATUSES
        }
        by_priority = {
            priority: int(count)
            for priority, count in session.execute(
                select(Ticket.priority, func.count(Ticket.id)).group_by(Ticket.priority)
            )
        }
        open_count = sum(by_status[status] for status in ("new", "open", "in_progress"))
        review = int(
            session.execute(
                select(func.count(Ticket.id)).where(
                    Ticket.needs_review.is_(True), Ticket.status.in_(["new", "open", "in_progress"])
                )
            ).scalar_one()
        )
        reviewed = int(
            session.execute(
                select(func.count(Ticket.id)).where(Ticket.reviewed_at.is_not(None))
            ).scalar_one()
        )
    return {
        "total": total,
        "open": open_count,
        "open_needs_review": review,
        "reviewed": reviewed,
        "by_status": by_status,
        "by_priority": by_priority,
    }
