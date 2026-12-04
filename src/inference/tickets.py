"""Ticket helpers kept for compatibility, backed by the SQLAlchemy repository.

The app and API call this module (or `src.persistence` directly); both share the
same database so a ticket created in the UI is visible over the API.
"""
from __future__ import annotations

from pathlib import Path

from src.persistence import repository
from src.persistence.models import STATUSES, InvalidTransition


def init_db(db_path: Path | None = None) -> None:
    repository.init_db(db_path=db_path)


def add_ticket(record: dict, db_path: Path | None = None, actor: str | None = None) -> int:
    """Create a ticket in the `new` state and return its id."""
    return int(repository.create_ticket(record, actor=actor, db_path=db_path)["id"])


def list_tickets(
    limit: int = 200,
    status: str | None = None,
    needs_review: bool | None = None,
    db_path: Path | None = None,
    priority: str | None = None,
    search: str | None = None,
    offset: int = 0,
) -> list[dict]:
    result = repository.list_tickets(
        limit=min(int(limit), 500),
        offset=offset,
        status=status,
        priority=priority,
        needs_review=needs_review,
        search=search,
        db_path=db_path,
    )
    return result["items"]


def update_ticket(
    ticket_id: int,
    status: str | None = None,
    corrected_priority: str | None = None,
    note: str | None = None,
    db_path: Path | None = None,
) -> bool:
    """Legacy update path. Status changes still obey the lifecycle rules."""
    updated = False
    if status is not None:
        try:
            updated = repository.transition(ticket_id, status, db_path=db_path) is not None
        except InvalidTransition:
            return False
    if corrected_priority is not None or note is not None:
        updated = (
            repository.update_fields(
                ticket_id, note=note, corrected_priority=corrected_priority, db_path=db_path
            )
            is not None
        ) or updated
    return updated


def ticket_summary(db_path: Path | None = None) -> dict:
    return repository.summary(db_path=db_path)


__all__ = ["STATUSES", "add_ticket", "init_db", "list_tickets", "ticket_summary", "update_ticket"]
