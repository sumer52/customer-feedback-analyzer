from __future__ import annotations

import pytest

from src.persistence import (
    InvalidTransition,
    add_review,
    create_ticket,
    get_ticket,
    list_tickets,
    reviews_for_ticket,
    summary,
    ticket_events,
    transition,
    update_fields,
)


def _record(**overrides):
    record = {
        "feedback_text": "The parcel never arrived.",
        "sentiment": "Negative",
        "sentiment_confidence": 0.99,
        "complaint_type": "Delivery",
        "complaint_type_confidence": 0.9,
        "priority": "High",
        "priority_confidence": 0.45,
        "needs_review": True,
        "review_reasons": ["low_confidence"],
        "suggested_team": "Logistics",
        "suggested_sla_hours": 4,
        "model_version": "v2-cluster-eval",
    }
    record.update(overrides)
    return record


def test_create_and_read_ticket(tmp_path):
    db = tmp_path / "tickets.db"
    ticket = create_ticket(_record(), actor="test", db_path=db)
    assert ticket["status"] == "new"
    assert ticket["needs_review"] is True
    assert ticket["priority"] == "High"

    fetched = get_ticket(ticket["id"], db_path=db)
    assert fetched["complaint_type"] == "Delivery"

    page = list_tickets(db_path=db)
    assert page["total"] == 1
    assert page["items"][0]["feedback_text"] == "The parcel never arrived."


def test_lifecycle_transitions_and_history(tmp_path):
    db = tmp_path / "tickets.db"
    ticket = create_ticket(_record(), db_path=db)
    ticket_id = ticket["id"]

    transition(ticket_id, "open", actor="agent", db_path=db)
    transition(ticket_id, "in_progress", actor="agent", db_path=db)
    transition(ticket_id, "resolved", actor="agent", db_path=db)
    transition(ticket_id, "closed", actor="agent", db_path=db)
    assert get_ticket(ticket_id, db_path=db)["status"] == "closed"

    events = ticket_events(ticket_id, db_path=db)
    assert [event["to_status"] for event in events] == ["new", "open", "in_progress", "resolved", "closed"]


def test_invalid_transition_is_rejected(tmp_path):
    db = tmp_path / "tickets.db"
    ticket = create_ticket(_record(), db_path=db)
    with pytest.raises(InvalidTransition):
        transition(ticket["id"], "resolved", db_path=db)


def test_reviews_do_not_overwrite_predictions(tmp_path):
    db = tmp_path / "tickets.db"
    ticket = create_ticket(_record(), db_path=db)
    add_review(ticket["id"], accepted=False, corrected_priority="Medium", note="agent disagrees", db_path=db)

    stored = get_ticket(ticket["id"], db_path=db)
    assert stored["priority"] == "High"
    assert stored["corrected_priority"] == "Medium"
    assert len(reviews_for_ticket(ticket["id"], db_path=db)) == 1


def test_filters_search_and_pagination(tmp_path):
    db = tmp_path / "tickets.db"
    create_ticket(_record(needs_review=True), db_path=db)
    create_ticket(_record(needs_review=False, priority="Low", feedback_text="pricing question"), db_path=db)
    create_ticket(_record(needs_review=False, priority="Low", feedback_text="app crashes"), db_path=db)

    assert len(list_tickets(needs_review=True, db_path=db)["items"]) == 1
    assert len(list_tickets(priority="Low", db_path=db)["items"]) == 2
    assert list_tickets(search="crashes", db_path=db)["total"] == 1

    first = list_tickets(limit=2, offset=0, db_path=db)
    second = list_tickets(limit=2, offset=2, db_path=db)
    assert len(first["items"]) == 2
    assert len(second["items"]) == 1
    assert first["total"] == 3


def test_legacy_database_is_upgraded_in_place(tmp_path):
    """A v2 ticket table (no updated_at / model_version) must keep working."""
    import sqlite3

    db = tmp_path / "legacy.db"
    connection = sqlite3.connect(db)
    connection.executescript(
        """
        CREATE TABLE tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            feedback_text TEXT NOT NULL,
            sentiment TEXT, complaint_type TEXT, priority TEXT,
            priority_confidence REAL, needs_review INTEGER DEFAULT 0,
            status TEXT DEFAULT 'open'
        );
        INSERT INTO tickets (created_at, feedback_text, status)
        VALUES ('2026-01-01T00:00:00+00:00', 'legacy row', 'open');
        """
    )
    connection.commit()
    connection.close()

    created = create_ticket(_record(), db_path=db)
    assert created["id"] == 2
    assert get_ticket(1, db_path=db)["feedback_text"] == "legacy row"
    assert list_tickets(db_path=db)["total"] == 2


def test_update_fields_and_summary(tmp_path):
    db = tmp_path / "tickets.db"
    ticket = create_ticket(_record(), db_path=db)
    assert update_fields(ticket["id"], note="called customer", db_path=db)["note"] == "called customer"

    stats = summary(db_path=db)
    assert stats["total"] == 1
    assert stats["open"] == 1
    assert stats["reviewed"] == 0
    assert stats["by_status"]["new"] == 1
