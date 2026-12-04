from __future__ import annotations

from src.inference import add_ticket, list_tickets, ticket_summary, update_ticket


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
        "suggested_team": "Logistics",
        "suggested_sla_hours": 4,
    }
    record.update(overrides)
    return record


def test_ticket_round_trip(tmp_path):
    db = tmp_path / "tickets.db"
    ticket_id = add_ticket(_record(), db_path=db)
    assert ticket_id == 1

    tickets = list_tickets(db_path=db)
    assert len(tickets) == 1
    assert tickets[0]["complaint_type"] == "Delivery"
    assert tickets[0]["status"] == "open"

    assert update_ticket(ticket_id, status="closed", corrected_priority="Medium", db_path=db)
    updated = list_tickets(db_path=db)[0]
    assert updated["status"] == "closed"
    assert updated["corrected_priority"] == "Medium"

    summary = ticket_summary(db_path=db)
    assert summary["total"] == 1
    assert summary["open"] == 0


def test_ticket_filters(tmp_path):
    db = tmp_path / "tickets.db"
    add_ticket(_record(needs_review=True), db_path=db)
    add_ticket(_record(needs_review=False), db_path=db)

    assert len(list_tickets(needs_review=True, db_path=db)) == 1
    assert len(list_tickets(status="open", db_path=db)) == 2


def test_update_missing_ticket_returns_false(tmp_path):
    assert update_ticket(999, status="closed", db_path=tmp_path / "tickets.db") is False
