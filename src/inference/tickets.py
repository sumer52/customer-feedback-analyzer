"""Minimal ticket store on SQLite (stdlib only).

SQLite is the default because tickets are low-volume local records; set
`TICKETS_DB_URL` to a SQLAlchemy/PostgreSQL URL only when records must persist
beyond one machine. Feedback text is stored here because the ticket is the record
of the complaint - it is never written to application logs.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB = Path(os.environ.get("TICKETS_DB", ROOT / "data" / "tickets.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    feedback_text TEXT NOT NULL,
    sentiment TEXT,
    sentiment_confidence REAL,
    complaint_type TEXT,
    complaint_type_confidence REAL,
    priority TEXT,
    priority_confidence REAL,
    needs_review INTEGER NOT NULL DEFAULT 0,
    channel TEXT,
    customer_type TEXT,
    order_value REAL,
    days_as_customer REAL,
    suggested_team TEXT,
    suggested_sla_hours INTEGER,
    status TEXT NOT NULL DEFAULT 'open',
    corrected_priority TEXT,
    note TEXT
);
"""

FIELDS = (
    "feedback_text",
    "sentiment",
    "sentiment_confidence",
    "complaint_type",
    "complaint_type_confidence",
    "priority",
    "priority_confidence",
    "needs_review",
    "channel",
    "customer_type",
    "order_value",
    "days_as_customer",
    "suggested_team",
    "suggested_sla_hours",
    "status",
    "corrected_priority",
    "note",
)


@contextmanager
def _connect(db_path: Path | None = None):
    path = Path(db_path or DEFAULT_DB)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    finally:
        connection.close()


def init_db(db_path: Path | None = None) -> None:
    with _connect(db_path) as connection:
        connection.executescript(SCHEMA)


def add_ticket(record: dict, db_path: Path | None = None) -> int:
    """Insert one analyzed record as a ticket; returns the new id."""
    init_db(db_path)
    payload = {field: record.get(field) for field in FIELDS}
    payload["needs_review"] = int(bool(record.get("needs_review", False)))
    payload["status"] = record.get("status") or "open"
    payload["created_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    columns = ", ".join(payload)
    placeholders = ", ".join("?" for _ in payload)
    with _connect(db_path) as connection:
        cursor = connection.execute(
            f"INSERT INTO tickets ({columns}) VALUES ({placeholders})", tuple(payload.values())
        )
        return int(cursor.lastrowid)


def list_tickets(
    limit: int = 200,
    status: str | None = None,
    needs_review: bool | None = None,
    db_path: Path | None = None,
) -> list[dict]:
    init_db(db_path)
    query = "SELECT * FROM tickets"
    clauses, params = [], []
    if status:
        clauses.append("status = ?")
        params.append(status)
    if needs_review is not None:
        clauses.append("needs_review = ?")
        params.append(int(needs_review))
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(int(limit))
    with _connect(db_path) as connection:
        return [dict(row) for row in connection.execute(query, params)]


def update_ticket(
    ticket_id: int,
    status: str | None = None,
    corrected_priority: str | None = None,
    note: str | None = None,
    db_path: Path | None = None,
) -> bool:
    """Update mutable ticket fields; returns False when the ticket does not exist."""
    updates, params = [], []
    for column, value in (
        ("status", status),
        ("corrected_priority", corrected_priority),
        ("note", note),
    ):
        if value is not None:
            updates.append(f"{column} = ?")
            params.append(value)
    if not updates:
        return False
    init_db(db_path)
    params.append(int(ticket_id))
    with _connect(db_path) as connection:
        cursor = connection.execute(
            f"UPDATE tickets SET {', '.join(updates)} WHERE id = ?", tuple(params)
        )
        return cursor.rowcount > 0


def ticket_summary(db_path: Path | None = None) -> dict:
    init_db(db_path)
    with _connect(db_path) as connection:
        total = connection.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        open_count = connection.execute(
            "SELECT COUNT(*) FROM tickets WHERE status = 'open'"
        ).fetchone()[0]
        review = connection.execute(
            "SELECT COUNT(*) FROM tickets WHERE needs_review = 1 AND status = 'open'"
        ).fetchone()[0]
        by_priority = {
            row["priority"]: row["count"]
            for row in connection.execute(
                "SELECT priority, COUNT(*) AS count FROM tickets GROUP BY priority"
            )
        }
    return {
        "total": int(total),
        "open": int(open_count),
        "open_needs_review": int(review),
        "by_priority": by_priority,
    }
