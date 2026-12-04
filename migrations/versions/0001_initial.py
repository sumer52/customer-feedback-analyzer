"""initial tickets, events and reviews

Revision ID: 0001_initial
Revises:
Create Date: 2026-12-05
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "tickets",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("feedback_text", sa.Text(), nullable=False),
        sa.Column("channel", sa.String(length=64)),
        sa.Column("customer_type", sa.String(length=64)),
        sa.Column("order_value", sa.Float()),
        sa.Column("days_as_customer", sa.Float()),
        sa.Column("sentiment", sa.String(length=32)),
        sa.Column("sentiment_confidence", sa.Float()),
        sa.Column("complaint_type", sa.String(length=64)),
        sa.Column("complaint_type_confidence", sa.Float()),
        sa.Column("priority", sa.String(length=16)),
        sa.Column("priority_confidence", sa.Float()),
        sa.Column("priority_margin", sa.Float()),
        sa.Column("high_priority_probability", sa.Float()),
        sa.Column("needs_review", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("review_reasons", sa.JSON()),
        sa.Column("suggested_team", sa.String(length=64)),
        sa.Column("suggested_sla_hours", sa.Integer()),
        sa.Column("model_version", sa.String(length=64)),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="new"),
        sa.Column("corrected_priority", sa.String(length=16)),
        sa.Column("note", sa.Text()),
        sa.Column("reviewed_at", sa.DateTime(timezone=True)),
        sa.Column("reviewed_by", sa.String(length=120)),
    )
    op.create_index("ix_tickets_status", "tickets", ["status"])

    op.create_table(
        "ticket_events",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("ticket_id", sa.Integer(), sa.ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("actor", sa.String(length=120)),
        sa.Column("action", sa.String(length=32), nullable=False),
        sa.Column("from_status", sa.String(length=16)),
        sa.Column("to_status", sa.String(length=16)),
        sa.Column("detail", sa.Text()),
    )
    op.create_index("ix_ticket_events_ticket_id", "ticket_events", ["ticket_id"])

    op.create_table(
        "reviews",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("ticket_id", sa.Integer(), sa.ForeignKey("tickets.id", ondelete="CASCADE"), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reviewer", sa.String(length=120)),
        sa.Column("accepted", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("corrected_sentiment", sa.String(length=32)),
        sa.Column("corrected_complaint_type", sa.String(length=64)),
        sa.Column("corrected_priority", sa.String(length=16)),
        sa.Column("note", sa.Text()),
    )
    op.create_index("ix_reviews_ticket_id", "reviews", ["ticket_id"])


def downgrade() -> None:
    op.drop_index("ix_reviews_ticket_id", table_name="reviews")
    op.drop_table("reviews")
    op.drop_index("ix_ticket_events_ticket_id", table_name="ticket_events")
    op.drop_table("ticket_events")
    op.drop_index("ix_tickets_status", table_name="tickets")
    op.drop_table("tickets")
