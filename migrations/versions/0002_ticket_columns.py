"""add v3 columns to an existing tickets table

Revision ID: 0002_ticket_columns
Revises: 0001_initial
Create Date: 2026-12-05
"""
from __future__ import annotations

import sqlalchemy as sa
from alembic import context, op

revision = "0002_ticket_columns"
down_revision = "0001_initial"
branch_labels = None
depends_on = None

COLUMNS = [
    ("updated_at", sa.DateTime(timezone=True)),
    ("priority_margin", sa.Float()),
    ("high_priority_probability", sa.Float()),
    ("review_reasons", sa.JSON()),
    ("model_version", sa.String(length=64)),
    ("reviewed_at", sa.DateTime(timezone=True)),
    ("reviewed_by", sa.String(length=120)),
]


def upgrade() -> None:
    if context.is_offline_mode():
        # No connection to introspect in --sql mode. Fresh databases already get these
        # columns from 0001_initial; legacy tables are upgraded by ensure_schema() at
        # runtime, so emitting unconditional ALTERs here would only break fresh ones.
        return
    inspector = sa.inspect(op.get_bind())
    existing = {column["name"] for column in inspector.get_columns("tickets")}
    for name, column_type in COLUMNS:
        if name in existing:
            continue
        op.add_column("tickets", sa.Column(name, column_type))


def downgrade() -> None:
    for name, _ in reversed(COLUMNS):
        op.drop_column("tickets", name)
