"""Add append-only investigation notes and case timeline entries."""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "investigation_notes",
        sa.Column("note_id", sa.String(40), primary_key=True),
        sa.Column("prediction_seq", sa.BigInteger(), sa.ForeignKey("predictions.seq"), nullable=False),
        sa.Column("actor", sa.String(80), nullable=False),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("kind", sa.String(16), nullable=False),
        sa.Column("created_at", sa.BigInteger(), nullable=False),
    )
    op.create_index("ix_investigation_notes_prediction_seq", "investigation_notes", ["prediction_seq"])


def downgrade() -> None:
    op.drop_index("ix_investigation_notes_prediction_seq", table_name="investigation_notes")
    op.drop_table("investigation_notes")
