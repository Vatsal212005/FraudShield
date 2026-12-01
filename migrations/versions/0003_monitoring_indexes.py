"""Index ordered serving monitoring windows and latest analyst outcomes."""

from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_index("ix_prediction_monitor_window", "predictions", ["stream", "domain", "model_version", "event_time"])
    op.create_index("ix_feedback_prediction_latest", "analyst_feedback", ["prediction_seq", "created_at", "feedback_id"])


def downgrade() -> None:
    op.drop_index("ix_feedback_prediction_latest", table_name="analyst_feedback")
    op.drop_index("ix_prediction_monitor_window", table_name="predictions")
