from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    event,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def timestamp(value: datetime) -> int:
    delta = value - EPOCH
    return (delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds


def datetime_from(value: int) -> datetime:
    return EPOCH + timedelta(microseconds=value)


def now_us() -> int:
    return timestamp(datetime.now(UTC))


class Base(DeclarativeBase):
    pass


class Prediction(Base):
    __tablename__ = "predictions"
    __table_args__ = (
        UniqueConstraint("stream", "transaction_id", name="uq_stream_transaction"),
        Index("ix_prediction_stream_time", "stream", "event_time", "transaction_id"),
        Index("ix_prediction_stream_account", "stream", "account_id", "event_time"),
        Index("ix_prediction_stream_device", "stream", "device_id", "event_time"),
        Index("ix_prediction_stream_domain", "stream", "domain", "event_time"),
        Index("ix_prediction_stream_wallet", "stream", "wallet_id", "event_time"),
        Index("ix_prediction_stream_recipient", "stream", "recipient_id", "event_time"),
        Index("ix_prediction_stream_seq", "stream", "seq"),
        Index("ix_prediction_stream_decision", "stream", "decision", "seq"),
        Index("ix_prediction_monitor_window", "stream", "domain", "model_version", "event_time"),
    )

    seq: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True)
    stream: Mapped[str] = mapped_column(String(80))
    transaction_id: Mapped[str] = mapped_column(String(80))
    event_time: Mapped[int] = mapped_column(BigInteger)
    account_id: Mapped[str] = mapped_column(String(80))
    device_id: Mapped[str] = mapped_column(String(80))
    wallet_id: Mapped[str | None] = mapped_column(String(80))
    recipient_id: Mapped[str | None] = mapped_column(String(80))
    domain: Mapped[str] = mapped_column(String(16))
    decision: Mapped[str] = mapped_column(String(24))
    model_version: Mapped[str] = mapped_column(String(40))
    policy_version: Mapped[str] = mapped_column(ForeignKey("policies.version"))
    payload: Mapped[dict[str, Any]] = mapped_column(JSON)
    features: Mapped[dict[str, float]] = mapped_column(JSON)
    result: Mapped[dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[int] = mapped_column(BigInteger)
    simulation_label: Mapped[int | None]
    simulation_scenario: Mapped[str | None] = mapped_column(String(32))


class Policy(Base):
    __tablename__ = "policies"
    __table_args__ = (Index("ix_policy_domain_model_time", "domain", "model_version", "created_at"),)

    version: Mapped[str] = mapped_column(String(80), primary_key=True)
    domain: Mapped[str] = mapped_column(String(16))
    model_version: Mapped[str] = mapped_column(String(40))
    review: Mapped[float]
    block: Mapped[float]
    changed_by: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[int] = mapped_column(BigInteger)


class Case(Base):
    __tablename__ = "investigation_cases"

    case_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    prediction_seq: Mapped[int] = mapped_column(ForeignKey("predictions.seq"), index=True, unique=True)
    status: Mapped[str] = mapped_column(String(16))
    reason: Mapped[str] = mapped_column(String(32))
    created_at: Mapped[int] = mapped_column(BigInteger)
    updated_at: Mapped[int] = mapped_column(BigInteger)


class Feedback(Base):
    __tablename__ = "analyst_feedback"
    __table_args__ = (Index("ix_feedback_prediction_latest", "prediction_seq", "created_at", "feedback_id"),)

    feedback_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    prediction_seq: Mapped[int] = mapped_column(ForeignKey("predictions.seq"), index=True)
    outcome: Mapped[str] = mapped_column(String(32))
    analyst_id: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[int] = mapped_column(BigInteger)


class InvestigationNote(Base):
    __tablename__ = "investigation_notes"

    note_id: Mapped[str] = mapped_column(String(40), primary_key=True)
    prediction_seq: Mapped[int] = mapped_column(ForeignKey("predictions.seq"), index=True)
    actor: Mapped[str] = mapped_column(String(80))
    message: Mapped[str] = mapped_column(Text)
    kind: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[int] = mapped_column(BigInteger)


class IllicitWallet(Base):
    __tablename__ = "illicit_wallet_facts"

    stream: Mapped[str] = mapped_column(String(80), primary_key=True)
    wallet_id: Mapped[str] = mapped_column(String(80), primary_key=True)
    known_at: Mapped[int] = mapped_column(BigInteger)
    recorded_by: Mapped[str] = mapped_column(String(80))


def make_engine(url: str) -> Engine:
    options: dict[str, Any] = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        options["connect_args"] = {"check_same_thread": False, "timeout": 30}
    engine = create_engine(url, **options)
    if engine.dialect.name == "sqlite":
        @event.listens_for(engine, "connect")
        def enable_foreign_keys(connection: Any, _: Any) -> None:
            connection.execute("PRAGMA foreign_keys=ON")
    return engine


@contextmanager
def write_session(engine: Engine) -> Iterator[Session]:
    # Serialize state mutations through the database, including across workers.
    with Session(engine) as session, session.begin():
        if engine.dialect.name == "postgresql":
            session.execute(text("SELECT pg_advisory_xact_lock(72114625)"))
        elif engine.dialect.name == "sqlite":
            session.execute(text("BEGIN IMMEDIATE"))
        yield session


def velocity_columns() -> list[str]:
    windows = []
    for alias, seconds in (("count_1m", 60), ("count_5m", 300), ("count_1h", 3600), ("count_24h", 86400)):
        lower = seconds * 1_000_000
        windows.append(
            f"COUNT(*) OVER (PARTITION BY account_id ORDER BY event_time "
            f"RANGE BETWEEN {lower} PRECEDING AND 1 PRECEDING) AS {alias}"
        )
    return windows


def velocity_window_sql() -> str:
    """Return trailing windows for published events with strict same-time exclusion."""
    columns = ", ".join(velocity_columns())
    return (
        f"SELECT * FROM (SELECT transaction_id, {columns} FROM predictions "
        "WHERE stream = :stream AND account_id = :account_id) AS features WHERE transaction_id = :transaction_id"
    )
