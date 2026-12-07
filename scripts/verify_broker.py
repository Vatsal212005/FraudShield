"""Verify Kafka transactions, idempotent scoring, alerts, lag and redacted dead letters."""

import argparse
import json
import time
from pathlib import Path
from uuid import uuid4

from confluent_kafka import Consumer, KafkaException, Producer, TopicPartition
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraudshield.config import Settings
from fraudshield.database import Prediction, make_engine
from fraudshield.domain import Decision
from fraudshield.resources import check_headroom
from fraudshield.streaming import (
    ALERTS,
    DEAD_LETTER,
    PREDICTIONS,
    SOURCE,
    brokers,
    lag,
    produce_demo,
    run_consumer,
    topics,
)


def read_outputs(timeout: int = 20) -> dict:
    consumer = Consumer({"bootstrap.servers": brokers(), "group.id": f"verify-{uuid4().hex}",
                         "enable.auto.commit": False, "auto.offset.reset": "earliest", "isolation.level": "read_committed",
                         "enable.partition.eof": True})
    watched = (PREDICTIONS, ALERTS, DEAD_LETTER)
    consumer.assign([TopicPartition(name, 0, 0) for name in watched])
    results = {name: [] for name in watched}
    eof = set()
    deadline = time.monotonic() + timeout
    try:
        while time.monotonic() < deadline and len(eof) < len(watched):
            message = consumer.poll(.5)
            if message is None:
                continue
            if message.error():
                if message.error().name() == "_PARTITION_EOF":
                    eof.add(message.topic())
                    continue
                raise KafkaException(message.error())
            results[message.topic()].append(json.loads(message.value()))
    finally:
        consumer.close()
    if len(eof) != len(watched):
        raise TimeoutError("timed out reading committed outputs")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=int, default=120)
    parser.add_argument("--output", type=Path, default=Path("data/ops/kafka-benchmark.json"))
    args = parser.parse_args()
    check_headroom("Kafka integration benchmark")
    settings = Settings()
    if "data/ops/" not in settings.database_url.replace("\\", "/"):
        parser.error("use a disposable, migrated database under data/ops")
    topics()
    existing = read_outputs()
    if any(existing.values()) or lag()["total_lag"]:
        raise ValueError("use a new dedicated test broker with empty topics")
    stream = "async-verify-" + uuid4().hex
    produce_demo(args.events, 43, stream, duplicate=True)
    producer = Producer({"bootstrap.servers": brokers(), "message.timeout.ms": 10000})
    producer.produce(SOURCE, key=stream.encode(), value=b'{"invalid":"not-a-transaction"}')
    if producer.flush(12):
        raise RuntimeError("invalid input fixture could not be delivered")
    summary = run_consumer(args.events+2, 12)
    output = read_outputs()
    engine = make_engine(settings.database_url)
    with Session(engine) as session:
        predictions = list(session.scalars(select(Prediction).where(Prediction.stream == stream)))
    engine.dispose()
    alerts = sum(row.decision != Decision.approve for row in predictions)
    assert summary["processed"] == args.events+2
    assert len(predictions) == len(output[PREDICTIONS]) == args.events
    assert len(output[ALERTS]) == alerts
    assert len({row["event_id"] for row in output[PREDICTIONS]}) == args.events
    assert len(output[DEAD_LETTER]) == 1 and output[DEAD_LETTER][0]["reason"] == "invalid_event"
    assert "not-a-transaction" not in str(output[DEAD_LETTER])
    remaining = lag()
    assert remaining["total_lag"] == 0
    summary.update(predictions=len(predictions), alerts=alerts, dead_letters=1, lag=remaining,
                   duplicate_inputs=1, stream=stream, seed=43)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
