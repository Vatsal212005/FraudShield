"""Kafka ingress and post-commit scoring outputs for the optional engineering profile."""

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from sqlalchemy.exc import SQLAlchemyError

from .config import Settings
from .domain import Decision, Event, OpaqueID
from .inference import Conflict, ScoringService, Unavailable

SOURCE = "fraudshield.transactions"
PREDICTIONS = "fraudshield.predictions"
ALERTS = "fraudshield.alerts"
DEAD_LETTER = "fraudshield.dead-letter"
GROUP = "fraudshield-scoring-v1"
MAX_EVENT_BYTES = 65536


class Envelope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    stream: OpaqueID
    event: Event

    @field_validator("stream")
    @classmethod
    def async_only(cls, value: str) -> str:
        if not value.startswith("async-"):
            raise ValueError("use an isolated async stream")
        return value


@dataclass(frozen=True)
class Outcome:
    publications: tuple[tuple[str, str, dict], ...]


def process(payload: bytes | None, source: dict, scorer: ScoringService, attempts: int = 3,
            pause=time.sleep) -> Outcome:
    """Score the event first. A broker transaction commits output messages and its input offset."""
    value = payload or b""
    reason = "invalid_event"
    envelope = None
    try:
        if len(value) <= MAX_EVENT_BYTES:
            envelope = Envelope.model_validate_json(value)
    except ValidationError:
        pass
    if envelope is not None:
        for attempt in range(attempts):
            try:
                scored = scorer.score([envelope.event], envelope.stream, ingress=source)[0]
                if scored.ingress != source:
                    return Outcome(())
                event_id = f"{scored.stream}:{scored.transaction_id}"
                body = {"event_id": event_id, "source": source, "prediction": scored.model_dump(mode="json")}
                messages = [(PREDICTIONS, event_id, body)]
                if scored.decision != Decision.approve:
                    messages.append((ALERTS, event_id, body))
                return Outcome(tuple(messages))
            except Conflict:
                reason = "duplicate_content_or_out_of_order"
                break
            except (SQLAlchemyError, Unavailable):
                reason = "scoring_unavailable"
                if attempt + 1 < attempts:
                    pause(0.2 * 2**attempt)
    key = f"{source['topic']}:{source['partition']}:{source['offset']}"
    return Outcome(((DEAD_LETTER, key, {
        "source": source, "reason": reason, "digest": hashlib.sha256(value).hexdigest(),
    }),))


def brokers() -> str:
    return os.getenv("FRAUDSHIELD_KAFKA_BOOTSTRAP", "127.0.0.1:19092")


def serialized(value: dict) -> bytes:
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def run_consumer(limit: int | None, idle_timeout: float | None) -> dict:
    from confluent_kafka import Consumer, KafkaException, Producer, TopicPartition

    service = ScoringService(Settings())
    consumer = Consumer({
        "bootstrap.servers": brokers(), "group.id": GROUP, "enable.auto.commit": False,
        "enable.auto.offset.store": False, "auto.offset.reset": "earliest", "isolation.level": "read_committed",
    })
    producer = Producer({
        "bootstrap.servers": brokers(), "transactional.id": os.getenv("FRAUDSHIELD_KAFKA_WORKER_ID", "fraudshield-worker-1"),
        "transaction.timeout.ms": 30000,
    })
    done = 0
    measured = 0.0
    idle_since = time.monotonic()
    try:
        producer.init_transactions(15)
        consumer.subscribe([SOURCE])
        while limit is None or done < limit:
            msg = consumer.poll(0.5)
            if msg is None:
                if idle_timeout and time.monotonic() - idle_since > idle_timeout:
                    break
                continue
            if msg.error():
                raise KafkaException(msg.error())
            position = {"topic": msg.topic(), "partition": msg.partition(), "offset": msg.offset()}
            started = time.perf_counter()
            outcome = process(msg.value(), position, service)
            producer.begin_transaction()
            try:
                for topic, key, body in outcome.publications:
                    producer.produce(topic, key=key.encode(), value=serialized(body))
                producer.send_offsets_to_transaction(
                    [TopicPartition(msg.topic(), msg.partition(), msg.offset() + 1)],
                    consumer.consumer_group_metadata(), 10,
                )
                producer.commit_transaction(10)
            except Exception:
                producer.abort_transaction(10)
                raise
            done += 1
            measured += time.perf_counter() - started
            idle_since = time.monotonic()
        return {"processed": done, "group": GROUP, "busy_seconds": measured,
                "busy_records_per_second": done/measured if measured else None,
                "measurement": "scoring and transactional publication, excluding polling and startup"}
    finally:
        consumer.close()
        if service.redis:
            service.redis.close()
        service.engine.dispose()


def produce_demo(count: int, seed: int, stream: str, duplicate: bool) -> None:
    from confluent_kafka import Producer

    from .synthetic import generate

    producer = Producer({"bootstrap.servers": brokers(), "enable.idempotence": True, "message.timeout.ms": 15000})
    samples, _ = generate(count, seed)
    failures = []

    def delivery(error, _):
        if error:
            failures.append(str(error))

    for index, sample in enumerate(samples):
        value = Envelope(stream=stream, event=sample.event).model_dump_json().encode()
        for _ in range(2 if duplicate and index == 0 else 1):
            producer.produce(SOURCE, key=stream.encode(), value=value, on_delivery=delivery)
            producer.poll(0)
    outstanding = producer.flush(20)
    if failures or outstanding:
        raise RuntimeError(f"broker delivery failed for {max(len(failures), outstanding)} events")
    print(json.dumps({"stream": stream, "events": count, "duplicate_events": int(duplicate)}))


def lag() -> dict:
    from confluent_kafka import Consumer, TopicPartition

    consumer = Consumer({"bootstrap.servers": brokers(), "group.id": GROUP, "enable.auto.commit": False})
    try:
        metadata = consumer.list_topics(SOURCE, timeout=5)
        topic = metadata.topics[SOURCE]
        if topic.error:
            raise RuntimeError(str(topic.error))
        partitions = [TopicPartition(SOURCE, part) for part in sorted(topic.partitions)]
        offsets = consumer.committed(partitions, timeout=5)
        result = []
        for offset in offsets:
            low, high = consumer.get_watermark_offsets(offset, timeout=5)
            start = max(offset.offset, low)
            result.append({"partition": offset.partition, "committed": offset.offset, "high": high, "lag": max(0, high-start)})
        return {"topic": SOURCE, "group": GROUP, "partitions": result, "total_lag": sum(row["lag"] for row in result)}
    finally:
        consumer.close()


def topics() -> None:
    from confluent_kafka import KafkaException
    from confluent_kafka.admin import AdminClient, NewTopic

    client = AdminClient({"bootstrap.servers": brokers()})
    names = (SOURCE, PREDICTIONS, ALERTS, DEAD_LETTER)
    for name, task in client.create_topics([NewTopic(name, 1, 1) for name in names], request_timeout=12).items():
        try:
            task.result(timeout=15)
        except KafkaException as error:
            if error.args[0].name() != "TOPIC_ALREADY_EXISTS":
                raise
        print(name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("topics")
    commands.add_parser("lag")
    demo = commands.add_parser("produce")
    demo.add_argument("--events", type=int, default=100)
    demo.add_argument("--seed", type=int, default=43)
    demo.add_argument("--stream", default="async-demo-43")
    demo.add_argument("--duplicate", action="store_true")
    worker = commands.add_parser("consume")
    worker.add_argument("--max-messages", type=int)
    worker.add_argument("--idle-timeout", type=float)
    args = parser.parse_args()
    if args.command == "topics":
        topics()
    elif args.command == "lag":
        print(json.dumps(lag(), indent=2))
    elif args.command == "produce":
        produce_demo(args.events, args.seed, args.stream, args.duplicate)
    else:
        print(json.dumps(run_consumer(args.max_messages, args.idle_timeout)))


if __name__ == "__main__":
    main()
