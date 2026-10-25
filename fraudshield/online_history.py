"""Redis read-through account and device histories with SQL version checks."""

import hashlib
import json
import logging
from collections import Counter, deque

from pydantic import ValidationError
from redis import Redis
from redis.exceptions import RedisError
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .database import Prediction, timestamp
from .domain import Event
from .features import AccountHistory, FeatureState, WINDOWS

LOGGER = logging.getLogger(__name__)


def freeze_history(history: AccountHistory) -> dict:
    return {
        "events": [event.model_dump(mode="json") for event in history.events_24h],
        "previous": history.previous.model_dump(mode="json") if history.previous else None,
        "count": history.count, "total": history.total, "devices": sorted(history.devices),
        "countries": sorted(history.countries), "merchants": dict(history.merchants),
    }


def thaw_history(value: dict) -> AccountHistory:
    recent = deque(Event.model_validate(event) for event in value["events"])
    dates = [event.occurred_at for event in recent]
    return AccountHistory(
        events_24h=recent, windows={name: deque(dates) for name in WINDOWS},
        recipient_counts=Counter(event.recipient_wallet_id for event in recent if event.recipient_wallet_id),
        failures=sum(int(event.prior_auth_failed) for event in recent),
        count=int(value["count"]), total=float(value["total"]), devices=set(value["devices"]),
        countries=set(value["countries"]), merchants=Counter(value["merchants"]),
        previous=Event.model_validate(value["previous"]) if value["previous"] else None,
    )


class HistoryCache:
    def __init__(self, client: Redis, namespace: str, ttl: int = 1800) -> None:
        self.client = client
        self.namespace = hashlib.sha256(namespace.encode()).hexdigest()[:16]
        self.ttl = ttl

    def hydrate(self, session: Session, stream: str, event: Event, state: FeatureState,
                staged: dict[str, tuple[dict, dict | list]]) -> None:
        cutoff = timestamp(event.occurred_at)
        prefix = self._prefix(stream)
        keys = [":".join((*prefix, kind, identifier)) for kind, identifier in
                (("account", event.account_id), ("device", event.device_id))]
        try:
            raw = self.client.mget(keys)
        except RedisError:
            raw = [None, None]

        filters = (Prediction.stream == stream, Prediction.event_time < cutoff)
        collation = "C" if session.get_bind().dialect.name == "postgresql" else "BINARY"
        account_filters = (*filters, Prediction.account_id == event.account_id)
        device_filters = (*filters, Prediction.device_id == event.device_id)

        for kind, key, value, query in zip(("account", "device"), keys, raw,
                                             (account_filters, device_filters), strict=True):
            head = session.scalar(select(func.max(Prediction.seq)).where(*query)) or 0
            lower = 0
            try:
                cached = json.loads(value) if value else None
                if cached and 0 <= cached["head"] <= head and cached["cutoff"] <= cutoff:
                    if kind == "account":
                        state.accounts[event.account_id] = thaw_history(cached["history"])
                    else:
                        state.device_accounts[event.device_id] = set(cached["history"])
                    lower = cached["head"]
            except (KeyError, TypeError, ValueError, ValidationError):
                pass
            if kind == "account":
                history = state.accounts[event.account_id]
                for payload in session.scalars(select(Prediction.payload).where(*query, Prediction.seq > lower)
                                               .order_by(Prediction.event_time, Prediction.transaction_id.collate(collation))):
                    history.observe(Event.model_validate(payload))
                history.expire(event.occurred_at)
                snapshot = freeze_history(history)
            else:
                history = state.device_accounts[event.device_id]
                history.update(session.scalars(select(Prediction.account_id).where(
                    *query, Prediction.seq > lower).distinct()))
                snapshot = sorted(history)
            staged[key] = {"head": head, "cutoff": cutoff}, snapshot

    def _prefix(self, stream: str) -> tuple[str, str, str]:
        return "fraudshield:history:v1", self.namespace, hashlib.sha256(stream.encode()).hexdigest()[:20]

    def publish(self, staged: dict[str, tuple[dict, dict | list]]) -> None:
        if not staged:
            return
        try:
            with self.client.pipeline(transaction=False) as pipe:
                for key, (version, snapshot) in staged.items():
                    document = json.dumps(version | {"history": snapshot}, separators=(",", ":"))
                    if len(document) <= 1_000_000:
                        pipe.set(key, document, ex=self.ttl)
                pipe.execute()
        except RedisError:
            LOGGER.warning("online history cache write failed")
