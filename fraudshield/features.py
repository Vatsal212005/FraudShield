from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from itertools import groupby
from math import asin, cos, radians, sin, sqrt

import networkx as nx

from .domain import Event, RiskDomain, TransactionType

WINDOWS = {"count_1m": 60, "count_5m": 300, "count_1h": 3600, "count_24h": 86400}
CURRENT = ("amount_usd", "hour", "day_of_week", "is_crypto_transfer", "account_age_days")
BEHAVIOR = (
    *WINDOWS, "historical_mean_amount", "amount_deviation", "seconds_since_previous",
    "unique_recipients_24h", "failed_count_24h", "merchant_interactions",
)
DEVICE_GEO = ("new_device", "other_accounts_on_device", "unusual_country", "distance_km")
GRAPH = ("wallet_frequency_24h", "wallet_degree", "wallet_clustering", "illicit_neighbor_share")
FEATURE_SCHEMA = "event-v1"
FEATURES = {
    RiskDomain.payment: (*CURRENT, *BEHAVIOR, *DEVICE_GEO),
    RiskDomain.crypto: (*CURRENT, *BEHAVIOR, *DEVICE_GEO, *GRAPH),
}


@dataclass(frozen=True)
class WalletFact:
    wallet_id: str
    known_at: datetime


@dataclass
class AccountHistory:
    events_24h: deque[Event] = field(default_factory=deque)
    windows: dict[str, deque[datetime]] = field(default_factory=lambda: {key: deque() for key in WINDOWS})
    recipient_counts: Counter[str] = field(default_factory=Counter)
    failures: int = 0
    total: float = 0
    count: int = 0
    devices: set[str] = field(default_factory=set)
    countries: set[str] = field(default_factory=set)
    merchants: Counter[str] = field(default_factory=Counter)
    previous: Event | None = None

    def expire(self, now: datetime) -> None:
        for key, seconds in WINDOWS.items():
            lower = now - timedelta(seconds=seconds)
            timestamps = self.windows[key]
            while timestamps and timestamps[0] < lower:
                timestamps.popleft()
        lower = now - timedelta(days=1)
        while self.events_24h and self.events_24h[0].occurred_at < lower:
            previous = self.events_24h.popleft()
            if recipient := previous.recipient_wallet_id:
                self.recipient_counts[recipient] -= 1
                if self.recipient_counts[recipient] == 0:
                    del self.recipient_counts[recipient]
            self.failures -= int(previous.prior_auth_failed)

    def observe(self, event: Event) -> None:
        self.expire(event.occurred_at)
        self.events_24h.append(event)
        for timestamps in self.windows.values():
            timestamps.append(event.occurred_at)
        if event.recipient_wallet_id:
            self.recipient_counts[event.recipient_wallet_id] += 1
        self.failures += int(event.prior_auth_failed)
        self.total += event.amount_usd
        self.count += 1
        self.devices.add(event.device_id)
        if event.country:
            self.countries.add(event.country)
        if event.merchant_id:
            self.merchants[event.merchant_id] += 1
        self.previous = event


def distance_km(previous: Event | None, current: Event) -> float:
    if previous is None or previous.latitude is None or current.latitude is None:
        return 0.0
    lat1, lat2 = radians(previous.latitude), radians(current.latitude)
    lon_difference = radians(current.longitude - previous.longitude)
    angle = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin(lon_difference / 2) ** 2
    return 2 * 6371.0 * asin(sqrt(min(1, angle)))


class FeatureState:
    """State contains only events older than the group being scored."""

    def __init__(self) -> None:
        self.accounts: dict[str, AccountHistory] = defaultdict(AccountHistory)
        self.device_accounts: dict[str, set[str]] = defaultdict(set)
        self.graph = nx.Graph()
        self.wallet_events: dict[str, deque[datetime]] = defaultdict(deque)
        self.illicit_since: dict[str, datetime] = {}

    def observe(self, event: Event) -> None:
        self.accounts[event.account_id].observe(event)
        self.device_accounts[event.device_id].add(event.account_id)
        self.observe_graph(event.wallet_id, event.recipient_wallet_id, event.occurred_at)

    def observe_graph(self, wallet: str | None, recipient: str | None, occurred_at: datetime) -> None:
        if wallet:
            self.graph.add_node(wallet)
            self.wallet_events[wallet].append(occurred_at)
            if recipient:
                self.graph.add_edge(wallet, recipient)
                self.wallet_events[recipient].append(occurred_at)

    def add_fact(self, fact: WalletFact) -> None:
        existing = self.illicit_since.get(fact.wallet_id, fact.known_at)
        self.illicit_since[fact.wallet_id] = min(existing, fact.known_at)

    def values(self, event: Event) -> dict[str, float]:
        now = event.occurred_at
        history = self.accounts[event.account_id]
        history.expire(now)
        previous = history.previous
        mean = history.total / history.count if history.count else 0.0
        values = {
            "amount_usd": event.amount_usd,
            "hour": now.hour,
            "day_of_week": now.weekday(),
            "is_crypto_transfer": float(event.transaction_type == TransactionType.crypto_transfer),
            "account_age_days": (now - event.account_opened_at).total_seconds() / 86400,
            **{key: len(timestamps) for key, timestamps in history.windows.items()},
            "historical_mean_amount": mean,
            "amount_deviation": (event.amount_usd - mean) / max(mean, 1) if history.count else 0.0,
            "seconds_since_previous": (now - previous.occurred_at).total_seconds() if previous else -1.0,
            "unique_recipients_24h": len(history.recipient_counts),
            "failed_count_24h": history.failures,
            "merchant_interactions": history.merchants[event.merchant_id],
            "new_device": float(event.device_id not in history.devices),
            "other_accounts_on_device": len(self.device_accounts[event.device_id] - {event.account_id}),
            "unusual_country": float(bool(event.country and history.countries and event.country not in history.countries)),
            "distance_km": distance_km(previous, event),
        }
        if event.wallet_id:
            timestamps = self.wallet_events[event.wallet_id]
            lower = now - timedelta(days=1)
            while timestamps and timestamps[0] < lower:
                timestamps.popleft()
            neighbors = list(self.graph[event.wallet_id]) if event.wallet_id in self.graph else []
            share = sum(self.illicit_since.get(node, now) < now for node in neighbors)
            values.update(
                wallet_frequency_24h=len(timestamps),
                wallet_degree=len(neighbors),
                wallet_clustering=nx.clustering(self.graph, event.wallet_id) if neighbors else 0.0,
                illicit_neighbor_share=share / len(neighbors) if neighbors else 0.0,
            )
        return {name: float(values[name]) for name in FEATURES[event.domain]}


def offline_features(
    events: Iterable[Event], facts: Iterable[WalletFact] = ()
) -> Iterator[tuple[Event, dict[str, float]]]:
    state = FeatureState()
    for fact in facts:
        state.add_fact(fact)
    ordered = sorted(events, key=lambda event: (event.occurred_at, event.transaction_id))
    for _, same_time in groupby(ordered, key=lambda event: event.occurred_at):
        group = list(same_time)
        for event in group:
            yield event, state.values(event)
        for event in group:
            state.observe(event)
