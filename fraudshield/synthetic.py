from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal

import numpy as np

from .domain import Event, TransactionType
from .features import WalletFact

Mode = Literal["normal", "increased_fraud", "drift", "scenario"]
SCENARIOS = (
    "stolen_card", "account_takeover", "card_testing", "high_velocity",
    "unusual_spending", "unfamiliar_device", "geographical_anomaly",
    "suspicious_transfer", "coordinated_accounts",
)
LOCATIONS = (("US", 40.71, -74.0), ("GB", 51.50, -0.12), ("IN", 19.08, 72.88), ("SG", 1.35, 103.82))


@dataclass(frozen=True)
class Sample:
    event: Event
    label: int
    scenario: str


@dataclass(frozen=True)
class Profile:
    opening: datetime
    typical_amount: float
    home: tuple[str, float, float]
    devices: tuple[str, str]
    merchants: tuple[str, ...]
    wallet_id: str
    contacts: tuple[str, ...]


def generate(
    count: int = 6000,
    seed: int = 42,
    accounts: int = 140,
    fraud_rate: float = 0.065,
    mode: Mode = "normal",
    scenario: str | None = None,
    *,
    quiet_fraud_stress: bool = False,
    crypto_fraction: float = 0.33,
) -> tuple[list[Sample], list[WalletFact]]:
    if count < 1 or accounts < 8 or not 0 < fraud_rate < 1 or not 0 <= crypto_fraction <= 1:
        raise ValueError("invalid transaction count, accounts, fraud rate or crypto fraction")
    if scenario and scenario not in SCENARIOS:
        raise ValueError("unrecognized scenario")
    rng = np.random.default_rng(seed)
    start = datetime(2024, 1, 1, tzinfo=UTC)
    profiles = [
        Profile(
            opening=start - timedelta(days=int(rng.integers(7, 900))),
            typical_amount=float(rng.lognormal(3.4, 0.85)),
            home=LOCATIONS[int(rng.integers(len(LOCATIONS)))],
            devices=(f"device-{index}-0", f"device-{index}-1"),
            merchants=tuple(f"merchant-{value}" for value in rng.choice(75, 5, replace=False)),
            wallet_id=f"wallet-{index}",
            contacts=tuple(f"wallet-{(index + offset) % accounts}" for offset in (1, 2, 5)),
        )
        for index in range(accounts)
    ]
    facts = [WalletFact(f"registry-wallet-{index}", start + timedelta(days=3 + index)) for index in range(4)]
    samples: list[Sample] = []
    now = start
    episode: deque[tuple[int, str]] = deque()
    effective_rate = min(0.45, fraud_rate * 2.5) if mode == "increased_fraud" else fraud_rate
    for index in range(count):
        if episode:
            account, behavior = episode.popleft()
            seconds = int(rng.integers(4, 18))
        else:
            account = int(rng.integers(accounts))
            seconds = int(rng.integers(25, 950))
            behavior = "legitimate"
            if mode == "scenario" and index % 18 == 8:
                behavior = scenario or SCENARIOS[(index // 18) % len(SCENARIOS)]
            elif rng.random() < effective_rate and mode != "scenario":
                behavior = str(rng.choice(SCENARIOS))
                if quiet_fraud_stress:
                    behavior = "quiet_fraud"
            if behavior in {"card_testing", "high_velocity", "coordinated_accounts"}:
                related = (account, account, account)
                if behavior == "coordinated_accounts":
                    related = tuple((account + offset) % accounts for offset in (1, 2, 3))
                episode.extend((related_account, behavior) for related_account in related)
            elif mode != "scenario" and rng.random() < 0.05:
                episode.extend((account, "legitimate") for _ in range(2))
        now += timedelta(seconds=seconds)
        profile = profiles[account]
        crypto = rng.random() < crypto_fraction
        if behavior in {"suspicious_transfer", "coordinated_accounts"}:
            crypto = True
        elif behavior in {"stolen_card", "card_testing"}:
            crypto = False
        transfer = crypto and (rng.random() < 0.65 or behavior in {"suspicious_transfer", "coordinated_accounts"})
        kind = TransactionType.debit_card
        if crypto:
            kind = TransactionType.crypto_transfer if transfer else TransactionType.crypto_purchase
        recipient = str(rng.choice(profile.contacts)) if transfer else None
        amount = profile.typical_amount * float(rng.lognormal(0, 0.52))
        device = profile.devices[int(rng.random() < 0.18)]
        country, lat, lon = profile.home
        merchant = str(rng.choice(profile.merchants)) if rng.random() < 0.88 else f"merchant-{rng.integers(75)}"
        failed = rng.random() < 0.035
        if rng.random() < 0.07:
            device = f"visitor-{rng.integers(accounts * 4)}"
        if rng.random() < 0.035:
            country, lat, lon = LOCATIONS[int(rng.integers(len(LOCATIONS)))]
        if behavior in {"stolen_card", "account_takeover", "unfamiliar_device"} and rng.random() < 0.81:
            device = f"visitor-{rng.integers(accounts * 4)}"
        if behavior in {"stolen_card", "geographical_anomaly"} and rng.random() < 0.86:
            country, lat, lon = LOCATIONS[(LOCATIONS.index(profile.home) + int(rng.integers(1, 4))) % 4]
        if behavior in {"unusual_spending", "account_takeover", "suspicious_transfer"}:
            amount *= float(rng.lognormal(1.15, 0.65))
        if behavior == "card_testing":
            amount *= float(rng.uniform(0.02, 0.16))
            failed = rng.random() < 0.55
        if behavior == "coordinated_accounts":
            device = f"shared-{rng.integers(3)}"
            recipient = "registry-wallet-0"
        if behavior == "suspicious_transfer" and rng.random() < 0.71:
            recipient = f"registry-wallet-{rng.integers(4)}"
        if behavior == "quiet_fraud":
            amount *= float(rng.uniform(0.92, 1.14))
        if mode == "drift":
            amount *= 1.8
            if rng.random() < 0.20:
                device = f"visitor-{rng.integers(accounts * 4)}"
        event = Event(
            transaction_id=f"synth-{seed}-{index:09d}", account_id=f"account-{account}",
            occurred_at=now, account_opened_at=profile.opening, transaction_type=kind,
            amount_usd=round(max(0.01, amount), 2), device_id=device, merchant_id=merchant if not transfer else None,
            wallet_id=profile.wallet_id if crypto else None, recipient_wallet_id=recipient,
            country=country, latitude=lat, longitude=lon, prior_auth_failed=failed,
        )
        samples.append(Sample(event, int(behavior != "legitimate"), behavior))
    return samples, facts
