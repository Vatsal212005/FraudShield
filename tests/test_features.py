from datetime import timedelta
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from conftest import START, event

from fraudshield.features import WalletFact, offline_features
from fraudshield.preprocessing import history
from fraudshield.sequential import sequences
from fraudshield.synthetic import SCENARIOS, generate
from fraudshield.training import chronological_splits


def test_velocity_uses_strictly_earlier_events_and_inclusive_lower_boundary():
    data = [
        event("at-boundary", 0, amount_usd=10, prior_auth_failed=True),
        event("same-time-a", 60, amount_usd=3000, prior_auth_failed=True),
        event("same-time-b", 60, device_id="new", country="GB", latitude=51.5, longitude=-0.1),
        event("later", 61),
        event("future", 60 * 60 * 30, amount_usd=99999),
    ]
    rows = {item.transaction_id: row for item, row in offline_features(reversed(data))}
    same = rows["same-time-b"]
    assert same["count_1m"] == 1
    assert same["count_24h"] == 1
    assert same["historical_mean_amount"] == 10
    assert same["seconds_since_previous"] == 60
    assert same["failed_count_24h"] == 1
    assert same["new_device"] == 1
    assert same["unusual_country"] == 1
    assert same["distance_km"] > 5000
    assert same["merchant_interactions"] == 1
    assert rows["later"]["count_1m"] == 2
    assert rows["later"]["count_5m"] == 3
    assert rows["future"]["count_24h"] == 0
    assert rows["future"]["historical_mean_amount"] == 762.5


def test_wallet_facts_and_edges_only_become_available_after_their_time():
    def crypto(tx: str, time: int, wallet: str, other: str):
        return event(tx, time, transaction_type="crypto_transfer", wallet_id=wallet, recipient_wallet_id=other)

    events = [
        crypto("ab", 1, "a", "b"), crypto("bc", 2, "b", "c"), crypto("ac", 3, "a", "c"),
        crypto("before", 5, "a", "d"), crypto("at", 8, "a", "d"),
        crypto("after", 9, "a", "d"), crypto("future", 10, "a", "future-wallet"),
    ]
    facts = [WalletFact("b", START + timedelta(seconds=8)), WalletFact("future-wallet", START)]
    rows = {item.transaction_id: row for item, row in offline_features(events, facts)}
    assert rows["before"]["wallet_clustering"] == 1
    assert rows["before"]["wallet_degree"] == 2
    assert rows["at"]["illicit_neighbor_share"] == 0
    assert rows["after"]["illicit_neighbor_share"] == pytest.approx(1 / 3)
    assert rows["after"]["wallet_frequency_24h"] == 4


def test_benchmark_features_exclude_ties_and_later_rows():
    frame = pd.DataFrame({"group": ["a", "a", "a", "a", "b"]})
    features = history(frame, frame.group, np.array([0, 60, 60, 61, 100]), np.array([10, 20, 50, 100, 3]), "account")
    assert features.account_count_1m.tolist() == [0, 1, 1, 2, 0]
    assert features.account_mean_amount.iloc[3] == pytest.approx(80 / 3)


def test_sequence_excludes_same_time_peer_and_other_accounts():
    events = [event("a", 0), event("b", 1), event("c", 1), event("d", 3, account_id="other"), event("e", 4)]
    values, mask = sequences(events, np.arange(1, 6, dtype=np.float32).reshape((-1, 1)), length=5)
    assert values[1, mask[1], 0].tolist() == [1, 2]
    assert values[2, mask[2], 0].tolist() == [1, 3]
    assert values[3, mask[3], 0].tolist() == [4]
    assert values[4, mask[4], 0].tolist() == [1, 2, 3, 5]


def test_partitions_keep_equal_timestamps_together():
    times = np.repeat(np.arange(12), 4)
    labels = np.tile(np.array([0, 1]), 24)
    folds = chronological_splits(times, labels)
    for earlier, later in pairwise(folds):
        assert times[earlier][-1] < times[later][0]
    assert sum(len(labels[fold]) for fold in folds) == len(labels)


def test_seeded_replay_produces_all_named_scenarios_and_opaque_identifiers():
    one, facts = generate(180, 45, mode="scenario")
    two, other_facts = generate(180, 45, mode="scenario")
    assert one == two
    assert facts == other_facts
    assert {sample.scenario for sample in one if sample.label} == set(SCENARIOS)
    assert all("label" not in sample.event.model_dump() for sample in one)
    assert len({sample.event.transaction_id for sample in one}) == len(one)
