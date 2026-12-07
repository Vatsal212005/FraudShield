"""Regression tests for optional engineering paths and their safety boundaries."""

import json
import os
import shutil
from dataclasses import replace
from itertools import pairwise

import joblib
import mlflow
import numpy as np
import pytest
import redis
from conftest import event
from sqlalchemy import select
from sqlalchemy.orm import Session

from fraudshield.api import create_app
from fraudshield.config import Settings
from fraudshield.database import Prediction, now_us
from fraudshield.domain import RiskDomain, Thresholds
from fraudshield.features import offline_features
from fraudshield.inference import Unavailable
from fraudshield.lifecycle import mlflow_client, promote, register_bundle, rollback
from fraudshield.monitoring import Limits, input_report
from fraudshield.online_history import HistoryCache
from fraudshield.retrain import eligible_data, fold_indices, promotion_gate
from fraudshield.streaming import ALERTS, DEAD_LETTER, PREDICTIONS, SOURCE, Envelope, process


class MemoryCache:
    def __init__(self):
        self.values = {}

    def mget(self, keys):
        return [self.values.get(key) for key in keys]

    def pipeline(self, transaction=False):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def set(self, key, value, *, ex):
        assert ex == 20
        self.values[key] = value

    def execute(self):
        pass


def test_cache_parity_with_duplicates_batch_rollback_and_cold_start(client):
    address = os.getenv("FRAUDSHIELD_TEST_REDIS_URL")
    cache = redis.Redis.from_url(address, socket_timeout=1) if address else MemoryCache()
    service = client.app.state.service
    service.history = HistoryCache(cache, service.settings.database_url, ttl=20)
    events = [event("a", 0), event("b", 60), event("c", 60, account_id="other"), event("d", 120), event("z", 86520)]
    try:
        assert service.score([events[0]]) == service.score([events[0]])
        service.score(events[1:3])
        with pytest.raises(ValueError, match="nondecreasing"):
            service.score([events[3], event("late", 10)])
        assert service.score([events[3]])[0].transaction_id == "d"
        if address:
            keys = list(cache.scan_iter(f"fraudshield:history:v1:{service.history.namespace}:*"))
            assert keys and all(0 < cache.ttl(key) <= 20 for key in keys)
            cache.delete(*keys)
        else:
            cache.values.clear()
        service.score([events[4]])
        for item, expected in offline_features(events):
            found = client.get(f"/v1/transactions/{item.transaction_id}").json()
            assert found["point_in_time_features"] == pytest.approx(expected)
            assert found["prediction"]["feature_retrieval_ms"] >= 0
    finally:
        if address:
            cache.close()


def test_streaming_distinguishes_source_replay_from_duplicate_events(client):
    source = {"topic": SOURCE, "partition": 0, "offset": 7}
    service = client.app.state.service
    service.update_policy(RiskDomain.payment, Thresholds(review=0, block=1), "tests")
    message = Envelope(stream="async-check", event=event("queued", 30)).model_dump_json().encode()
    first = process(message, source, service)
    assert [topic for topic, _, _ in first.publications] == [PREDICTIONS, ALERTS]
    assert process(message, source, service) == first
    assert not process(message, source | {"offset": 8}, service).publications
    changed = Envelope(stream="async-check", event=event("queued", 31)).model_dump_json().encode()
    assert process(changed, source | {"offset": 9}, service).publications[0][0] == DEAD_LETTER
    invalid = process(b'{"sensitive":"sample-private-data"}', source, service)
    assert "sample-private-data" not in str(invalid)
    with Session(service.engine) as db:
        assert list(db.scalars(select(Prediction.transaction_id))) == ["queued"]


def test_streaming_retries_transient_scoring_and_routes_exhaustion(client):
    source = {"topic": SOURCE, "partition": 0, "offset": 1}
    service = client.app.state.service
    payload = Envelope(stream="async-retry", event=event("retry", 40)).model_dump_json().encode()
    delays = []

    class Intermittent:
        calls = 0

        def score(self, *args, **kwargs):
            self.calls += 1
            if self.calls < 3:
                raise Unavailable("temporary failure")
            return service.score(*args, **kwargs)

    attempt = Intermittent()
    assert process(payload, source, attempt, pause=delays.append).publications[0][0] == PREDICTIONS
    assert attempt.calls == 3 and delays == [.2, .4]
    exhausted = process(payload, source, Intermittent(), attempts=2, pause=lambda _: None)
    assert exhausted.publications[0][0] == DEAD_LETTER
    assert exhausted.publications[0][2]["reason"] == "scoring_unavailable"


def test_drift_reports_distribution_shift_and_missing_schema():
    reference = {"amount": np.linspace(8, 12, 80), "history": np.arange(80, dtype=float)}
    current = [{"amount": 80.0}] * 80
    result = input_report(reference, current, Limits())
    alerts = {(item["type"], item.get("feature")) for item in result["alerts"]}
    assert ("data_drift", "amount") in alerts
    assert ("missing_feature", "history") in alerts and ("schema", None) in alerts
    same = [{"amount": x, "history": y} for x, y in zip(*reference.values(), strict=True)]
    assert not input_report(reference, same, Limits())["alerts"]


def test_matured_labels_stop_at_next_temporal_fold_and_gate_weak_models():
    times = np.arange(200, dtype=np.int64)
    labels = times % 2
    known = times + 5
    parts = fold_indices(times, labels, known)
    assert all(known[part].max() < times[next_part].min() for part, next_part in pairwise(parts))
    incumbent = {"n": 140, "positives": 40, "pr_auc": .55, "recall": .7, "false_positive_rate": .03, "estimated_loss": 500}
    assert not promotion_gate(incumbent, incumbent)["eligible"]
    assert promotion_gate(incumbent | {"pr_auc": .58, "estimated_loss": 450}, incumbent)["eligible"]


def test_label_collection_excludes_unknown_and_blocked_and_retains_history(client):
    service = client.app.state.service
    service.update_policy(RiskDomain.payment, Thresholds(review=1, block=1), "tests")
    unconfirmed, eligible = event("unconfirmed", 1), event("confirmed", 2)
    service.score([unconfirmed, eligible])
    service.update_policy(RiskDomain.payment, Thresholds(review=0, block=0), "tests")
    service.score([event("blocked", 3)])
    for transaction_id in ("confirmed", "blocked"):
        response = client.post("/v1/feedback", json={"transaction_id": transaction_id,
                               "outcome": "confirmed_fraud", "analyst_id": "analyst"})
        assert response.status_code == 201
    selected, counts = eligible_data(service, "live", RiskDomain.payment, now_us()+1, 0, False, 100)
    assert counts == {"history_rows": 3, "domain_rows": 3, "unknown_excluded": 1,
                      "blocked_excluded": 1, "eligible": 1, "positives": 1}
    assert selected[0][4] == pytest.approx(dict(offline_features([unconfirmed, eligible]))[eligible])


def test_oversize_api_input_and_public_auth_configuration(client):
    assert client.post("/v1/transactions", content=b"x" * 1_049_000).status_code == 413
    assert client.post("/v1/transactions", content=iter([b"x" * 600_000, b"x" * 600_000])).status_code == 413
    with pytest.raises(ValueError, match="protected mode"):
        create_app(Settings(require_auth=True, operator_key="a"*24, admin_key="a"*24))
    with pytest.raises(ValueError, match="protected mode"):
        create_app(Settings(require_auth=True, operator_key="a"*24, admin_key="b"*24, cors_origins="*"))


def test_registry_rejects_unqualified_and_promotes_rolls_back_only_isolated_manifest(tmp_path, model_dir):
    settings = replace(Settings(), model_dir=tmp_path, mlflow_uri=f"sqlite:///{tmp_path.as_posix()}/test-mlflow.db")
    model = RiskDomain.payment
    name = "fraudshield-payment"
    old = "1"*32
    new = "a"*32
    existing = model_dir / f"payment-{old}.joblib"
    shutil.copy2(existing, tmp_path / existing.name)
    manifest = tmp_path / "payment.json"
    manifest.write_text(json.dumps({"version": old}), encoding="utf-8")
    candidate = tmp_path / "candidate.joblib"
    joblib.dump(joblib.load(existing) | {"version": new}, candidate)
    registry = mlflow_client(settings)
    experiment = registry.create_experiment("tested-lifecycle", artifact_location=(tmp_path/"runs").as_uri())
    run = registry.create_run(experiment)
    registry.set_tag(run.info.run_id, "fraudshield.promotion_gate", "passed")
    rejected = register_bundle(settings, candidate, run.info.run_id, model, new, old, False, "unit-fixture")
    allowed = register_bundle(settings, candidate, run.info.run_id, model, new, old, True, "unit-fixture")
    registry.set_terminated(run.info.run_id, "FINISHED")
    with pytest.raises(ValueError, match="eligible"):
        promote(settings, model, rejected, old, "tests")
    with pytest.raises(ValueError, match="compared"):
        promote(settings, model, allowed, "c"*32, "tests")
    assert json.loads(manifest.read_text())["version"] == old
    assert promote(settings, model, allowed, old, "tests")["to"] == new
    assert str(registry.get_model_version_by_alias(name, "champion").version) == allowed
    assert rollback(settings, model, new, "tests")["to"] == old
    assert len(json.loads(manifest.read_text())["deployments"]) == 2
    assert not (model_dir / f"payment-{new}.joblib").exists()
    mlflow.set_tracking_uri(Settings().mlflow_uri)
