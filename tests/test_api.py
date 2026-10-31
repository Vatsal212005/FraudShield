from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

import pytest
from fastapi.testclient import TestClient

from fraudshield.evaluation import write_json
from fraudshield.features import offline_features
from conftest import event


def send(client: TestClient, item):
    response = client.post("/v1/transactions", json=item.model_dump(mode="json"))
    assert response.status_code == 200, response.text
    return response.json()


def test_benchmark_protocol_is_exposed_without_changing_serving_contract(client, tmp_path):
    stage = {"rows": 70, "positives": 4, "first_time": 1, "last_time": 5}
    write_json(tmp_path / "ieee" / "latest.json", {
        "dataset": "ieee", "selected": "lightgbm", "run_id": "a" * 32, "target": "payment fraud",
        "provenance": "benchmark", "feature_schema": "benchmark-v2",
        "benchmark_protocol": "previously_observed_retrospective_holdout",
        "split": {role: stage for role in ("fit", "calibration", "policy", "test")},
        "cost_assumptions": {}, "development_comparison": {"logistic": {"ap": 0.10}},
        "metrics": {"lightgbm": {"pr_auc": 0.20}},
    })
    response = client.get("/v1/models/performance", params={"dataset": "ieee"})
    assert response.status_code == 200
    assert response.json()["split"]["train"]["n"] == 70
    assert response.json()["feature_schema"] == "benchmark-v2"
    assert response.json()["benchmark_protocol"] == "previously_observed_retrospective_holdout"
    comparisons = client.get("/v1/models/comparisons", params={"dataset": "ieee"}).json()
    assert "logistic" in comparisons["development_comparison"]
    assert send(client, event("serving-bundle", 10))["risk_probability"] >= 0


def test_published_report_can_be_used_without_local_benchmark_training(client, tmp_path):
    write_json(tmp_path.parent / "reference" / "handbook" / "metrics.json",
               {"dataset": "handbook", "run_id": "b" * 32, "metrics": {"logistic": {"pr_auc": .3}},
                "reference_evaluation": {
                    "dataset": "handbook", "selected": "xgboost", "run_id": "c" * 32,
                    "target": "transaction fraud", "provenance": "benchmark", "split": {}, "cost_assumptions": {},
                    "benchmark_protocol": "reference", "metrics": {"xgboost": {"pr_auc": 0.61}},
                }})
    response = client.get("/v1/models/comparisons", params={"dataset": "handbook"})
    assert response.status_code == 200 and response.json()["run_id"] == "b" * 32
    reference = client.get("/v1/models/comparisons", params={"dataset": "handbook", "protocol": "reference"})
    assert reference.status_code == 200 and reference.json()["run_id"] == "c" * 32
    version = client.get("/v1/models/performance", params={"dataset": "handbook", "version": "c" * 32})
    assert version.status_code == 200 and version.json()["metrics"]["pr_auc"] == 0.61
    missing = client.get("/v1/models/performance", params={"dataset": "handbook", "version": "d" * 32})
    assert missing.status_code == 404


def test_online_and_offline_features_match_including_crypto_triangle(client):
    events = [
        event("ab", 0, transaction_type="crypto_transfer", wallet_id="a", recipient_wallet_id="b"),
        event("bc", 60, transaction_type="crypto_transfer", wallet_id="b", recipient_wallet_id="c",
              account_id="other"),
        event("ac", 60, transaction_type="crypto_transfer", wallet_id="a", recipient_wallet_id="c"),
        event("ad", 70, transaction_type="crypto_transfer", wallet_id="a", recipient_wallet_id="d"),
        event("payment", 80),
    ]
    response = client.post("/v1/predictions/batch", json={"events": [item.model_dump(mode="json") for item in events]})
    assert response.status_code == 200, response.text
    assert [row["domain"] for row in response.json()] == ["crypto"] * 4 + ["payment"]
    for item, expected in offline_features(events):
        detail = client.get(f"/v1/transactions/{item.transaction_id}").json()
        assert detail["point_in_time_features"] == pytest.approx(expected)
        assert detail["sql_velocity"] == {key: expected[key] for key in detail["sql_velocity"]}
    graph = client.get("/v1/crypto/graph/a?hops=2").json()
    assert {"source": "b", "target": "c"} in graph["edges"]


def test_batch_rolls_back_when_late_and_idempotency_is_serialized(client):
    data = event("retry", 100)
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(lambda _: send(client, data), range(4)))
    assert responses == [responses[0]] * 4
    assert client.get("/v1/dashboard").json()["total"] == 1
    changed = event("retry", 100, amount_usd=25)
    assert client.post("/v1/predictions", json=changed.model_dump(mode="json")).status_code == 409
    response = client.post("/v1/predictions/batch", json={"events": [
        event("would-be-inserted", 110).model_dump(mode="json"),
        event("late", 99).model_dump(mode="json"),
    ]})
    assert response.status_code == 409
    assert client.get("/v1/transactions/would-be-inserted").status_code == 404
    assert client.get("/readyz").status_code == 200


def test_policy_history_investigation_feedback_and_explanation(client):
    earlier = send(client, event("before-policy", 0))
    endpoint = "/v1/policies/payment"
    patch = {"review": 0, "block": 1, "actor": "analyst-test"}
    assert client.put(endpoint, json=patch).status_code == 401
    auth = {"X-API-Key": "test-admin"}
    assert client.put(endpoint, json={**patch, "review": 1, "block": 0}, headers=auth).status_code == 422
    response = client.put(endpoint, json=patch, headers=auth)
    assert response.status_code == 200, response.text
    new_policy = response.json()["version"]
    scored = send(client, event("investigate", 30))
    assert scored["decision"] == "manual_review"
    assert scored["policy_version"] == new_policy
    assert earlier["policy_version"] != new_policy
    assert len(client.get(endpoint + "/history").json()) == 2
    assert client.get("/v1/alerts").json()[-1]["transaction_id"] == "investigate"
    case = client.post("/v1/cases", json={"transaction_id": "investigate", "reason": "risk_alert"}).json()
    assert client.patch(f'/v1/cases/{case["case_id"]}', json={"status": "investigating"}).json()["status"] == "investigating"
    assert client.get("/v1/cases").json()[0]["transaction_id"] == "investigate"
    feedback = {"transaction_id": "investigate", "outcome": "confirmed_fraud", "analyst_id": "analyst-test"}
    assert client.post("/v1/feedback", json=feedback).status_code == 201
    assert client.get("/v1/transactions/investigate/feedback").json()[0]["outcome"] == "confirmed_fraud"
    explain = client.get("/v1/transactions/investigate/explanation")
    assert explain.status_code == 200, explain.text
    assert explain.json()["method"] == "SHAP"
    assert explain.json()["risk_probability"] == scored["risk_probability"]
    assert len(explain.json()["contributions"]) > 5
    assert client.get("/v1/accounts/account-main/risk").json()["event_count"] == 2


def test_replay_controls_and_actual_scoring(client):
    response = client.post("/v1/simulation/start", json={
        "mode": "scenario", "scenario": "card_testing", "count": 20, "events_per_second": 10,
    })
    assert response.status_code == 202
    stream = response.json()["stream"]
    assert client.post("/v1/simulation/control", json={"action": "pause"}).json()["state"] == "paused"
    assert client.post("/v1/simulation/control", json={"action": "speed", "events_per_second": 100}).status_code == 200
    assert client.post("/v1/simulation/control", json={"action": "resume"}).json()["state"] == "running"
    deadline = monotonic() + 7
    while monotonic() < deadline and client.get("/v1/simulation").json()["state"] != "completed":
        sleep(0.04)
    assert client.get("/v1/simulation").json()["processed"] == 20
    rows = client.get("/v1/transactions", params={"stream": stream}).json()
    assert len(rows) == 20
    assert any(row["simulation_label"] == 1 for row in rows)
    assert all(row["model_version"] and row["decision_latency_ms"] >= row["model_inference_ms"] for row in rows)
    assert client.get("/v1/dashboard").json()["total"] == 0


def test_sensitive_payload_fields_and_naive_timestamp_are_rejected(client):
    payload = event("validation", 0).model_dump(mode="json")
    response = client.post("/v1/predictions", json={**payload, "card_number": "1234567891234567"})
    assert response.status_code == 422
    assert "1234567891234567" not in response.text
    assert client.post("/v1/predictions", json={**payload, "occurred_at": "2025-04-01T00:00:00"}).status_code == 422
