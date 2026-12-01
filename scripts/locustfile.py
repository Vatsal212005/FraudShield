"""Single-user synchronous scoring benchmark for an isolated local service."""

import csv
import json
import os
from pathlib import Path

import numpy as np
from locust import HttpUser, between, events, task
from locust.exception import StopUser

from fraudshield.synthetic import generate

TIMES = {"feature_retrieval_ms": [], "model_inference_ms": [], "decision_latency_ms": []}
COUNT = int(os.getenv("FRAUDSHIELD_LOAD_EVENTS", "600"))
SEED = int(os.getenv("FRAUDSHIELD_LOAD_SEED", "43"))


class AuthorizationUser(HttpUser):
    wait_time = between(0, 0)

    def on_start(self):
        samples, _ = generate(COUNT, SEED)
        self.payloads = iter(sample.event.model_dump(mode="json") for sample in samples)

    @task
    def authorize(self):
        payload = next(self.payloads, None)
        if payload is None:
            raise StopUser()
        key = os.getenv("FRAUDSHIELD_OPERATOR_KEY", "")
        headers = {"X-API-Key": key} if key else {}
        with self.client.post("/v1/transactions", json=payload, headers=headers, name="authorization",
                              timeout=10, catch_response=True) as response:
            if response.status_code != 200:
                response.failure(f"scoring status {response.status_code}")
                return
            scores = response.json()
            if not all(key in scores for key in TIMES):
                response.failure("missing backend timing measurements")
                return
            for key, values in TIMES.items():
                if scores[key] is not None:
                    values.append(scores[key])


@events.test_stop.add_listener
def save(environment, **_):
    stats = environment.stats.get("authorization", "POST")
    result = {
        "mode": "local synchronous HTTP", "expected_events": COUNT, "seed": SEED,
        "requests": stats.num_requests, "errors": stats.num_failures, "error_rate": stats.fail_ratio,
        "avg_http_ms": stats.avg_response_time, "http_p50_ms": stats.get_response_time_percentile(.50),
        "http_p95_ms": stats.get_response_time_percentile(.95),
        "http_p99_ms": stats.get_response_time_percentile(.99), "requests_per_second": stats.total_rps,
        "users": 1,
    }
    for key, values in TIMES.items():
        result[key] = {"n": len(values), "mean": float(np.mean(values)), "p95": float(np.percentile(values, 95))} if values else None
    path = Path(os.getenv("FRAUDSHIELD_LOAD_OUTPUT", "data/ops/locust.json"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Write the summary synchronously after the test stops. Locust's optional
    # background CSV writer can race file closure during headless shutdown.
    summary = {key: value for key, value in result.items() if not isinstance(value, dict)}
    for key in TIMES:
        summary.update({f"{key}_{stat}": value for stat, value in (result[key] or {}).items()})
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
