"""Exercise a running FraudShield API over HTTP and verify SSE resumption."""

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
from dotenv import load_dotenv


def check(response: httpx.Response):
    response.raise_for_status()
    return response.json()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    options = parser.parse_args()
    load_dotenv()
    key = os.getenv("FRAUDSHIELD_OPERATOR_KEY")
    headers = {"X-API-Key": key} if key else {}
    token = uuid4().hex[:12]
    now = datetime.now(UTC)
    card = {
        "transaction_id": f"smoke-card-{token}", "account_id": f"smoke-account-{token}",
        "occurred_at": now.isoformat(), "account_opened_at": (now - timedelta(days=90)).isoformat(),
        "transaction_type": "debit_card", "amount_usd": 24.75, "device_id": f"smoke-device-{token}",
        "merchant_id": "smoke-merchant", "country": "US",
    }
    crypto = {
        **card, "transaction_id": f"smoke-crypto-{token}", "transaction_type": "crypto_transfer",
        "occurred_at": (now + timedelta(microseconds=1)).isoformat(), "merchant_id": None,
        "wallet_id": f"smoke-wallet-{token}", "recipient_wallet_id": f"smoke-recipient-{token}",
    }
    with httpx.Client(base_url=options.base_url, headers=headers, timeout=25, trust_env=False) as client:
        readiness = check(client.get("/readyz"))
        assert readiness["status"] == "ready"
        results = check(client.post("/v1/predictions/batch", json={"events": [card, crypto]}))
        assert [row["domain"] for row in results] == ["payment", "crypto"]
        assert check(client.post("/v1/predictions", json=card)) == results[0]
        for row in results:
            transaction_path = f'/v1/transactions/{row["transaction_id"]}'
            detail = check(client.get(transaction_path))
            assert all(detail["point_in_time_features"][key] == value for key, value in detail["sql_velocity"].items())
            explanation = check(client.get(f"{transaction_path}/explanation"))
            assert explanation["method"] == "SHAP" and explanation["contributions"]
            assert explanation["risk_probability"] == row["risk_probability"]
        graph = check(client.get(f'/v1/crypto/graph/{crypto["wallet_id"]}'))
        assert any(edge["target"] == crypto["recipient_wallet_id"] for edge in graph["edges"])
        assert check(client.get("/v1/models/comparisons"))["metrics"]
        with client.stream("GET", "/v1/stream", headers={"Last-Event-ID": str(results[0]["seq"])}) as response:
            response.raise_for_status()
            assert response.headers["Content-Type"].startswith("text/event-stream")
            for line in response.iter_lines():
                if line.startswith("data: "):
                    assert json.loads(line.removeprefix("data: "))["seq"] == results[1]["seq"]
                    break
            else:
                raise AssertionError("expected a transaction on the SSE stream")
    print(json.dumps({"readiness": readiness, "HTTP_scoring_SHAP_graph_and_SSE": "passed", "decisions": results},
                     indent=2))


if __name__ == "__main__":
    main()
