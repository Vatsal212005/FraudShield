# FraudShield frontend API

Use a base URL of `http://127.0.0.1:8000` for the default local or Compose backend. `/docs` exposes Swagger UI and `/openapi.json` provides the machine-readable contract. The frontend can call read and operational routes with an operator key when configured. Use a server-side proxy for authenticated deployments so browser code never receives the shared operator or administrator keys.

## Score a transaction

`POST /v1/transactions` and `POST /v1/predictions` both score and persist the event. Send an opaque `transaction_id`, `account_id`, and `device_id`, a timezone-aware `occurred_at` and `account_opened_at`, a positive normalized USD amount, and the transaction type. Optional coordinates are rounded to one decimal place before feature computation and persistence. If supplied, latitude and longitude travel together. Send only tokenized identifiers and coarse transaction location. Omit card numbers, CVVs, private keys and customer identifying data.

```json
{
  "transaction_id": "demo-card-001",
  "account_id": "account-a",
  "occurred_at": "2026-12-06T10:00:00Z",
  "account_opened_at": "2025-07-01T00:00:00Z",
  "transaction_type": "debit_card",
  "amount_usd": 47.25,
  "device_id": "device-a",
  "merchant_id": "merchant-a",
  "country": "IN",
  "latitude": 19.1,
  "longitude": 72.9
}
```

For `crypto_purchase`, include `wallet_id`. For `crypto_transfer`, also include a distinct `recipient_wallet_id`. The crypto score describes suspicious activity in the trained target domain. The payment score describes modeled debit card fraud. The synthetic artifact provenance applies to both.

Example response shape with illustrative values

```json
{
  "seq": 418,
  "stream": "live",
  "transaction_id": "demo-card-001",
  "occurred_at": "2026-12-06T10:00:00Z",
  "domain": "payment",
  "risk_probability": 0.12,
  "risk_score": 12,
  "decision": "manual_review",
  "model_name": "lightgbm",
  "model_version": "9365a0cb68f441469f269514ce39d459",
  "policy_version": "9365a0cb68f441469f269514ce39d459-default",
  "feature_schema": "event-v1",
  "provenance": "fraudshield_synthetic",
  "indicators": ["New device with account history"],
  "model_inference_ms": 2.1,
  "decision_latency_ms": 6.5,
  "simulation_label": null,
  "simulation_scenario": null
}
```

Render the returned `decision` because it reflects the active policy. The rule-based `indicators` summarize familiar signals, and the SHAP route supplies model contributions. The service records model scoring time and server decision time separately. The HTTP `Server-Timing` header also captures server handling through the response headers, including the database commit on scoring requests. Browser transit time is additional.

Send new live events in nondecreasing event time. An identical event with the same ID returns its persisted score and decision. A changed payload for a previously used ID or a new event older than the latest live event returns `409`. Equal timestamps are accepted, and same-time events are excluded from each other’s features. Batch scoring takes `{"events":[...]}` with 1–100 events in order. A rejected event rolls back the new writes in the batch.

## Endpoints

Pass `X-API-Key` for configured operator routes. Policy updates and the wallet registry always require an administrator key. `GET /healthz` and `GET /readyz` have no key requirement.

| Method and path | Input | Response |
|---|---|---|
| `GET /healthz` | None | Liveness status |
| `GET /readyz` | None | Database status, active model domains and Redis status. HTTP 503 when the DB or trained models are unavailable |
| `POST /v1/transactions`, `POST /v1/predictions` | Transaction event | Persisted score and decision |
| `POST /v1/predictions/batch` | `{"events":[...]}` | Array of persisted scores in request order |
| `GET /v1/transactions` | `stream`, `after_seq`, `limit`, optional `domain` | Ascending scores to paginate by last `seq` |
| `GET /v1/transactions/{transaction_id}` | `stream` | Original normalized event, score, features, SQL velocity values and storage time |
| `GET /v1/transactions/{transaction_id}/explanation` | `stream` | SHAP base value and sorted `{feature,value,shap_value}` contributions for the saved model version and output scale |
| `GET /v1/accounts/{account_id}/risk` | `stream` | Event and decision counts and most recent related score |
| `GET /v1/wallets/{wallet_id}/risk` | `stream` | Combined wallet event count, decision counts, and most recent related score |
| `GET /v1/crypto/graph/{wallet_id}` | `stream`, `hops` (1–2), `limit` | Center, node IDs and directed `{source,target}` edges |
| `GET /v1/alerts` | `stream`, `after_seq`, `limit`, optional `domain` | Manual-review and blocked decisions |
| `POST /v1/cases` | `{"transaction_id":"…","stream":"live","reason":"risk_alert"}` | HTTP 201 with one new case for the transaction |
| `GET /v1/cases` | `stream`, optional `status`, `offset`, `limit` | Investigation cases |
| `PATCH /v1/cases/{case_id}` | `{"status":"investigating"}` | Updated case |
| `POST /v1/feedback` | `{"transaction_id":"…","outcome":"confirmed_fraud","analyst_id":"analyst-a","stream":"live"}` | HTTP 201 and an append-only feedback entry |
| `GET /v1/transactions/{transaction_id}/feedback` | `stream`, `limit` | Analyst feedback history |
| `GET /v1/dashboard` | `stream` | Decision counts by domain and number of open cases |
| `GET /v1/models/comparisons` | `dataset`, optional `protocol` | Selected model, candidate comparisons, and split boundaries for the requested protocol |
| `GET /v1/models/performance` | `dataset`, optional `model`, `version`, `protocol` | Metrics for a single model in a specific or latest run |
| `GET /v1/models/versions` | None | Active versions, provenance and policy defaults, plus saved deployment versions |
| `GET /v1/policies/{domain}` | `payment` or `crypto` | Active policy for the loaded model version |
| `GET /v1/policies/{domain}/history` | `limit` | Version history |
| `PUT /v1/policies/{domain}` | Administrator key and `{"review":0.15,"block":0.75,"actor":"risk-admin"}` | New policy version. Earlier decision records retain their version |
| `POST /v1/admin/illicit-wallets` | Administrator key and `{"wallet_id":"wallet-a","actor":"risk-admin"}` | Recorded wallet information and server-stamped `known_at` |
| `GET /v1/simulation` | None | Replay state, stream, counts, and speed |
| `POST /v1/simulation/start` | Mode, seed, count, events per second and optional named scenario | HTTP 202, state and isolated replay stream |
| `POST /v1/simulation/control` | `{"action":"pause"}`, `resume`, `stop`, or `{"action":"speed","events_per_second":20}` | Updated replay state |
| `GET /v1/stream` | `stream`, `after_seq` and/or `Last-Event-ID` | Server-Sent Events with persisted scores and stable replay cursor |

Supported case reasons are `risk_alert`, `analyst_referral`, and `customer_report`. Case states are `open`, `investigating`, and `closed`. Feedback outcomes are `confirmed_fraud`, `confirmed_illicit` (crypto), `legitimate`, and `inconclusive`. Feedback storage remains separate from the wallet registry. Available benchmark names are `synthetic_payment`, `synthetic_crypto`, `ieee`, `handbook`, `elliptic_tx`, and `elliptic_wallet`.

The latest IEEE-CIS, Handbook, and Elliptic transaction reports default to `benchmark_protocol: "temporal"`. Add `protocol=reference` to either evaluation endpoint to display its separate published-protocol assessment. Compare candidate development metrics within one protocol. The selected model’s `metrics` are measured on its retrospective holdout. The evaluation endpoints use the shipped reports when local training output is absent. Serving-model versions remain available through `/v1/models/versions`.

```http
GET /v1/models/performance?dataset=ieee&protocol=reference
GET /v1/models/comparisons?dataset=elliptic_tx&protocol=temporal
```

Example fields from the IEEE-CIS reference response

```json
{
  "dataset": "ieee",
  "benchmark_protocol": "reference",
  "run_id": "da2f1f1f1cd048a682910fb1a5596133",
  "model": "lightgbm",
  "feature_schema": "benchmark-v3",
  "split": {"test": {"n": 147635, "positives": 5100}},
  "metrics": {"pr_auc": 0.56211, "roc_auc": 0.91742, "f1": 0.53794}
}
```

The response identifies the dataset, protocol, run ID, selected model, split sizes and positive counts, and feature schema. In `metrics`, `pr_auc` is Average Precision and the confusion matrix is ordered `[[TN, FP], [FN, TP]]`. `fixed_fpr_recall` distinguishes observed ROC diagnostic recall from recall and realized FPR at a threshold frozen on development data. `reference_check` in the comparison response gives the independently fitted published baseline where applicable. The Handbook reference response includes `reference_eligible_metrics` for the published card-eligibility cohort. Request a saved run through `version=<run_id>` on the performance endpoint. Requests for an unavailable protocol or run return `404`.

## Server-Sent Events and replay

Load an initial page, read its greatest `seq`, then connect to `/v1/stream?stream=live&after_seq=418` using that cursor. For configured operator authentication, a fetch-based SSE client or a server proxy can forward the key in a header. On reconnect send `Last-Event-ID` or reuse the last sequence in `after_seq`. Deduplicate by `(stream, seq)`. Redis wakes stream readers after commit. Durable history and the cursor support catch-up after missed notifications.

```text
id: 419
event: transaction
data: {"seq":419,"stream":"live","transaction_id":"demo-crypto-002","domain":"crypto",...}
```

Example deterministic replay request

```json
{
  "mode": "scenario",
  "scenario": "card_testing",
  "count": 60,
  "seed": 43,
  "events_per_second": 12
}
```

Connect to the `stream` returned by the start endpoint for history, metrics, and SSE. Modes are `normal`, `increased_fraud`, `drift`, and `scenario`. Named scenarios are `stolen_card`, `account_takeover`, `card_testing`, `high_velocity`, `unusual_spending`, `unfamiliar_device`, `geographical_anomaly`, `suspicious_transfer`, and `coordinated_accounts`. A replay score has the same shape as a live score and also carries its simulator label and scenario. The active replay keeps its controls in the backend process. Use one Uvicorn worker for replay controls.

## Errors

`401` means a required API key is missing or invalid. `404` means the requested entity, report, or model is absent. `409` covers event ordering, ID conflicts, duplicate cases, and invalid replay state transitions. `422` contains field validation errors. `503` indicates an unavailable dependency or missing configuration or artifact. Decisions are safe to retry with the same transaction ID and event content after a transport error.

## Operator console data

The web console sends same-origin requests through its Next.js proxy. The proxy identifies administrative calls and supplies the corresponding backend credential server-side. The underlying FastAPI routes below are also available to trusted clients.

| Method and path | Inputs and result |
|---|---|
| GET /v1/console/streams | Recent persisted streams with event counts and their latest recorded times. |
| GET /v1/console/overview | Stream, payment domain or type, and optional timezone-aware start and end. Returns decisions, time buckets, risk bands, labeled metrics, amounts, top flagged accounts, recent alerts, and latency. The end boundary is exclusive. |
| GET /v1/console/records | The same cohort filters plus search, account, wallet, decision, minimum risk, and alerts-only. Accepts limit up to 200, offset, sort and order. Returns total matches, the full stream cursor, and event/prediction pairs. Sort values are seq, time, risk, amount, and latency. |
| GET /v1/console/export | The same cohort filters as records. Streams a CSV of the full match set with spreadsheet-safe text values. |
| GET /v1/console/transactions/{transaction_id}/notes | Stream and optional limit. Returns append-only notes and recorded status changes. |
| POST /v1/console/transactions/{transaction_id}/notes | Stream and a JSON body containing message and actor. Persists an analyst note. |
| GET /v1/console/wallets/{wallet_id}/classification | Stream. Returns the known-illicit registry state or unknown. Wallet graph responses also include the latest associated score and registry indicator for each bounded node. |
| GET /v1/console/monitoring | Stream and domain. Returns current and prior active-model score histograms, feature missingness, and standardized feature mean shifts against the saved reference input. |
| POST /v1/console/policy-preview | Labeled replay stream, domain, review and block. Returns hypothetical decisions, threshold metrics, and cost components using persisted scores from the active model. |
| GET /v1/models/visuals | Dataset, optional protocol, and asset. Available assets are curves, importance, importance-data, and confusion. PNG assets and importance values come from the selected saved evaluation. |

Case lists accept transaction_id or account_id. A case can be escalated, and status changes record an optional actor. Replay start accepts a crypto_fraction between 0 and 1. Targeted fraud scenarios can keep their designated payment type.

Example threshold estimate request

```json
{"stream":"replay-<recorded-run-id>","domain":"payment","review":0.2,"block":0.75}
```

The protected risk policy write remains the existing PUT endpoint and uses the administrator credential. Preview calls do not change the active policy.
