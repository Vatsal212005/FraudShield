# FraudShield

### Machine learning for debit-card fraud detection and cryptocurrency risk intelligence

[![Release](https://img.shields.io/badge/release-v1.0.1-2563eb)](https://github.com/Vatsal212005/FraudShield/releases/tag/v1.0.1)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Engineering validation](https://github.com/Vatsal212005/FraudShield/actions/workflows/engineering.yml/badge.svg?branch=main)](https://github.com/Vatsal212005/FraudShield/actions/workflows/engineering.yml)

FraudShield is an end-to-end fraud risk engineering platform that combines transaction classification, point-in-time behavioral features, explainable predictions, event streaming, analyst investigations and controlled model lifecycle management. It provides a working local risk operations console rather than stopping at an offline classification notebook.

The project addresses two related but distinct problems: identifying suspicious debit-card activity at authorization time and assessing risk in cryptocurrency transactions and wallet relationships. A scoring service turns available transaction context into a calibrated probability, applies a versioned risk policy, and persists the decision and supporting evidence for investigation. An independent research pipeline evaluates models on historical public datasets under explicitly defined protocols.

**The live demonstration uses synthetic-data models. Public benchmark reports are separate retrospective research assessments, not models serving real financial transactions.** The source is public; the application runs locally.

[Quickstart](#quickstart) · [Architecture](#system-architecture) · [ML results](#model-performance) · [API](#api-and-integration) · [Engineering benchmarks](#engineering-benchmarks) · [Release](https://github.com/Vatsal212005/FraudShield/releases/tag/v1.0.1)

![FraudShield risk overview with persisted synthetic replay data](docs/screenshots/overview.png)

| Payment risk model | Crypto risk model | HTTP scoring | Automated verification |
|---|---|---|---|
| 0.9081 ROC-AUC | 0.9055 ROC-AUC | 30 ms p95 | 40 backend + 7 browser tests |
| Synthetic LightGBM holdout | Synthetic random forest holdout | Local, one-user SQLite test | v1.0.1 hosted CI passed |

## Contents

- [Problem and design objectives](#problem-and-design-objectives)
- [Application walkthrough](#application-walkthrough)
- [System architecture](#system-architecture)
- [Technology stack](#technology-stack)
- [Data and prediction targets](#data-and-prediction-targets)
- [Point-in-time feature engineering](#point-in-time-feature-engineering)
- [Machine learning methodology](#machine-learning-methodology)
- [Model performance](#model-performance)
- [Risk policy and explainability](#risk-policy-and-explainability)
- [Streaming and distributed processing](#streaming-and-distributed-processing)
- [Monitoring and model lifecycle](#monitoring-and-model-lifecycle)
- [Engineering benchmarks](#engineering-benchmarks)
- [Quickstart](#quickstart)
- [API and integration](#api-and-integration)
- [Testing and CI](#testing-and-ci)
- [Security and deployment boundaries](#security-and-deployment-boundaries)
- [Repository structure and documentation](#repository-structure-and-documentation)
- [License and provenance](#license-and-provenance)

## Problem and design objectives

Fraud classification is an imbalanced, time-dependent decision problem. Missing a fraudulent payment creates potential financial loss; incorrectly blocking a legitimate customer creates friction and potentially lost business. Sending every uncertain transaction to manual review is also impractical because investigation capacity is limited. Consequently, the model must be evaluated not only by its ability to rank suspicious transactions but also by how it behaves at a particular operating threshold.

Cryptocurrency analysis introduces another dimension: relationships between wallets and prior transfer activity can provide context that a transaction amount alone cannot capture. A high-risk score or connection to a flagged wallet is evidence for further investigation, not proof of illicit intent.

FraudShield is organized around four practical requirements:

- **Decision-time correctness:** use information available strictly before the event being scored; preserve chronological evaluation boundaries and avoid future-label leakage.
- **Operational decisions:** convert estimated risk into approve, manual-review or block recommendations while accounting for review workload and estimated costs.
- **Traceable investigation:** retain model and policy versions, features, explanations and analyst notes so the reasoning behind a decision remains inspectable.
- **Engineering reliability:** support persisted events, retry-safe processing, feature parity checks, reproducible evaluation, drift monitoring and explicit release control.

## Application walkthrough

The Next.js console reads actual backend responses. Its stream selector keeps separate simulation cohorts and their labels isolated. The overview summarizes approval, review and block decisions, risk bands, transaction amounts, recent alerts, flagged accounts and latency. Filters change the cohort used by the backend rather than simply changing a static chart.

### Live transactions and alerts

![Live transaction monitoring](docs/screenshots/live-transactions.png)

The live monitoring view displays scores and decisions from a persisted transaction stream. Server-Sent Events (SSE) deliver new records using stable sequence identifiers; the client can reconnect and retrieve missed records. Analysts can filter by domain, account, wallet, decision and minimum risk. Alerts are derived from review and block decisions, and filtered records can be exported as spreadsheet-safe CSV.

### Transaction investigation and account profiles

![Transaction investigation workspace](docs/screenshots/investigation.png)

An investigation brings together normalized event attributes, historical behavioral features, the recorded decision, model and policy versions, related entity information and signed SHAP feature contributions. Analysts can create cases, update investigation status, record feedback and append notes. Account profiles summarize activity and decision history within the selected stream. Feedback is retained separately from the original prediction, preserving the evidence used when the transaction was scored.

### Cryptocurrency network explorer

![Cryptocurrency wallet graph](docs/screenshots/crypto-network.png)

The explorer provides bounded one- and two-hop views of directed wallet relationships. Nodes expose associated risk scores and known-illicit registry indicators, where available. The graph provides context for suspicious transfers and related activity without assuming that a high-risk neighbor automatically establishes illicit behavior. Registry facts, simulated labels and analyst feedback are kept distinct.

### Model performance and experiment comparison

![Model performance dashboard](docs/screenshots/model-performance.png)

The model dashboard reads saved evaluation reports and visualizations from the API. Analysts can examine candidate estimators, confusion matrices, ROC and precision-recall curves, and feature importance. For IEEE-CIS, the Fraud Detection Handbook and Elliptic transactions, the default assessment is leakage-controlled temporal evaluation; a separate published-reference protocol is selectable. These are different evaluation conditions, not interchangeable scores from a single experiment.

### Risk policy simulator

![Risk policy simulation](docs/screenshots/policy-simulator.png)

The policy interface previews how different review and block thresholds change decisions, workload, classification metrics and estimated financial costs on an eligible labeled replay. Previewing a threshold does not change the live policy. An authorized administrator must explicitly apply a new version, and earlier predictions retain the policy version under which they were made.

### Model monitoring

![Model monitoring interface](docs/screenshots/model-monitoring.png)

The monitoring interface displays score distributions, missingness and feature shifts using current and prior data. The engineering monitoring job additionally evaluates statistical distribution changes, operational measurements and available outcomes. This separation is important: a change in model scores can be observed immediately, while reliable fraud-performance metrics require mature labels.

## System architecture

FraudShield separates the synchronous scoring path from asynchronous event processing and offline research. PostgreSQL is the primary storage service in the Compose configuration; a lightweight SQLite profile supports a laptop demonstration. The trained serving bundle and its active manifest determine which model is loaded, independently of the public benchmark reports.

```mermaid
flowchart TB
    Client[Next.js analyst console] --> Proxy[Same-origin API proxy]
    Proxy --> API[FastAPI service]
    HTTP[Transaction source] --> API
    Replay[Synthetic replay] --> API
    API --> Score[Scoring service and risk policy]
    Score --> Features[Point-in-time features]
    Features --> DB[(PostgreSQL or SQLite)]
    Features --> Cache[(Optional Redis history)]
    Score --> Model[Frozen serving artifacts]
    Score --> DB
    DB --> SSE[Committed decision stream / SSE]
    SSE --> Proxy
    Producer[Async producer] --> Broker[Kafka-compatible broker]
    Broker --> Consumer[Scoring consumer]
    Consumer --> Score
    Consumer --> Outputs[Predictions / alerts / dead letters]
    Data[Partitioned Parquet] --> Spark[PySpark temporal features]
    Spark --> Parity[Python and SQL parity checks]
    DB --> Monitor[Monitoring and eligible outcomes]
    Monitor --> Candidate[Candidate preparation / evaluation]
    Candidate --> Registry[MLflow registry]
    Registry --> Approval[Explicit promotion or rollback]
    Approval --> Model
    Research[Public dataset research] --> Reports[Saved evaluation reports]
    Reports --> API
```

### Synchronous scoring path

```mermaid
sequenceDiagram
    participant C as Client
    participant A as FastAPI
    participant S as Scoring service
    participant D as SQL database
    participant M as Serving model
    C->>A: POST transaction
    A->>S: Validated normalized event
    S->>D: Check ID, event order and prior history
    S->>M: Compute risk using point-in-time features
    M-->>S: Risk probability
    S->>S: Apply versioned policy
    S->>D: Persist event, prediction and evidence
    D-->>S: Commit
    S-->>A: Persisted decision
    A-->>C: Risk, action and versions
```

An identical retry returns the original persisted decision. Reusing an ID with different event content or introducing an out-of-order new event returns HTTP 409. Events at equal timestamps are accepted but excluded from one another's historical feature sets. Redis updates and stream notifications occur after database commit, preventing an unsuccessful write from advancing the cached history.

The design deliberately prioritizes deterministic event ordering and recoverable writes over unrestricted concurrent throughput. The demonstrated local configuration uses one backend worker, particularly for in-process replay controls.

For storage, cache consistency and release boundaries, see [Architecture](ARCHITECTURE.md).

## Technology stack

| Layer | Technologies and responsibilities |
|---|---|
| Data and ML | Python, NumPy, pandas, scikit-learn, LightGBM, XGBoost, CatBoost, PyTorch; preprocessing, training and research experiments |
| Explainability and graphs | SHAP, NetworkX, optional PyTorch Geometric; model attribution and graph research |
| API and persistence | FastAPI, Uvicorn, SQLAlchemy, Alembic, PostgreSQL / SQLite |
| Online features | Redis with version-aware cached histories and SQL fallback |
| Distributed processing | PySpark, Parquet, PyArrow |
| Streaming | Apache Kafka verification; Kafka-compatible Redpanda Compose configuration |
| MLOps | MLflow, versioned serving manifests, statistical monitoring and candidate gates |
| Frontend | Next.js App Router, React, TypeScript, Tailwind CSS, TanStack Query and Table, Recharts, React Flow, Zustand |
| Validation and packaging | pytest, Playwright, Ruff, ESLint, Docker, GitHub Actions, dependency and secret scanning |

## Data and prediction targets

The training and research pipelines deliberately distinguish generated event data from public historical datasets. The label definition and information available at inference time differ across sources.

| Dataset | Rows in documented assessment | Target and purpose |
|---|---:|---|
| Synthetic debit card | 65,829 | Simulated fraudulent debit-card activity; serving-model training and evaluation |
| Synthetic crypto | 34,171 | Simulated suspicious cryptocurrency activity; serving-model training and evaluation |
| IEEE-CIS | 590,540 | Labeled e-commerce/card transactions joined with released identity information; retrospective fraud research |
| Fraud Detection Handbook | 1,754,155 | Simulated card transactions with delayed confirmation; temporal fraud research |
| Elliptic++ transactions | 203,769 total; 46,564 labeled | Illicit versus licit Bitcoin transaction classification; unknown labels can contribute graph history |
| Elliptic++ wallets | 265,354 labeled | Wallet snapshot classification; supplementary graph-risk research |

The two synthetic serving models use 100,000 seeded transactions in total. Synthetic scenarios include stolen cards, account takeover, card testing, unusual spending, high velocity, unfamiliar devices, geographical anomalies and coordinated transfers. Generated labels permit controlled simulations, but do not represent naturally occurring customer behavior.

IEEE-CIS identity attributes are anonymized and do not necessarily establish true customer identities or decision-time availability. The Handbook dataset represents a simulated transaction environment and explicitly models fraud confirmation delays. Elliptic labels describe illicit blockchain activity rather than chargeback or card-fraud outcomes. The temporal protocol excludes opaque bidirectional reference features that cannot be justified as available at the scoring timestamp.

Raw data and trained binaries are not redistributed in the source repository. See [Dataset documentation](DATASET_DOCUMENTATION.md) and [References and upstream terms](docs/REFERENCES.md) for acquisition, methodology and licensing context.

## Point-in-time feature engineering

The serving feature schema is `event-v1`. Its inputs combine current event attributes with prior account behavior, device and geographic context, and cryptocurrency graph features. Public research uses separate feature schemas appropriate to the source datasets.

Let $T$ be the transaction timestamp and $w$ a window duration. The transaction velocity feature for account $a$ is

$$
N_w(a,T)=\sum_i \mathbf{1}[a_i=a,\ T-w\le t_i<T].
$$

The left boundary is included, but the event at $T$ and any same-time peer are excluded. This prevents a future transaction or another event in the same timestamp group from affecting the current score. The historical amount deviation is computed as

$$
D(a,T)=\frac{x_T-\bar{x}_{a,<T}}{\max(\bar{x}_{a,<T},1)},
$$

with zero used when the account has no history.

| Representative feature | Calculation or input | Risk context |
|---|---|---|
| `count_1m`, `count_5m`, `count_1h`, `count_24h` | Strictly prior account events in rolling windows | Transaction bursts and card testing |
| `historical_mean_amount`, `amount_deviation` | Prior account average and relative deviation | Unusual purchase or transfer size |
| `seconds_since_previous` | Time since the preceding eligible event; -1 if absent | Rapid repeated activity |
| `failed_count_24h` | Prior failed authorizations | Repeated unsuccessful attempts |
| `merchant_interactions` | Historical account interactions with the current merchant | Familiarity with transaction counterparties |
| `unique_recipients_24h` | Recent distinct recipients | Changes in recipient diversity |
| `new_device`, `other_accounts_on_device` | Prior device exposure and distinct other accounts | Unfamiliar devices and shared infrastructure |
| `unusual_country`, `distance_km` | Prior country history and coarse location movement | Geographic inconsistencies |
| `account_age_days`, `hour`, `day_of_week` | Current validated event context | Account tenure and temporal patterns |
| `wallet_frequency_24h`, `wallet_degree`, `wallet_clustering` | Prior wallet activity and graph topology | Concentration and connectivity |
| `illicit_neighbor_share` | Prior-known illicit neighbor fraction | Exposure to previously recorded wallet risk |

### Online and offline consistency

Offline Python features process ordered timestamp groups. Online SQL queries restrict histories to the current stream, entity and strictly earlier timestamps. Redis maintains bounded account snapshots and device membership with a default TTL of 1,800 seconds. SQL validates the eligible sequence prefix, and stale cache entries can be supplemented with the remaining database history. If Redis is unavailable, scoring can fall back to SQL.

The Spark implementation independently calculates nine temporal fields with numeric microsecond range windows. Its parity test also compares four SQL window fields. It does not claim Spark parity for all geographic, merchant or graph features; those remain in the Python and SQL paths.

Read [Feature engineering](FEATURE_ENGINEERING.md) for schema and implementation details.

## Machine learning methodology

### Chronological assessment and selection

The modeling workflow treats time as a first-class constraint. Development fitting and selection, calibration, operating-policy selection and final holdout evaluation are separated chronologically. Equal timestamps remain together. Temporal public protocols restrict features to defensible decision-time information and apply label embargoes where appropriate.

The reference protocols reproduce documented experimental split conventions: a 75/25 local IEEE-CIS split, the Handbook's published week structure and confirmation gap, and Elliptic snapshots 1–34 for fitting and 35–49 for assessment. The stricter temporal assessments use their own feature availability rules and splits. Both are retrospective and reuse historical datasets previously examined during development; neither constitutes a prospective independent production trial.

### Estimator families

| Approach | Purpose in FraudShield |
|---|---|
| Rules and logistic regression | Interpretable baselines for measuring the value of learned nonlinear relationships |
| Random forest | Nonlinear tabular classification; selected synthetic crypto serving model |
| XGBoost and LightGBM | Boosted-tree classification of mixed behavioral and transactional features; LightGBM serves synthetic card risk |
| CatBoost | Additional public wallet-risk research |
| Isolation Forest | Unsupervised anomaly baseline rather than a replacement for supervised fraud probabilities |
| Sequence transformer | Research comparison using ordered available event history |
| Weighted ensemble | Selected model for the three leakage-controlled public transaction benchmarks |
| Graph research | Supplementary investigation of graph information and wallet/transaction representations |

Tree ensembles can represent nonlinear interactions such as a large amount on an unfamiliar device shortly after multiple failed transactions. The transformer and other experimental models provide comparisons, but are not automatically selected for serving.

Class imbalance is addressed through training-fold weighting or resampling in relevant experiments. Calibration is a separate step on chronological data, while operational thresholds are selected after learning. This separation avoids conflating model ranking, probability quality and the eventual business decision.

### Evaluation metrics

- **Average Precision (AP):** summarizes precision across recall increments. It is particularly useful for rare-event ranking; the positive-class prevalence provides a useful no-skill reference.
- **ROC-AUC:** measures ranking across true- and false-positive rates. A high ROC-AUC alone does not guarantee a manageable alert queue.
- **F1:** harmonic mean of precision and recall at a selected operating point, $F_1=2PR/(P+R)$.
- **Recall at fixed FPR:** examines how much fraud can be detected within an allowed false-positive rate. Reports distinguish diagnostic ROC values from thresholds frozen on development data and applied to holdout data.
- **Review workload and estimated cost:** measure the operational effect of a score policy under stated assumptions.

See [ML methodology](ML_METHODOLOGY.md) and [Model card](MODEL_CARD.md).

## Model performance

### Leakage-controlled temporal evaluation (default)

| Dataset | Selected model | Holdout rows | Positive rate | AP | ROC-AUC | F1 |
|---|---|---:|---:|---:|---:|---:|
| IEEE-CIS | Weighted ensemble | 88,581 | 3.48% | 0.3221 | 0.8712 | 0.3633 |
| Fraud Detection Handbook | Weighted ensemble | 263,123 | 0.89% | 0.4345 | 0.7345 | 0.5236 |
| Elliptic transactions | Weighted ensemble | 16,670 | 6.50% | 0.6133 | 0.9021 | 0.3478 |

The low positive prevalence makes AP particularly informative. For example, the Handbook result has AP 0.4345 despite a holdout positive rate of 0.89%. This reflects ranking capability on that retrospective sample, not the percentage of future fraud prevented. F1 reflects a particular threshold and should not be expected to move in lockstep with ROC-AUC.

<details>
<summary>View saved temporal ROC and precision-recall curves</summary>

**IEEE-CIS**

![IEEE-CIS temporal evaluation curves](reports/reference/ieee/curves.png)

**Fraud Detection Handbook**

![Handbook temporal evaluation curves](reports/reference/handbook/curves.png)

**Elliptic transactions**

![Elliptic temporal evaluation curves](reports/reference/elliptic_tx/curves.png)

</details>

### Published-reference protocols

| Dataset | Selected model | Holdout rows | Positive rate | AP | ROC-AUC | F1 |
|---|---|---:|---:|---:|---:|---:|
| IEEE-CIS | LightGBM | 147,635 | 3.45% | 0.5621 | 0.9174 | 0.5379 |
| Fraud Detection Handbook | XGBoost | 67,080 | 0.85% | 0.6942 | 0.9049 | 0.6827 |
| Elliptic transactions | XGBoost | 16,670 | 6.50% | 0.7959 | 0.9338 | 0.7830 |

These are the project's saved results under reference protocols, not numbers claimed from another paper as independent production performance. Differences in feature availability, eligibility rules and split boundaries mean cross-protocol score differences are not a controlled model comparison.

### Synthetic serving models

| Domain | Serving estimator | Holdout rows | Positive rate | AP | ROC-AUC | F1 |
|---|---|---:|---:|---:|---:|---:|
| Debit card | LightGBM | 9,874 | 9.86% | 0.7499 | 0.9081 | 0.5948 |
| Crypto | Random forest | 5,126 | 14.40% | 0.8073 | 0.9055 | 0.6642 |

The separate supplementary Elliptic wallet assessment reports CatBoost AP 0.0931, ROC-AUC 0.5888 and F1 0.1106 on 39,219 holdout wallets (5.16% positives). This weaker result is retained as an explicit limitation of the wallet classification research.

<details>
<summary>Inspect feature-family ablation results</summary>

| Synthetic domain | Removed family | Holdout AP | AP change |
|---|---|---:|---:|
| Debit card | Behavior | 0.5388 | -0.2111 |
| Debit card | Device and geography | 0.6583 | -0.0916 |
| Crypto | Behavior | 0.7207 | -0.0866 |
| Crypto | Device and geography | 0.3551 | -0.4522 |
| Crypto | Wallet graph | 0.7698 | -0.0375 |

Each ablation refits the selected model using the matching synthetic split. The large crypto device/geography effect also highlights dependence on the synthetic generator's assumptions.

</details>

The full [benchmark report](BENCHMARKS.md) includes baseline comparisons, class imbalance experiments, operating points and measurement scope. Machine-readable reports and plots live under [`reports/reference/`](reports/reference/).

## Risk policy and explainability

A model predicts risk; a versioned policy converts it into an action. If $r$ and $b$ are the review and block thresholds with $r\le b$, a probability $p$ below $r$ is approved, a probability between the thresholds is reviewed, and a probability at or above $b$ is blocked.

Threshold optimization accounts for missed fraud losses, recoverable reviewed fraud, false declines and review costs. The documented synthetic example assigns a cost of 3 per review, 18 per false decline and 80% recovery on reviewed fraud. These are configurable modeling assumptions, not measured financial losses or universal business rates.

| Review cutoff | Block cutoff | Review load | Precision | Recall | Estimated cost |
|---:|---:|---:|---:|---:|---:|
| 16.33% | 73.57% | 7.50% | 53.60% | 66.53% | 17,594.26 |
| 26.22% | 73.57% | 2.50% | 78.95% | 58.79% | 18,739.94 |

The two examples come from the synthetic debit-card validation grid. Increasing the review cutoff reduces manual workload and increases precision in this example, at the expense of recall and estimated cost.

SHAP explanations return the saved model's base value, individual feature values and signed contributions on the declared output scale. They describe how a model arrived at its score, not causal proof that an individual feature caused fraud. Rule-based indicators offer separate, human-readable context.

## Streaming and distributed processing

### Kafka event pipeline

```mermaid
sequenceDiagram
    participant P as Producer
    participant K as Kafka broker
    participant C as Scoring consumer
    participant D as SQL store
    P->>K: Event keyed by async stream
    K->>C: Partition and source offset
    C->>D: Persist score and source coordinates
    D-->>C: Committed decision
    C->>K: Publish output and commit offset transactionally
```

The asynchronous path decouples transaction intake from downstream predictions and alerts. A SQL commit and a Kafka transaction are separate boundaries, so recovery is explicit: a crash after SQL commit allows the same source offset to publish its saved prediction on retry. A separately enqueued duplicate advances its offset without publishing an extra prediction. Invalid or exhausted input produces a redacted dead letter. Tests cover retries and retry exhaustion.

The local broker experiment used Apache Kafka with a single consumer and partition. This demonstrates the tested deduplication and transactional publication behavior, not general exactly-once delivery across arbitrary distributed systems.

### Spark batch features

Spark reads seeded, partitioned Parquet events, applies prior-only account windows and derives distinct prior device-account membership using first-seen timelines. It writes transformed Parquet and compares output with Python and SQL implementations, including tied timestamps. Local WSL2 execution avoided the native Windows Hadoop dependency issue. Multi-node cluster performance has not been measured.

## Monitoring and model lifecycle

The statistical monitoring job computes feature distribution changes using Population Stability Index (PSI), Jensen-Shannon divergence and Kolmogorov-Smirnov statistics. It also reports missingness, anomalies and operational signals. The documented 360-event drift fixture triggered nine feature-drift alerts and three feature-anomaly flags. Score JS divergence was 0.0161, below its configured 0.10 alert threshold, illustrating that feature drift and score drift can behave differently.

Supervised outcome metrics are computed only where labels are available. Candidate preparation checks confirmation and maturation timing, reconstructs prior-only features and excludes operationally blocked rows from the supervised cohort. The latter creates a selection-bias limitation because outcomes of blocked transactions may be unavailable.

```mermaid
flowchart LR
    H[Eligible mature labels] --> F[Chronological folds]
    F --> C[Candidate fit and comparison]
    C --> G{Evaluation gates passed?}
    G -->|No| R[Reject candidate]
    G -->|Yes| M[Register candidate in MLflow]
    M --> A{Explicit approval and artifact verification}
    A -->|Approved| S[Atomic manifest switch]
    S --> L[Restart serving to load version]
    L --> B[Rollback using recorded previous bundle if needed]
```

Promotion checks candidate results, artifact hashes, the compared incumbent and explicit approval. A scheduler can prepare or evaluate candidates, but does not automatically deploy them. An isolated MLflow registry test verified alias updates, artifact reload and rollback. Candidate preparation found 237 eligible simulated payment events and 11 positives across four chronological folds; the recorded preparation-only run did not fit or release a new model.

## Engineering benchmarks

| Experiment | Measured result |
|---|---|
| HTTP scoring | 400 requests, 0 errors, 44.53 requests/s; mean 22.24 ms; p50 20 ms; p95 30 ms; p99 62 ms |
| Feature retrieval | Mean 1.12 ms; p95 2.46 ms |
| Model inference | Mean 3.66 ms; p95 7.92 ms |
| Kafka active processing | 47.45 records/s; 122 committed offsets; 120 unique predictions; 15 alerts; 1 redacted dead letter; zero final lag |
| Spark feature parity | 3,000 rows; all nine Python and four SQL fields matched; 18.11 s Parquet processing after 40.66 s startup; 1,491 MiB peak process-tree memory |
| Redis integration | Verified TTL, online/offline agreement, duplicate handling, rollback and cold-cache recovery |
| Local console | Fresh browser matched 540 persisted replay events; readiness HTTP 200 |

Measurements used a laptop with Intel Core i7-14650HX and 15.71 GiB usable RAM. HTTP used one Locust user and one Uvicorn worker with SQLite. Kafka used one consumer and one partition; its throughput excludes polling and startup but includes scoring and transactional publication. Spark used local mode under WSL2. These are bounded engineering checks, not capacity estimates for a production cluster.

Raw measurement summaries: [HTTP](docs/benchmarks/locust.json), [Kafka](docs/benchmarks/kafka-benchmark.json), [Spark](docs/benchmarks/spark-benchmark.json). See [verification report](FINAL_PROJECT_REPORT.md).

## Quickstart

The lightweight Windows setup requires Git, Python 3.13, Node.js 22 and PowerShell 7. It runs the console without Docker, using an isolated SQLite database and one backend worker. A fresh checkout generates small disposable synthetic serving fixtures; those fixtures are not the frozen research or serving models used in the published benchmark results.

```powershell
git clone https://github.com/Vatsal212005/FraudShield.git
cd FraudShield
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip==26.3
python -m pip install -r requirements.lock
if (!(Test-Path artifacts)) {
    python -m scripts.prepare_ci_models
    if ($LASTEXITCODE -ne 0) { throw 'Fixture generation failed.' }
    New-Item -ItemType Directory artifacts | Out-Null
    Copy-Item -Path data/ci-models/* -Destination artifacts
}
npm --prefix frontend ci
npm --prefix frontend run build
pwsh -File scripts/start_console.ps1 -Demo -Production -Python (Get-Command python).Source
```

| Local resource | Address |
|---|---|
| FraudShield console | http://127.0.0.1:3000 |
| FastAPI Swagger UI | http://127.0.0.1:8000/docs |
| Readiness check | http://127.0.0.1:8000/readyz |

Existing installations can use their trusted serving artifacts instead. Never load untrusted serialized model files. Use the resource preflight before heavyweight operations:

```sh
python -m fraudshield.resources
```

The [deployment guide](DEPLOYMENT.md) provides the optional PostgreSQL, Redis, broker, Spark and MLflow profiles, fixture commands and environment settings. Full Compose and Redpanda runtime validation remain outstanding.

### Suggested demonstration

Start a normal replay from Transaction Simulator, then load the guided card-testing scenario. Inspect the incoming decisions, open a flagged transaction, review its SHAP contributions and add an investigation note. Switch to a crypto stream to inspect a wallet's two-hop graph. Compare the public temporal and reference evaluation protocols, then preview an alternative risk policy. The [five-minute demo guide](DEMO_GUIDE.md) contains a detailed sequence and drift fixture instructions.

## API and integration

The scoring API accepts normalized amounts and tokenized identifiers rather than payment card numbers, CVVs or cryptocurrency private keys. Example local request (use a new stream/database or an event time consistent with existing live history):

```http
POST /v1/transactions
Content-Type: application/json
```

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
  "country": "IN"
}
```

The response contains the persisted sequence, risk probability, decision, model and policy versions, feature schema, provenance and timing information. Use the returned decision rather than recomputing it in the client. For protected routes, send the configured `X-API-Key` from a trusted server, not browser code.

| Endpoint | Purpose |
|---|---|
| `POST /v1/predictions/batch` | Score 1–100 ordered events transactionally |
| `GET /v1/transactions/{transaction_id}` | Retrieve event, score and feature evidence |
| `GET /v1/transactions/{transaction_id}/explanation` | Retrieve signed SHAP contributions |
| `GET /v1/crypto/graph/{wallet_id}` | Bounded directed wallet neighborhood |
| `POST /v1/cases`, `POST /v1/feedback` | Create investigation and append feedback |
| `GET /v1/models/performance` | Retrieve saved dataset and protocol metrics |
| `GET /v1/models/visuals` | Retrieve benchmark plots and importance data |
| `POST /v1/console/policy-preview` | Simulate alternative thresholds without changing policy |
| `PUT /v1/policies/{domain}` | Administrator-only policy update |
| `GET /v1/stream` | SSE with durable sequence cursor and reconnect support |
| `GET /healthz`, `GET /readyz` | Liveness and dependency/model readiness |

Example evaluation query: `/v1/models/performance?dataset=ieee&protocol=temporal`. See the complete [API contract](docs/API.md) for authentication, schemas, error responses and replay controls.

## Testing and CI

The [v1.0.1 release](https://github.com/Vatsal212005/FraudShield/releases/tag/v1.0.1) passed all five hosted jobs on [main](https://github.com/Vatsal212005/FraudShield/actions/runs/47749019116) and the [release tag](https://github.com/Vatsal212005/FraudShield/actions/runs/47749409701).

| CI job | Verified result |
|---|---|
| Backend | Ruff 0.17.6; 40 pytest tests passed |
| Frontend | TypeScript, ESLint and Next.js production build passed |
| Browser integration | Seven Chrome end-to-end tests passed |
| Containers | Backend and frontend image builds passed |
| Supply chain | Hosted supply-chain checks passed |

Backend coverage includes feature correctness, scoring, decision policies, public benchmark protocols and engineering controls. Browser tests exercise protected routes, sign-out, investigations, benchmark views and live replay. The local pre-publication audit also tested a clean source export and checked serving probabilities before and after dependency upgrades.

For the full backend suite, with the virtual environment active:

```sh
python -m pip install -r requirements-research.txt -r requirements-graph.txt -r requirements-stream.txt
python -m pip install -r requirements-torch.txt --index-url https://download.pytorch.org/whl/cpu/
python -m pip install -r requirements-dev.txt
python -m pip check
python -m ruff check fraudshield scripts tests migrations
python -m pytest -q
npm --prefix frontend run lint
npm --prefix frontend run typecheck
npm --prefix frontend run build
```

The browser suite requires a configured backend, seeded replay, role credentials and frontend URL. Follow the integration setup in [engineering.yml](.github/workflows/engineering.yml) before running `npm --prefix frontend run test:e2e`.

## Security and deployment boundaries

The Next.js same-origin proxy keeps operator and administrator API keys on the server. It restricts permitted operations, validates mutation origins and uses signed, short-lived HTTP-only session cookies. The backend validates normalized input, limits mutation body size, protects policy and registry updates, and rejects unsafe key or CORS settings in protected startup mode. SQL queries use bound values, and dead-letter records redact raw input.

The December 7, 2026 publication audit remediated 32 unique dependency advisories (59 original entries). Subsequent Python and npm scans reported zero known advisories within their documented scope, and the published history passed credential scanning. This is a point-in-time audit, not a guarantee against future vulnerabilities. [Security report](SECURITY.md) documents the scan boundaries and upstream release checks.

**Remaining limitations:**

- Synthetic models and replay scenarios are not representative of all real customer or fraud behavior. Public benchmark metrics are retrospective; an independently collected prospective test is still needed.
- Label delay, blocked-transaction selection bias and potential disparate customer harm require further evaluation before operational use.
- Container image builds are verified; full Compose runtime and Redpanda container runtime are not. The earlier Spark parity run has not been repeated with the upgraded PyArrow pin.
- The local benchmark does not establish concurrency limits, production SLOs, cluster scalability or disaster recovery performance.
- Real deployment requires private networking, TLS, identity federation, secrets management, retention controls, rate limits, tested backups and governance review. No regulatory compliance or financial authorization guarantee is claimed.

## Repository structure and documentation

```text
FraudShield/
├── fraudshield/          # API, features, training, research, policy, streaming, MLOps
├── frontend/             # Next.js console, proxy, UI components and browser tests
├── migrations/           # Alembic schema and indexes
├── scripts/              # Fixtures, launchers, benchmarking and verification
├── tests/                # Python regression and engineering tests
├── reports/reference/    # Saved research metrics and visualizations
├── docs/                 # API, references, screenshots and benchmark evidence
├── .github/workflows/    # Hosted engineering validation
├── compose.yaml          # Lightweight service configuration
├── compose.engineering.yaml
├── requirements.lock
└── README.md
```

| Document | Contents |
|---|---|
| [Architecture](ARCHITECTURE.md) | Request, scoring, persistence and release boundaries |
| [Feature engineering](FEATURE_ENGINEERING.md) | Feature families and online/offline semantics |
| [ML methodology](ML_METHODOLOGY.md) | Chronological evaluation, calibration and challenger selection |
| [Benchmarks](BENCHMARKS.md) | Complete model and system results |
| [Model card](MODEL_CARD.md) | Intended use, training data and ethical limitations |
| [Dataset documentation](DATASET_DOCUMENTATION.md) | Data provenance and target definitions |
| [API reference](docs/API.md) | Routes, payloads, SSE and error handling |
| [Deployment](DEPLOYMENT.md) | Local setup, optional infrastructure and hosting proposals |
| [Demo guide](DEMO_GUIDE.md) | Guided walkthrough and drift evidence |
| [Engineering verification](FINAL_PROJECT_REPORT.md) | Test evidence, audit results and remaining checks |
| [Security](SECURITY.md) | Controls, dependency findings and operational gates |
| [References](docs/REFERENCES.md) | Dataset terms and research attribution |

## License and provenance

Original project source is available under the [MIT License](LICENSE). Third-party datasets, code and dependencies retain their respective terms; the source license does not authorize redistribution of restricted data. The repository ships aggregate evaluation reports and reproducible code rather than raw datasets or private model storage.

The initial commit history was reconstructed retrospectively to represent the logical sequence of implementation milestones. Assigned dates are not independently verified dates of original development. Final audit and publication activities retain their actual dates. See [Git history provenance](GIT_HISTORY.md) for details.
