# FraudShield
### Debit-card and cryptocurrency risk intelligence

FraudShield is an engineering portfolio project for scoring transaction risk, investigating alerts, and evaluating model behavior. The local console shows real decisions, SHAP explanations, and wallet relationships. Live demo scores use saved synthetic-data models. Separate evaluation bundles describe public research datasets.

The system addresses a common fraud operations problem. Card and cryptocurrency activity must be scored quickly, while investigators need enough context to decide which alerts to review and model operators need evidence that thresholds and features remain appropriate.

[Quickstart](DEPLOYMENT.md#local-console) · [Architecture](ARCHITECTURE.md) · [Benchmarks](BENCHMARKS.md) · [Verification](FINAL_PROJECT_REPORT.md)

![Risk overview from a scored synthetic replay](docs/screenshots/overview.png)

## What it demonstrates

- **Risk decisions with constraints.** Prior-only account velocity, device sharing, and wallet-neighborhood features feed calibrated classification. A versioned policy maps probabilities to approve, review, or block decisions.
- **Evidence for investigation.** The console streams persisted decisions via SSE and separates analyst feedback, confirmed wallet facts, and simulator outcomes.
- **Evaluation integrity.** The model dashboard defaults to leakage-controlled temporal evaluation. Published-reference bundles are available separately. Benchmarks report Average Precision, ROC-AUC, F1, review workload, and cost assumptions.
- **Operational controls.** The engineering path includes Spark feature generation, an optional Kafka-compatible broker, versioned Redis histories, statistical monitoring, and MLflow registration with explicit promotion and rollback. See the verification report for the tested boundaries.

The stack includes Python, FastAPI, SQLAlchemy and Alembic, scikit-learn, LightGBM and XGBoost, and a Next.js and TypeScript console. PostgreSQL and Redis support the service profiles, with SQLite available for the local demo.

## Serving and engineering paths

```mermaid
flowchart LR
    UI["Next.js analyst console"] --> API["FastAPI scoring and investigation"]
    API --> Models["Frozen serving bundles and policy"]
    API --> DB["PostgreSQL or SQLite"]
    API --> Redis["Optional Redis history and notifications"]
    Source["Async transaction producer"] --> Broker["Kafka-compatible broker"]
    Broker --> Consumer["Scoring consumer"]
    Consumer --> DB
    Consumer --> Out["Predictions, alerts and dead letters"]
    Batch["Partitioned Parquet"] --> Spark["Spark temporal features"]
    DB --> Monitoring["Monitoring and eligible labels"]
    Monitoring --> Registry["MLflow candidate registry"]
    Registry --> Release["Explicit promotion and rollback"]
    Release --> Models
```

## Measured results

The console defaults to leakage-controlled temporal evaluation. Both protocol groups are retrospective holdouts. AP is Average Precision.

| Dataset | Temporal model | AP / ROC-AUC / F1 | Published-reference model | AP / ROC-AUC / F1 |
|---|---|---|---|---|
| IEEE-CIS | Weighted ensemble | 0.3221 / 0.8712 / 0.3633 | LightGBM | 0.5621 / 0.9174 / 0.5379 |
| Fraud Detection Handbook | Weighted ensemble | 0.4345 / 0.7345 / 0.5236 | XGBoost | 0.6942 / 0.9049 / 0.6827 |
| Elliptic transactions | Weighted ensemble | 0.6133 / 0.9021 / 0.3478 | XGBoost | 0.7959 / 0.9338 / 0.7830 |

| Laptop benchmark | Measurement |
|---|---|
| Synchronous HTTP with SQLite | 400 requests, zero errors, 44.53 requests/s. 22.24 ms mean, 20 ms p50, 30 ms p95 and 62 ms p99. |
| Asynchronous Kafka | 47.45 active records/s, excluding polling and startup. 122 committed offsets, 120 unique predictions, 15 alerts, one redacted dead letter and zero final lag. |
| Spark on WSL2 | 3,000 rows with tied timestamps. Nine Python fields and four SQL window fields matched. Parquet processing took 18.11 s, startup took 40.66 s and peak process-tree memory was 1,491 MiB. |

See the [benchmarks](BENCHMARKS.md) for holdout sizes, prevalence, synthetic-model results and measurement scope.

## Console screenshots

[Live transactions](docs/screenshots/live-transactions.png) · [Transaction investigation](docs/screenshots/investigation.png) · [Crypto explorer](docs/screenshots/crypto-network.png) · [Model performance](docs/screenshots/model-performance.png) · [Risk policy simulator](docs/screenshots/policy-simulator.png) · [Model monitoring](docs/screenshots/model-monitoring.png)

## Run locally

The Windows quickstart uses Python 3.13, Node.js 22, SQLite and one backend worker. A clean checkout can generate small synthetic serving fixtures. An existing installation can use its trusted serving bundles. [Setup and deployment](DEPLOYMENT.md) · [Five-minute demo](DEMO_GUIDE.md)

The deployment guide includes commands for the full Python suite and the Chrome tests, plus the optional service profiles. [API contract](docs/API.md)

## Evidence and limitations

[ML methodology](ML_METHODOLOGY.md) explains chronological partitions, calibration, and cost policy. [Dataset documentation](DATASET_DOCUMENTATION.md) and the [model card](MODEL_CARD.md) document provenance and limitations. [Security](SECURITY.md) records dependency findings and release gates. [Research references and notices](docs/REFERENCES.md) document the upstream terms.

The system supports educational demonstrations and engineering evaluation. Local results describe this laptop and dataset snapshots. Live financial authorization, compliance, and production-scale claims are outside the demonstrated scope.

The initial commit sequence is a transparent retrospective reconstruction. The final audit and release use their actual dates. [History provenance](GIT_HISTORY.md) · [MIT License](LICENSE)
