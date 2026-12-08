# FraudShield

> A fraud risk demo for developers and analysts to score synthetic debit-card and cryptocurrency transactions, investigate alerts, and compare models.

[![Engineering checks](https://github.com/Vatsal212005/FraudShield/actions/workflows/engineering.yml/badge.svg?branch=main)](https://github.com/Vatsal212005/FraudShield/actions/workflows/engineering.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

![FraudShield risk dashboard showing a synthetic transaction replay](docs/screenshots/overview.png)

## Why?

A fraud score is only useful if an analyst can understand it and decide what to do next. FraudShield links each score to a versioned decision policy, an explanation, and transaction history. Its public benchmark reports distinguish historical model evaluation from the synthetic models that power the demo.

## Features

- **Transaction scoring and investigation.** FastAPI scores debit-card and cryptocurrency events with point-in-time features. The Next.js console shows decisions, SHAP explanations, investigation cases, and wallet graphs.
- **Replay and risk policy simulation.** Replay generated transactions, stream scored events, and preview how review and block thresholds change estimated cost.
- **Model evaluation.** Compare leakage-controlled temporal and published-reference protocols for IEEE-CIS, Fraud Detection Handbook, and Elliptic. The Elliptic temporal holdout reached **0.902 ROC-AUC** and **0.613 average precision**. [Benchmark results](docs/BENCHMARKS.md)
- **Optional engineering services.** Explore Kafka processing, PySpark feature engineering, Redis feature history, drift monitoring, and MLflow model releases. [Architecture](docs/ARCHITECTURE.md)

## Quick start

From PowerShell 7 on Windows, clone the repo and launch the SQLite demo:

```powershell
git clone https://github.com/Vatsal212005/FraudShield.git
cd FraudShield
python -m venv .venv
$python = (Resolve-Path '.venv/Scripts/python.exe').Path
& $python -m pip install -r requirements.lock
& $python -m scripts.prepare_ci_models
New-Item -ItemType Directory -Force artifacts | Out-Null
Copy-Item -Path data/ci-models/* -Destination artifacts
npm --prefix frontend ci
npm --prefix frontend run build
pwsh -File scripts/start_console.ps1 -Demo -Production -Python $python
```

Open the URL printed by the launcher, or visit [the local console](http://127.0.0.1:3000) and select the synthetic replay. You should see scored transactions and a risk overview.

## Installation

### Prerequisites

- Python 3.13 and Node.js 22
- Git and PowerShell 7 for the Windows launcher
- Docker with Compose for the optional container profiles

### Steps

1. Follow the quick start for a clean checkout. If you already have trusted serving artifacts in `artifacts/`, use the existing artifacts and skip the fixture generation and copy steps.
2. For PostgreSQL and optional Redis, Kafka, Spark, or MLflow services, follow the profile-specific setup in the [deployment guide](docs/DEPLOYMENT.md).

## Usage

Start **Transaction Simulator** in the console, then inspect flagged transactions and their explanations. Open **Model Performance** to compare the saved retrospective evaluations.

Query a specific evaluation from the default local API:

```powershell
$result = Invoke-RestMethod 'http://127.0.0.1:8000/v1/models/performance?dataset=elliptic_tx&protocol=temporal'
$result.metrics.pr_auc
```

The saved Elliptic temporal report returns average precision of approximately `0.6133`. For request payloads, access keys, and event-stream examples, see the [API reference](docs/API.md) and [demo guide](docs/DEMO_GUIDE.md).

## Configuration

| Variable | Default | Description |
|---|---|---|
| `PORT` | `3000` | Next.js console port used by the local launcher |
| `BACKEND_URL` | `http://127.0.0.1:8000` | Server-side API address used by Next.js |
| `FRAUDSHIELD_DATABASE_URL` | `sqlite:///fraudshield.db` | Backend connection. The demo launcher uses `data/console-local.db`. |
| `FRAUDSHIELD_MODEL_DIR` | `artifacts` | Directory with trusted serving bundles |
| `FRAUDSHIELD_REDIS_URL` | Unset | Optional Redis feature store and event notifications |
| `FRAUDSHIELD_REQUIRE_AUTH` | `0` | Set to `1` for protected startup with distinct operator and administrator keys |

See the [backend environment example](.env.example), [frontend environment example](frontend/.env.example), and [security notes](SECURITY.md) before exposing a deployment.

## Project structure

```text
fraudshield/         API, scoring, features, streaming, and model lifecycle
frontend/            Next.js analyst console and browser tests
migrations/          Database schema and indexes
tests/               Python test suite
scripts/             Demo setup and verification tools
requirements/        Optional dependency manifests
reports/reference/   Saved benchmark results and charts
docs/                Architecture, setup, API, and research documentation
```

## Roadmap

- [x] Verify the local console, synthetic replay, and saved public benchmarks.
- [x] Run hosted backend, frontend, browser, image-build, and supply-chain checks.
- [ ] Validate the full Compose and Redpanda runtime in the intended deployment environment.
- [ ] Rerun Spark feature parity with the updated PyArrow pin.

## Contributing

Use a [GitHub issue](https://github.com/Vatsal212005/FraudShield/issues) to report a problem or propose a change. Include reproduction steps and use synthetic fixtures in examples and tests.

Install the test dependencies from the [deployment guide](docs/DEPLOYMENT.md#local-console), then run:

```powershell
python -m pytest -q
npm --prefix frontend run typecheck
npm --prefix frontend run lint
```

For Chrome integration tests, use the seeded fixture and service startup in the [engineering workflow](.github/workflows/engineering.yml) before running `npm --prefix frontend run test:e2e`.

## FAQ / Troubleshooting

**The backend reports that serving models are unavailable.** Check that `artifacts/payment.json` and `artifacts/crypto.json` are present, or generate the clean-checkout fixtures in the quick start.

**The dashboard is empty.** Select the replay from the stream selector or start a new scenario in **Transaction Simulator**.

**Port 3000 or 8000 is already in use.** Pass `-FrontendPort` and `-BackendPort` to the launcher. [Deployment guide](docs/DEPLOYMENT.md#local-console)

## License

Original project code is distributed under the [MIT License](LICENSE). Third-party datasets and dependencies retain their own terms. [Dataset documentation](docs/DATASET_DOCUMENTATION.md) · [Third-party notices](docs/REFERENCES.md)

## Acknowledgements / Contact

The public evaluations use IEEE-CIS, the Fraud Detection Handbook, and Elliptic. Their upstream sources and evaluation context are documented in the [research references](docs/REFERENCES.md). For questions or reproducible issues, use [GitHub Issues](https://github.com/Vatsal212005/FraudShield/issues).
