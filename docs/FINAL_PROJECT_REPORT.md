# FraudShield engineering verification

FraudShield scores synthetic debit-card and cryptocurrency transactions, supports analyst investigation, and presents six public ML evaluation bundles. The engineering workflows add prior-only batch features, transactional event processing, monitored feature history, and controlled model releases.

## Directly measured evidence

| Check | Evidence |
|---|---|
| Frozen synthetic debit-card model | LightGBM, AP 0.7499, ROC-AUC 0.9081, F1 0.5948. Holdout 9,874 events. |
| Frozen synthetic crypto model | Random forest, AP 0.8073, ROC-AUC 0.9055, F1 0.6642. Holdout 5,126 events. |
| Public benchmark results | Six saved IEEE-CIS, Handbook and Elliptic transaction bundles retain their protocol-specific results in [Benchmarks](BENCHMARKS.md). |
| Synchronous system benchmark | 400 seeded HTTP requests, 0 errors, 44.53 requests/s. Mean 22.24 ms, p50 20 ms, p95 30 ms, p99 62 ms. |
| Scoring timing breakdown | Mean history feature retrieval 1.12 ms and mean model inference 3.66 ms. Their p95 values were 2.46 ms and 7.92 ms. |
| Asynchronous Kafka | Apache Kafka 4.4.0 processed 122 source records at 47.45 active records/s over 2.57 s. Committed outputs contained 120 unique predictions, 15 alerts and one redacted dead letter. All source offsets committed with zero final lag. |
| Spark feature parity | Spark 4.1.4 in WSL2 processed 3,000 rows, including tied timestamps. Nine Python feature fields and four SQL window fields matched. Parquet read, transform and write took 18.11 s after 40.66 s of startup. Peak local process-tree RSS was 1,491 MiB. |
| Drift scenario | 360 scored events. Payment windows contained 137 current and 100 prior events. The current window generated 9 feature-drift and 3 feature-anomaly alerts. Prediction JS divergence was 0.0161 against a threshold of 0.10. |
| Redis | Redis 7.0.15 integration verified online/offline agreement, TTL, duplicate processing, transactional rollback, and cold-cache recovery against SQLite. |
| MLflow | Isolated local SQLite registry exercised eligibility rejection, champion alias update, artifact reload and rollback. |
| Candidate eligibility | A preparation-only run found 237 eligible synthetic payment events with 11 positives across chronological folds of 130, 36, 35 and 36 rows. Candidate fitting and release were outside this validation run's scope. |

The system benchmarks ran on a laptop with an Intel Core i7-14650HX and 15.71 GiB of usable RAM. HTTP used one Uvicorn worker and one Locust user. Kafka used one consumer and one partition. Both used isolated SQLite databases and the existing serving bundles. Kafka's timer includes scoring and transactional publication and excludes polling and startup. A separate 40-request HTTP check verified clean shutdown, matching JSON and CSV totals, and the original benchmark checksum. These are local engineering measurements.

Published-reference and leakage-controlled temporal evaluations cover different protocols and are identified separately in the console and [Benchmarks](BENCHMARKS.md). Synthetic holdout results describe the serving models. Those models were preserved along with the public artifacts, original databases and MLflow history.

## Test execution

| Suite or check | Result |
|---|---|
| Python backend | 40 passed, 0 failed, 0 skipped |
| Chrome end to end | 7 passed, 0 failed, 0 skipped |
| Build and static checks | Next.js production build, TypeScript, ESLint, Ruff and `pip check` passed |
| Deployment and CI configuration | Lightweight and full-plus-Spark Compose configurations and the local actionlint workflow check passed |
| Documented launcher | Fresh Chrome session showed 540 persisted replay transactions, matched the API's temporal benchmark default and recorded zero page errors. Backend readiness returned HTTP 200. |

Protected browser tests exercised authentication, authorization, real transaction and wallet investigations, all six benchmark bundles, threshold controls and live replay. Backend tests covered scoring retry and exhaustion, independent of Kafka's live duplicate and commit checks.

The pre-publication audit reran both suites after upgrading the Python security-sensitive packages. A fresh source export installed the locked dependencies, built the console, scored a 540-event replay using generated fixtures, and served the temporal benchmark through the frontend proxy. The two existing serving models produced identical probabilities on 80 saved reference rows each before and after the upgrades. An MLflow migration rehearsal preserved 223 runs across 19 experiments on a database copy. The original MLflow database checksum was unchanged.

The hosted CI remediation run passed all five jobs. Ruff 0.17.6 checked the backend, scripts, tests, and migrations. Pytest passed all 40 tests, and Chrome passed all seven workflows, including sign-out and rejection of subsequent protected requests. The frontend build, backend and frontend image builds, and supply-chain checks also passed. [Hosted CI run](https://github.com/Vatsal212005/FraudShield/actions/runs/47748407407)

## Project structure

| Directory | Purpose |
|---|---|
| `fraudshield/` | Serving, features, original benchmark methodology, streaming, monitoring, registry, and candidate code |
| `frontend/` | Next.js console, same-origin proxy and Chrome regression tests |
| `migrations/` | Schema and additive query indexes |
| `reports/reference/` | Published model evidence and visuals |
| `scripts/` | Local launchers, fixtures, benchmark renderer, and engineering verification |
| `.github/workflows/` | Hosted backend, frontend, browser integration, image build, and supply-chain checks |
| `data/ops/` | Local ignored logs, temporary databases and measured benchmark evidence |

## Deployment and remaining checks

Follow [Deployment](DEPLOYMENT.md) for the lightweight console and optional engineering profiles. The documented production launcher was verified using the saved local replay. An earlier Compose check verified PostgreSQL integration. Hosted CI builds the backend and frontend images. The full Compose runtime and Redpanda container runtime remain unverified. Spark used WSL2 to avoid the Windows Hadoop NativeIO dependency, and broker integration ran on standalone Apache Kafka.

The local demo is ready for use. The source export passed the local readiness audit. Original source is available under the MIT License, with upstream restrictions and notices documented separately. Public deployment requires verification in the intended environment and continued dependency scanning. Use protected startup, trusted artifacts, mature labels, a durable database, and audited release roles for a shared instance. [License](../LICENSE) · [Third-party terms](REFERENCES.md)

See [Security](../SECURITY.md) for publication and deployment gates and [the model card](MODEL_CARD.md) for outcome and ethical limits.

## Relevance to fraud ML engineering

The project maps point-in-time features to real-time authorization; rare-event metrics and cost policy to review operations; wallet context and notes to investigation; reproducible splits and evidence to model governance; and stream deduplication, monitoring and rollback to system ownership.
