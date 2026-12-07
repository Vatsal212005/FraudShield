# Deployment and operations

## Local console

Use Python 3.13, Node.js 22 and PowerShell 7. The clean source checkout ships the public benchmark reports under `reports/reference/`. The demo below creates small seeded serving fixtures when a trusted local artifact set is absent. Keep the full serving bundles in `artifacts/` on an existing installation. Load joblib only from a trusted workspace.

```powershell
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

The launcher uses one worker, an isolated SQLite file and no Docker services. The [API contract](docs/API.md) covers evaluation and connection settings. Use `-BackendPort` and `-FrontendPort` for an isolated parallel demo only when there is sufficient memory.

For the full backend suite, install `requirements-research.txt`, `requirements-graph.txt` and `requirements-stream.txt`, then install `requirements-torch.txt` using the [PyTorch CPU index](https://download.pytorch.org/whl/cpu/). Run `python -m pip check` and `python -m pytest -q`. Install `requirements-dev.txt` and run `python -m ruff check fraudshield scripts tests migrations` to use the same pinned Ruff as CI. The Chrome test reads role keys, a scored replay ID and the frontend URL from environment variables. The [integration job](.github/workflows/engineering.yml) gives the complete seeded fixture and startup sequence.

## Docker Compose

- **Lightweight.** Run `docker compose --profile lightweight up -d --wait frontend`. This starts PostgreSQL, the backend, and the console. Redis, MLflow, Kafka and Spark remain optional.
- **Full engineering.** The overlay adds Redis, the Redpanda broker, a scoring consumer, MLflow, and a monitoring worker. Spark is an on-demand job. On a 16 GiB laptop select a single service to validate at a time. Probe the resource guard before intensive operations.

```sh
python -m fraudshield.resources
docker compose -f compose.yaml -f compose.engineering.yaml --profile full config --quiet
docker compose -f compose.yaml -f compose.engineering.yaml up -d --wait broker
python -m pip install -r requirements-stream.txt
python -m fraudshield.streaming topics
python -m fraudshield.streaming produce --events 100 --stream async-demo-43 --duplicate
python -m fraudshield.streaming consume --max-messages 101 --idle-timeout 15
python -m fraudshield.streaming lag
docker compose -f compose.yaml -f compose.engineering.yaml stop broker
```

Port 19092 is host loopback. The Docker-internal listener is `broker:9092`. For a remote broker replace the development listener with TLS/SASL settings and a dedicated ACL. Stop services between checks. Existing named volumes are reused. Avoid `down -v` when preserving data.

Install JVM 17+ and `requirements-spark.txt` for local Spark, or use the separate Spark Docker image. The verified WSL2 run used Temurin 21, Python 3.12, a 640 MiB driver, two shuffle partitions and `local[1]`. The driver and workers should use the same compatible Linux Python environment. The command writes `spark-benchmark.json`.

On Linux or WSL, install from a fresh Linux Python environment before launching the JVM. Windows Hadoop may require unavailable native libraries for Parquet I/O.

```sh
python -m fraudshield.resources
python -m pip install -r requirements-spark.txt numpy==2.3.4 pyarrow==23.0.1 psutil==7.2.2 pydantic==2.11.7 networkx==3.5 sqlalchemy==2.0.44
SPARK_LOCAL_IP=127.0.0.1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m fraudshield.spark_features --output data/ops/spark-local --rows 3000 --seed 43 --master 'local[1]' --driver-memory 640m --partitions 2
```

For broker verification, start an empty dedicated single-node broker and use one partition and replication factor one for Kafka's offsets and transaction state topics. The local run used Kafka 4.4.0 with Temurin 21, one active JVM CPU, a 224 MiB heap, and a 16 MiB log-cleaner deduplication buffer. Keep the broker private and point the verifier at a fresh database and report path.

```sh
export FRAUDSHIELD_KAFKA_BOOTSTRAP=127.0.0.1:19092
export FRAUDSHIELD_DATABASE_URL=sqlite:///data/ops/kafka-check.db
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m alembic upgrade head
python -m scripts.verify_broker --events 120 --output data/ops/kafka-check.json
```

This verifies committed records, duplicate handling, redacted dead letters and zero final lag. The worker measures active handling time including scoring and Kafka commits. The full Redpanda Compose profile requires its own runtime verification.

## Synchronous load test

Use a fresh isolated database and one Uvicorn worker. Initialize it with `python -m alembic upgrade head`. Run the resource preflight before starting the test. In the command below the API is running on port 8977.

```powershell
$env:FRAUDSHIELD_LOAD_EVENTS = '400'
$env:FRAUDSHIELD_LOAD_OUTPUT = 'data/ops/locust-fresh.json'
python -m pip install -r requirements-ops.txt
python -m locust -f scripts/locustfile.py --headless --users 1 --spawn-rate 1 --run-time 18s --host http://127.0.0.1:8977
```

The test-stop handler writes JSON and CSV summaries synchronously. Use a new report path for each run and avoid Locust's separate `--csv` option for this harness.

## Monitoring and candidate release

```sh
python -m fraudshield.monitoring --stream live --domain payment --window-hours 24
python -m fraudshield.retrain --domain payment --stream live --as-of 2026-12-01T00:00:00Z
python -m fraudshield.lifecycle history --domain payment
```

The date above is a reproducible example. Pick a recorded extraction cutoff appropriate for your own data. Add `--prepare-only` to check cohorts and temporal folds without fitting. A scheduler can call the retraining command with an explicit cutoff or start the monitoring job with `--interval 300`. Keep the scheduling account separate from the release account. No candidate is promoted by a scheduled job.

A release requires the registered version, the compared serving version, the approver identifier, and `--approve`. Use `python -m fraudshield.lifecycle promote --help` for exact arguments. Restart backend and consumers to adopt an approved manifest. Use `rollback` with the active version to restore the previously recorded bundle and `reconcile` if registry alias synchronization failed. Keep raw data, sensitive artifacts, and release write access private.

Back up the MLflow database and artifact store before updating an existing installation. Exercise `mlflow db upgrade` on a copy, confirm the registry and experiment history, and plan service downtime for a real migration. Use a fresh SQLite database for the local demo.

## Hosting options

A Vercel frontend can deploy from `frontend/` as a Next.js app. Set server-only `BACKEND_URL`, operator and admin keys, and an independent session secret. Deploy the backend as a separate HTTPS container with a durable database and mounted trusted serving artifacts. Enforce protected startup with `FRAUDSHIELD_REQUIRE_AUTH=1`. Choose a host that supports the expected SSE connection durations. The client reconnects via its sequence cursor.

A candidate AWS design uses ECS/Fargate for API and workers, RDS PostgreSQL, ElastiCache Redis, S3 for versioned artifact storage, and MSK or a compatible managed stream. CloudWatch can collect operational metrics. Private subnets, IAM roles, secrets management, TLS, network restrictions and tested backup and restore remain required. This architecture is a proposal. Hosted quotas, idle behavior, egress, queues and persistent storage are provider-specific and may incur charges.
