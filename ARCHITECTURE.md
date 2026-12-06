# Architecture

## Request and scoring boundaries

Next.js forwards allowed operations through a same-origin proxy. FastAPI validates opaque event identifiers, timestamps, amounts, and domain-specific wallet fields. Scoring serializes writes and requires nondecreasing event time for new events within one stream. An identical replay returns the persisted decision. A conflicting payload returns HTTP 409. Predictions retain model version, policy version, point-in-time features and timing.

PostgreSQL is the primary Compose storage path, with SQLite for the local demo. Indexed queries scope records by stream and entity. Alembic manages investigations and append-only notes. SSE uses committed prediction sequence IDs. Redis notifications wake readers, while polling can recover missed notifications.

## Asynchronous event processing

```mermaid
sequenceDiagram
    Producer->>Broker: Validated event keyed by isolated async stream
    Broker->>Consumer: Input partition and offset
    Consumer->>Database: Commit score and original source coordinates
    Consumer->>Broker: Commit predictions, alerts and source offset in a transaction
```

The broker path is for asynchronous events and downstream notifications. The HTTP path serves an immediate authorization-time response. If a consumer crashes after the SQL commit, replay of the same offset can publish the saved score. A separately enqueued duplicate receives its original SQL decision and advances its offset without repeating the output message. Invalid or terminally failed input goes to a redacted dead-letter record. A single consumer handles an ordered stream in the demo. Partition ownership, cross-stream ordering and broker outage SLOs require separate scaling work.

## Online and offline paths

Redis stores bounded account snapshots and device account sets with a TTL. SQL version checks determine the valid cache prefix. Writes go to Redis only after SQL commit, and failed requests therefore cannot advance cached history. Wallet graph features read indexed SQL edges and wallet facts. Batch Spark computes the documented temporal subset from partitioned Parquet.

## Release and observability

The serving manifest is the authority for loaded artifacts. MLflow stores experiment metadata, candidate tags and aliases. Promotion requires a matching incumbent, a passing completed run, a hash-verified artifact, and an explicit approval command. Restart serving to adopt the atomically switched manifest. Rollback reloads the preceding artifact recorded in the manifest history. Registry alias repair is an explicit reconciliation step.

Monitoring separates feature drift from changes in predicted risk scores and computes label metrics only on observed outcomes. [Feature engineering](FEATURE_ENGINEERING.md), [deployment](DEPLOYMENT.md) and the [API contract](docs/API.md) contain the operational details.
