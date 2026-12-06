# Feature engineering

`event-v1` combines current transaction values, prior account behavior, device and geographic signals, and crypto-neighborhood features. Offline computes over ordered event groups. Online uses SQL rows with a strict timestamp cutoff. At time T the 5-minute window includes the range [T−300s, T), including exact-boundary older events and excluding peers at T.

| Family | Examples | Point-in-time rule |
|---|---|---|
| Current event | USD amount, UTC hour, account age | Validated incoming fields |
| Account behavior | 1m, 5m, 1h and 24h counts, amount deviation, merchant repetition | Prior rows in the same stream and account |
| Device and location | New device, other accounts on device, distance | Prior device/account events and coarse coordinates |
| Wallet graph | Degree, clustering, frequency, known-illicit neighbor share | Edges and facts strictly earlier than the transaction |

Redis stores compact account histories and device membership, including rolling counters and account-level totals. Keys are separated by database, stream and entity, expire after 1,800 seconds by default, and are refreshed after SQL commit. On every read, SQL supplies the last eligible sequence. A stale cache can supply a prefix and SQL supplies the remainder. Failures fall back to SQL. The cache contains operational data and should use private network access.

Spark uses numeric microsecond range windows for counts, historical mean, previous time, failed-auth counts and device novelty. A device first-seen timeline supplies the distinct count of other prior accounts. Its scope is the nine fields in `PARITY_FIELDS`. Graph features, geographic distance and merchant counters remain Python and SQL features. Use `python -m fraudshield.spark_features --output data/ops/spark --rows 10000` to create a seeded partitioned input, transform it, write Parquet and compare row-by-row with Python and SQL. Local Spark mode reports only local processing time and process-tree memory.
