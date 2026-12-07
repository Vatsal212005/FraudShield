"""Spark batch features with strict event-time windows shared with serving."""

import argparse
import json
import os
import platform
import sqlite3
from pathlib import Path
from threading import Event as ThreadEvent
from threading import Thread
from time import perf_counter

from .features import WINDOWS
from .resources import check_headroom

PARITY_FIELDS = (*WINDOWS, "historical_mean_amount", "seconds_since_previous",
                 "failed_count_24h", "new_device", "other_accounts_on_device")


def features(frame):
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    by_account = Window.partitionBy("account_id").orderBy("event_us")
    prior = by_account.rangeBetween(Window.unboundedPreceding, -1)
    daily = by_account.rangeBetween(-86400 * 1_000_000, -1)
    known_device = Window.partitionBy("account_id", "device_id").orderBy("event_us").rangeBetween(
        Window.unboundedPreceding, -1)
    result = frame.select(
        "*", *(F.count("*").over(by_account.rangeBetween(-seconds * 1_000_000, -1)).alias(name)
               for name, seconds in WINDOWS.items()),
        F.coalesce(F.avg("amount_usd").over(prior), F.lit(0.0)).alias("historical_mean_amount"),
        F.coalesce((F.col("event_us") - F.max("event_us").over(prior)) / 1_000_000, F.lit(-1.0))
        .alias("seconds_since_previous"),
        F.coalesce(F.sum(F.col("prior_auth_failed").cast("long")).over(daily), F.lit(0)).alias("failed_count_24h"),
        (F.count("*").over(known_device) == 0).cast("long").alias("new_device"),
    )
    first = frame.groupBy("device_id", "account_id").agg(F.min("event_us").alias("first_us"))
    arrivals = first.select("device_id", F.col("first_us").alias("event_us"), F.lit(1).alias("new_account"))
    timeline = frame.select("device_id", "event_us").distinct().withColumn("new_account", F.lit(0))
    by_device = Window.partitionBy("device_id").orderBy("event_us").rangeBetween(Window.unboundedPreceding, -1)
    counts = (arrivals.unionByName(timeline).groupBy("device_id", "event_us")
              .agg(F.sum("new_account").alias("arrived"))
              .withColumn("prior_accounts", F.coalesce(F.sum("arrived").over(by_device), F.lit(0)))
              .select("device_id", "event_us", "prior_accounts"))
    return (result.join(counts, ["device_id", "event_us"], "inner")
            .join(first, ["device_id", "account_id"], "inner")
            .withColumn("other_accounts_on_device",
                        F.col("prior_accounts") - (F.col("first_us") < F.col("event_us")).cast("long"))
            .drop("prior_accounts", "first_us"))


def write_fixture(path: Path, events: list) -> None:
    import pyarrow as pa
    import pyarrow.dataset as ds

    from .database import timestamp

    schema = pa.schema([("transaction_id", pa.string()), ("account_id", pa.string()), ("device_id", pa.string()),
                        ("amount_usd", pa.float64()), ("prior_auth_failed", pa.bool_()),
                        ("event_us", pa.int64()), ("event_day", pa.string())])
    rows = [{"transaction_id": event.transaction_id, "account_id": event.account_id, "device_id": event.device_id,
             "amount_usd": event.amount_usd, "prior_auth_failed": event.prior_auth_failed,
             "event_us": timestamp(event.occurred_at), "event_day": event.occurred_at.date().isoformat()} for event in events]
    ds.write_dataset(pa.Table.from_pylist(rows, schema=schema), path, format="parquet",
                     partitioning=ds.partitioning(pa.schema([("event_day", pa.string())]), flavor="hive"))


def compare(rows: list, events: list) -> dict:
    import numpy as np

    from .database import timestamp, velocity_columns
    from .features import offline_features

    expected = {event.transaction_id: values for event, values in offline_features(events)}
    with sqlite3.connect(":memory:") as db:
        db.execute("CREATE TABLE events(transaction_id TEXT, account_id TEXT, event_time INTEGER)")
        db.executemany("INSERT INTO events VALUES (?,?,?)",
                       [(event.transaction_id, event.account_id, timestamp(event.occurred_at)) for event in events])
        columns = ", ".join(velocity_columns())
        sql = {row[0]: row[1:] for row in db.execute(f"SELECT transaction_id,{columns} FROM events")}
    if len(rows) != len(events):
        raise ValueError(f"Spark returned {len(rows)} rows for {len(events)} inputs")
    seen = set()
    for row in rows:
        key = row["transaction_id"]
        if key in seen:
            raise ValueError(f"duplicate Spark transaction {key}")
        seen.add(key)
        np.testing.assert_allclose([row[name] for name in PARITY_FIELDS],
                                   [expected[key][name] for name in PARITY_FIELDS], rtol=1e-9, atol=1e-8)
        np.testing.assert_array_equal([row[name] for name in WINDOWS], sql[key])
    return {"rows": len(rows), "python_fields": list(PARITY_FIELDS), "sql_fields": list(WINDOWS)}


def run(args: argparse.Namespace) -> dict:
    import psutil
    from pyspark.sql import SparkSession

    from .synthetic import generate

    check_headroom("Spark benchmark")
    args.output.mkdir(parents=True, exist_ok=True)
    events = None
    if args.input is None:
        if (args.output / "input").exists():
            raise FileExistsError("choose a new output directory for fixture generation")
        samples, _ = generate(args.rows, args.seed)
        events = [sample.event for sample in samples]
        # Deliberately add same-timestamp peers to the deterministic parity fixture.
        for index in range(1, len(events), 23):
            events[index] = events[index].model_copy(update={"occurred_at": events[index-1].occurred_at})
        args.input = args.output / "input"
        write_fixture(args.input, events)

    process = psutil.Process()
    stopped = ThreadEvent()
    peak = 0

    def measure() -> None:
        nonlocal peak
        while not stopped.is_set():
            names = [process, *process.children(recursive=True)]
            sizes = []
            for child in names:
                try:
                    sizes.append(child.memory_info().rss)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            peak = max(peak, sum(sizes))
            stopped.wait(.1)

    probe = Thread(target=measure, daemon=True)
    probe.start()
    session = None
    start = perf_counter()
    try:
        session = (SparkSession.builder.master(args.master).appName("FraudShield batch features")
                   .config("spark.sql.session.timeZone", "UTC").config("spark.ui.enabled", "false")
                   .config("spark.driver.memory", args.driver_memory)
                   .config("spark.sql.shuffle.partitions", args.partitions).getOrCreate())
        session.sparkContext.setLogLevel("WARN")
        started = perf_counter()
        frame = session.read.parquet(str(args.input.resolve()))
        target = str((args.output / "features").resolve())
        features(frame).write.mode("error").partitionBy("event_day").parquet(target)
        write_seconds = perf_counter() - started
        parity = None
        output = session.read.parquet(target)
        if events is not None:
            parity = compare(output.select("transaction_id", *PARITY_FIELDS).collect(), events)
        rows = output.count()
        return {"master": session.sparkContext.master, "spark_version": session.version,
                "python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
                "driver_memory": args.driver_memory, "shuffle_partitions": args.partitions,
                "input": str(args.input), "rows": rows, "parity": parity, "local_mode": args.master.startswith("local"),
                "spark_start_seconds": started-start, "read_transform_write_seconds": write_seconds,
                "peak_local_process_tree_rss_mib": round(peak/2**20, 2)}
    finally:
        if session is not None:
            session.stop()
        stopped.set()
        probe.join(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="partitioned Parquet with the fixture schema")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=10000, choices=range(2, 100001), metavar="[2-100000]")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--master", default="local[1]")
    parser.add_argument("--partitions", type=int, default=2)
    parser.add_argument("--driver-memory", default="768m")
    args = parser.parse_args()
    result = run(args)
    (args.output / "spark-benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
