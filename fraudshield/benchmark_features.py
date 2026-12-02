"""Feature matrices for published-release and point-in-time evaluations."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from .ingestion import csv_source
from .preprocessing import labels_for, read_csv
from .research import prepare
from .research_features import DAY, bounded_history, codes, key_for

Protocol = Literal["reference", "temporal"]
SCHEMA = "benchmark-v3"
ELLIPTIC_EVENT_FIELDS = (
    "fees", "size", "total_BTC", "num_input_addresses", "num_output_addresses",
    "in_BTC_min", "in_BTC_max", "in_BTC_mean", "in_BTC_median", "in_BTC_total",
    "out_BTC_min", "out_BTC_max", "out_BTC_mean", "out_BTC_median", "out_BTC_total",
)


@dataclass
class Matrix:
    events: pd.DataFrame
    features: pd.DataFrame
    provenance: str
    availability: str


def ieee_v_columns(path: Path, columns: list[str], limit: int = 144, sample: int = 150_000) -> list[str]:
    """Rank published columns on an early fit-only prefix. Score missingness as its own bin."""
    early = read_csv(path, "train_transaction.csv", usecols=["isFraud", *columns], nrows=sample,
                     dtype={column: "float32" for column in columns})
    y = early["isFraud"].to_numpy()
    base = y.mean()
    ranks = []
    for name in columns:
        values = early[name].to_numpy()
        mask = np.isfinite(values)
        cuts = np.unique(np.quantile(values[mask], np.linspace(0, 1, 11)[1:-1])) if mask.any() else []
        groups = np.where(mask, np.searchsorted(cuts, values, side="right"), 10)
        counts = np.bincount(groups, minlength=11) + 20
        rates = (np.bincount(groups, weights=y, minlength=11) + base * 20) / counts
        divergence = rates*np.log(rates/base) + (1-rates)*np.log((1-rates)/(1-base))
        ranks.append((float(np.average(divergence, weights=counts)), name))
    return [name for _, name in sorted(ranks, reverse=True)[:limit]]


def prefix_numeric(keys: pd.Series, times: np.ndarray, values: pd.DataFrame, prefix: str) -> pd.DataFrame:
    array = values.to_numpy(dtype=np.float64, na_value=np.nan)
    outputs = np.full(array.shape, np.nan, dtype=np.float32)
    for indices in keys.groupby(keys, sort=False).indices.values():
        if len(indices) < 2:
            continue
        at = times[indices]
        cut = np.searchsorted(at, at, side="left")
        batch = array[indices]
        counts = np.vstack((np.zeros(batch.shape[1]), np.isfinite(batch).cumsum(axis=0)))
        sums = np.vstack((np.zeros(batch.shape[1]), np.nan_to_num(batch).cumsum(axis=0)))
        outputs[indices] = sums[cut] / np.where(counts[cut] == 0, np.nan, counts[cut])
    return pd.DataFrame(outputs, columns=[f"{prefix}_{column}_mean" for column in values])


def ieee_matrix(path: Path, protocol: Protocol, cache: Path, fingerprint: str) -> Matrix:
    previous, _ = prepare("ieee", path, cache, 0, fingerprint)
    metadata_cols = ["TransactionID", "TransactionDT", "isFraud", "TransactionAmt", "card1", "card2", "card5",
                     "addr1", "P_emaildomain", "R_emaildomain", "ProductCD"]
    with csv_source(path, "train_transaction.csv") as handle:
        columns = pd.read_csv(handle, nrows=0).columns.tolist()
    numeric = [c for c in columns if c.startswith(("C", "D")) and c[1:].isdigit()] + ["dist1", "dist2"]
    v_columns = ieee_v_columns(path, [c for c in columns if c.startswith("V") and c[1:].isdigit()]) if protocol == "reference" else []
    add = numeric + v_columns if protocol == "reference" else []
    frame = read_csv(path, "train_transaction.csv", usecols=metadata_cols + add,
                     dtype={name: "float32" for name in add})
    frame.sort_values(["TransactionDT", "TransactionID"], kind="stable", ignore_index=True, inplace=True)
    times = frame["TransactionDT"].to_numpy(dtype="int64")
    np.testing.assert_array_equal(previous["_time"], times)
    np.testing.assert_array_equal(previous["_label"], frame["isFraud"])
    events = pd.DataFrame({"time": times, "label": frame["isFraud"].astype("int8"),
                           "amount": frame["TransactionAmt"],
                           "entity": key_for(frame, ["card1", "card2", "card5", "addr1"]).fillna(0),
                           "context": key_for(frame, ["P_emaildomain", "R_emaildomain", "addr1", "ProductCD"])})
    base = previous.drop(columns=[column for column in previous if column.startswith("_")])
    del previous
    if protocol == "temporal":
        # Sparse absolute IDs stay out of the matrix. These summaries use only past events.
        weekday = (times // DAY) % 7
        group = key_for(frame, ["addr1", "P_emaildomain", "ProductCD"])
        extra = bounded_history(group, times, events["amount"].to_numpy(), "payment_context",
                                {"1h": 3600, "1d": DAY, "14d": 14*DAY})
        extra["relative_weekday"] = weekday.astype(np.float32)
        return Matrix(events, pd.concat([base, extra], axis=1, copy=False), "public_ieee_cis_competition",
                      "declared event fields, prior unlabeled history, and training-only delayed history")
    identity_sets = {"TransactionID", "DeviceType", "DeviceInfo", *[f"id_{i:02d}" for i in range(1, 39)]}
    identity = read_csv(path, "train_identity.csv", usecols=lambda name: name in identity_sets)
    if identity["TransactionID"].duplicated().any():
        raise ValueError("IEEE identity IDs must be unique")
    identity = identity.set_index("TransactionID").reindex(frame["TransactionID"]).reset_index(drop=True)
    for name in identity:
        if not pd.api.types.is_numeric_dtype(identity[name]):
            identity[name] = codes(identity[name].astype("string").str.lower())
    identity = identity.add_prefix("release_").astype("float32")
    days = times/DAY
    frame["card_registration_anchor"] = np.floor(days - frame["D1"])
    uid = key_for(frame, ["card1", "addr1", "card_registration_anchor"]).where(frame["D1"].notna())
    histories = bounded_history(uid, times, events["amount"].to_numpy(), "approx_account", {"7d": 7*DAY, "30d": 30*DAY})
    usable = ["TransactionAmt", "D4", "D9", "D10", "D15", *[f"C{i}" for i in range(1, 15)]]
    aggregates = prefix_numeric(uid, times, frame[usable], "approx_account")
    normalized = {f"{key}_relative": frame[key].to_numpy()-days for key in
                  ("D4", "D6", "D7", "D8", "D10", "D11", "D12", "D13", "D14", "D15")}
    return Matrix(events, pd.concat([base, frame[add], identity, histories, aggregates,
                                     pd.DataFrame(normalized, dtype=np.float32)], axis=1, copy=False),
                  "public_ieee_cis_competition", "published competition columns with undocumented generation; "
                  "approximate account aggregates use only earlier rows")


def handbook_matrix(path: Path, protocol: Protocol, cache: Path, fingerprint: str) -> Matrix:
    columns = ["TRANSACTION_ID", "TX_DATETIME", "TX_AMOUNT", "TX_FRAUD", "CUSTOMER_ID", "TERMINAL_ID"]
    files = sorted(path.rglob("*.pkl"))
    if not files:
        raise FileNotFoundError(path)
    raw = pd.concat((pd.read_pickle(file).loc[:, columns].astype(
        {"CUSTOMER_ID": "int32", "TERMINAL_ID": "int32", "TX_FRAUD": "int8"}) for file in files),
        ignore_index=True)
    raw.sort_values(["TX_DATETIME", "TRANSACTION_ID"], kind="stable", ignore_index=True, inplace=True)
    event_time = pd.to_datetime(raw["TX_DATETIME"], utc=True)
    times = event_time.to_numpy(dtype="datetime64[s]").astype("int64")
    amount = raw["TX_AMOUNT"].to_numpy(dtype=np.float64)
    events = pd.DataFrame({"time": times, "label": raw["TX_FRAUD"], "amount": amount,
                           "entity": raw["CUSTOMER_ID"], "context": raw["TERMINAL_ID"]})
    clock = pd.DataFrame({"amount": amount.astype("float32"), "night": event_time.dt.hour.le(5),
                          "weekend": event_time.dt.dayofweek.ge(5)})
    windows = {f"{days}d": days*DAY for days in (1, 7, 30)}
    if protocol == "reference":
        customer = bounded_history(raw["CUSTOMER_ID"], times, amount, "customer", windows)
        for key in windows:
            count = customer[f"customer_{key}_count"]
            mean = customer[f"customer_{key}_mean"]
            customer[f"customer_{key}_mean"] = ((mean*count+amount)/(count+1)).astype("float32")
            customer[f"customer_{key}_count"] = count+1
        count_means = [f"customer_{key}_{suffix}" for key in windows for suffix in ("count", "mean")]
        base = pd.concat([clock, customer[count_means]], axis=1, copy=False)
    else:
        base, _ = prepare("handbook", path, cache, 7*DAY, fingerprint)
        np.testing.assert_array_equal(base["_time"], times)
        base.drop(columns=[c for c in base if c.startswith("_") or "confirmed_rate" in c], inplace=True)
        # Long-history dispersion alone misses abrupt changes during a burst.
        extra = bounded_history(raw["CUSTOMER_ID"], times, amount, "customer", {"3d": 3*DAY, "14d": 14*DAY}, median=True)
        extra.drop(columns=[c for c in extra if c in base], inplace=True)
        median = extra["customer_median"].to_numpy()
        extra["amount_vs_card_median"] = ((amount + 1)/(median + 1)).astype("float32")
        horizons = {"3h": 10800, "3d": 3*DAY}
        terminal = bounded_history(raw["TERMINAL_ID"], times, amount, "terminal_local", horizons)
        base = pd.concat([base, extra, terminal], axis=1, copy=False)
    return Matrix(events, base, "public_handbook_simulated",
                  "transaction fields and past histories; training-only terminal labels with seven-day confirmation delay")


def elliptic_matrix(path: Path, protocol: Protocol, cache: Path, fingerprint: str) -> Matrix:
    with csv_source(path, "txs_features.csv") as handle:
        all_columns = pd.read_csv(handle, nrows=0).columns.tolist()
    columns = list(ELLIPTIC_EVENT_FIELDS) if protocol == "temporal" else [
        column for column in all_columns if column.startswith(("Local_feature_", "Aggregate_feature_"))
    ]
    raw = read_csv(path, "txs_features.csv", usecols=["txId", "Time step", *columns],
                   dtype={name: "float32" for name in columns})
    raw.sort_values(["Time step", "txId"], kind="stable", ignore_index=True, inplace=True)
    potential = labels_for(path, "txs_classes.csv", "txId")
    if not potential.index.is_unique:
        raise ValueError("Elliptic transaction labels must have unique IDs")
    label = raw["txId"].map(potential)
    valid = label.notna()
    events = pd.DataFrame({"time": raw.loc[valid, "Time step"].to_numpy(dtype="int64"),
                           "label": label[valid].to_numpy(dtype="int8")})
    if protocol == "reference":
        frame = raw.loc[valid, columns].reset_index(drop=True)
        frame["Time_step"] = events["time"].astype("float32")
        return Matrix(events, frame, "public_elliptic_plus_plus",
                      "original Elliptic feature families from the Elliptic++ distribution, including bidirectional aggregates")
    base, _ = prepare("elliptic_tx", path, cache, 0, fingerprint)
    np.testing.assert_array_equal(base["_time"], events["time"])
    np.testing.assert_array_equal(base["_label"], events["label"])
    base.drop(columns=[column for column in base if column.startswith("_")], inplace=True)
    observed = raw.loc[valid, columns].reset_index(drop=True)
    observed["fee_by_byte"] = observed["fees"] / observed["size"].clip(lower=1)
    observed["relative_fee"] = observed["fees"] / observed["total_BTC"].clip(lower=1e-8)
    observed["output_size_skew"] = (observed["out_BTC_max"] + 1e-8)/(observed["out_BTC_mean"] + 1e-8)
    observed["input_size_skew"] = (observed["in_BTC_max"] + 1e-8)/(observed["in_BTC_mean"] + 1e-8)
    edge = read_csv(path, "txs_edgelist.csv")
    stamp = raw.set_index("txId")["Time step"]
    edge = edge.loc[edge["txId1"].map(stamp).le(edge["txId2"].map(stamp))].drop_duplicates()
    upstream = raw.set_index("txId")[["fees", "size", "total_BTC", "num_input_addresses", "num_output_addresses"]]
    observed_parents = edge.join(upstream, on="txId1", validate="many_to_one").groupby("txId2").agg(
        {"fees": ["mean", "max"], "size": ["mean"], "total_BTC": ["mean", "sum"],
         "num_input_addresses": ["mean"], "num_output_addresses": ["mean"]})
    observed_parents.columns = [f"parent_{field}_{aggregation}" for field, aggregation in observed_parents.columns]
    parent_values = observed_parents.reindex(raw.loc[valid, "txId"]).reset_index(drop=True)
    return Matrix(events, pd.concat([base, observed, parent_values], axis=1, copy=False),
                  "public_elliptic_plus_plus", "named current-transaction fields, incoming dependencies only, prior snapshots")
