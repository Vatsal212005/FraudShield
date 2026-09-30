from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .ingestion import csv_source
from .preprocessing import elliptic_inputs, elliptic_tx, elliptic_wallet, history, labels_for, read_csv

SCHEMA = "benchmark-v2"
DAY = 86400


@dataclass
class Prepared:
    frame: pd.DataFrame
    families: dict[str, list[str]]
    source: dict


def bounded_history(
    keys: pd.Series, times: np.ndarray, amount: np.ndarray, prefix: str, windows: dict[str, int],
    labels: np.ndarray | None = None, delay: int = 0, median: bool = False,
) -> pd.DataFrame:
    def zeros() -> np.ndarray:
        return np.zeros(len(times), dtype=np.float32)

    result = {f"{prefix}_{suffix}": zeros() for suffix in ("mean", "std", "deviation", "prior_count")}
    result[f"{prefix}_seconds_since"] = np.full(len(times), -1, dtype=np.float32)
    if median:
        result[f"{prefix}_median"] = zeros()
    if labels is not None:
        result[f"{prefix}_confirmed_rate"] = zeros()
    for window in windows:
        result.update({f"{prefix}_{window}_count": zeros(), f"{prefix}_{window}_mean": zeros()})
        if labels is not None:
            result[f"{prefix}_{window}_confirmed_rate"] = zeros()
    groups = keys.groupby(keys, sort=False, observed=True).indices
    for indices in groups.values():
        if len(indices) < 2:
            continue
        at = times[indices]
        vals = amount[indices].astype(np.float64)
        right = np.searchsorted(at, at, side="left")
        prior = right > 0
        rs = right[prior]
        actual = indices[prior]
        sums = np.r_[0.0, vals.cumsum()]
        squares = np.r_[0.0, (vals * vals).cumsum()]
        means = sums[rs] / rs
        result[f"{prefix}_mean"][actual] = means
        result[f"{prefix}_std"][actual] = np.sqrt(np.maximum(squares[rs] / rs - means**2, 0))
        result[f"{prefix}_deviation"][actual] = (vals[prior] - means) / np.maximum(means, 1)
        result[f"{prefix}_prior_count"][indices] = right
        result[f"{prefix}_seconds_since"][actual] = at[prior] - at[rs - 1]
        if median and len(rs):
            running = pd.Series(vals).expanding().median().to_numpy()
            result[f"{prefix}_median"][actual] = running[rs - 1]
        if labels is not None:
            known = np.r_[0, (labels[indices] >= 0).cumsum(dtype=np.int64)]
            positive = np.r_[0, (labels[indices] == 1).cumsum(dtype=np.int64)]
            confirmed = np.searchsorted(at, at - delay, side="left")
            result[f"{prefix}_confirmed_rate"][indices] = positive[confirmed] / (known[confirmed] + 10.0)
        for name, seconds in windows.items():
            left = np.searchsorted(at, at - seconds, side="left")
            count = right - left
            result[f"{prefix}_{name}_count"][indices] = count
            result[f"{prefix}_{name}_mean"][indices] = (sums[right] - sums[left]) / np.maximum(count, 1)
            if labels is not None:
                start = np.searchsorted(at, at - delay - seconds, side="left")
                result[f"{prefix}_{name}_confirmed_rate"][indices] = (
                    positive[confirmed] - positive[start]
                ) / (known[confirmed] - known[start] + 10.0)
    return pd.DataFrame(result)


def key_for(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    return pd.util.hash_pandas_object(frame[columns], index=False, categorize=True).astype("UInt64")


def pair_history(owner: pd.Series, partner: pd.Series, times: np.ndarray) -> np.ndarray:
    """Count distinct prior partners, withholding all partners in the current timestamp tie."""
    out = np.zeros(len(times), dtype=np.float32)
    for indices in owner.groupby(owner, sort=False).indices.values():
        if len(indices) < 2:
            continue
        vals = partner.iloc[indices]
        fresh = (~vals.duplicated() & vals.notna()).to_numpy()
        at = times[indices]
        right = np.searchsorted(at, at, side="left")
        out[indices] = np.r_[0, fresh.cumsum()][right]
    return out


def codes(text: pd.Series) -> np.ndarray:
    # Fixed hash buckets avoid fitting a category vocabulary to future observations.
    return (pd.util.hash_pandas_object(text.fillna(""), index=False).to_numpy() % 65521).astype(np.float32)


def finish(groups: dict[str, pd.DataFrame], base: pd.DataFrame, source: dict) -> Prepared:
    result = pd.concat([base, *(group.reset_index(drop=True).astype("float32", copy=False) for group in groups.values())],
                       axis=1, copy=False)
    if not result.columns.is_unique:
        raise ValueError("duplicate research feature names")
    return Prepared(result, {key: list(value.columns) for key, value in groups.items()}, source)


IEEE_TRANSACTION = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
                    "card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2",
                    "P_emaildomain", "R_emaildomain", *[f"M{i}" for i in range(1, 10)]]
IEEE_IDENTITY = ["TransactionID", "DeviceInfo", "DeviceType", "id_30", "id_31", "id_32", "id_33"]


def ieee_research(path: Path) -> Prepared:
    with csv_source(path, "train_transaction.csv") as handle:
        available = pd.read_csv(handle, nrows=0).columns.tolist()
    with csv_source(path, "train_identity.csv") as handle:
        available_identity = pd.read_csv(handle, nrows=0).columns.tolist()
    source_cols = [c for c in IEEE_TRANSACTION if c in available]
    ident_cols = [c for c in IEEE_IDENTITY if c in available_identity]
    trans = read_csv(path, "train_transaction.csv", usecols=source_cols)
    identity = read_csv(path, "train_identity.csv", usecols=ident_cols)
    table = trans.merge(identity, on="TransactionID", how="left", validate="one_to_one", indicator=True)
    table = table.sort_values(["TransactionDT", "TransactionID"], kind="stable", ignore_index=True)
    times = table["TransactionDT"].to_numpy(dtype=np.int64)
    amount = table["TransactionAmt"].to_numpy(dtype=np.float64)
    base = pd.DataFrame({
        "_time": times, "_label": table["isFraud"].astype("int8"), "_amount": amount,
        "_segment": table["ProductCD"].astype("string"),
    })
    known_card = table["card1"].notna()
    legacy = pd.DataFrame({"transaction_amount": amount, "is_debit": table["card6"].eq("debit")})
    for value in ("W", "C", "R", "H", "S"):
        legacy[f"product_{value.lower()}"] = table["ProductCD"].eq(value)
    for value in ("visa", "mastercard", "american express", "discover"):
        legacy[f"network_{value.replace(' ', '_')}"] = table["card4"].eq(value)
    old_proxy = key_for(table, ["card1", "card2", "card3", "card5", "addr1"]).where(known_card)
    legacy = legacy.join(history(table, old_proxy, times, amount, "card_proxy"))
    raw = pd.DataFrame({
        "amount_log": np.log1p(np.maximum(amount, 0)),
        "amount_cents": np.rint((amount % 1) * 100),
        "fractional_cents": (np.abs(amount * 100 - np.rint(amount * 100)) > 0.001).astype(np.float32),
        "relative_hour": (times // 3600) % 24,
    })
    for column in [c for c in source_cols if c.startswith(("card", "addr", "M"))]:
        raw[f"{column}_value"] = table[column] if pd.api.types.is_numeric_dtype(table[column]) else codes(table[column])
        raw[f"{column}_missing"] = table[column].isna()
    for column in ("P_emaildomain", "R_emaildomain"):
        raw[f"{column}_hash"] = codes(table[column])
        raw[f"{column}_missing"] = table[column].isna()
        raw[f"{column}_free_mail"] = table[column].isin(["gmail.com", "yahoo.com", "hotmail.com", "outlook.com"])
    raw["same_email_domain"] = table["P_emaildomain"].notna() & table["P_emaildomain"].eq(table["R_emaildomain"])
    normalized = table[ident_cols[1:]].astype("string").apply(
        lambda values: values.str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
    )
    device = pd.DataFrame()
    for column in normalized:
        device[f"{column}_hash"] = codes(normalized[column])
        device[f"{column}_missing"] = normalized[column].isna()
    for column, name in (("DeviceInfo", "device"), ("id_30", "os"), ("id_31", "browser")):
        coarse = normalized[column].str.extract(r"^([a-z]+)", expand=False)
        device[f"{name}_family"] = codes(coarse)
    device_key = key_for(normalized, ["DeviceInfo", "id_30", "id_31"]).where(normalized["DeviceInfo"].notna())
    card = key_for(table, ["card1", "card2", "card3", "card5"]).where(known_card)
    address_card = key_for(table, ["card1", "card2", "card3", "card5", "addr1", "addr2"]).where(known_card)
    entity = key_for(table, ["card1", "card2", "card3", "card5", "addr1", "P_emaildomain"]).where(known_card)
    base["_entity"] = entity
    entities = pd.DataFrame({
        "card_address_interaction": (address_card.fillna(0).to_numpy(dtype="uint64") % 65521).astype("float32"),
        "prior_devices_per_entity": pair_history(entity, device_key, times),
        "prior_entities_per_device": pair_history(device_key, entity, times),
    })
    temporal = bounded_history(entity, times, amount, "entity", {"5m": 300, "24h": DAY, "7d": 7*DAY}, median=True)
    temporal = temporal.join(bounded_history(card, times, amount, "card", {"1h": 3600, "7d": 7*DAY}))
    temporal = temporal.join(bounded_history(device_key, times, amount, "device", {"24h": DAY}))
    temporal = temporal.join(bounded_history(key_for(table, ["ProductCD", "addr1"]), times, amount,
                                            "product_address", {"24h": DAY}))
    return finish({"core": legacy, "raw": raw, "identity_device": device, "entity": entities, "temporal": temporal},
                  base, {"source_rows": len(table), "identity_rows": len(identity),
                         "identity_matches": int(table["_merge"].eq("both").sum()),
                         "original_columns": available + [column for column in available_identity if column != "TransactionID"],
                         "included_columns": source_cols + [column for column in ident_cols if column != "TransactionID"],
                         "excluded_unverified": ["C", "D", "V", "unlisted id", "dist"],
                         "duplicate_transaction_ids": int(trans["TransactionID"].duplicated().sum())})


def handbook_research(path: Path, delay: int) -> Prepared:
    files = sorted(path.rglob("*.pkl"))
    if not files:
        raise FileNotFoundError("Handbook daily data is unavailable")
    columns = ["TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT", "TX_FRAUD"]
    def read_day(file: Path) -> pd.DataFrame:
        frame = pd.read_pickle(file).loc[:, columns]
        return frame.astype({"CUSTOMER_ID": "int32", "TERMINAL_ID": "int32", "TX_FRAUD": "int8"})

    table = pd.concat((read_day(file) for file in files), ignore_index=True, copy=False)
    table = table.sort_values(["TX_DATETIME", "TRANSACTION_ID"], kind="stable", ignore_index=True)
    time = pd.to_datetime(table["TX_DATETIME"], utc=True)
    times = time.to_numpy(dtype="datetime64[s]").astype("int64")
    amount = table["TX_AMOUNT"].to_numpy()
    target = table["TX_FRAUD"].to_numpy()
    base = pd.DataFrame({
        "_time": times, "_label": target, "_amount": amount, "_entity": table["CUSTOMER_ID"],
        "_segment": pd.cut(amount, [0, 25, 75, 150, np.inf], labels=["≤25", "25–75", "75–150", ">150"],
                           include_lowest=True).astype("string"),
    })
    core = pd.DataFrame({"transaction_amount": amount, "hour": time.dt.hour, "day_of_week": time.dt.dayofweek,
                         "weekend": time.dt.dayofweek.ge(5), "night": time.dt.hour.le(5)})
    customer = bounded_history(table["CUSTOMER_ID"], times, amount, "customer",
                               {"1m": 60, "1d": DAY, "7d": 7*DAY, "30d": 30*DAY})
    # The registry comes from a fixed early cohort before any development validation.
    # Later outcomes remain unavailable to this feature, even if a delay has elapsed.
    registry_cutoff = int(times[int(.10 * len(times))])
    registry = np.where(times < registry_cutoff, target, -1).astype("int8")
    terminal = bounded_history(table["TERMINAL_ID"], times, amount, "terminal",
                               {"1d": DAY, "7d": 7*DAY, "30d": 30*DAY}, labels=registry, delay=delay)
    interactions = bounded_history(key_for(table, ["CUSTOMER_ID", "TERMINAL_ID"]), times, amount,
                                   "customer_terminal", {"7d": 7*DAY})
    interactions["new_terminal"] = interactions["customer_terminal_prior_count"].eq(0)
    return finish({"core": core, "customer": customer, "terminal": terminal, "interactions": interactions}, base,
                  {"source_rows": len(table), "files": len(files), "confirmation_delay_seconds": delay,
                   "terminal_registry_before": registry_cutoff, "terminal_registry_rows": int((registry >= 0).sum()),
                   "duplicate_transaction_ids": int(table["TRANSACTION_ID"].duplicated().sum())})


def tx_research(path: Path) -> Prepared:
    original = elliptic_tx(path, None)
    senders, recipients, times = elliptic_inputs(path)
    labeled = labels_for(path, "txs_classes.csv", "txId")
    index = pd.Series(times.index, index=times.index).rename("tx")
    order = pd.DataFrame({"time": times, "tx": index, "label": labeled.reindex(times.index)}).sort_values(["time", "tx"])
    order = order.dropna(subset="label")
    np.testing.assert_array_equal(original.times, order["time"])
    np.testing.assert_array_equal(original.labels, order["label"])
    base = pd.DataFrame({"_time": original.times, "_label": original.labels.astype("int8"),
                         "_segment": np.where(original.frame["input_address_count"].gt(1), "multi-input", "0–1 input")})
    roles = []
    for frame, column, direction in ((senders, "input_address", "input"), (recipients, "output_address", "output")):
        role = frame.rename(columns={column: "address"}).drop_duplicates()
        role["direction"] = direction
        roles.append(role)
    actors = pd.concat(roles, ignore_index=True).drop_duplicates(["address", "txId", "direction"])
    actors["step"] = actors["txId"].map(times)
    actors.dropna(subset="step", inplace=True)
    cohorts = actors.groupby(["address", "step"], sort=False, observed=True).size().rename("n").reset_index()
    cohorts = cohorts.sort_values(["address", "step"])
    cohorts["prior"] = cohorts.groupby("address", sort=False)["n"].cumsum() - cohorts["n"]
    cohorts["age"] = cohorts["step"] - cohorts.groupby("address", sort=False)["step"].transform("min")
    actors = actors.merge(cohorts[["address", "step", "prior", "age"]], on=["address", "step"], validate="many_to_one")
    actors["known"] = actors["prior"].gt(0)
    incidence = pd.DataFrame(index=order.index)
    for direction in ("input", "output"):
        current = actors.loc[actors["direction"].eq(direction)]
        by_tx = current.groupby("txId").agg(
            share_known=("known", "mean"), prior_mean=("prior", "mean"), prior_max=("prior", "max"),
            avg_age=("age", "mean"), participants=("address", "size"),
        ).add_prefix(f"{direction}_")
        incidence = incidence.join(by_tx)
    local = original.frame[["input_address_count", "output_address_count"]].copy()
    local["actor_ratio"] = (local["input_address_count"] + 1) / (local["output_address_count"] + 1)
    graph = original.frame.drop(columns=["input_address_count", "output_address_count"]).copy()
    graph["parents_per_actor"] = graph["parent_count"] / (local["input_address_count"] + 1)
    graph["grandparent_ratio"] = graph["grandparent_count"] / (graph["parent_count"] + 1)
    return finish({"local": local, "graph": graph, "participant_history": incidence.fillna(0)}, base,
                  {"source_rows": len(times), "unknown_nodes": len(times)-len(order), "feature_asof": "observed transaction and earlier completed snapshots"})


def wallet_research(path: Path) -> Prepared:
    original = elliptic_wallet(path, None)
    x = original.frame
    base = pd.DataFrame({"_time": original.times, "_label": original.labels.astype("int8"),
                         "_segment": np.where(x["current_send_count"].gt(0), "sender", "recipient-only")})
    graph = pd.DataFrame({
        "send_share": x["current_send_count"] / np.maximum(x["current_tx_degree"], 1),
        "receive_share": x["current_receive_count"] / np.maximum(x["current_tx_degree"], 1),
        "coactors_per_tx": x["current_coactor_count"] / np.maximum(x["current_tx_degree"], 1),
        "role_overlap": x["current_send_count"] + x["current_receive_count"] - x["current_tx_degree"],
        "activity_shift": x["current_tx_degree"] / (1 + x["prior_tx_degree"]),
    })
    wallet_labels = read_csv(path, "wallets_classes.csv", usecols=["address", "class"])
    return finish({"wallet_graph": x, "wallet_ratios": graph}, base,
                  {"source_rows": len(wallet_labels), "unique_addresses": int(wallet_labels["address"].nunique()),
                   "feature_asof": "close of earliest observable wallet snapshot"})
