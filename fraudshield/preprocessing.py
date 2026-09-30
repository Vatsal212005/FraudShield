from collections import defaultdict
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from .ingestion import csv_source
from .training import Dataset


def read_csv(path: Path, name: str, **options: Any) -> pd.DataFrame:
    with csv_source(path, name) as handle:
        return pd.read_csv(handle, **options)


def history(
    frame: pd.DataFrame, keys: pd.Series, times: np.ndarray, amount: np.ndarray, prefix: str,
) -> pd.DataFrame:
    outputs = {
        **{f"{prefix}_count_{name}": np.zeros(len(frame)) for name in ("1m", "5m", "1h", "24h")},
        f"{prefix}_mean_amount": np.zeros(len(frame)),
        f"{prefix}_amount_deviation": np.zeros(len(frame)),
        f"{prefix}_previous_seconds": np.full(len(frame), -1.0),
    }
    for indices in frame.groupby(keys, sort=False, dropna=True).indices.values():
        order = times[indices]
        first = np.searchsorted(order, order, side="left")
        for name, seconds in (("1m", 60), ("5m", 300), ("1h", 3600), ("24h", 86400)):
            outputs[f"{prefix}_count_{name}"][indices] = first - np.searchsorted(order, order - seconds)
        earlier = first > 0
        cumulative = np.r_[0, np.cumsum(amount[indices], dtype=np.float64)]
        mean = cumulative[first[earlier]] / first[earlier]
        outputs[f"{prefix}_mean_amount"][indices[earlier]] = mean
        outputs[f"{prefix}_amount_deviation"][indices[earlier]] = (amount[indices[earlier]] - mean) / np.maximum(mean, 1)
        outputs[f"{prefix}_previous_seconds"][indices[earlier]] = order[earlier] - order[first[earlier] - 1]
    return pd.DataFrame(outputs)


def ieee(path: Path, limit: int | None) -> Dataset:
    card_fields = ["card1", "card2", "card3", "card5", "addr1"]
    columns = ["TransactionID", "TransactionDT", "isFraud", "TransactionAmt", "ProductCD",
               "card4", "card6", *card_fields]
    frame = read_csv(path, "train_transaction.csv", nrows=limit, usecols=columns)
    frame = frame.sort_values(["TransactionDT", "TransactionID"], kind="stable", ignore_index=True)
    times = frame["TransactionDT"].to_numpy()
    amounts = frame["TransactionAmt"].to_numpy()
    proxy = frame[card_fields].fillna(-1).astype("int64").astype(str).agg(":".join, axis=1)
    proxy = proxy.where(frame["card1"].notna())
    behavior = history(frame, proxy, times, amounts, "card_proxy")
    raw = pd.DataFrame({"transaction_amount": amounts, "is_debit": frame["card6"].eq("debit").astype(float)})
    for name in ("W", "C", "R", "H", "S"):
        raw[f"product_{name.lower()}"] = frame["ProductCD"].eq(name).astype(float)
    for name in ("visa", "mastercard", "american express", "discover"):
        raw[f"network_{name.replace(' ', '_')}"] = frame["card4"].eq(name).astype(float)
    return Dataset("ieee", "public_ieee_cis_competition", "payment fraud", raw.join(behavior), times,
                   frame["isFraud"].to_numpy(dtype=int), amounts, {"card_proxy_history": tuple(behavior)},
                   rule_recipe=(("card_proxy_count_5m", "ge", 3, 0.30),
                                ("card_proxy_amount_deviation", "ge", 2.5, 0.30),
                                ("transaction_amount", "ge", 500, 0.25)))


def handbook(path: Path, limit: int | None) -> Dataset:
    files = sorted(path.rglob("*.pkl"))
    if not files:
        raise FileNotFoundError("expected the official Handbook daily pickle files")
    columns = ["TRANSACTION_ID", "TX_DATETIME", "CUSTOMER_ID", "TERMINAL_ID", "TX_AMOUNT", "TX_FRAUD"]
    chunks = []
    remaining = limit
    for source in files:
        daily = pd.read_pickle(source).loc[:, columns]
        if remaining is not None:
            daily = daily.iloc[:remaining]
            remaining -= len(daily)
        chunks.append(daily)
        if remaining == 0:
            break
    frame = pd.concat(chunks, ignore_index=True).sort_values(
        ["TX_DATETIME", "TRANSACTION_ID"], kind="stable", ignore_index=True,
    )
    time = pd.to_datetime(frame["TX_DATETIME"], utc=True)
    times = time.to_numpy(dtype="datetime64[s]").astype("int64")
    amounts = frame["TX_AMOUNT"].to_numpy()
    customer = history(frame, frame["CUSTOMER_ID"], times, amounts, "customer")
    terminal = history(frame, frame["TERMINAL_ID"], times, amounts, "terminal")
    current = pd.DataFrame({"transaction_amount": amounts, "hour": time.dt.hour, "day_of_week": time.dt.dayofweek})
    return Dataset("handbook", "public_handbook_simulated", "simulated payment card fraud",
                   current.join([customer, terminal]), times, frame["TX_FRAUD"].to_numpy(dtype=int), amounts,
                   {"customer_history": tuple(customer), "terminal_history": tuple(terminal)},
                   rule_recipe=(("transaction_amount", "ge", 220, 0.38), ("customer_amount_deviation", "ge", 2.5, 0.28),
                                ("customer_count_5m", "ge", 2, 0.20), ("terminal_count_5m", "ge", 4, 0.1)))


def labels_for(path: Path, file: str, key: str) -> pd.Series:
    frame = read_csv(path, file, dtype={"class": str})
    # Class 3 and textual unknown remain missing. Unlabeled nodes may still contribute topology.
    return frame.set_index(key)["class"].str.strip().str.lower().map({"1": 1, "2": 0, "illicit": 1, "licit": 0})


def elliptic_inputs(path: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    time = read_csv(path, "txs_features.csv", usecols=["txId", "Time step"]).set_index("txId")["Time step"]
    senders = read_csv(path, "AddrTx_edgelist.csv")
    recipients = read_csv(path, "TxAddr_edgelist.csv")
    return senders, recipients, time


def elliptic_tx(path: Path, limit: int | None) -> Dataset:
    senders, recipients, times = elliptic_inputs(path)
    labels = labels_for(path, "txs_classes.csv", "txId")
    edges = read_csv(path, "txs_edgelist.csv")
    edges["source_time"] = edges["txId1"].map(times)
    edges["target_time"] = edges["txId2"].map(times)
    edges = edges[edges["source_time"].le(edges["target_time"])]
    dependencies = nx.from_pandas_edgelist(edges, "txId1", "txId2", create_using=nx.DiGraph)
    graph_history = nx.DiGraph()
    send_counts = senders.groupby("txId")["input_address"].nunique()
    receive_counts = recipients.groupby("txId")["output_address"].nunique()
    temporal: list[tuple] = []
    tx_history: dict[int, frozenset] = {}
    for step, cohort in times.groupby(times, sort=True):
        incoming = []
        for tx in sorted(cohort.index):
            predecessors = tuple(dependencies.predecessors(tx)) if tx in dependencies else ()
            grandparents = set()
            for predecessor in predecessors:
                if predecessor not in tx_history:
                    tx_history[predecessor] = frozenset(dependencies.predecessors(predecessor))
                grandparents.update(tx_history[predecessor])
            degree = [graph_history.out_degree(node) if node in graph_history else 0 for node in predecessors]
            if pd.notna(label := labels.get(tx)):
                temporal.append((int(step), int(label), int(send_counts.get(tx, 0)), int(receive_counts.get(tx, 0)),
                                 len(predecessors), len(grandparents), sum(degree), max(degree, default=0)))
            incoming.extend((predecessor, tx) for predecessor in predecessors)
        graph_history.add_edges_from(incoming)
        if limit and len(temporal) >= limit:
            break
    columns = ("time", "label", "input_address_count", "output_address_count", "parent_count",
               "grandparent_count", "parent_prior_output_degree_sum", "parent_prior_output_degree_max")
    frame = pd.DataFrame(temporal[:limit], columns=columns)
    graph = tuple(columns[4:])
    return Dataset("elliptic_tx", "public_elliptic_plus_plus", "illicit Bitcoin transactions",
                   frame.drop(columns=["time", "label"]), frame["time"].to_numpy(), frame["label"].to_numpy(),
                   None, {"transaction_graph": graph},
                   rule_recipe=(("parent_count", "ge", 3, 0.29), ("output_address_count", "ge", 5, 0.26),
                                ("grandparent_count", "ge", 6, 0.20), ("input_address_count", "ge", 5, 0.22)))


def elliptic_wallet(path: Path, limit: int | None) -> Dataset:
    senders, recipients, times = elliptic_inputs(path)
    labels = labels_for(path, "wallets_classes.csv", "address")
    metadata = read_csv(path, "wallets_features.csv", usecols=["address", "Time step"])
    metadata = metadata.dropna().groupby("address", as_index=False)["Time step"].min()
    metadata["label"] = metadata["address"].map(labels)
    metadata = metadata.dropna().sort_values(["Time step", "address"]).iloc[:limit].reset_index(drop=True)
    senders = senders.rename(columns={"input_address": "address"}).drop_duplicates()
    recipients = recipients.rename(columns={"output_address": "address"}).drop_duplicates()
    for events in (senders, recipients):
        events["step"] = events["txId"].map(times)
    train_records = []
    prior_counts: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    prior_txs: dict[str, int] = defaultdict(int)
    from_steps = senders.groupby("step").indices
    to_steps = recipients.groupby("step").indices
    candidates = dict(iter(metadata.groupby("Time step")))
    for step in sorted(set(from_steps) | set(to_steps) | set(candidates)):
        if step > metadata["Time step"].max():
            break
        outgoing = senders.iloc[from_steps.get(step, [])]
        incoming = recipients.iloc[to_steps.get(step, [])]
        current = pd.concat([outgoing[["address", "txId"]], incoming[["address", "txId"]]]).drop_duplicates()
        graph_degree = current.groupby("address")["txId"].size().to_dict()
        tx_degree = current.groupby("txId")["address"].size()
        coactors = current.assign(coactors=current["txId"].map(tx_degree) - 1).groupby("address")["coactors"].sum()
        sends = outgoing.groupby("address").size().to_dict()
        receives = incoming.groupby("address").size().to_dict()
        if step in candidates:
            for row in candidates[step].itertuples(index=False, name=None):
                address, _, label = row
                sent_before, received_before = prior_counts[address]
                train_records.append((int(step), int(label), sends.get(address, 0), receives.get(address, 0),
                                      int(sent_before), int(received_before), prior_txs[address],
                                      graph_degree.get(address, 0), int(coactors.get(address, 0))))
        for addresses, index in ((sends, 0), (receives, 1)):
            for address, count in addresses.items():
                prior_counts[address][index] += count
        for address, degree in graph_degree.items():
            prior_txs[address] += degree
    columns = ("time", "label", "current_send_count", "current_receive_count", "prior_send_count",
               "prior_receive_count", "prior_tx_degree", "current_tx_degree", "current_coactor_count")
    frame = pd.DataFrame(train_records, columns=columns)
    return Dataset("elliptic_wallet", "public_elliptic_plus_plus", "illicit Bitcoin addresses at end of snapshot",
                   frame.drop(columns=["time", "label"]), frame["time"].to_numpy(), frame["label"].to_numpy(),
                   None, {"wallet_graph": tuple(columns[6:])},
                   rule_recipe=(("current_coactor_count", "ge", 8, 0.3), ("current_tx_degree", "ge", 3, 0.25),
                                ("current_send_count", "ge", 2, 0.22), ("current_receive_count", "ge", 4, 0.18)))


def load_benchmark(dataset: str, path: Path, limit: int | None) -> Dataset:
    if limit is not None and limit < 40:
        raise ValueError("use a benchmark limit of at least 40")
    return {"ieee": ieee, "handbook": handbook, "elliptic-tx": elliptic_tx, "elliptic-wallet": elliptic_wallet}[dataset](path, limit)
