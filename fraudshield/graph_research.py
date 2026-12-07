"""Development-only inductive graph comparisons on Elliptic++ transaction dependencies."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import mlflow
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch_geometric.nn import GATConv, GCNConv, SAGEConv

from .config import Settings
from .evaluation import write_json
from .preprocessing import labels_for, read_csv
from .research import (
    baseline,
    digest_sources,
    memory_check,
    monitor_memory,
    rank_metrics,
    temporal_partitions,
)


class Detector(nn.Module):
    def __init__(self, kind: str, columns: int) -> None:
        super().__init__()
        layer = {"sage": SAGEConv, "gcn": GCNConv, "gat": GATConv}.get(kind)
        self.local = nn.Linear(columns, 24)
        self.first = layer(columns, 24) if layer else None
        self.second = layer(24, 24) if layer else None
        self.out = nn.Linear(24 if layer is None or columns == 1 else 48, 1)
        self.hybrid = layer is not None and columns > 1

    def forward(self, values: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
        local = self.local(values).relu()
        if self.first is None:
            return self.out(local).ravel()
        embedding = self.second(self.first(values, edges).relu(), edges).relu()
        return self.out(torch.cat((embedding, local), dim=1) if self.hybrid else embedding).ravel()


def graph_inputs(path: Path, neighbors: int) -> tuple[np.ndarray, ...]:
    time = read_csv(path, "txs_features.csv", usecols=["txId", "Time step"]).sort_values(["Time step", "txId"])
    ids = pd.Index(time["txId"])
    at = time["Time step"].to_numpy()
    labeled = labels_for(path, "txs_classes.csv", "txId").reindex(ids).fillna(-1).to_numpy(dtype=np.int8)
    senders = read_csv(path, "AddrTx_edgelist.csv")
    recipients = read_csv(path, "TxAddr_edgelist.csv")
    left = senders.groupby("txId")["input_address"].nunique().reindex(ids, fill_value=0)
    right = recipients.groupby("txId")["output_address"].nunique().reindex(ids, fill_value=0)
    edge = read_csv(path, "txs_edgelist.csv")
    pairs = np.stack([ids.get_indexer(edge[column]) for column in ("txId1", "txId2")])
    pairs = pairs[:, (pairs >= 0).all(axis=0)]
    pairs = pairs[:, at[pairs[0]] <= at[pairs[1]]]
    edges = pd.DataFrame({"from": pairs[0], "to": pairs[1]}).drop_duplicates().sort_values(["to", "from"])
    limited = edges.groupby("to", sort=False).head(neighbors)
    parent_count = np.bincount(edges["to"], minlength=len(at))
    values = np.log1p(np.column_stack((parent_count, left, right))).astype(np.float32)
    return at, labeled, limited[["from", "to"]].to_numpy().T.copy(), values


def snapshot(at: np.ndarray, edges: np.ndarray, x: np.ndarray, cutoff: int) -> tuple[torch.Tensor, torch.Tensor]:
    end = int(np.searchsorted(at, cutoff, side="right"))
    # Prefix snapshots contain complete observable dependencies. Incoming messages
    # follow the transaction DAG, including ancestors observable in the same snapshot.
    prefix = edges[:, (edges < end).all(axis=0)]
    return torch.from_numpy(x[:end]), torch.from_numpy(prefix)


def evaluate_fold(kind: str, graph_only: bool, at: np.ndarray, labels: np.ndarray, edges: np.ndarray,
                  values: np.ndarray, fit_indices: np.ndarray, assess_indices: np.ndarray, epochs: int, seed: int,
                  focal: bool = False) -> dict:
    torch.manual_seed(seed)
    start = perf_counter()
    x = values[:, :1] if graph_only else values
    train_x, train_edges = snapshot(at, edges, x, int(at[fit_indices[-1]]))
    y = torch.as_tensor(labels[fit_indices], dtype=torch.float32)
    index = torch.from_numpy(fit_indices)
    ratio = np.float32(((len(y) - y.sum()) / y.sum()).item())
    weight = float(np.sqrt(ratio))
    model = Detector(kind, x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=.009)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight), reduction="none")
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(train_x, train_edges)[index]
        losses = loss(logits, y)
        if focal:
            positive = torch.sigmoid(logits)
            correct = torch.where(y == 1, positive, 1-positive)
            losses = losses * (1-correct).square()
        losses.mean().backward()
        optimizer.step()
    model.eval()
    val_x, val_edges = snapshot(at, edges, x, int(at[assess_indices[-1]]))
    with torch.no_grad():
        predictions = torch.sigmoid(model(val_x, val_edges)[torch.from_numpy(assess_indices)]).numpy()
    return rank_metrics(labels[assess_indices], predictions) | {"duration_seconds": perf_counter()-start}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fan-in", type=int, default=32)
    parser.add_argument("--ram-limit", type=float, default=87.5)
    parser.add_argument("--output", type=Path, default=Path("reports/dev/elliptic_graph/development.json"))
    args = parser.parse_args()
    if args.epochs < 1 or args.fan_in < 1 or not 70 <= args.ram_limit <= 90:
        parser.error("positive epoch and fan-in budgets and a RAM guard between 70 and 90 are required")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with monitor_memory(args.output.with_suffix(".ram.jsonl")):
        log: list[dict] = []
        memory_check(args.ram_limit, log, "graph input")
        at, labels, edges, values = graph_inputs(args.input, args.fan_in)
        labeled = np.flatnonzero(labels != -1)
        hold = int(baseline("elliptic_tx")["split"]["test"]["first_time"])
        folds, _, _, _ = temporal_partitions(at[labeled], hold, 0, 3)
        metadata = {"seed": args.seed, "epochs": args.epochs, "fan_in": args.fan_in,
                    "fingerprint": digest_sources("elliptic_tx", args.input),
                    "labeled_rows": len(labeled), "context_rows": len(at) - len(labeled)}
        result = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {
            "metadata": metadata, "candidates": {},
        }
        if result["metadata"] != metadata:
            raise ValueError("graph checkpoint configuration differs; use a separate output path")
        mlflow.set_tracking_uri(Settings().mlflow_uri)
        mlflow.set_experiment("elliptic_graph_development")
        with mlflow.start_run(run_name=f"inductive-{args.seed}") as run:
            result["run_id"] = run.info.run_id
            for label, kind, graph_only in (("local_mlp", "local", False), ("sage_graph", "sage", True),
                                            ("sage_hybrid", "sage", False), ("gcn_hybrid", "gcn", False),
                                            ("gat_hybrid", "gat", False), ("sage_focal", "sage", False)):
                scores = result["candidates"].setdefault(label, [])
                for number, fold in enumerate(folds[len(scores):], start=len(scores)):
                    memory_check(args.ram_limit, log, f"{label}:{number}")
                    metrics = evaluate_fold(kind, graph_only, at, labels, edges, values,
                                            labeled[fold.train_start:fold.train_end],
                                            labeled[fold.validate_start:fold.validate_end], args.epochs, args.seed,
                                            focal=label == "sage_focal")
                    scores.append(metrics)
                    write_json(args.output, result)
                mlflow.log_metric(f"{label}_mean_ap", float(np.mean([score["ap"] for score in scores])))
                print(label, float(np.mean([score["ap"] for score in scores])))
            mlflow.log_params({key: val for key, val in metadata.items()})
            mlflow.log_artifact(str(args.output), artifact_path="evaluation")


if __name__ == "__main__":
    main()
