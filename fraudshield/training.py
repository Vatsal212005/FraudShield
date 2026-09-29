import argparse
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter_ns
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from .config import Settings
from .domain import Event, RiskDomain, Thresholds
from .evaluation import save_plots, write_json
from .features import BEHAVIOR, DEVICE_GEO, FEATURE_SCHEMA, GRAPH, offline_features
from .models import BenchmarkRules, CalibratedModel, Rules, TabularModel, build_estimator
from .policy import Costs, evaluate, fixed_fpr, optimize
from .synthetic import generate

SUPERVISED = ("logistic", "random_forest", "xgboost", "lightgbm")


@dataclass
class Dataset:
    name: str
    provenance: str
    target: str
    frame: pd.DataFrame
    times: NDArray
    labels: NDArray
    amounts: NDArray | None
    ablation: dict[str, tuple[str, ...]]
    events: Sequence[Event] = ()
    rule_recipe: tuple[tuple[str, str, float, float], ...] = ()


def chronological_splits(times: NDArray, labels: NDArray) -> tuple[slice, ...]:
    if len(times) < 40 or np.any(times[:-1] > times[1:]):
        raise ValueError("expected at least 40 chronologically sorted observations")
    unique, counts = np.unique(times, return_counts=True)
    if len(unique) < 4:
        raise ValueError("at least four distinct times are needed")
    boundaries = np.r_[0, counts.cumsum()]
    cuts = [0]
    for fraction in (0.55, 0.70, 0.85):
        minimum = cuts[-1] + 1
        maximum = len(unique) - (4 - len(cuts))
        candidates = np.arange(minimum, maximum + 1)
        cuts.append(int(candidates[np.argmin(np.abs(boundaries[candidates] - fraction * len(times)))]))
    cuts.append(len(unique))
    folds = tuple(slice(int(boundaries[i]), int(boundaries[j])) for i, j in zip(cuts[:-1], cuts[1:], strict=True))
    if any(len(np.unique(labels[fold])) != 2 for fold in folds):
        raise ValueError("each temporal partition must contain both classes; use a larger temporal span")
    return folds


def synthetic_datasets(count: int, seed: int, accounts: int, fraud_rate: float) -> dict[RiskDomain, Dataset]:
    samples, facts = generate(count, seed, accounts, fraud_rate)
    labels = {sample.event.transaction_id: sample.label for sample in samples}
    rows: dict[RiskDomain, list] = {domain: [] for domain in RiskDomain}
    for event, features in offline_features((sample.event for sample in samples), facts):
        rows[event.domain].append((event, features))
    return {
        domain: Dataset(
            name=f"synthetic_{domain.value}", provenance="fraudshield_synthetic",
            target="simulated payment fraud" if domain == RiskDomain.payment else "simulated suspicious crypto activity",
            frame=pd.DataFrame([features for _, features in records]),
            times=np.array([event.occurred_at.timestamp() for event, _ in records]),
            labels=np.array([labels[event.transaction_id] for event, _ in records]),
            amounts=np.array([event.amount_usd for event, _ in records]),
            ablation={"behavior": BEHAVIOR, "device_geo": DEVICE_GEO, "wallet_graph": GRAPH},
            events=[event for event, _ in records],
        )
        for domain, records in rows.items()
    }


def train_tabular(name: str, frame: pd.DataFrame, labels: NDArray, seed: int) -> TabularModel:
    estimator = build_estimator(name, seed, float((labels == 0).sum() / labels.sum()))
    if name == "isolation_forest":
        estimator.fit(frame)
    else:
        estimator.fit(frame, labels)
    return TabularModel(name, estimator)


def measure_latency(scorer: Any, frame: pd.DataFrame | tuple[NDArray, NDArray]) -> float:
    if isinstance(frame, tuple):
        windows, valid = frame
        rows = [(windows[i:i+1], valid[i:i+1]) for i in range(min(len(windows), 30))]
    else:
        rows = [frame.iloc[i:i+1] for i in range(min(len(frame), 30))]
    scorer(rows[0])
    samples = []
    for row in rows:
        started = perf_counter_ns()
        scorer(row)
        samples.append((perf_counter_ns() - started) / 1e6)
    return float(np.median(samples))


def model_params(model: Any) -> dict:
    if isinstance(model, TabularModel):
        return model.estimator.steps[-1][1].get_params(deep=False)
    if hasattr(model, "epochs"):
        return {"epochs": model.epochs, "sequence_length": 12, "embedding_dim": 32, "encoder_layers": 2}
    return {}


@threadpool_limits.wrap(limits=1)
def run_experiment(
    dataset: Dataset, seed: int, costs: Costs, settings: Settings, epochs: int = 5,
    deployment_domain: RiskDomain | None = None, skip_models: set[str] | None = None,
    run_parameters: dict | None = None,
) -> dict:
    x, y = dataset.frame, dataset.labels
    train, calibrate, validate, test = chronological_splits(dataset.times, y)
    cost_amounts = dataset.amounts if dataset.amounts is not None else np.full(len(y), costs.missing_amount_proxy)
    test_amounts = dataset.amounts[test] if dataset.amounts is not None else None
    skipped = skip_models or set()
    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment(dataset.name)
    with mlflow.start_run(run_name=f"{dataset.name}-seed-{seed}") as parent:
        version = parent.info.run_id
        output = settings.report_dir / dataset.name / version
        output.mkdir(parents=True, exist_ok=True)
        mlflow.log_params({
            "seed": seed, "provenance": dataset.provenance, "target": dataset.target,
            "omitted_models": ",".join(sorted(skipped)), **asdict(costs), **(run_parameters or {}),
        })
        candidates = ["rules", *SUPERVISED, "isolation_forest"]
        if dataset.events and epochs > 0 and "transformer" not in skipped:
            candidates.append("transformer")
        metrics: dict[str, dict] = {}
        scores: dict[str, NDArray] = {}
        chosen_thresholds = {}
        diagnostics = {}
        for name in candidates:
            if name in skipped:
                continue
            if name == "transformer":
                from .sequential import SequentialModel, sequences

                sequence_data = sequences(dataset.events, x.to_numpy(dtype=np.float32))

                def subset(fold: slice) -> tuple[NDArray, NDArray]:
                    return sequence_data[0][fold], sequence_data[1][fold]

                model = SequentialModel(seed, epochs)
                model.fit(subset(train), y[train])
                calibration_input, validation_input, test_input = map(subset, (calibrate, validate, test))
            else:
                calibration_input, validation_input, test_input = x.iloc[calibrate], x.iloc[validate], x.iloc[test]
                if name == "rules":
                    model = BenchmarkRules(dataset.rule_recipe) if dataset.rule_recipe else Rules()
                else:
                    model = train_tabular(name, x.iloc[train], y[train], seed)
            calibrated = CalibratedModel.fit(model, calibration_input, y[calibrate]) if name != "rules" else None
            scorer = calibrated.predict if calibrated else model.raw
            validation_scores = scorer(validation_input)
            thresholds, grid = optimize(y[validate], cost_amounts[validate], validation_scores, costs)
            chosen_thresholds[name] = thresholds
            pd.DataFrame(grid).to_csv(output / f"thresholds_{name}.csv", index=False)
            scores[name] = scorer(test_input)
            result = evaluate(y[test], test_amounts, scores[name], thresholds, costs,
                              measure_latency(scorer, test_input), calibrated is not None)
            result.update(thresholds=thresholds.model_dump(), validation_cost=grid[0]["estimated_loss"],
                          validation_pr_auc=float(average_precision_score(y[validate], validation_scores)),
                          fixed_fpr_recall=fixed_fpr(y[validate], validation_scores, y[test], scores[name]))
            f1_optimum = min(grid, key=lambda row: (-round(row["flag_f1"], 12), row["estimated_loss"]))
            f1_thresholds = Thresholds(review=f1_optimum["review"], block=f1_optimum["block"])
            f1_result = evaluate(y[test], test_amounts, scores[name], f1_thresholds, costs,
                                 result["inference_ms"], calibrated is not None)
            diagnostics[name] = {
                "validation_cost_policy": grid[0],
                "validation_f1_policy": f1_optimum,
                "test_at_validation_f1_policy": {key: f1_result[key] for key in (
                    "precision", "recall", "f1", "false_positive_rate", "estimated_loss",
                    "estimated_proxy_cost", "review_rate", "block_rate", "confusion_matrix",
                )},
            }
            metrics[name] = result
            with mlflow.start_run(run_name=name, nested=True):
                mlflow.log_params({"model": name, **model_params(model), **thresholds.model_dump()})
                mlflow.log_metrics({key: val for key, val in result.items() if isinstance(val, (int, float))})
                model_file = output / f"{name}.joblib"
                joblib.dump(calibrated if calibrated else model, model_file, compress=3)
                mlflow.log_artifact(str(model_file), artifact_path="model")
            logging.info("%s %s test AP %.4f", dataset.name, name, result["pr_auc"])
            del model, calibrated, scorer, calibration_input, validation_input, test_input
            if name == "transformer":
                del sequence_data
        eligible = [name for name in SUPERVISED if name in metrics]
        if not eligible:
            raise ValueError("at least one supervised estimator is required")
        selected = min(eligible, key=lambda name: (metrics[name]["validation_cost"], -metrics[name]["validation_pr_auc"]))
        winner = joblib.load(output / f"{selected}.joblib")
        test_frame = x.iloc[test]
        rng = np.random.default_rng(seed)
        sample_indices = np.sort(rng.choice(len(test_frame), min(len(test_frame), 2500), replace=False))
        perm_frame = test_frame.iloc[sample_indices].copy()
        perm_labels = y[test][sample_indices]
        baseline = average_precision_score(perm_labels, winner.predict(perm_frame))
        importance = {}
        for column in perm_frame:
            shuffled = perm_frame.copy()
            shuffled[column] = rng.permutation(perm_frame[column].to_numpy())
            importance[column] = float(baseline - average_precision_score(perm_labels, winner.predict(shuffled)))
        pd.Series(importance, name="test_ap_decrease").to_csv(output / "importance.csv")
        ablations = []
        for group, removed in dataset.ablation.items():
            drop = [column for column in removed if column in x]
            if not drop or len(drop) == len(x.columns):
                continue
            reduced = x.drop(columns=drop)
            estimator = train_tabular(selected, reduced.iloc[train], y[train], seed)
            trial = CalibratedModel.fit(estimator, reduced.iloc[calibrate], y[calibrate])
            trial_scores = trial.predict(reduced.iloc[test])
            thresholds, _ = optimize(y[validate], cost_amounts[validate], trial.predict(reduced.iloc[validate]), costs)
            outcome = evaluate(y[test], test_amounts, trial_scores, thresholds, costs,
                               measure_latency(trial.predict, reduced.iloc[test]), True)
            ablations.append({"removed": group, "columns": drop, "test_pr_auc": outcome["pr_auc"],
                              "delta_pr_auc": outcome["pr_auc"] - metrics[selected]["pr_auc"],
                              "estimated_loss": outcome["estimated_loss"]})
        report = {
            "dataset": dataset.name, "provenance": dataset.provenance, "target": dataset.target,
            "run_id": version, "seed": seed, "selected": selected, "cost_assumptions": asdict(costs),
            "selection": "lowest validation cost among deployable supervised models, then validation AP",
            "features": x.columns.tolist(), "metrics": metrics, "ablations": ablations,
            "total_rows": len(y), "total_positives": int(y.sum()), "prevalence": float(y.mean()),
            "parameters": run_parameters or {},
            "policy_diagnostics": diagnostics,
            "split": {
                name: {"n": len(y[fold]), "positives": int(y[fold].sum()),
                       "first_time": float(dataset.times[fold][0]), "last_time": float(dataset.times[fold][-1])}
                for name, fold in zip(("train", "calibration", "policy_validation", "test"),
                                      (train, calibrate, validate, test), strict=True)
            },
        }
        write_json(output / "metrics.json", report)
        write_json(output / "ablations.json", {"ablations": ablations})
        pd.DataFrame(metrics).T.to_csv(output / "comparison.csv", index_label="model")
        save_plots(output, y[test], scores, metrics, selected, pd.Series(importance))
        mlflow.log_param("selected_model", selected)
        for path in output.iterdir():
            if path.suffix != ".joblib":
                mlflow.log_artifact(str(path), artifact_path="evaluation")
        if deployment_domain:
            artifact = {
                "domain": deployment_domain.value, "schema": FEATURE_SCHEMA, "version": version,
                "name": selected, "predictor": winner, "features": x.columns.tolist(),
                "thresholds": chosen_thresholds[selected].model_dump(), "provenance": dataset.provenance,
                "reference": x.iloc[train].sample(min(len(x.iloc[train]), 80), random_state=seed),
            }
            settings.model_dir.mkdir(parents=True, exist_ok=True)
            artifact_file = settings.model_dir / f"{deployment_domain.value}-{version}.joblib"
            joblib.dump(artifact, artifact_file, compress=3)
            mlflow.log_artifact(str(artifact_file), artifact_path="deployment")
            write_json(settings.model_dir / f"{deployment_domain.value}.json", {
                "version": version, "artifact": artifact_file.name, "name": selected,
                "feature_schema": FEATURE_SCHEMA, "provenance": dataset.provenance,
            })
        write_json(settings.report_dir / dataset.name / "latest.json", report)
        return report


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate FraudShield models.")
    parser.add_argument("--dataset", choices=["synthetic", "ieee", "handbook", "elliptic-tx", "elliptic-wallet"],
                        default="synthetic")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--limit", type=int, help="Limit this benchmark to the first N source observations")
    parser.add_argument("--events", type=int, default=6000)
    parser.add_argument("--accounts", type=int, default=140)
    parser.add_argument("--fraud-rate", type=float, default=0.065)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--skip-model", action="append", default=[],
                        choices=[*SUPERVISED, "isolation_forest", "rules", "transformer"])
    parser.add_argument("--review-capacity", type=float, default=0.08)
    parser.add_argument("--precision-k", type=int, default=50)
    parser.add_argument("--false-decline", type=float, default=18.0)
    parser.add_argument("--review-cost", type=float, default=3.0)
    parser.add_argument("--review-recovery", type=float, default=0.8)
    parser.add_argument("--missed-fraction", type=float, default=1.0)
    parser.add_argument("--missing-amount-proxy", type=float, default=100.0)
    return parser.parse_args()


def main() -> None:
    args = arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger().setLevel(logging.INFO)
    settings = Settings()
    costs = Costs(args.missed_fraction, args.false_decline, args.review_cost, args.review_recovery,
                  args.review_capacity, args.precision_k, args.missing_amount_proxy)
    skipped = set(args.skip_model)
    if args.dataset == "synthetic":
        for domain, dataset in synthetic_datasets(args.events, args.seed, args.accounts, args.fraud_rate).items():
            run_experiment(dataset, args.seed, costs, settings, args.epochs, domain, skipped, {
                "events": args.events, "accounts": args.accounts, "fraud_rate": args.fraud_rate,
            })
    else:
        from .preprocessing import load_benchmark

        if args.input is None:
            raise SystemExit("--input is required for a public benchmark")
        dataset = load_benchmark(args.dataset, args.input, args.limit)
        run_experiment(dataset, args.seed, costs, settings, epochs=0, skip_models=skipped,
                       run_parameters={"source_limit": args.limit or "full"})


if __name__ == "__main__":
    main()
