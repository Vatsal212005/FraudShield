"""Measure serving bundles against independent synthetic stress populations."""

import argparse
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .config import Settings
from .domain import RiskDomain
from .evaluation import write_json
from .features import offline_features
from .inference import Bundle
from .policy import Costs, evaluate
from .research import calibration_errors, rank_metrics
from .synthetic import generate

SCENARIOS = ("independent", "quiet_fraud", "amount_and_device_shift", "new_customers",
             "device_population", "prevalence_shift", "coordinated_bursts", "delayed_registry")


def batch(case: str, count: int, seed: int):
    mode = {"amount_and_device_shift": "drift", "prevalence_shift": "increased_fraud",
            "coordinated_bursts": "scenario"}.get(case, "normal")
    samples, facts = generate(
        count, seed, accounts=550 if case == "new_customers" else 140, mode=mode,
        scenario="coordinated_accounts" if mode == "scenario" else None,
        quiet_fraud_stress=case == "quiet_fraud",
    )
    if case == "device_population":
        samples = [replace(sample, event=sample.event.model_copy(
            update={"device_id": f"checkout-{i % 17}"})) if i % 3 == 0 else sample
                   for i, sample in enumerate(samples)]
    if case == "delayed_registry":
        facts = [replace(fact, known_at=fact.known_at + timedelta(days=30)) for fact in facts]
    return samples, facts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=Path, default=Path("reports/dev/synthetic_stress/stress.json"))
    args = parser.parse_args()
    settings = Settings()
    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment("synthetic_stress")
    results = {}
    with mlflow.start_run(run_name=f"stress-seed-{args.seed}") as run, threadpool_limits(limits=1):
        for case in SCENARIOS:
            samples, facts = batch(case, args.events, args.seed)
            by_id = {sample.event.transaction_id: sample.label for sample in samples}
            rows = {domain: [] for domain in RiskDomain}
            for event, features in offline_features((sample.event for sample in samples), facts):
                rows[event.domain].append((features, by_id[event.transaction_id], event.amount_usd))
            measured = {}
            for domain, records in rows.items():
                x = pd.DataFrame([row[0] for row in records])
                y = np.array([row[1] for row in records])
                dollars = np.array([row[2] for row in records])
                if len(np.unique(y)) != 2:
                    continue
                model = Bundle.load(settings.model_dir, domain)
                probabilities = model.predictor.predict(x)
                row = evaluate(y, dollars, probabilities, model.thresholds, Costs(), 0, True)
                row.pop("inference_ms")
                measured[domain.value] = row | rank_metrics(y, probabilities) | calibration_errors(y, probabilities)
                measured[domain.value]["bundle_version"] = model.version
                mlflow.log_metric(f"{case}_{domain.value}_ap", row["pr_auc"])
            results[case] = measured
            print(case, json.dumps({key: value["ap"] for key, value in measured.items()}))
        write_json(args.output, {"run_id": run.info.run_id, "seed": args.seed, "events_per_case": args.events,
                                 "metrics": results})
        mlflow.log_artifact(str(args.output), artifact_path="evaluation")


if __name__ == "__main__":
    main()
