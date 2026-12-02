"""Verify and publish the selected local benchmark bundles and evaluation reports."""

import argparse
import gc
import json
import shutil
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score
from threadpoolctl import threadpool_limits

from fraudshield.benchmarks import SCHEMA, _ranges, active_card_mask, candidates, partition, predict, splits
from fraudshield.config import Settings
from fraudshield.domain import Thresholds
from fraudshield.evaluation import write_json
from fraudshield.policy import Costs, evaluate
from fraudshield.research import adjust


def verify(cache: Path, work: Path, report: dict, run: mlflow.entities.Run) -> dict:
    dataset, protocol = report["dataset"], report["benchmark_protocol"]
    fingerprint = run.data.params["fingerprint"]
    feature_dir = cache / "features" / f"{dataset}-{protocol}-{SCHEMA}-{fingerprint[:16]}"
    metadata = json.loads((feature_dir / "schema.json").read_text(encoding="utf-8"))
    if fingerprint != metadata["fingerprint"] or run.info.status != "FINISHED":
        raise ValueError(f"Unverified run {run.info.run_id}")
    x = np.load(feature_dir / "x.npy", mmap_mode="r")
    events = pd.read_parquet(feature_dir / "events.parquet")
    times = events["time"].to_numpy()
    _, final, delay, _ = splits(dataset, protocol, times)
    fit, assessment = _ranges(final, times)
    registry_end = assessment.start if (dataset, protocol) == ("handbook", "reference") else fit.stop
    package = joblib.load(work / "calibration.joblib")
    specs = candidates(dataset, protocol)
    scores = np.zeros(assessment.stop-assessment.start, dtype=np.float64)
    for name, weight in package["weights"].items():
        model = joblib.load(work / f"{name}.joblib")
        recipe = specs[name].get("features", "no_history_labels")
        values, columns = partition(x, events, assessment, registry_end, delay, dataset, recipe,
                                    metadata["features"], work / "verify.npy")
        if columns != package["columns"][name] or model.n_features_in_ != len(columns):
            raise ValueError(f"Feature order mismatch in {name}")
        np.testing.assert_array_equal(model.classes_, [0, 1])
        measured = predict(model, values)
        score_file = work / f"assessment-{name}.npy"
        if score_file.is_file():
            np.testing.assert_allclose(measured, np.load(score_file, mmap_mode="r"), rtol=0, atol=1e-7)
        scores += weight*measured
        del values, model, measured
        gc.collect()
    y = events["label"].to_numpy()[assessment]
    probabilities = adjust(package["calibrator"], scores)
    original = report["metrics"][report["selected"]]
    np.testing.assert_allclose([average_precision_score(y, probabilities), roc_auc_score(y, probabilities)],
                               [original["pr_auc"], original["roc_auc"]], rtol=0, atol=1e-10)
    np.testing.assert_array_equal(confusion_matrix(y, probabilities >= package["threshold"]),
                                  original["confusion_matrix"])
    if (dataset, protocol) == ("handbook", "reference"):
        eligible = active_card_mask(events, final, assessment, delay)
        amounts = events["amount"].to_numpy()[assessment][eligible]
        report["reference_eligible_metrics"] = evaluate(y[eligible], amounts, probabilities[eligible],
                                                        Thresholds(review=package["threshold"], block=1), Costs(),
                                                        original["inference_ms"], True)
    report["member_features"] = package["columns"]
    report["features"] = list(dict.fromkeys(feature for cols in package["columns"].values() for feature in cols))
    report["artifact_metadata"] = {"source_fingerprint": fingerprint, "seed": int(run.data.params["seed"]),
                                   "cpu_workers": 1, "benchmark_only": True, "reload_verified": True}
    return package


def publish(cache: Path, config: Settings) -> None:
    mlflow.set_tracking_uri(config.mlflow_uri)
    tracked = mlflow.MlflowClient()
    reference = config.report_dir.parent / "reference"
    archive = cache.parent / "history" / f"{SCHEMA}-superseded-reports"
    verified = {}
    for path in sorted(cache.glob("*/complete.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        key = report["dataset"], report["benchmark_protocol"]
        if key in verified:
            raise ValueError(f"Multiple completed experiments for {key}; use a dedicated cache directory")
        tracked_run = tracked.get_run(report["run_id"])
        package = verify(cache, path.parent, report, tracked_run)
        verified[key] = report, path.parent, package["weights"]
        print(f"Verified {key[0]}/{key[1]} {report['run_id']}", flush=True)

    datasets = ("ieee", "handbook", "elliptic_tx")
    for dataset in datasets:
        for protocol in ("reference", "temporal"):
            if (dataset, protocol) not in verified:
                raise ValueError(f"Missing completed {dataset}/{protocol} run")

    for dataset in datasets:
        destination = reference / dataset
        current = destination / "metrics.json"
        old_folder = archive / dataset
        if current.exists() and json.loads(current.read_text(encoding="utf-8")).get("feature_schema") != SCHEMA:
            if not destination.resolve().is_relative_to(reference.resolve()) or not old_folder.resolve().is_relative_to(archive.resolve()):
                raise ValueError("Report paths must stay within their respective directories")
            archive.mkdir(parents=True, exist_ok=True)
            destination.replace(old_folder)
        destination.mkdir(parents=True, exist_ok=True)
        for protocol in ("reference", "temporal"):
            report, work, members = verified[dataset, protocol]
            run_id = report["run_id"]
            source = config.report_dir / dataset / run_id
            release = destination if protocol == "temporal" else destination / "reference"
            release.mkdir(parents=True, exist_ok=True)
            for entry in source.iterdir():
                if entry.suffix in (".csv", ".png"):
                    shutil.copy2(entry, release / entry.name)
            bundle = config.model_dir / "benchmarks" / dataset / protocol / run_id
            bundle.mkdir(parents=True, exist_ok=True)
            for model in [*members, "calibration"]:
                shutil.copy2(work / f"{model}.joblib", bundle)
            write_json(bundle / "manifest.json", {"run_id": run_id, "dataset": dataset, "protocol": protocol,
                                                 "model": report["selected"], "schema": SCHEMA, "weights": members,
                                                 "member_features": report["member_features"], **report["artifact_metadata"]})
            write_json(source / "metrics.json", report)
        merged = verified[dataset, "temporal"][0] | {"reference_evaluation": verified[dataset, "reference"][0]}
        write_json(current, merged)
        write_json(config.report_dir / dataset / "latest.json", merged)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("data/research/benchmark-v3"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        publish(args.cache, Settings())


if __name__ == "__main__":
    main()
