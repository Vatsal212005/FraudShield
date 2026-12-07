"""Train an isolated challenger on point-in-time, outcome-eligible history."""

import argparse
import hashlib
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session
from threadpoolctl import threadpool_limits

from .config import Settings
from .database import Feedback, IllicitWallet, Policy, Prediction, datetime_from, timestamp
from .domain import Decision, Event, RiskDomain, Thresholds
from .features import FEATURE_SCHEMA, FEATURES, WalletFact, offline_features
from .inference import ScoringService
from .lifecycle import register_bundle
from .models import CalibratedModel
from .policy import Costs, evaluate, optimize
from .resources import check_headroom
from .training import chronological_splits, train_tabular


def eligible_data(service: ScoringService, stream: str, domain: RiskDomain, as_of: int, delay_us: int,
                  simulation: bool, maximum: int) -> tuple[list, dict]:
    counts = Counter()
    with Session(service.engine) as session:
        latest = (select(Feedback.feedback_id).where(Feedback.prediction_seq == Prediction.seq,
                   Feedback.created_at <= as_of).order_by(Feedback.created_at.desc(), Feedback.feedback_id.desc())
                  .limit(1).correlate(Prediction).scalar_subquery())
        rows = session.execute(select(Prediction, Feedback.outcome, Feedback.created_at)
                               .outerjoin(Feedback, Feedback.feedback_id == latest)
                               .where(Prediction.stream == stream, Prediction.event_time <= as_of)
                               .order_by(Prediction.event_time, Prediction.transaction_id).limit(maximum+1)).all()
        facts = [WalletFact(item.wallet_id, datetime_from(item.known_at)) for item in session.scalars(
            select(IllicitWallet).where(IllicitWallet.stream == stream, IllicitWallet.known_at <= as_of))]
    if len(rows) > maximum:
        raise ValueError("history exceeds the configured row budget; use an isolated cohort or raise the explicit limit")
    label_map = ({"confirmed_illicit": 1, "confirmed_fraud": 1, "legitimate": 0}
                 if domain == RiskDomain.crypto else {"confirmed_fraud": 1, "legitimate": 0})
    events, eligible = [], {}
    for row, outcome, known in rows:
        event = Event.model_validate(row.payload)
        events.append(event)
        counts["history_rows"] += 1
        if event.domain != domain:
            continue
        counts["domain_rows"] += 1
        if not simulation and row.decision == Decision.block:
            counts["blocked_excluded"] += 1
            continue
        label = row.simulation_label if simulation else label_map.get(outcome)
        if label is None:
            counts["unknown_excluded"] += 1
            continue
        matured = max(row.event_time + delay_us, known or row.event_time) if not simulation else row.event_time + delay_us
        if matured > as_of:
            counts["immature_excluded"] += 1
            continue
        eligible[event.transaction_id] = (int(label), matured)
    result = []
    for event, values in offline_features(events, facts):
        if event.transaction_id in eligible:
            label, known = eligible[event.transaction_id]
            result.append((timestamp(event.occurred_at), label, known, event.amount_usd, values))
    counts["eligible"] = len(result)
    counts["positives"] = sum(row[1] for row in result)
    return result, dict(counts)


def fold_indices(times: np.ndarray, labels: np.ndarray, known: np.ndarray) -> list[np.ndarray]:
    folds = chronological_splits(times, labels)
    eligible = []
    for i, fold in enumerate(folds):
        positions = np.arange(fold.start, fold.stop)
        if i < len(folds)-1:
            positions = positions[known[positions] < times[fold.stop]]
        if len(positions) < 8 or np.unique(labels[positions]).size != 2:
            raise ValueError(f"fold {i+1} has insufficient matured observations in both classes")
        eligible.append(positions)
    return eligible


def promotion_gate(candidate: dict, incumbent: dict) -> dict:
    checks = {
        "minimum_100_holdout_rows": candidate["n"] >= 100,
        "minimum_20_positive_and_negative": min(candidate["positives"], candidate["n"]-candidate["positives"]) >= 20,
        "ap_gain_at_least_0_005": candidate["pr_auc"] >= incumbent["pr_auc"] + .005,
        "recall_drop_at_most_0_03": candidate["recall"] >= incumbent["recall"] - .03,
        "fpr_increase_at_most_0_01": candidate["false_positive_rate"] <= incumbent["false_positive_rate"] + .01,
        "estimated_cost_no_higher": candidate["estimated_loss"] <= incumbent["estimated_loss"],
    }
    return {"eligible": all(checks.values()), "checks": checks}


def run(settings: Settings, domain: RiskDomain, stream: str, as_of: int, delay_hours: float, algorithm: str,
        seed: int, max_events: int, output: Path, simulation: bool) -> dict:
    check_headroom("challenger preparation")
    service = ScoringService(settings)
    try:
        champion = service.bundle(domain)
        with Session(service.engine) as session:
            incumbent_policy = session.scalar(select(Policy).where(
                Policy.domain == domain, Policy.model_version == champion.version, Policy.created_at <= as_of,
            ).order_by(Policy.created_at.desc(), Policy.version.desc()).limit(1))
            incumbent_threshold = (Thresholds(review=incumbent_policy.review, block=incumbent_policy.block)
                                   if incumbent_policy else champion.thresholds)
            incumbent_policy_version = incumbent_policy.version if incumbent_policy else "bundle_default"
        records, counts = eligible_data(service, stream, domain, as_of, int(delay_hours * 3600 * 1_000_000),
                                        simulation, max_events)
    finally:
        if service.redis:
            service.redis.close()
        service.engine.dispose()
    times = np.array([row[0] for row in records], dtype=np.int64)
    labels = np.array([row[1] for row in records], dtype=np.int8)
    known = np.array([row[2] for row in records], dtype=np.int64)
    amounts = np.array([row[3] for row in records], dtype=float)
    values = pd.DataFrame([row[4] for row in records], columns=FEATURES[domain])
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("feature values must be finite")
    train, calibration, policy, test = fold_indices(times, labels, known)
    if algorithm == champion.name:
        raise ValueError("select a different algorithm to train an independent challenger")
    options = Costs()
    check_headroom("challenger fit")
    with threadpool_limits(limits=1):
        raw = train_tabular(algorithm, values.iloc[train], labels[train], seed)
        candidate = CalibratedModel.fit(raw, values.iloc[calibration], labels[calibration])
        threshold, _ = optimize(labels[policy], amounts[policy], candidate.predict(values.iloc[policy]), options)
        candidate_metrics = evaluate(labels[test], amounts[test], candidate.predict(values.iloc[test]), threshold, options, 0, True)
        incumbent_metrics = evaluate(labels[test], amounts[test], champion.predictor.predict(values.iloc[test]),
                                     incumbent_threshold, options, 0, True)
    for metrics in (candidate_metrics, incumbent_metrics):
        metrics.pop("inference_ms")
    gate = promotion_gate(candidate_metrics, incumbent_metrics)
    output.mkdir(parents=True, exist_ok=True)
    provenance = "fraudshield_synthetic_challenger" if simulation else "fraudshield_confirmed_label_challenger"
    digest = hashlib.sha256(pd.util.hash_pandas_object(values.assign(time=times, label=labels, known=known),
                                                     index=False).to_numpy().tobytes()).hexdigest()
    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment("fraudshield-eligible-challengers")
    with mlflow.start_run(run_name=f"{domain.value}-{algorithm}") as active:
        version = active.info.run_id
        file = output / f"{domain.value}-{version}.joblib"
        joblib.dump({
            "domain": domain.value, "version": version, "schema": FEATURE_SCHEMA, "features": list(FEATURES[domain]),
            "name": algorithm, "predictor": candidate, "thresholds": threshold.model_dump(),
            "reference": values.iloc[train[-128:]].copy(),
            "provenance": provenance,
        }, file, compress=3)
        report = {"version": version, "champion": champion.version, "algorithm": algorithm, "domain": domain.value,
                  "stream": stream, "as_of": datetime_from(as_of).isoformat(), "delay_hours": delay_hours,
                  "seed": seed, "label_source": provenance, "cohort": counts, "data_sha256": digest,
                  "champion_policy": incumbent_policy_version,
                  "folds": {name: {"rows": len(indices), "positives": int(labels[indices].sum()),
                                   "first": int(times[indices[0]]), "last": int(times[indices[-1]])}
                            for name, indices in zip(("train", "calibration", "policy", "holdout"),
                                                      (train, calibration, policy, test), strict=True)},
                  "thresholds": threshold.model_dump(), "champion_metrics": incumbent_metrics,
                  "candidate_metrics": candidate_metrics, "gate": gate, "registry_version": None}
        mlflow.log_params({"seed": seed, "algorithm": algorithm, "domain": domain.value, "champion": champion.version,
                           "delay_hours": delay_hours, "data_sha256": digest, "feature_schema": FEATURE_SCHEMA})
        mlflow.set_tag("fraudshield.promotion_gate", "passed" if gate["eligible"] else "failed")
        for prefix, metrics in (("challenger", candidate_metrics), ("champion", incumbent_metrics)):
            mlflow.log_metrics({f"{prefix}.{key}": metrics[key]
                                for key in ("pr_auc", "recall", "false_positive_rate", "estimated_loss")})
        if gate["eligible"]:
            report["registry_version"] = register_bundle(settings, file, version, domain, version, champion.version,
                                                         True, provenance)
        else:
            mlflow.log_artifact(str(file), artifact_path="rejected")
        mlflow.log_dict(report, "evaluation.json")
        (output / f"{version}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain", choices=[domain.value for domain in RiskDomain], required=True)
    parser.add_argument("--stream", default="live")
    parser.add_argument("--delay-hours", type=float, default=168)
    parser.add_argument("--as-of", required=True, help="timezone-aware extraction snapshot")
    parser.add_argument("--algorithm", choices=["logistic", "random_forest", "lightgbm", "xgboost"], default="logistic")
    parser.add_argument("--seed", type=int, default=43)
    parser.add_argument("--max-events", type=int, default=50000)
    parser.add_argument("--output", type=Path, default=Path("data/ops/challengers"))
    parser.add_argument("--simulation-labels", action="store_true")
    parser.add_argument("--prepare-only", action="store_true", help="Validate the cohort and folds without fitting")
    args = parser.parse_args()
    as_of = datetime.fromisoformat(args.as_of)
    if as_of.utcoffset() is None or as_of > datetime.now(UTC) or not np.isfinite(args.delay_hours) or args.delay_hours < 0:
        parser.error("use a past, timezone-aware snapshot and a nonnegative finite delay")
    if not 40 <= args.max_events <= 100000:
        parser.error("row limit must be between 40 and 100000")
    if args.simulation_labels and not args.stream.startswith("replay-"):
        parser.error("simulation labels require an isolated replay")
    settings, domain, cutoff = Settings(), RiskDomain(args.domain), timestamp(as_of)
    if args.prepare_only:
        check_headroom("challenger cohort preparation")
        service = ScoringService(settings)
        try:
            records, counts = eligible_data(service, args.stream, domain, cutoff,
                                            int(args.delay_hours * 3600 * 1_000_000),
                                            args.simulation_labels, args.max_events)
        finally:
            if service.redis:
                service.redis.close()
            service.engine.dispose()
        times, labels, known = (np.asarray([row[col] for row in records], dtype=np.int64) for col in range(3))
        partitions = fold_indices(times, labels, known)
        print(json.dumps({"stream": args.stream, "domain": domain.value, "cohort": counts,
                          "fold_rows": [len(part) for part in partitions],
                          "fold_positives": [int(labels[part].sum()) for part in partitions]}, indent=2))
        return
    report = run(settings, domain, args.stream, cutoff, args.delay_hours,
                 args.algorithm, args.seed, args.max_events, args.output, args.simulation_labels)
    print(json.dumps({key: report[key] for key in ("version", "champion", "cohort", "gate", "registry_version")}, indent=2))


if __name__ == "__main__":
    main()
