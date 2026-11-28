"""Run bounded, reproducible monitoring windows over persisted serving inputs."""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .config import Settings
from .database import Feedback, Prediction, datetime_from, timestamp
from .domain import Decision, RiskDomain
from .features import FEATURES
from .inference import ScoringService


@dataclass(frozen=True)
class Limits:
    minimum: int = 30
    max_sample: int = 5000
    psi: float = 0.25
    ks_effect: float = 0.15
    alpha: float = 0.05
    js: float = 0.10
    missing: float = 0.02
    anomaly: float = 0.20
    volume_ratio: float = 2.0
    p95_ms: float = 75.0

    def __post_init__(self) -> None:
        if not 2 <= self.minimum <= self.max_sample <= 20000:
            raise ValueError("monitoring sample bounds must satisfy 2 <= minimum <= maximum <= 20000")
        if self.volume_ratio <= 1 or self.p95_ms <= 0 or self.psi <= 0:
            raise ValueError("volume ratio must exceed one, and PSI and latency limits must be positive")
        if not all(0 < limit <= 1 for limit in (self.ks_effect, self.alpha, self.js, self.missing, self.anomaly)):
            raise ValueError("proportion limits must be in (0, 1]")


def distribution(reference: np.ndarray, current: np.ndarray, bins: np.ndarray) -> tuple[float, float]:
    def frequencies(values: np.ndarray) -> np.ndarray:
        counts = np.histogram(values, bins)[0].astype(float) + 0.5
        return counts / counts.sum()

    p, q = frequencies(reference), frequencies(current)
    return float(np.sum((q-p)*np.log(q/p))), float(jensenshannon(p, q, base=2)**2)


def quantile_bins(values: np.ndarray) -> np.ndarray:
    points = np.unique(np.quantile(values, np.linspace(.1, .9, 9)))
    if len(points) == 1:
        radius = max(abs(float(points[0])) * 1e-9, 1e-9)
        points = np.array([points[0]-radius, points[0]+radius])
    return np.r_[-np.inf, points, np.inf]


def input_report(reference: dict[str, np.ndarray], observed: list[dict], limits: Limits) -> dict:
    items, alerts = {}, []
    expected = set(reference)
    schema_mismatches = sum(set(row) != expected for row in observed)
    if schema_mismatches:
        alerts.append({"type": "schema", "affected": schema_mismatches})
    corrected_alpha = limits.alpha / max(1, len(reference))
    for name, expected_values in reference.items():
        actual = np.array([row.get(name, np.nan) for row in observed], dtype=float)
        base = expected_values[np.isfinite(expected_values)]
        finite = actual[np.isfinite(actual)]
        missing = 1 - len(finite)/len(actual) if len(actual) else None
        row = {"missing_rate": missing, "reference_n": len(base), "current_n": len(finite)}
        if missing is not None and missing >= limits.missing and len(actual) >= limits.minimum:
            alerts.append({"type": "missing_feature", "feature": name, "observed": missing})
        if min(len(base), len(finite)) >= limits.minimum:
            psi, js = distribution(base, finite, quantile_bins(base))
            ks = ks_2samp(base, finite, method="asymp")
            low, high = np.quantile(base, [.01, .99])
            outliers = float(np.mean((finite < low) | (finite > high)))
            row.update(psi=psi, js=js, ks_statistic=float(ks.statistic), ks_pvalue=float(ks.pvalue),
                       outside_reference_p01_p99=outliers)
            if psi >= limits.psi or (ks.pvalue < corrected_alpha and ks.statistic >= limits.ks_effect):
                alerts.append({"type": "data_drift", "feature": name, "psi": psi, "ks": float(ks.statistic)})
            if outliers >= limits.anomaly:
                alerts.append({"type": "feature_anomalies", "feature": name, "observed": outliers})
        items[name] = row
    return {"features": items, "schema_mismatches": schema_mismatches, "alerts": alerts}


def outcome_metrics(labels: list[tuple[int, bool]]) -> dict:
    n = len(labels)
    positives = sum(y for y, _ in labels)
    flagged = sum(flag for _, flag in labels)
    tp = sum(y and flag for y, flag in labels)
    return {"labeled": n, "positives": positives, "precision": tp/flagged if flagged else None,
            "recall": tp/positives if positives else None,
            "fpr": (flagged-tp)/(n-positives) if n > positives else None}


def monitor(service: ScoringService, stream: str, domain: RiskDomain, hours: float, limits: Limits,
            end: datetime | None = None, simulation: bool = False) -> dict:
    if not math.isfinite(hours) or not 0 < hours <= 24*30:
        raise ValueError("window hours must be between zero and 720")
    bundle = service.bundle(domain)
    root = (Prediction.stream == stream, Prediction.domain == domain, Prediction.model_version == bundle.version)
    step = timedelta(hours=hours)
    with Session(service.engine) as session:
        latest = session.scalar(select(func.max(Prediction.event_time)).where(*root))
        end = end or (datetime_from(latest) + timedelta(microseconds=1) if latest is not None else datetime.now(UTC))
        bounds = [timestamp(end-2*step), timestamp(end-step), timestamp(end)]

        def window(start: int, finish: int) -> tuple[int, list]:
            condition = (*root, Prediction.event_time >= start, Prediction.event_time < finish)
            total = session.scalar(select(func.count()).where(*condition))
            known = (select(Feedback.outcome).where(Feedback.prediction_seq == Prediction.seq,
                     Feedback.created_at <= timestamp(datetime.now(UTC))).order_by(Feedback.created_at.desc(),
                     Feedback.feedback_id.desc()).limit(1).scalar_subquery())
            rows = session.execute(select(Prediction.features, Prediction.decision, Prediction.result,
                                          Prediction.simulation_label, known).where(*condition)
                                   .order_by(Prediction.event_time.desc(), Prediction.seq.desc())
                                   .limit(limits.max_sample)).all()
            return int(total), rows

        previous_volume, previous = window(*bounds[:2])
        volume, current = window(*bounds[1:])
    reference = {key: bundle.reference[key].to_numpy(dtype=float) for key in FEATURES[domain]}
    result = input_report(reference, [row[0] for row in current], limits)
    alerts = result["alerts"]
    scores = np.array([row[2]["risk_probability"] for row in current])
    previous_scores = np.array([row[2]["risk_probability"] for row in previous])
    js = None
    if min(len(scores), len(previous_scores)) >= limits.minimum:
        _, js = distribution(previous_scores, scores, np.linspace(0, 1, 11))
        if js >= limits.js:
            alerts.append({"type": "prediction_drift", "js": js})
    p95 = float(np.percentile([row[2]["decision_latency_ms"] for row in current], 95)) if current else None
    if len(current) >= limits.minimum and p95 > limits.p95_ms:
        alerts.append({"type": "inference_latency", "p95_ms": p95})
    if max(volume, previous_volume) >= limits.minimum and (max(volume, previous_volume) /
                                                         max(1, min(volume, previous_volume))) >= limits.volume_ratio:
        alerts.append({"type": "volume_anomaly", "current": volume, "previous": previous_volume})
    mapping = {"confirmed_fraud": 1, "confirmed_illicit": 1, "legitimate": 0}

    def outcomes(rows: list) -> dict:
        labels = [(row[3] if simulation else mapping.get(row[4]), row[1] != Decision.approve) for row in rows]
        return outcome_metrics([(label, action) for label, action in labels if label is not None])

    return result | {
        "generated_at": datetime.now(UTC).isoformat(), "stream": stream, "domain": domain.value,
        "model_version": bundle.version, "window_end": end.isoformat(), "window_hours": hours,
        "current_volume": volume, "previous_volume": previous_volume, "sample_n": len(current),
        "previous_sample_n": len(previous), "prediction_js": js, "p95_decision_ms": p95,
        "label_source": "simulation" if simulation else "latest analyst outcomes as of monitoring time",
        "current_outcomes": outcomes(current), "previous_outcomes": outcomes(previous), "limits": asdict(limits),
    }


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", default="live")
    parser.add_argument("--domain", choices=[domain.value for domain in RiskDomain], default="payment")
    parser.add_argument("--window-hours", type=float, default=24)
    parser.add_argument("--end")
    parser.add_argument("--limits", type=Path, help="JSON file overriding monitored threshold values")
    parser.add_argument("--simulation-labels", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("data/ops/monitor.json"))
    parser.add_argument("--interval", type=int, default=0, help="Seconds between scheduled snapshots")
    args = parser.parse_args()
    if args.interval and args.interval < 30:
        parser.error("scheduled interval must be at least 30 seconds")
    if args.simulation_labels and not args.stream.startswith("replay-"):
        parser.error("simulation labels require an isolated replay stream")
    end = datetime.fromisoformat(args.end) if args.end else None
    if end is not None and end.utcoffset() is None:
        parser.error("end timestamp requires a timezone")
    limits = Limits(**json.loads(args.limits.read_text(encoding="utf-8"))) if args.limits else Limits()
    while True:
        service = ScoringService(Settings())
        try:
            report = monitor(service, args.stream, RiskDomain(args.domain), args.window_hours,
                             limits, end, args.simulation_labels)
            write_report(args.output, report)
            print(json.dumps({key: report[key] for key in ("stream", "model_version", "current_volume", "alerts")}),
                  flush=True)
        finally:
            if service.redis:
                service.redis.close()
            service.engine.dispose()
        if not args.interval:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
