"""Read models for the operator console. Scoring and benchmark artifacts remain separate."""

import csv
import io
import math
from collections import Counter, defaultdict
from typing import Annotated, Literal
from uuid import uuid4

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from .database import (
    Case,
    Feedback,
    IllicitWallet,
    InvestigationNote,
    Prediction,
    datetime_from,
    now_us,
    timestamp,
    write_session,
)
from .domain import Decision, OpaqueID, RiskDomain, Thresholds, TransactionType
from .inference import Scored, ScoringService
from .policy import Costs

CLOCK = 1_000_000


class Filters(BaseModel):
    stream: OpaqueID = "live"
    domain: RiskDomain | None = None
    payment_type: TransactionType | None = None
    decision: Decision | None = None
    risk_min: int | None = Field(default=None, ge=0, le=100)
    search: str | None = Field(default=None, max_length=80)
    account: OpaqueID | None = None
    wallet: OpaqueID | None = None
    start: AwareDatetime | None = None
    end: AwareDatetime | None = None
    alerts: bool = False

    def clauses(self) -> list:
        filters = [Prediction.stream == self.stream]
        if self.domain:
            filters.append(Prediction.domain == self.domain)
        if self.payment_type:
            filters.append(Prediction.payload["transaction_type"].as_string() == self.payment_type)
        if self.decision:
            filters.append(Prediction.decision == self.decision)
        if self.risk_min is not None:
            filters.append(Prediction.result["risk_score"].as_integer() >= self.risk_min)
        if self.alerts:
            filters.append(Prediction.decision != Decision.approve)
        if self.search:
            fields = (Prediction.transaction_id, Prediction.account_id, Prediction.device_id,
                      Prediction.wallet_id, Prediction.recipient_id)
            filters.append(or_(*(func.lower(field).contains(self.search.lower(), autoescape=True) for field in fields)))
        if self.account:
            filters.append(Prediction.account_id == self.account)
        if self.wallet:
            filters.append(or_(Prediction.wallet_id == self.wallet, Prediction.recipient_id == self.wallet))
        if self.start:
            filters.append(Prediction.event_time >= timestamp(self.start))
        if self.end:
            filters.append(Prediction.event_time < timestamp(self.end))
        if self.start and self.end and self.start >= self.end:
            raise HTTPException(422, "date range must end after it starts")
        return filters


class NoteInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    message: str = Field(min_length=1, max_length=2000)
    actor: OpaqueID


class RecordFilters(Filters):
    limit: int = Field(default=25, ge=1, le=200)
    offset: int = Field(default=0, ge=0)
    sort: Literal["seq", "time", "risk", "amount", "latency"] = "seq"
    order: Literal["asc", "desc"] = "desc"


class Preview(Thresholds):
    stream: OpaqueID
    domain: RiskDomain


def note_data(row: InvestigationNote) -> dict:
    return {"note_id": row.note_id, "actor": row.actor, "message": row.message, "kind": row.kind,
            "recorded_at": datetime_from(row.created_at)}


def record(row: Prediction) -> dict:
    return {"event": row.payload, "prediction": Scored(seq=row.seq, **row.result)}


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def overview(session: Session, scope: Filters) -> dict:
    filters = scope.clauses()
    total, first, last = session.execute(select(func.count(), func.min(Prediction.event_time),
                                                 func.max(Prediction.event_time)).where(*filters)).one()
    step = next((width * CLOCK for width in (3600, 14400, 86400, 604800, 2592000)
                 if (last - first) / CLOCK <= width * 23), 7776000 * CLOCK) if total else 3600 * CLOCK
    empty_point = {"total": 0, "alerts": 0, "labeled": 0, "positives": 0, "true_positives": 0, "false_positives": 0}
    timeline = defaultdict(lambda: empty_point.copy())
    distribution = [0] * 10
    counts = {decision.value: 0 for decision in Decision}
    domains = {domain.value: 0 for domain in RiskDomain}
    label_counts = Counter()
    suspected = confirmed = 0.0
    latest_feedback = (select(Feedback.outcome).where(Feedback.prediction_seq == Prediction.seq)
                       .order_by(Feedback.created_at.desc(), Feedback.feedback_id.desc()).limit(1).scalar_subquery())
    query = select(Prediction.event_time, Prediction.domain, Prediction.decision, Prediction.payload,
                   Prediction.result, Prediction.simulation_label, latest_feedback).where(*filters)
    for event_time, domain, decision, event, result, simulated, outcome in session.execute(
        query.execution_options(yield_per=512)
    ):
        counts[decision] += 1
        domains[domain] += 1
        flagged = decision != Decision.approve
        amount = event["amount_usd"]
        if flagged:
            suspected += amount
        if outcome in ("confirmed_fraud", "confirmed_illicit"):
            confirmed += amount
        label = simulated if scope.stream != "live" else {
            "confirmed_fraud": 1, "confirmed_illicit": 1, "legitimate": 0,
        }.get(outcome)
        point = timeline[event_time // step * step]
        point["total"] += 1
        point["alerts"] += flagged
        if label is not None:
            point["labeled"] += 1
            point["positives"] += label
            point["true_positives"] += bool(flagged and label)
            point["false_positives"] += bool(flagged and not label)
            label_counts[label, flagged] += 1
        distribution[min(result["risk_score"] // 10, 9)] += 1
    tp, fp = label_counts[1, True], label_counts[0, True]
    positives, negatives = tp + label_counts[1, False], fp + label_counts[0, False]
    latency = Prediction.result["decision_latency_ms"].as_float()
    p95 = session.scalar(select(latency).where(*filters).order_by(latency).offset(math.ceil(total * .95) - 1)
                         .limit(1)) if total else None
    score = func.max(Prediction.result["risk_score"].as_integer()).label("risk")
    accounts = session.execute(select(Prediction.account_id, score, func.count().label("alert_count"))
                               .where(*filters, Prediction.decision != Decision.approve)
                               .group_by(Prediction.account_id).order_by(score.desc(), Prediction.account_id)
                               .limit(5)).mappings().all()
    alerts = session.scalars(select(Prediction).where(*filters, Prediction.decision != Decision.approve)
                             .order_by(Prediction.seq.desc()).limit(6))
    cases = session.scalar(select(func.count()).select_from(Case).join(Prediction)
                           .where(*filters, Case.status != "closed"))
    return {
        "stream": scope.stream, "total": total, "decisions": counts, "domains": domains, "p95_ms": p95,
        "suspected_amount": suspected, "confirmed_amount": confirmed, "open_cases": cases,
        "label_source": "analyst_feedback" if scope.stream == "live" else "simulated_ground_truth",
        "labeled": positives + negatives, "positives": positives, "confirmed_rate": ratio(positives, positives + negatives),
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, positives), "fpr": ratio(fp, negatives),
        "timeline": [{"time": datetime_from(at), **timeline.get(at, empty_point)}
                     for at in range(first // step * step, last // step * step + step, step)] if total else [],
        "histogram": [{"range": f"{i*10}–{i*10 + 9}" if i < 9 else "90–100",
                       "count": count} for i, count in enumerate(distribution)],
        "accounts": [dict(row) for row in accounts],
        "alerts": [record(row) for row in alerts],
    }


def monitor_sample(rows: list[Prediction], baseline) -> list[dict]:
    if not rows or baseline.empty:
        return []
    output = []
    for name in baseline.columns:
        values = np.asarray([row.features.get(name, np.nan) for row in rows], dtype=float)
        actual = values[np.isfinite(values)]
        expected = baseline[name].dropna().to_numpy(dtype=float)
        origin = float(np.mean(expected)) if len(expected) else None
        current = float(np.mean(actual)) if len(actual) else None
        std = float(np.std(expected)) if len(expected) else 0.0
        output.append({"feature": name, "baseline_mean": origin, "current_mean": current,
                       "standardized_shift": abs(current - origin) / std if std > 0 and current is not None else None,
                       "missing_rate": 1 - len(actual) / len(values)})
    return sorted(output, key=lambda item: item["standardized_shift"] or 0, reverse=True)


def build_router(settings, scorer, operator, admin, load_report) -> APIRouter:
    router = APIRouter(tags=["console"])
    Service = Annotated[ScoringService, Depends(scorer)]
    Scope = Annotated[Filters, Query()]
    paged = Annotated[int, Query(ge=1, le=200)]
    secured = [Depends(operator)]

    @router.get("/v1/console/streams", dependencies=secured)
    def streams(service: Service):
        with Session(service.engine) as session:
            found = session.execute(select(Prediction.stream, func.count(), func.max(Prediction.created_at))
                                    .group_by(Prediction.stream)
                                    .order_by(func.max(Prediction.created_at).desc()).limit(25)).all()
        result = [{"stream": key, "count": count, "updated_at": datetime_from(updated)} for key, count, updated in found]
        if not any(item["stream"] == "live" for item in result):
            result.insert(0, {"stream": "live", "count": 0, "updated_at": None})
        return result

    @router.get("/v1/console/records", dependencies=secured)
    def records(service: Service, scope: Annotated[RecordFilters, Query()]):
        filters = scope.clauses()
        column = {"seq": Prediction.seq, "time": Prediction.event_time,
                  "risk": Prediction.result["risk_score"].as_integer(),
                  "amount": Prediction.payload["amount_usd"].as_float(),
                  "latency": Prediction.result["decision_latency_ms"].as_float()}[scope.sort]
        with Session(service.engine) as session:
            count, cursor = session.execute(select(func.count(), func.max(Prediction.seq))
                                            .where(Prediction.stream == scope.stream)).one()
            total = count if len(filters) == 1 else session.scalar(select(func.count()).where(*filters))
            items = session.scalars(select(Prediction).where(*filters).order_by(
                                    column.asc() if scope.order == "asc" else column.desc(), Prediction.seq.desc())
                                    .limit(scope.limit).offset(scope.offset))
            return {"total": total, "cursor": cursor or 0, "items": [record(row) for row in items]}

    @router.get("/v1/console/export", dependencies=secured)
    def export(service: Service, scope: Scope):
        filters = scope.clauses()

        def chunks():
            fields = ["transaction_id", "account_id", "occurred_at", "transaction_type", "amount_usd",
                      "device_id", "country", "risk_score", "decision", "model_version", "decision_latency_ms"]
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            yield output.getvalue()
            output.seek(0)
            output.truncate()
            with Session(service.engine) as session:
                query = select(Prediction).where(*filters).order_by(Prediction.seq.desc()).execution_options(yield_per=512)
                for partition in session.scalars(query).partitions():
                    for row in partition:
                        values = row.payload | row.result
                        writer.writerow({key: f"'{value}" if isinstance(value, str) and value.startswith(
                            ("=", "-", "+", "@", "\t", "\r")) else value for key, value in values.items()})
                    yield output.getvalue()
                    output.seek(0)
                    output.truncate()

        return StreamingResponse(chunks(), media_type="text/csv",
                                 headers={"Content-Disposition": 'attachment; filename="fraudshield-transactions.csv"'})

    @router.get("/v1/console/overview", dependencies=secured)
    def summary(service: Service, scope: Scope):
        with Session(service.engine) as session:
            return overview(session, scope)

    @router.get("/v1/console/monitoring", dependencies=secured)
    def monitoring(service: Service, stream: OpaqueID = "live", domain: RiskDomain = RiskDomain.payment):
        bundle = service.bundle(domain)
        with Session(service.engine) as session:
            items = list(session.scalars(select(Prediction).where(Prediction.stream == stream,
                         Prediction.domain == domain, Prediction.model_version == bundle.version)
                         .order_by(Prediction.seq.desc()).limit(1000)))
        period = items if len(items) <= 500 else items[:500]
        previous = items[500:]
        p95 = float(np.percentile([r.result["decision_latency_ms"] for r in period], 95)) if period else None
        bins = [{"range": f"{i*10}–{(i+1)*10}", "current": 0, "previous": 0} for i in range(10)]
        for name, rows in (("current", period), ("previous", previous)):
            for row in rows:
                bins[min(row.result["risk_score"] // 10, 9)][name] += 1
        return {"stream": stream, "version": bundle.version, "current_rows": len(period),
                "previous_rows": len(previous), "p95_ms": p95, "histogram": bins,
                "features": monitor_sample(period, bundle.reference)}

    @router.post("/v1/console/policy-preview", dependencies=secured)
    def policy_preview(data: Preview, service: Service):
        if data.stream == "live":
            raise HTTPException(422, "select a labeled synthetic replay for policy preview")
        model = service.bundle(data.domain)
        costs = Costs()
        counts = Counter()
        missed = 0.0
        with Session(service.engine) as session:
            rows = session.execute(select(Prediction.simulation_label, Prediction.payload, Prediction.result)
                                   .where(Prediction.stream == data.stream, Prediction.domain == data.domain,
                                          Prediction.simulation_label.is_not(None), Prediction.model_version == model.version)
                                   .execution_options(yield_per=512))
            for label, event, result in rows:
                action = data.decide(result["risk_probability"])
                counts[label, action] += 1
                if label and action != Decision.block:
                    missed += event["amount_usd"] * (1 if action == Decision.approve else 1 - costs.review_recovery)
        reviews = counts[0, Decision.manual_review] + counts[1, Decision.manual_review]
        false_declines = counts[0, Decision.block]
        fp = false_declines + counts[0, Decision.manual_review]
        tp = counts[1, Decision.manual_review] + counts[1, Decision.block]
        total = sum(counts.values())
        if not total:
            raise HTTPException(404, "no labeled replay scores from the active model for this domain")
        review_cost = reviews * costs.review_cost
        decline_cost = false_declines * costs.false_decline
        return {"n": total, "model_version": model.version, "precision": ratio(tp, tp + fp),
                "recall": ratio(tp, tp + counts[1, Decision.approve]),
                "fpr": ratio(fp, fp + counts[0, Decision.approve]),
                "review_count": reviews, "missed_amount": missed, "review_cost": review_cost,
                "false_decline_cost": decline_cost, "estimated_cost": missed + review_cost + decline_cost,
                "review_recovery": costs.review_recovery, "cost_per_review": costs.review_cost,
                "cost_per_false_decline": costs.false_decline}

    @router.get("/v1/console/wallets/{wallet_id}/classification", dependencies=secured)
    def wallet_classification(wallet_id: OpaqueID, service: Service, stream: OpaqueID = "live"):
        with Session(service.engine) as session:
            fact = session.get(IllicitWallet, (stream, wallet_id))
            return {"wallet_id": wallet_id, "classification": "known_illicit" if fact else "unknown",
                    "known_at": datetime_from(fact.known_at) if fact else None}

    @router.get("/v1/console/transactions/{transaction_id}/notes", dependencies=secured)
    def notes(transaction_id: OpaqueID, service: Service, stream: OpaqueID = "live", limit: paged = 100):
        with Session(service.engine) as session:
            query = (select(InvestigationNote).join(Prediction).where(Prediction.transaction_id == transaction_id,
                     Prediction.stream == stream).order_by(InvestigationNote.created_at.desc()).limit(limit))
            return [note_data(row) for row in session.scalars(query)]

    @router.post("/v1/console/transactions/{transaction_id}/notes", dependencies=secured, status_code=201)
    def add_note(transaction_id: OpaqueID, data: NoteInput, service: Service, stream: OpaqueID = "live"):
        with write_session(service.engine) as session:
            seq = session.scalar(select(Prediction.seq).where(Prediction.transaction_id == transaction_id,
                                                              Prediction.stream == stream))
            if seq is None:
                raise HTTPException(404, "transaction not found")
            row = InvestigationNote(note_id=uuid4().hex, prediction_seq=seq, actor=data.actor,
                                    message=data.message, kind="note", created_at=now_us())
            session.add(row)
            return note_data(row)

    @router.get("/v1/console/access", dependencies=secured)
    def access():
        return {"operator_key_required": bool(settings.operator_key), "administrator_configured": bool(settings.admin_key)}

    @router.get("/v1/console/access/admin", dependencies=[Depends(admin)])
    def admin_access():
        return {"role": "administrator"}

    @router.get("/v1/models/visuals", dependencies=secured)
    def visuals(dataset: str, asset: Literal["curves", "importance", "importance-data", "confusion"],
                protocol: Literal["temporal", "reference"] | None = None):
        report = load_report(dataset, protocol=protocol)
        folder = settings.report_dir / dataset / report["run_id"]
        reference = settings.report_dir.parent / "reference" / dataset
        if report.get("benchmark_protocol") == "reference":
            reference /= "reference"
        model = report["selected"]
        if not model.replace("_", "").isalnum():
            raise HTTPException(404, "invalid model visual")
        filename = {"curves": "curves.png", "importance": "importance.png", "importance-data": "importance.csv",
                    "confusion": f"confusion_{model}.png"}[asset]
        for location in (folder, reference):
            file = location / filename
            if file.is_file():
                if asset == "importance-data":
                    with file.open(newline="", encoding="utf-8") as handle:
                        rows = [(row[0], float(row[1])) for row in list(csv.reader(handle))[1:] if len(row) >= 2]
                    return [{"feature": key, "importance": value} for key, value in
                            sorted(rows, key=lambda row: abs(row[1]), reverse=True)[:15]]
                return FileResponse(file, media_type="image/png")
        raise HTTPException(404, "evaluation visual unavailable")

    return router
