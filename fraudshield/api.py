import asyncio
import hmac
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

import networkx as nx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis
from redis.exceptions import RedisError
from sqlalchemy import func, or_, select, text, union_all
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from .config import Settings
from .console import build_router
from .database import (
    Case,
    Feedback,
    IllicitWallet,
    InvestigationNote,
    Policy,
    Prediction,
    datetime_from,
    now_us,
    velocity_window_sql,
    write_session,
)
from .domain import Decision, Event, OpaqueID, RiskDomain, Thresholds
from .inference import Conflict, Scored, ScoringService, Unavailable, policy_data
from .replay import Replay, ReplayControl, ReplayStart
from .security import BodyLimit

logger = logging.getLogger("fraudshield.api")
PageSize = Annotated[int, Query(ge=1, le=200)]
StreamName = Annotated[OpaqueID, Query()]
AccessKey = Annotated[str | None, Header(alias="X-API-Key")]
CaseStatus = Literal["open", "investigating", "escalated", "closed"]
REPORTS = {"synthetic_payment", "synthetic_crypto", "ieee", "handbook", "elliptic_tx", "elliptic_wallet"}


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Batch(Payload):
    events: list[Event] = Field(min_length=1, max_length=100)


class PolicyChange(Thresholds):
    actor: OpaqueID


class CaseCreate(Payload):
    transaction_id: OpaqueID
    stream: OpaqueID = "live"
    reason: Literal["risk_alert", "analyst_referral", "customer_report"]


class CaseUpdate(Payload):
    status: CaseStatus
    actor: OpaqueID | None = None


class FeedbackInput(Payload):
    transaction_id: OpaqueID
    stream: OpaqueID = "live"
    outcome: Literal["confirmed_fraud", "confirmed_illicit", "legitimate", "inconclusive"]
    analyst_id: OpaqueID


class WalletFactInput(Payload):
    wallet_id: OpaqueID
    actor: OpaqueID


def find_prediction(session: Session, transaction_id: str, stream: str) -> Prediction:
    row = session.scalar(select(Prediction).where(
        Prediction.transaction_id == transaction_id, Prediction.stream == stream,
    ))
    if row is None:
        raise HTTPException(404, "transaction not found")
    return row


def serialize_case(row: Case, transaction_id: str, stream: str) -> dict:
    return {
        "case_id": row.case_id, "transaction_id": transaction_id, "stream": stream,
        "status": row.status, "reason": row.reason, "created_at": datetime_from(row.created_at),
        "updated_at": datetime_from(row.updated_at),
    }


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    origins = [item.strip() for item in settings.cors_origins.split(",") if item.strip()]
    if settings.require_auth and (min(len(settings.operator_key), len(settings.admin_key)) < 24
                                  or settings.operator_key == settings.admin_key or "*" in origins):
        raise ValueError("protected mode requires distinct keys of at least 24 characters and explicit CORS origins")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service = await run_in_threadpool(ScoringService, settings)
        app.state.service = service
        app.state.replay = Replay(service)
        try:
            yield
        finally:
            await app.state.replay.stop()
            if service.redis:
                service.redis.close()
            service.engine.dispose()

    app = FastAPI(title="FraudShield", version="1.0", lifespan=lifespan,
                  description="Transaction risk scoring, investigation, evaluation and synthetic replay.")
    app.add_middleware(BodyLimit)
    app.add_middleware(
        CORSMiddleware, allow_origins=origins,
        allow_methods=["GET", "POST", "PUT", "PATCH"], allow_headers=["Content-Type", "X-API-Key", "Last-Event-ID"],
        expose_headers=["Server-Timing"],
    )

    def scorer(request: Request) -> ScoringService:
        return request.app.state.service

    def operator(key: AccessKey = None) -> None:
        if settings.operator_key and not hmac.compare_digest(settings.operator_key.encode(), (key or "").encode()):
            raise HTTPException(401, "operator API key required")

    def admin(key: AccessKey = None) -> None:
        if not settings.admin_key:
            raise HTTPException(503, "administrator API key must be configured")
        if not hmac.compare_digest(settings.admin_key.encode(), (key or "").encode()):
            raise HTTPException(401, "administrator API key required")

    Service = Annotated[ScoringService, Depends(scorer)]
    Operator = Depends(operator)
    Admin = Depends(admin)

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, error: RequestValidationError) -> JSONResponse:
        issues = [{"location": item["loc"], "message": item["msg"]} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": issues})

    @app.exception_handler(Conflict)
    async def conflict(_: Request, error: Conflict) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(error)})

    @app.exception_handler(Unavailable)
    async def unavailable(_: Request, error: Unavailable) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(error)})

    @app.exception_handler(SQLAlchemyError)
    async def database_error(_: Request, error: SQLAlchemyError) -> JSONResponse:
        logger.error(json.dumps({"event": "database_error", "error_type": type(error).__name__}))
        return JSONResponse(status_code=503, content={"detail": "storage temporarily unavailable"})

    @app.middleware("http")
    async def request_timing(request: Request, call_next):
        started = perf_counter()
        response = await call_next(request)
        elapsed = (perf_counter() - started) * 1000
        response.headers["Server-Timing"] = f"app;dur={elapsed:.3f}"
        route = request.scope.get("route")
        if route:
            logger.info(json.dumps({"event": "request", "route": route.path, "status": response.status_code,
                                    "latency_ms": round(elapsed, 3)}))
        return response

    @app.get("/healthz", tags=["operations"])
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/readyz", tags=["operations"])
    def ready(service: Service) -> JSONResponse:
        status = service.check()
        ready_now = len(service.bundles) == len(RiskDomain)
        return JSONResponse(status_code=200 if ready_now else 503,
                            content={"status": "ready" if ready_now else "not_ready", **status})

    @app.post("/v1/transactions", response_model=Scored, dependencies=[Operator], tags=["scoring"])
    @app.post("/v1/predictions", response_model=Scored, dependencies=[Operator], tags=["scoring"])
    def predict(event: Event, service: Service) -> Scored:
        return service.score([event])[0]

    @app.post("/v1/predictions/batch", response_model=list[Scored], dependencies=[Operator], tags=["scoring"])
    def batch(batch: Batch, service: Service) -> list[Scored]:
        return service.score(batch.events)

    @app.get("/v1/transactions", response_model=list[Scored], dependencies=[Operator], tags=["scoring"])
    @app.get("/v1/alerts", response_model=list[Scored], dependencies=[Operator], tags=["investigations"])
    def transactions(service: Service, request: Request, stream: StreamName = "live",
                     after_seq: Annotated[int, Query(ge=0)] = 0, limit: PageSize = 50,
                     domain: RiskDomain | None = None) -> list[Scored]:
        query = select(Prediction).where(Prediction.stream == stream, Prediction.seq > after_seq)
        if request.url.path.endswith("/alerts"):
            query = query.where(Prediction.decision != Decision.approve)
        if domain:
            query = query.where(Prediction.domain == domain)
        with Session(service.engine) as session:
            return [Scored(seq=row.seq, **row.result) for row in session.scalars(query.order_by(Prediction.seq).limit(limit))]

    @app.get("/v1/transactions/{transaction_id}", dependencies=[Operator], tags=["scoring"])
    def transaction(transaction_id: OpaqueID, service: Service, stream: StreamName = "live") -> dict:
        with Session(service.engine) as session:
            row = find_prediction(session, transaction_id, stream)
            velocity = session.execute(text(velocity_window_sql()), {
                "transaction_id": transaction_id, "stream": stream, "account_id": row.account_id,
            }).mappings().one()
            return {
                "event": row.payload, "prediction": Scored(seq=row.seq, **row.result),
                "point_in_time_features": row.features,
                "sql_velocity": {key: value for key, value in velocity.items() if key != "transaction_id"},
                "recorded_at": datetime_from(row.created_at),
            }

    @app.get("/v1/transactions/{transaction_id}/explanation", dependencies=[Operator], tags=["scoring"])
    def explanation(transaction_id: OpaqueID, service: Service, stream: StreamName = "live") -> dict:
        with Session(service.engine) as session:
            row = find_prediction(session, transaction_id, stream)
            session.expunge(row)
        return service.explain(row)

    def profile(service: ScoringService, stream: str, condition, identifier: str, id_field: str) -> dict:
        filters = (Prediction.stream == stream, condition)
        with Session(service.engine) as session:
            row = session.scalar(select(Prediction).where(*filters).order_by(Prediction.seq.desc()).limit(1))
            if not row:
                raise HTTPException(404, "no transactions for this profile")
            counts = dict(session.execute(select(Prediction.decision, func.count()).where(*filters)
                                          .group_by(Prediction.decision)).all())
            return {id_field: identifier, "stream": stream, "event_count": sum(counts.values()),
                    "decisions": counts, "latest_related_prediction": Scored(seq=row.seq, **row.result)}

    @app.get("/v1/accounts/{account_id}/risk", dependencies=[Operator], tags=["investigations"])
    def account_risk(account_id: OpaqueID, service: Service, stream: StreamName = "live") -> dict:
        return profile(service, stream, Prediction.account_id == account_id, account_id, "account_id")

    @app.get("/v1/wallets/{wallet_id}/risk", dependencies=[Operator], tags=["investigations"])
    def wallet_risk(wallet_id: OpaqueID, service: Service, stream: StreamName = "live") -> dict:
        condition = or_(Prediction.wallet_id == wallet_id, Prediction.recipient_id == wallet_id)
        return profile(service, stream, condition, wallet_id, "wallet_id")

    @app.get("/v1/crypto/graph/{wallet_id}", dependencies=[Operator], tags=["investigations"])
    def wallet_graph(wallet_id: OpaqueID, service: Service, stream: StreamName = "live",
                     hops: Annotated[int, Query(ge=1, le=2)] = 1, limit: PageSize = 100) -> dict:
        graph = nx.DiGraph()
        graph.add_node(wallet_id)
        frontier = {wallet_id}
        with Session(service.engine) as session:
            for _ in range(hops):
                edges = list(session.execute(select(Prediction.wallet_id, Prediction.recipient_id)
                             .where(Prediction.stream == stream, Prediction.recipient_id.is_not(None),
                                    or_(Prediction.wallet_id.in_(frontier), Prediction.recipient_id.in_(frontier)))
                             .distinct().order_by(Prediction.wallet_id, Prediction.recipient_id).limit(limit + 1)))
                new = {node for edge in edges for node in edge} - set(graph)
                for source, target in edges:
                    if graph.number_of_edges() >= limit:
                        break
                    graph.add_edge(source, target)
                frontier = new
                if not frontier or graph.number_of_edges() >= limit:
                    break
            participants = sorted(graph)
            roles = union_all(*(select(field.label("wallet"), Prediction.seq, Prediction.result)
                                .where(Prediction.stream == stream, field.in_(participants))
                                for field in (Prediction.wallet_id, Prediction.recipient_id))).subquery()
            ranked = select(roles.c.wallet, roles.c.result, func.row_number().over(
                partition_by=roles.c.wallet, order_by=roles.c.seq.desc()).label("position")).subquery()
            latest = dict(session.execute(select(ranked.c.wallet, ranked.c.result).where(ranked.c.position == 1)).all())
            known = set(session.scalars(select(IllicitWallet.wallet_id).where(
                IllicitWallet.stream == stream, IllicitWallet.wallet_id.in_(participants))))
        return {"center": wallet_id, "stream": stream, "nodes": sorted(graph),
                "edges": [{"source": source, "target": target} for source, target in graph.edges],
                "node_attributes": {identifier: {"risk": latest.get(identifier, {}).get("risk_score"),
                                                "known_illicit": identifier in known} for identifier in participants},
                "edge_limit": limit}

    @app.post("/v1/cases", status_code=201, dependencies=[Operator], tags=["investigations"])
    def create_case(data: CaseCreate, service: Service) -> dict:
        with write_session(service.engine) as session:
            prediction = find_prediction(session, data.transaction_id, data.stream)
            if session.scalar(select(Case.case_id).where(Case.prediction_seq == prediction.seq)):
                raise Conflict("an investigation already exists for this transaction")
            now = now_us()
            row = Case(case_id=uuid4().hex, prediction_seq=prediction.seq, status="open",
                       reason=data.reason, created_at=now, updated_at=now)
            session.add(row)
            return serialize_case(row, prediction.transaction_id, prediction.stream)

    @app.get("/v1/cases", dependencies=[Operator], tags=["investigations"])
    def cases(service: Service, stream: StreamName = "live", status: CaseStatus | None = None,
              limit: PageSize = 50, offset: Annotated[int, Query(ge=0)] = 0,
              transaction_id: OpaqueID | None = None, account_id: OpaqueID | None = None) -> list[dict]:
        query = select(Case, Prediction).join(Prediction).where(Prediction.stream == stream)
        if status:
            query = query.where(Case.status == status)
        if transaction_id:
            query = query.where(Prediction.transaction_id == transaction_id)
        if account_id:
            query = query.where(Prediction.account_id == account_id)
        with Session(service.engine) as session:
            return [serialize_case(case, row.transaction_id, row.stream) for case, row in session.execute(
                query.order_by(Case.created_at.desc(), Case.case_id).offset(offset).limit(limit)
            )]

    @app.patch("/v1/cases/{case_id}", dependencies=[Operator], tags=["investigations"])
    def update_case(case_id: OpaqueID, data: CaseUpdate, service: Service) -> dict:
        with write_session(service.engine) as session:
            row = session.get(Case, case_id)
            if not row:
                raise HTTPException(404, "case not found")
            prediction = session.get(Prediction, row.prediction_seq)
            if row.status != data.status:
                session.add(InvestigationNote(note_id=uuid4().hex, prediction_seq=row.prediction_seq,
                                              actor=data.actor or "analyst", kind="status",
                                              message=f"{row.status} → {data.status}", created_at=now_us()))
                row.status, row.updated_at = data.status, now_us()
            return serialize_case(row, prediction.transaction_id, prediction.stream)

    @app.post("/v1/feedback", status_code=201, dependencies=[Operator], tags=["investigations"])
    def create_feedback(data: FeedbackInput, service: Service) -> dict:
        with write_session(service.engine) as session:
            prediction = find_prediction(session, data.transaction_id, data.stream)
            if data.outcome == "confirmed_illicit" and prediction.domain != RiskDomain.crypto:
                raise HTTPException(422, "confirmed_illicit is only a crypto outcome")
            row = Feedback(feedback_id=uuid4().hex, prediction_seq=prediction.seq, outcome=data.outcome,
                           analyst_id=data.analyst_id, created_at=now_us())
            session.add(row)
            return {"feedback_id": row.feedback_id, **data.model_dump(), "recorded_at": datetime_from(row.created_at)}

    @app.get("/v1/transactions/{transaction_id}/feedback", dependencies=[Operator], tags=["investigations"])
    def feedback_history(transaction_id: OpaqueID, service: Service, stream: StreamName = "live",
                         limit: PageSize = 50) -> list[dict]:
        with Session(service.engine) as session:
            prediction = find_prediction(session, transaction_id, stream)
            rows = session.scalars(select(Feedback).where(Feedback.prediction_seq == prediction.seq)
                                   .order_by(Feedback.created_at.desc()).limit(limit))
            return [{"feedback_id": row.feedback_id, "outcome": row.outcome, "analyst_id": row.analyst_id,
                     "recorded_at": datetime_from(row.created_at)} for row in rows]

    @app.get("/v1/dashboard", dependencies=[Operator], tags=["analytics"])
    def dashboard(service: Service, stream: StreamName = "live") -> dict:
        with Session(service.engine) as session:
            groups = session.execute(select(Prediction.domain, Prediction.decision, func.count())
                                     .where(Prediction.stream == stream).group_by(Prediction.domain, Prediction.decision))
            by_domain = {domain.value: {decision.value: 0 for decision in Decision} for domain in RiskDomain}
            for domain, action, count in groups:
                by_domain[domain][action] = count
            cases_open = session.scalar(select(func.count()).select_from(Case).join(Prediction)
                                        .where(Prediction.stream == stream, Case.status != "closed"))
        totals = {action.value: sum(tally[action.value] for tally in by_domain.values()) for action in Decision}
        return {"stream": stream, "total": sum(totals.values()), "decisions": totals,
                "by_domain": by_domain, "open_cases": cases_open}

    def load_report(dataset: str, version: str | None = None,
                    protocol: Literal["reference", "temporal"] | None = None) -> dict:
        if dataset not in REPORTS:
            raise HTTPException(404, "unknown dataset")
        location: Path = settings.report_dir / dataset
        if version and (len(version) != 32 or any(char not in "0123456789abcdef" for char in version)):
            raise HTTPException(422, "invalid model version")
        path = location / version / "metrics.json" if version else location / "latest.json"
        if path.is_file():
            report = json.loads(path.read_text(encoding="utf-8"))
        else:
            reference = settings.report_dir.parent / "reference" / dataset / "metrics.json"
            if not reference.is_file():
                raise HTTPException(404, "evaluation run is unavailable")
            report = json.loads(reference.read_text(encoding="utf-8"))
        if version and report.get("run_id") != version:
            counterpart = report.get("reference_evaluation", {})
            if counterpart.get("run_id") != version:
                raise HTTPException(404, "evaluation run is unavailable")
            report = counterpart
        if protocol and report.get("benchmark_protocol") != protocol:
            counterpart = report.get("reference_evaluation", {})
            if version or counterpart.get("benchmark_protocol") != protocol:
                raise HTTPException(404, "evaluation protocol is unavailable")
            report = counterpart
        if "benchmark_protocol" in report and "fit" in report["split"]:
            # Earlier benchmark exports used internal names for the fit and policy partitions.
            fields = {"train": "fit", "calibration": "calibration", "policy_validation": "policy", "test": "test"}
            report["split"] = {role: {key: record[key] for key in ("positives", "first_time", "last_time")} |
                               {"n": record["rows"]}
                               for role, source in fields.items() if (record := report["split"].get(source))}
        return report

    @app.get("/v1/models/comparisons", dependencies=[Operator], tags=["analytics"])
    def comparisons(dataset: str = "synthetic_payment",
                    protocol: Literal["reference", "temporal"] | None = None) -> dict:
        return load_report(dataset, protocol=protocol)

    @app.get("/v1/models/performance", dependencies=[Operator], tags=["analytics"])
    def performance(dataset: str = "synthetic_payment", model: str | None = None, version: str | None = None,
                    protocol: Literal["reference", "temporal"] | None = None) -> dict:
        report = load_report(dataset, version, protocol)
        selected = model or report["selected"]
        if selected not in report["metrics"]:
            raise HTTPException(404, "model is unavailable in this run")
        return {key: report[key] for key in ("dataset", "run_id", "target", "provenance", "split", "cost_assumptions")} | {
            "model": selected, "metrics": report["metrics"][selected],
        } | {key: report[key] for key in ("benchmark_protocol", "feature_schema", "calibration_selected") if key in report}

    @app.get("/v1/models/versions", dependencies=[Operator], tags=["analytics"])
    def versions(service: Service) -> dict:
        return {
            "active": [model.metadata() for model in service.bundles.values()],
            "available": {domain.value: sorted(path.stem.split("-", 1)[1] for path in
                          settings.model_dir.glob(f"{domain.value}-*.joblib")) for domain in RiskDomain},
        }

    @app.get("/v1/policies/{domain}", dependencies=[Operator], tags=["policy"])
    def current_policy(domain: RiskDomain, service: Service) -> dict:
        with write_session(service.engine) as session:
            return policy_data(service.policy(session, service.bundle(domain)))

    @app.get("/v1/policies/{domain}/history", dependencies=[Operator], tags=["policy"])
    def policies(domain: RiskDomain, service: Service, limit: PageSize = 50) -> list[dict]:
        with Session(service.engine) as session:
            return [policy_data(row) for row in session.scalars(
                select(Policy).where(Policy.domain == domain).order_by(Policy.created_at.desc()).limit(limit))]

    @app.put("/v1/policies/{domain}", dependencies=[Admin], tags=["policy"])
    def update_policy(domain: RiskDomain, data: PolicyChange, service: Service) -> dict:
        return service.update_policy(domain, Thresholds(review=data.review, block=data.block), data.actor)

    @app.post("/v1/admin/illicit-wallets", status_code=201, dependencies=[Admin], tags=["policy"])
    def known_wallet(data: WalletFactInput, service: Service) -> dict:
        known_at = service.record_fact("live", data.wallet_id, data.actor)
        return {"wallet_id": data.wallet_id, "known_at": known_at}

    @app.get("/v1/simulation", dependencies=[Operator], tags=["simulation"])
    async def simulation_status(request: Request) -> dict:
        return request.app.state.replay.snapshot()

    @app.post("/v1/simulation/start", status_code=202, dependencies=[Operator], tags=["simulation"])
    async def simulation_start(request: Request, data: ReplayStart, service: Service) -> dict:
        for domain in RiskDomain:
            service.bundle(domain)
        try:
            return await request.app.state.replay.start(data)
        except ValueError as error:
            raise Conflict(str(error)) from error

    @app.post("/v1/simulation/control", dependencies=[Operator], tags=["simulation"])
    async def simulation_control(request: Request, data: ReplayControl) -> dict:
        try:
            return await request.app.state.replay.control(data)
        except ValueError as error:
            raise Conflict(str(error)) from error

    @app.get("/v1/stream", dependencies=[Operator], tags=["scoring"], response_class=StreamingResponse)
    async def stream_events(request: Request, service: Service, stream: StreamName = "live",
                            after_seq: Annotated[int, Query(ge=0)] = 0,
                            last_id: Annotated[int | None, Header(alias="Last-Event-ID", ge=0)] = None):
        def read(cursor: int) -> list[Scored]:
            with Session(service.engine) as session:
                rows = session.scalars(select(Prediction).where(Prediction.stream == stream, Prediction.seq > cursor)
                                       .order_by(Prediction.seq).limit(100))
                return [Scored(seq=row.seq, **row.result) for row in rows]

        async def stream_body():
            cursor = max(after_seq, last_id or 0)
            client = Redis.from_url(settings.redis_url, socket_connect_timeout=0.3) if settings.redis_url else None
            pubsub = client.pubsub() if client else None
            try:
                if pubsub:
                    try:
                        await pubsub.subscribe(f"fraudshield:stream:{stream}")
                    except RedisError:
                        await pubsub.aclose()
                        pubsub = None
                heartbeat = perf_counter()
                yield ": connected\n\n"
                while not await request.is_disconnected():
                    for result in await run_in_threadpool(read, cursor):
                        cursor = result.seq
                        yield f"id: {cursor}\nevent: transaction\ndata: {result.model_dump_json()}\n\n"
                    if perf_counter() - heartbeat >= 12:
                        yield ": keepalive\n\n"
                        heartbeat = perf_counter()
                    if pubsub:
                        try:
                            await pubsub.get_message(ignore_subscribe_messages=True, timeout=0.75)
                        except RedisError:
                            await pubsub.aclose()
                            pubsub = None
                    else:
                        await asyncio.sleep(0.5)
            finally:
                if pubsub:
                    await pubsub.aclose()
                if client:
                    await client.aclose()

        return StreamingResponse(stream_body(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    app.include_router(build_router(settings, scorer, operator, admin, load_report))
    return app


app = create_app()
