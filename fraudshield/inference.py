import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns
from typing import Any
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from redis import Redis
from redis.exceptions import RedisError
from sqlalchemy import or_, select, union
from sqlalchemy.orm import Session

from .config import Settings
from .database import (
    IllicitWallet,
    Policy,
    Prediction,
    datetime_from,
    make_engine,
    now_us,
    timestamp,
    write_session,
)
from .domain import Decision, Event, RiskDomain, Thresholds
from .features import FEATURE_SCHEMA, FEATURES, FeatureState, WalletFact
from .models import CalibratedModel, rule_indicators
from .online_history import HistoryCache

logger = logging.getLogger(__name__)


class Conflict(ValueError):
    pass


class Unavailable(ValueError):
    pass


class Scored(BaseModel):
    seq: int
    stream: str
    transaction_id: str
    occurred_at: datetime
    domain: RiskDomain
    risk_probability: float
    risk_score: int
    decision: Decision
    model_name: str
    model_version: str
    policy_version: str
    feature_schema: str
    provenance: str
    indicators: list[str]
    model_inference_ms: float
    feature_retrieval_ms: float | None = None
    decision_latency_ms: float
    simulation_label: int | None = None
    simulation_scenario: str | None = None
    ingress: dict[str, str | int] | None = None


@dataclass(frozen=True)
class Bundle:
    domain: RiskDomain
    version: str
    name: str
    predictor: CalibratedModel
    thresholds: Thresholds
    reference: pd.DataFrame
    provenance: str

    @classmethod
    def load(cls, directory: Path, domain: RiskDomain, version: str | None = None) -> "Bundle":
        if version is None:
            manifest = json.loads((directory / f"{domain.value}.json").read_text(encoding="utf-8"))
            version = manifest["version"]
        cls.validate_version(version)
        raw = joblib.load(directory / f"{domain.value}-{version}.joblib")
        return cls.from_payload(raw, domain, version)

    @staticmethod
    def validate_version(version: str) -> None:
        if len(version) != 32 or any(character not in "0123456789abcdef" for character in version):
            raise ValueError("invalid model version")

    @classmethod
    def from_payload(cls, raw: dict, domain: RiskDomain, version: str) -> "Bundle":
        cls.validate_version(version)
        if (
            raw["domain"] != domain or tuple(raw["features"]) != FEATURES[domain]
            or raw["schema"] != FEATURE_SCHEMA or raw["version"] != version
        ):
            raise ValueError(f"incompatible {domain} artifact")
        return cls(domain, version, raw["name"], raw["predictor"], Thresholds.model_validate(raw["thresholds"]),
                   raw["reference"], raw["provenance"])

    def score(self, features: dict[str, float]) -> float:
        frame = pd.DataFrame([features], columns=FEATURES[self.domain])
        return float(self.predictor.predict(frame)[0])

    def metadata(self) -> dict:
        return {
            "domain": self.domain, "version": self.version, "model": self.name,
            "feature_schema": FEATURE_SCHEMA, "provenance": self.provenance,
            "recommended_thresholds": self.thresholds.model_dump(),
        }

    def explain(self, features: dict[str, float]) -> dict:
        import shap

        pipeline = self.predictor.model.estimator
        estimator = pipeline.steps[-1][1]
        row = pipeline[:-1].transform(pd.DataFrame([features], columns=FEATURES[self.domain]))
        background = pipeline[:-1].transform(self.reference)
        if self.name == "logistic":
            explanation = shap.LinearExplainer(estimator, background)(row)
            scale = "uncalibrated_log_odds"
        elif self.name == "xgboost":
            # Native TreeSHAP also supports boosters on the newest XGBoost artifact format.
            from xgboost import DMatrix

            contributions = estimator.get_booster().predict(DMatrix(row), pred_contribs=True)[0]
            explanation = shap.Explanation(values=contributions[:-1][None, :],
                                           base_values=contributions[-1:])
            scale = "uncalibrated_log_odds"
        elif self.name == "lightgbm":
            explanation = shap.TreeExplainer(estimator)(row, check_additivity=False)
            scale = "uncalibrated_log_odds"
        elif self.name == "random_forest":
            explanation = shap.TreeExplainer(estimator)(row)
            scale = "uncalibrated_positive_class_probability"
        else:
            raise Unavailable("the stored model has no SHAP implementation")
        values = np.asarray(explanation.values)
        base = np.asarray(explanation.base_values)
        if values.ndim == 3:
            values = values[..., 1]
            base = base[..., 1]
        contributions = [
            {"feature": name, "value": features[name], "shap_value": float(value)}
            for name, value in zip(FEATURES[self.domain], values[0], strict=True)
        ]
        return {
            "method": "SHAP", "output_scale": scale, "base_value": float(base.reshape(-1)[0]),
            "contributions": sorted(contributions, key=lambda item: abs(item["shap_value"]), reverse=True),
        }


def policy_data(policy: Policy) -> dict[str, Any]:
    return {
        "version": policy.version, "domain": policy.domain, "model_version": policy.model_version,
        "review": policy.review, "block": policy.block, "changed_by": policy.changed_by,
        "created_at": datetime_from(policy.created_at),
    }


class ScoringService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.engine = make_engine(settings.database_url)
        self.bundles = {}
        for domain in RiskDomain:
            try:
                self.bundles[domain] = Bundle.load(settings.model_dir, domain)
            except FileNotFoundError:
                logger.warning("model artifact unavailable", extra={"domain": domain.value})
        self.redis = Redis.from_url(settings.redis_url, socket_timeout=0.25) if settings.redis_url else None
        self.history = HistoryCache(self.redis, settings.database_url, settings.history_ttl) if self.redis else None

    def check(self) -> dict:
        with Session(self.engine) as session:
            session.execute(select(Prediction.seq).limit(1))
        cache = "disabled"
        if self.redis:
            try:
                self.redis.ping()
                cache = "connected"
            except RedisError:
                cache = "degraded"
        return {"database": "connected", "redis": cache, "models": [domain.value for domain in self.bundles]}

    def bundle(self, domain: RiskDomain) -> Bundle:
        if domain not in self.bundles:
            raise Unavailable(f"{domain.value} model unavailable; run synthetic training and restart")
        return self.bundles[domain]

    def policy(self, session: Session, bundle: Bundle) -> Policy:
        existing = session.scalars(
            select(Policy).where(Policy.domain == bundle.domain, Policy.model_version == bundle.version)
            .order_by(Policy.created_at.desc(), Policy.version.desc()).limit(1)
        ).first()
        if existing is not None:
            return existing
        default = Policy(
            version=f"{bundle.version}-default", domain=bundle.domain, model_version=bundle.version,
            review=bundle.thresholds.review, block=bundle.thresholds.block, changed_by="training",
            created_at=now_us(),
        )
        session.add(default)
        session.flush()
        return default

    def update_policy(self, domain: RiskDomain, thresholds: Thresholds, actor: str) -> dict:
        bundle = self.bundle(domain)
        with write_session(self.engine) as session:
            previous = self.policy(session, bundle)
            policy = Policy(
                version=uuid4().hex, domain=domain, model_version=bundle.version,
                review=thresholds.review, block=thresholds.block, changed_by=actor,
                created_at=max(previous.created_at + 1, now_us()),
            )
            session.add(policy)
            return policy_data(policy)

    @staticmethod
    def historical_features(session: Session, event: Event, stream: str, cache: HistoryCache | None = None,
                            staged: dict | None = None) -> dict[str, float]:
        cutoff = timestamp(event.occurred_at)
        earlier = (Prediction.stream == stream, Prediction.event_time < cutoff)
        collation = "C" if session.get_bind().dialect.name == "postgresql" else "BINARY"
        order = (Prediction.event_time, Prediction.transaction_id.collate(collation))
        state = FeatureState()
        if cache is not None and staged is not None:
            cache.hydrate(session, stream, event, state, staged)
        else:
            for payload in session.scalars(
                select(Prediction.payload).where(*earlier, Prediction.account_id == event.account_id).order_by(*order)
            ):
                state.accounts[event.account_id].observe(Event.model_validate(payload))
            state.device_accounts[event.device_id].update(session.scalars(
                select(Prediction.account_id).where(*earlier, Prediction.device_id == event.device_id).distinct()))
        if event.domain == RiskDomain.crypto:
            # Include only prior edges incident to the wallet or its prior neighbors.
            incident = or_(Prediction.wallet_id == event.wallet_id, Prediction.recipient_id == event.wallet_id)
            wallet_pair = (*earlier, Prediction.domain == RiskDomain.crypto)
            neighbors = union(
                select(Prediction.wallet_id.label("wallet")).where(*wallet_pair, Prediction.recipient_id == event.wallet_id),
                select(Prediction.recipient_id.label("wallet")).where(*wallet_pair, Prediction.wallet_id == event.wallet_id,
                                                                   Prediction.recipient_id.is_not(None)),
            ).subquery()
            neighbors_query = select(neighbors.c.wallet)
            edges = session.execute(
                select(Prediction.wallet_id, Prediction.recipient_id, Prediction.event_time)
                .where(*wallet_pair, or_(incident, Prediction.wallet_id.in_(neighbors_query)
                                         & Prediction.recipient_id.in_(neighbors_query)))
                .order_by(*order)
            )
            for wallet, recipient, at in edges:
                state.observe_graph(wallet, recipient, datetime_from(at))
            facts = session.scalars(select(IllicitWallet).where(
                IllicitWallet.stream == stream, IllicitWallet.known_at < cutoff,
                IllicitWallet.wallet_id.in_(neighbors_query),
            ))
            for fact in facts:
                state.add_fact(WalletFact(fact.wallet_id, datetime_from(fact.known_at)))
        return state.values(event)

    def score(
        self, events: list[Event], stream: str = "live", truth: tuple[int, str] | None = None,
        *, ingress: dict[str, str | int] | None = None,
    ) -> list[Scored]:
        scored = []
        if not events:
            return scored
        published = False
        received = perf_counter_ns()
        staged = {}
        with write_session(self.engine) as session:
            latest = session.scalar(select(Prediction.event_time).where(Prediction.stream == stream)
                                    .order_by(Prediction.event_time.desc()).limit(1))
            for index, event in enumerate(events):
                started = received if index == 0 else perf_counter_ns()
                existing = session.scalar(select(Prediction).where(
                    Prediction.stream == stream, Prediction.transaction_id == event.transaction_id,
                ))
                payload = event.model_dump(mode="json")
                if existing:
                    if payload != existing.payload:
                        raise Conflict("transaction_id already exists with different event content")
                    scored.append(Scored(seq=existing.seq, **existing.result))
                    continue
                at = timestamp(event.occurred_at)
                if latest is not None and at < latest:
                    raise Conflict("new events must be submitted in nondecreasing event time within a stream")
                bundle = self.bundle(event.domain)
                started_features = perf_counter_ns()
                values = self.historical_features(session, event, stream, self.history, staged)
                feature_ms = (perf_counter_ns() - started_features) / 1e6
                active = self.policy(session, bundle)
                started_model = perf_counter_ns()
                probability = bundle.score(values)
                model_ms = (perf_counter_ns() - started_model) / 1e6
                action = Thresholds(review=active.review, block=active.block).decide(probability)
                indications = [reason for reason, _ in rule_indicators(values)]
                result = {
                    "stream": stream, "transaction_id": event.transaction_id, "occurred_at": payload["occurred_at"],
                    "domain": event.domain.value, "risk_probability": probability, "risk_score": round(100 * probability),
                    "decision": action.value, "model_name": bundle.name, "model_version": bundle.version,
                    "feature_schema": FEATURE_SCHEMA, "policy_version": active.version, "provenance": bundle.provenance,
                    "indicators": indications, "model_inference_ms": model_ms,
                    "feature_retrieval_ms": feature_ms,
                    "decision_latency_ms": (perf_counter_ns() - started) / 1e6,
                    "simulation_label": truth[0] if truth else None, "simulation_scenario": truth[1] if truth else None,
                    **({"ingress": ingress} if ingress else {}),
                }
                row = Prediction(
                    stream=stream, transaction_id=event.transaction_id, event_time=at, account_id=event.account_id,
                    device_id=event.device_id, wallet_id=event.wallet_id, recipient_id=event.recipient_wallet_id,
                    domain=event.domain, decision=action, model_version=bundle.version, policy_version=active.version,
                    payload=payload, features=values, result=result, created_at=now_us(),
                    simulation_label=result["simulation_label"], simulation_scenario=result["simulation_scenario"],
                )
                session.add(row)
                session.flush()
                scored.append(Scored(seq=row.seq, **result))
                latest = at
                published = True
        if self.history:
            self.history.publish(staged)
        if self.redis and published:
            try:
                self.redis.publish(f"fraudshield:stream:{stream}", "changed")
            except RedisError:
                logger.warning("redis notification failed; durable stream remains available")
        return scored

    def record_fact(self, stream: str, wallet_id: str, actor: str, known_at: datetime | None = None) -> datetime:
        with write_session(self.engine) as session:
            current = session.get(IllicitWallet, (stream, wallet_id))
            if current:
                return datetime_from(current.known_at)
            recorded = timestamp(known_at) if known_at else now_us()
            session.add(IllicitWallet(stream=stream, wallet_id=wallet_id, known_at=recorded, recorded_by=actor))
            return datetime_from(recorded)

    def explain(self, row: Prediction) -> dict:
        domain = RiskDomain(row.domain)
        active = self.bundles.get(domain)
        bundle = active if active and active.version == row.model_version else None
        try:
            bundle = bundle or Bundle.load(self.settings.model_dir, domain, row.model_version)
        except FileNotFoundError as error:
            raise Unavailable("the historical model artifact is unavailable") from error
        return {"transaction_id": row.transaction_id, "model_version": row.model_version,
                "risk_probability": row.result["risk_probability"], **bundle.explain(row.features)}
