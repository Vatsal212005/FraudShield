from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from fraudshield.api import create_app
from fraudshield.config import Settings
from fraudshield.domain import Event
from fraudshield.evaluation import write_json
from fraudshield.features import FEATURES, FEATURE_SCHEMA
from fraudshield.models import CalibratedModel
from fraudshield.training import synthetic_datasets, train_tabular

START = datetime(2025, 4, 1, tzinfo=UTC)


def event(transaction_id: str, seconds: int, **fields: Any) -> Event:
    payload = {
        "transaction_id": transaction_id, "occurred_at": START + timedelta(seconds=seconds),
        "account_opened_at": START - timedelta(days=100), "account_id": "account-main",
        "amount_usd": 20, "transaction_type": "debit_card", "device_id": "device-main",
        "merchant_id": "merchant-main", "country": "US", "latitude": 40.71, "longitude": -74.01,
    }
    return Event.model_validate({**payload, **fields})


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("models")
    for index, (domain, dataset) in enumerate(synthetic_datasets(500, 29, 30, 0.1).items()):
        midpoint = len(dataset.frame) // 2
        frame, labels = dataset.frame, np.asarray(dataset.labels)
        estimator = train_tabular("logistic", frame.iloc[:midpoint], labels[:midpoint], 29)
        calibrator = CalibratedModel.fit(estimator, frame.iloc[midpoint:], labels[midpoint:])
        version = str(index + 1) * 32
        joblib.dump({
            "name": "logistic", "domain": domain, "version": version, "schema": FEATURE_SCHEMA,
            "features": list(FEATURES[domain]), "predictor": calibrator, "reference": frame.iloc[:20],
            "thresholds": {"review": 0.2, "block": 0.8}, "provenance": "fraudshield_synthetic",
        }, directory / f"{domain}-{version}.joblib")
        write_json(directory / f"{domain}.json", {"version": version})
    return directory


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_dir: Path):
    url = f"sqlite:///{(tmp_path / 'test.db').as_posix()}"
    monkeypatch.setenv("FRAUDSHIELD_DATABASE_URL", url)
    command.upgrade(Config("alembic.ini"), "head")
    settings = Settings(database_url=url, model_dir=model_dir, report_dir=tmp_path, admin_key="test-admin",
                        operator_key="", redis_url="")
    with TestClient(create_app(settings)) as browser:
        yield browser
