"""MLflow registration and explicit, filesystem-atomic serving releases."""

import argparse
import hashlib
import json
import math
import os
import shutil
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from .config import Settings
from .domain import RiskDomain
from .inference import Bundle


def checksum(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def name_for(domain: RiskDomain) -> str:
    return f"fraudshield-{domain.value}"


def mlflow_client(settings: Settings) -> MlflowClient:
    mlflow.set_tracking_uri(settings.mlflow_uri)
    return MlflowClient(tracking_uri=settings.mlflow_uri, registry_uri=settings.mlflow_uri)


def register_bundle(settings: Settings, path: Path, run_id: str, domain: RiskDomain, version: str,
                    champion: str, eligible: bool, source: str) -> str:
    client = mlflow_client(settings)
    name = name_for(domain)
    try:
        client.get_registered_model(name)
    except MlflowException as error:
        if error.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        client.create_registered_model(name)
    tags = {"fraudshield.bundle_version": version, "fraudshield.champion_at_evaluation": champion,
            "fraudshield.gate": "passed" if eligible else "failed", "fraudshield.label_source": source,
            "fraudshield.sha256": checksum(path)}
    client.log_artifact(run_id, str(path), "serving")
    uri = client.get_run(run_id).info.artifact_uri.rstrip("/") + "/serving/" + path.name
    registered = client.create_model_version(name, uri, run_id, tags=tags, await_creation_for=30)
    if eligible:
        client.set_registered_model_alias(name, "challenger", registered.version)
    return str(registered.version)


@contextmanager
def release_lock(directory: Path, domain: RiskDomain):
    lock = directory / f".{domain.value}-deployment.lock"
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as error:
        raise ValueError(f"another deployment is active, or an interrupted deployment left {lock}") from error
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(str(os.getpid()))
        yield
    finally:
        lock.unlink(missing_ok=True)


def atomic_json(path: Path, data: dict) -> None:
    candidate = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        candidate.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        candidate.replace(path)
    finally:
        candidate.unlink(missing_ok=True)


def reload_bundle(path: Path, domain: RiskDomain, version: str) -> Bundle:
    bundle = Bundle.from_payload(joblib.load(path), domain, version)
    if bundle.reference.empty:
        raise ValueError("candidate lacks a scoring reference sample")
    predicted = bundle.predictor.predict(bundle.reference[:8])
    if not len(predicted) or not all(math.isfinite(float(value)) and 0 <= float(value) <= 1 for value in predicted):
        raise ValueError("artifact smoke check failed")
    return bundle


def publish_manifest(path: Path, previous: dict, bundle: Bundle, artifact: Path, actor: str,
                     action: str, registry_version: str | None) -> dict:
    history = previous.get("deployments", [])
    event = {
        "action": action, "from": previous["version"], "to": bundle.version, "actor": actor,
        "at": datetime.now(UTC).isoformat(), "registry_version": registry_version,
        "artifact_sha256": checksum(artifact),
        "previous_sha256": checksum(path.parent / f"{bundle.domain.value}-{previous['version']}.joblib"),
        "previous_registry_version": previous.get("registry_version"),
    }
    data = previous | {
        "version": bundle.version, "name": bundle.name, "artifact": artifact.name, "schema": "event-v1",
        "registry_version": registry_version, "sha256": event["artifact_sha256"], "deployments": [*history, event],
    }
    atomic_json(path, data)
    return event


def reconcile_alias(client: MlflowClient, name: str, version: str | None) -> None:
    if version:
        client.set_registered_model_alias(name, "champion", version)
    else:
        client.delete_registered_model_alias(name, "champion")


def promote(settings: Settings, domain: RiskDomain, registry_version: str, expected: str, actor: str) -> dict:
    client = mlflow_client(settings)
    name = name_for(domain)
    model = client.get_model_version(name, registry_version)
    tags = model.tags
    if model.status != "READY" or tags.get("fraudshield.gate") != "passed" or model.run_id is None:
        raise ValueError("candidate must be registered, ready and eligible")
    if tags.get("fraudshield.champion_at_evaluation") != expected:
        raise ValueError("candidate must have been compared against the expected champion")
    run = client.get_run(model.run_id)
    if run.info.status != "FINISHED" or run.data.tags.get("fraudshield.promotion_gate") != "passed":
        raise ValueError("candidate requires a finished passing evaluation run")
    version = tags["fraudshield.bundle_version"]
    Bundle.validate_version(version)
    path = settings.model_dir / f"{domain.value}.json"
    with release_lock(settings.model_dir, domain), TemporaryDirectory(dir=settings.model_dir) as stage:
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["version"] != expected or version == expected:
            raise ValueError("serving champion changed or the version is already active")
        downloaded = Path(mlflow.artifacts.download_artifacts(artifact_uri=model.source, dst_path=stage))
        if checksum(downloaded) != tags.get("fraudshield.sha256"):
            raise ValueError("candidate file digest differs from the registry record")
        bundle = reload_bundle(downloaded, domain, version)
        artifact = settings.model_dir / f"{domain.value}-{version}.joblib"
        if artifact.exists():
            if checksum(artifact) != checksum(downloaded):
                raise ValueError("an artifact with the candidate ID already exists with different bytes")
        else:
            candidate = Path(stage) / "validated.joblib"
            shutil.copy2(downloaded, candidate)
            candidate.replace(artifact)
        event = publish_manifest(path, previous, bundle, artifact, actor, "promote", registry_version)
        try:
            reconcile_alias(client, name, registry_version)
        except MlflowException:
            event["registry_sync_pending"] = True
        return event


def rollback(settings: Settings, domain: RiskDomain, expected: str, actor: str) -> dict:
    path = settings.model_dir / f"{domain.value}.json"
    with release_lock(settings.model_dir, domain):
        previous = json.loads(path.read_text(encoding="utf-8"))
        if previous["version"] != expected or not previous.get("deployments"):
            raise ValueError("expected champion or a verified previous deployment is unavailable")
        release = previous["deployments"][-1]
        version = release["from"]
        Bundle.validate_version(version)
        artifact = settings.model_dir / f"{domain.value}-{version}.joblib"
        if checksum(artifact) != release["previous_sha256"]:
            raise ValueError("rollback artifact digest mismatch")
        registry_version = release.get("previous_registry_version")
        event = publish_manifest(path, previous, reload_bundle(artifact, domain, version), artifact,
                                 actor, "rollback", registry_version)
        try:
            reconcile_alias(mlflow_client(settings), name_for(domain), registry_version)
        except MlflowException:
            event["registry_sync_pending"] = True
        return event


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("history", "reconcile", "promote", "rollback"):
        action = sub.add_parser(command)
        action.add_argument("--domain", choices=[domain.value for domain in RiskDomain], required=True)
        if command in ("promote", "rollback"):
            action.add_argument("--expected-champion", required=True)
            action.add_argument("--actor", required=True)
            action.add_argument("--approve", action="store_true", required=True)
        if command == "promote":
            action.add_argument("--registry-version", required=True)
    args = parser.parse_args()
    settings = Settings()
    domain = RiskDomain(args.domain)
    if args.command == "history":
        manifest = settings.model_dir / f"{domain.value}.json"
        result = json.loads(manifest.read_text(encoding="utf-8"))
    elif args.command == "reconcile":
        manifest = settings.model_dir / f"{domain.value}.json"
        with release_lock(settings.model_dir, domain):
            result = json.loads(manifest.read_text(encoding="utf-8"))
            reconcile_alias(mlflow_client(settings), name_for(domain), result.get("registry_version"))
    elif args.command == "promote":
        result = promote(settings, domain, args.registry_version, args.expected_champion, args.actor)
    else:
        result = rollback(settings, domain, args.expected_champion, args.actor)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
