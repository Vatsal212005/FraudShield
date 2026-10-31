from pathlib import Path

import mlflow

from fraudshield.config import Settings
from fraudshield.domain import RiskDomain
from fraudshield.inference import Bundle
from fraudshield.policy import Costs
from fraudshield.training import run_experiment, synthetic_datasets


def test_end_to_end_training_writes_report_and_reloadable_calibrated_bundle(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    data = synthetic_datasets(500, 29, 30, 0.1)[RiskDomain.payment]
    settings = Settings(report_dir=tmp_path / "reports", model_dir=tmp_path / "models",
                        mlflow_uri="sqlite:///mlflow-test.db")
    previous_uri = mlflow.get_tracking_uri()
    try:
        report = run_experiment(data, 29, Costs(), settings, epochs=0, deployment_domain=RiskDomain.payment,
                                skip_models={"random_forest", "xgboost", "lightgbm", "isolation_forest"})
    finally:
        mlflow.set_tracking_uri(previous_uri)
    selected = report["selected"]
    assert selected == "logistic"
    assert report["metrics"][selected]["fixed_fpr_recall"][0]["target_fpr"] == 0.001
    assert "validation_f1_policy" in report["policy_diagnostics"][selected]
    assert (settings.report_dir / data.name / report["run_id"] / "curves.png").is_file()
    bundle = Bundle.load(settings.model_dir, RiskDomain.payment)
    expected = bundle.predictor.predict(data.frame.iloc[:1])[0]
    assert bundle.score(data.frame.iloc[0].to_dict()) == expected
