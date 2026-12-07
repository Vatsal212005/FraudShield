"""Build disposable, seeded serving bundles for CI when saved demo artifacts are absent."""

from pathlib import Path

import joblib
import numpy as np
from threadpoolctl import threadpool_limits

from fraudshield.evaluation import write_json
from fraudshield.features import FEATURE_SCHEMA, FEATURES
from fraudshield.models import CalibratedModel
from fraudshield.training import synthetic_datasets, train_tabular


def main() -> None:
    output = Path("data/ci-models")
    output.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        for index, (domain, dataset) in enumerate(synthetic_datasets(1000, 29, 50, .12).items()):
            boundary = int(len(dataset.frame) * .7)
            frame, labels = dataset.frame, np.asarray(dataset.labels)
            model = train_tabular("logistic", frame.iloc[:boundary], labels[:boundary], 29)
            calibration = CalibratedModel.fit(model, frame.iloc[boundary:], labels[boundary:])
            version = str(index+1) * 32
            joblib.dump({
                "domain": domain.value, "version": version, "schema": FEATURE_SCHEMA, "features": list(FEATURES[domain]),
                "name": "logistic", "predictor": calibration, "reference": frame.iloc[:50],
                "thresholds": {"review": .13, "block": .32}, "provenance": "fraudshield_synthetic",
            }, output / f"{domain.value}-{version}.joblib")
            write_json(output / f"{domain.value}.json", {"version": version})


if __name__ == "__main__":
    main()
