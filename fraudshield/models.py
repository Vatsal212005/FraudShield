from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def positive_probability(estimator: Any, values: Any, label: int = 1) -> NDArray:
    columns = np.flatnonzero(np.asarray(estimator.classes_) == label)
    if len(columns) != 1:
        raise ValueError(f"estimator must expose exactly one probability column for class {label}")
    return estimator.predict_proba(values)[:, columns[0]]


def rule_indicators(features: dict[str, float]) -> list[tuple[str, float]]:
    conditions = [
        ("Several recent attempts", features.get("count_1m", 0) >= 2, 0.25),
        ("Elevated recent transaction velocity", features.get("count_5m", 0) >= 3, 0.16),
        ("New device with account history", features.get("new_device", 0) and features.get("historical_mean_amount", 0), 0.10),
        ("Device seen on multiple accounts", features.get("other_accounts_on_device", 0) >= 2, 0.24),
        ("Amount above historical spending", features.get("amount_deviation", 0) >= 2.5, 0.22),
        ("Unusually small amount after recent attempts", features.get("amount_deviation", 0) < -0.85 and features.get("count_5m", 0), 0.27),
        ("Unfamiliar country", features.get("unusual_country", 0), 0.16),
        ("Rapid change in transaction location", features.get("distance_km", 0) > 1500 and 0 <= features.get("seconds_since_previous", -1) < 7200, 0.27),
        ("Recent failed attempts", features.get("failed_count_24h", 0) >= 2, 0.13),
        ("Wallet linked to historically known illicit entities", features.get("illicit_neighbor_share", 0) > 0.12, 0.27),
    ]
    return [(reason, weight) for reason, triggered, weight in conditions if triggered]


class Rules:
    def raw(self, frame: pd.DataFrame) -> NDArray:
        return np.array([
            min(0.995, 0.015 + sum(weight for _, weight in rule_indicators(row)))
            for row in frame.to_dict("records")
        ])


class BenchmarkRules:
    def __init__(self, recipe: tuple[tuple[str, str, float, float], ...]) -> None:
        self.recipe = recipe

    def raw(self, frame: pd.DataFrame) -> NDArray:
        score = np.full(len(frame), 0.015)
        for column, operator, cutoff, weight in self.recipe:
            values = frame[column].to_numpy()
            flagged = values >= cutoff if operator == "ge" else values <= cutoff
            score += weight * flagged
        return np.clip(score, 0, 0.995)


def build_estimator(name: str, seed: int, positive_weight: float) -> Any:
    impute = SimpleImputer(strategy="median", keep_empty_features=True).set_output(transform="pandas")
    if name == "logistic":
        return make_pipeline(impute, StandardScaler().set_output(transform="pandas"),
                             LogisticRegression(class_weight="balanced", max_iter=900, random_state=seed))
    if name == "random_forest":
        return make_pipeline(impute, RandomForestClassifier(
            n_estimators=100, min_samples_leaf=6, max_depth=14, n_jobs=1,
            class_weight="balanced_subsample", random_state=seed,
        ))
    if name == "isolation_forest":
        return make_pipeline(impute, IsolationForest(n_estimators=100, n_jobs=1, random_state=seed))
    if name == "xgboost":
        from xgboost import XGBClassifier

        return make_pipeline(impute, XGBClassifier(
            n_estimators=110, max_depth=4, learning_rate=0.1, subsample=0.82, colsample_bytree=0.85,
            n_jobs=1, tree_method="hist", random_state=seed, scale_pos_weight=positive_weight,
        ))
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return make_pipeline(impute, LGBMClassifier(
            n_estimators=110, num_leaves=18, learning_rate=0.075, verbosity=-1, n_jobs=1,
            random_state=seed, class_weight="balanced", deterministic=True, force_col_wise=True,
        ))
    raise ValueError(f"unknown estimator {name}")


@dataclass
class TabularModel:
    name: str
    estimator: Any

    def raw(self, frame: pd.DataFrame) -> NDArray:
        if self.name == "isolation_forest":
            return -self.estimator.score_samples(frame)
        probabilities = positive_probability(self.estimator, frame).clip(1e-7, 1 - 1e-7)
        return np.log(probabilities / (1 - probabilities))


@dataclass
class CalibratedModel:
    model: Any
    calibrator: LogisticRegression

    @classmethod
    def fit(cls, model: Any, features: Any, labels: NDArray) -> "CalibratedModel":
        scores = model.raw(features)
        calibrator = LogisticRegression().fit(scores.reshape(-1, 1), labels)
        return cls(model, calibrator)

    def predict(self, features: Any) -> NDArray:
        return positive_probability(self.calibrator, self.model.raw(features).reshape(-1, 1))
