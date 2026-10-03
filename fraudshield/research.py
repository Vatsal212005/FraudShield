"""Resumable, temporal benchmark experiments. Serving bundles are managed separately."""

import argparse
import gc
import hashlib
import json
import logging
import platform
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from threading import Event, Thread
from time import perf_counter
from typing import Any

import joblib
import mlflow
import numpy as np
import optuna
import pandas as pd
import psutil
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .config import Settings
from .evaluation import save_plots, write_json
from .models import positive_probability
from .policy import Costs, evaluate, fixed_fpr, optimize
from .research_charts import diagnostics_figures, review_capacity, tree_shap
from .research_features import DAY, SCHEMA, handbook_research, ieee_research, tx_research, wallet_research
from .training import measure_latency

logger = logging.getLogger(__name__)
ARCHIVED = {"ieee": "ieee_full", "handbook": "handbook_full", "elliptic_tx": "elliptic_tx",
            "elliptic_wallet": "elliptic_wallet"}
PROFILES = {"quick": (2, 40000, 2), "standard": (3, 140000, 4), "extended": (4, 250000, 12)}
ALGORITHMS = ("logistic", "random_forest", "xgboost", "lightgbm", "catboost")
PROTOCOL = "temporal-dev-v1"


@dataclass(frozen=True)
class Fold:
    train_start: int
    train_end: int
    validate_start: int
    validate_end: int


@dataclass
class AveragingClassifier:
    first: Any
    second: Any
    weight: float

    @property
    def classes_(self) -> tuple[int, int]:
        return (0, 1)

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        scores = self.weight * positive_probability(self.first, x) + (1-self.weight) * positive_probability(self.second, x)
        return np.column_stack((1-scores, scores))


def temporal_partitions(times: np.ndarray, holdout_time: int, embargo: int, folds: int,
                        rolling: bool = False) -> tuple[list[Fold], Fold, slice, slice]:
    """Keep equal times together and embargo outcomes not available by the next boundary."""
    if np.any(times[:-1] > times[1:]):
        raise ValueError("temporal inputs must be sorted")
    hold = int(np.searchsorted(times, holdout_time))
    if not 0 < hold < len(times):
        raise ValueError("observed comparison holdout must lie inside the data")
    dev_times = np.unique(times[:hold])
    if len(dev_times) < 12:
        raise ValueError("insufficient development time coverage")

    def boundary(fraction: float) -> int:
        position = min(int(hold * fraction), hold - 1)
        return int(np.searchsorted(times, times[position]))

    def earlier(position: int) -> int:
        return int(np.searchsorted(times, times[position] - embargo, side="left"))

    tune_end = boundary(0.64)
    calibration_end = boundary(0.82)
    cuts = [boundary(float(value)) for value in np.linspace(0.28, 0.64, folds + 1)]
    result = [
        Fold(boundary(max(0.0, start / hold - 0.28)) if rolling else 0, earlier(start), start, end)
        for start, end in zip(cuts[:-1], cuts[1:], strict=True)
    ]
    fit = Fold(0, earlier(tune_end), tune_end, earlier(calibration_end))
    policy = slice(calibration_end, earlier(hold))
    if any(not (0 <= f.train_start < f.train_end <= f.validate_start < f.validate_end) for f in (*result, fit)):
        raise ValueError("insufficient temporal coverage for requested embargo and folds")
    if policy.start >= policy.stop:
        raise ValueError("policy partition has no matured outcomes")
    return result, fit, policy, slice(hold, len(times))


def handbook_weekly(times: np.ndarray, stop: int, delay: int, count: int = 3) -> list[Fold]:
    """One-week fit and assessment blocks with the Handbook label delay between them."""
    end = int(times[stop])
    week = 7 * DAY
    result = []
    for week_index in range(count, 0, -1):
        first = end - week_index * week
        last_fit = first - delay
        cuts = np.searchsorted(times, [last_fit-week, last_fit, first, first+week])
        result.append(Fold(*map(int, cuts)))
    if any(not fold.train_start < fold.train_end <= fold.validate_start < fold.validate_end for fold in result):
        raise ValueError("Handbook weekly diagnostic requires three complete development weeks")
    return result


def memory_check(limit: float, log: list[dict], stage: str) -> None:
    vm = psutil.virtual_memory()
    log.append({"stage": stage, "used_percent": vm.percent, "available_gib": vm.available / 2**30,
                "rss_gib": psutil.Process().memory_info().rss / 2**30})
    if vm.percent >= limit:
        raise MemoryError(f"system RAM utilization {vm.percent:.1f}% reached the {limit:.1f}% guard at {stage}; rerun to resume")


@contextmanager
def monitor_memory(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stopped = Event()

    def sample() -> None:
        process = psutil.Process()
        with path.open("a", encoding="utf-8") as handle:
            while not stopped.is_set():
                vm = psutil.virtual_memory()
                handle.write(json.dumps({"counter_seconds": perf_counter(), "used_percent": vm.percent,
                                         "available_gib": vm.available / 2**30,
                                         "process_rss_gib": process.memory_info().rss / 2**30}) + "\n")
                handle.flush()
                stopped.wait(2)

    thread = Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join(3)


def source_paths(name: str, path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if name == "handbook":
        return sorted(path.rglob("*.pkl"))
    if name == "ieee":
        return sorted(item for item in path.rglob("*.csv") if item.name in {"train_transaction.csv", "train_identity.csv"})
    wanted = {"txs_features.csv", "txs_classes.csv", "AddrTx_edgelist.csv", "TxAddr_edgelist.csv"}
    wanted |= {"txs_edgelist.csv"} if name == "elliptic_tx" else {"wallets_features.csv", "wallets_classes.csv"}
    return sorted(item for item in path.rglob("*.csv") if item.name in wanted)


def digest_sources(name: str, root: Path) -> str:
    sources = source_paths(name, root)
    if not sources:
        raise FileNotFoundError(root)
    digest = hashlib.sha256()
    for path in sources:
        digest.update(path.name.encode())
        digest.update(path.stat().st_size.to_bytes(8, "little"))
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(2**20), b""):
                digest.update(block)
    return digest.hexdigest()


def prepare(name: str, path: Path, cache: Path, delay: int, fingerprint: str) -> tuple:
    directory = cache / f"{name}-{SCHEMA}-{fingerprint[:16]}-{delay}"
    directory.mkdir(parents=True, exist_ok=True)
    meta_file, parquet = directory / "schema.json", directory / "features.parquet"
    if meta_file.is_file() and parquet.is_file():
        metadata = json.loads(meta_file.read_text(encoding="utf-8"))
        return pd.read_parquet(parquet), metadata
    if name == "handbook":
        dataset = handbook_research(path, delay)
    else:
        dataset = {"ieee": ieee_research, "elliptic_tx": tx_research, "elliptic_wallet": wallet_research}[name](path)
    metadata = {"families": dataset.families, "inventory": dataset.source, "fingerprint": fingerprint}
    temporary = directory / "features.tmp"
    dataset.frame.to_parquet(temporary, index=False, compression="zstd", row_group_size=65_536)
    temporary.replace(parquet)
    write_json(meta_file, metadata)
    return dataset.frame, metadata


def algorithm(name: str, seed: int, params: dict, weight: float) -> Any:
    if name == "logistic":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             StandardScaler(), LogisticRegression(
                                 C=params.get("reg", 0.2), class_weight={0: 1, 1: weight},
                                 max_iter=180, random_state=seed,
                             ))
    if name == "random_forest":
        return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                             RandomForestClassifier(
                                 n_estimators=params.get("trees", 75), max_depth=params.get("depth", 9),
                                 min_samples_leaf=params.get("leaf", 12), class_weight={0: 1, 1: weight},
                                 max_features=params.get("cols", 0.8), max_samples=params.get("rows"),
                                 n_jobs=1, random_state=seed,
                             ))
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(n_estimators=params.get("trees", 105), learning_rate=params.get("rate", .075),
                             max_depth=params.get("depth", 5), min_child_weight=params.get("leaf", 5),
                             colsample_bytree=params.get("cols", .85), subsample=params.get("rows", .85),
                             reg_alpha=params.get("alpha", 0), reg_lambda=params.get("reg", 2),
                             scale_pos_weight=weight, max_bin=128, tree_method="hist", n_jobs=1, random_state=seed)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(n_estimators=params.get("trees", 105), learning_rate=params.get("rate", .075),
                              num_leaves=params.get("leaves", 24), min_child_samples=params.get("leaf", 25),
                              colsample_bytree=params.get("cols", .85), subsample=params.get("rows", .85),
                              subsample_freq=1, reg_alpha=params.get("alpha", 0), reg_lambda=params.get("reg", 2),
                              class_weight={0: 1, 1: weight}, max_bin=127, verbosity=-1, n_jobs=1,
                              deterministic=True, force_col_wise=True, random_state=seed)
    from catboost import CatBoostClassifier

    return CatBoostClassifier(iterations=params.get("trees", 105), learning_rate=params.get("rate", .075),
                              depth=params.get("depth", 5), l2_leaf_reg=params.get("reg", 4),
                              rsm=params.get("cols", .85), subsample=params.get("rows", .85),
                              bootstrap_type="Bernoulli", class_weights=[1, weight],
                              border_count=96, thread_count=1, random_seed=seed,
                              verbose=False, allow_writing_files=False)


def fit_model(x: pd.DataFrame, y: np.ndarray, f: Fold, columns: list[str], name: str,
              params: dict, seed: int, cap: int, times: np.ndarray | None = None) -> Any:
    if name == "weighted_average":
        first, second = params["members"]
        return AveragingClassifier(fit_model(x, y, f, columns, first, {}, seed, cap, times),
                                   fit_model(x, y, f, columns, second, {}, seed, cap, times), params["weight"])
    indices = np.arange(f.train_start, f.train_end)
    if len(indices) > cap:
        indices = indices[np.linspace(0, len(indices) - 1, cap, dtype=int)]
    rng = np.random.default_rng(seed)
    weighting = params.get("imbalance", "mild")
    positives, negatives = indices[y[indices] == 1], indices[y[indices] == 0]
    if not len(positives) or not len(negatives):
        raise ValueError("training fold has only one class after deterministic sampling")
    early = None
    if times is not None and params.get("early_stop") and name in {"lightgbm", "xgboost", "catboost"}:
        pivot = times[indices[int(len(indices)*.84)]]
        inner, tail = indices[times[indices] < pivot], indices[times[indices] >= pivot]
        if len(tail) >= 30 and len(np.unique(y[inner])) == len(np.unique(y[tail])) == 2:
            early = (x.iloc[tail].loc[:, columns], y[tail])
            indices = inner
            positives, negatives = indices[y[indices] == 1], indices[y[indices] == 0]
    if weighting == "under":
        indices = np.sort(np.r_[positives, rng.choice(negatives, min(len(negatives), 12*len(positives)), replace=False)])
    elif weighting == "over":
        extra = min(len(negatives)//8, 4*len(positives)) - len(positives)
        if extra > 0:
            indices = np.sort(np.r_[indices, rng.choice(positives, extra)])
    ratio = len(negatives) / len(positives)
    weight = ratio if weighting == "inverse" else min(ratio**.5, 5.0) if weighting == "mild" else 1.0
    # Dense, high-cardinality payment matrices make wide split searches expensive.
    # Feature and row subsampling keep forest comparisons practical on one core.
    forest_budget = {"trees": 45, "cols": .23, "depth": 7, "rows": .6} if name == "random_forest" and len(columns) > 40 else {}
    model = algorithm(name, seed, forest_budget | params, weight)
    selected = x.iloc[indices].loc[:, columns]
    if early is None:
        model.fit(selected, y[indices])
    elif name == "lightgbm":
        from lightgbm import early_stopping

        model.fit(selected, y[indices], eval_set=[early], callbacks=[early_stopping(12, verbose=False)])
    elif name == "xgboost":
        model.set_params(early_stopping_rounds=12)
        model.fit(selected, y[indices], eval_set=[early], verbose=False)
    else:
        model.fit(selected, y[indices], eval_set=early, early_stopping_rounds=12)
    return model


def rank_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    fpr, recall, _ = roc_curve(y, pred)
    ap = float(average_precision_score(y, pred))
    return {"ap": ap, "roc_auc": float(roc_auc_score(y, pred)), "prevalence": float(y.mean()),
            "lift": ap / float(y.mean()), "recall_at_fpr_01": float(recall[fpr <= .01].max())}


def walk_score(x: pd.DataFrame, y: np.ndarray, folds: list[Fold], name: str, cols: list[str], params: dict,
               seed: int, cap: int, log: list[dict], ram: float, times: np.ndarray) -> dict:
    scores = []
    started = perf_counter()
    for number, fold in enumerate(folds):
        memory_check(ram, log, f"{name}:fold-{number+1}")
        fitted = fit_model(x, y, fold, cols, name, params, seed, cap, times)
        check = slice(fold.validate_start, fold.validate_end)
        if len(np.unique(y[check])) != 2:
            raise ValueError("validation fold contains only one class")
        probabilities = positive_probability(fitted, x.iloc[check].loc[:, cols])
        scores.append(rank_metrics(y[check], probabilities))
        del fitted, probabilities
        gc.collect()
    ap = np.asarray([row["ap"] for row in scores])
    low_fpr = float(np.mean([row["recall_at_fpr_01"] for row in scores]))
    return {"ap": float(ap.mean()), "ap_std": float(ap.std()), "recall_at_fpr_01": low_fpr,
            "objective": float(ap.mean() - .15*ap.std() + .02*low_fpr),
            "folds": scores, "duration_seconds": perf_counter()-started}


def calibration_errors(y: np.ndarray, p: np.ndarray) -> dict:
    memberships = np.minimum((p*10).astype(int), 9)
    ece = sum(abs(p[i].mean()-y[i].mean()) * i.sum() / len(y)
              for bin_id in range(10) if (i := memberships == bin_id).any())
    return {"brier": float(brier_score_loss(y, p)), "log_loss": float(log_loss(y, p, labels=[0, 1])),
            "ece": float(ece)}


def adjust(calibrator: Any, uncalibrated: np.ndarray) -> np.ndarray:
    if calibrator is None:
        return uncalibrated
    if isinstance(calibrator, IsotonicRegression):
        return calibrator.predict(uncalibrated)
    raw = np.clip(uncalibrated, 1e-7, 1-1e-7)
    return positive_probability(calibrator, np.log(raw/(1-raw)).reshape(-1, 1))


def fit_calibrator(name: str, p: np.ndarray, y: np.ndarray) -> Any:
    if name == "uncalibrated":
        return None
    if name == "isotonic":
        return IsotonicRegression(out_of_bounds="clip").fit(p, y)
    raw = np.clip(p, 1e-7, 1-1e-7)
    return LogisticRegression(C=1.0).fit(np.log(raw/(1-raw)).reshape(-1, 1), y)


def audit_features(x: pd.DataFrame, y: np.ndarray, times: np.ndarray, slices: dict[str, slice]) -> dict:
    output = {}
    sample = x.iloc[slices["fit"]].iloc[::max(1, (slices["fit"].stop-slices["fit"].start)//30000)]
    corr = sample.corr()
    correlations = [
        [str(corr.index[row]), str(corr.columns[col]), float(corr.iat[row, col])]
        for row, col in zip(*np.where(np.triu(np.abs(corr.to_numpy()) >= .96, k=1)), strict=True)
    ]
    for name, cut in slices.items():
        part = x.iloc[cut]
        part_y = y[cut]
        sampled = part.iloc[::max(1, len(part)//30000)]
        count = sampled.nunique()
        output[name] = {
            "rows": len(part), "positives": int(part_y.sum()), "prevalence": float(part_y.mean()),
            "first_time": int(times[cut][0]), "last_time": int(times[cut][-1]),
            "missing_share": part.isna().mean().to_dict(), "sample_distinct": count.to_dict(),
            "constant_columns": count.index[count <= 1].tolist(),
            "near_constant_columns": [column for column in sampled
                                      if sampled[column].value_counts(normalize=True, dropna=False).iloc[0] >= .995],
            "median": {column: float(median) if np.isfinite(median) else None
                       for column, median in sampled.median().items()},
            "p05": {column: float(value) if np.isfinite(value) else None
                    for column, value in sampled.quantile(.05).items()},
            "p95": {column: float(value) if np.isfinite(value) else None
                    for column, value in sampled.quantile(.95).items()},
        }
    return {"splits": output, "development_correlations": correlations}


def performance_by(group: np.ndarray, y: np.ndarray, scores: np.ndarray) -> dict:
    result = {}
    for key in pd.unique(group):
        mask = group == key
        if mask.sum() and len(np.unique(y[mask])) == 2:
            result[str(key)] = {"n": int(mask.sum()), **rank_metrics(y[mask], scores[mask]),
                                **calibration_errors(y[mask], scores[mask])}
    return result


def workload_policies(times: np.ndarray, entities: np.ndarray | None, y: np.ndarray, p: np.ndarray,
                      amount: np.ndarray | None, fixed: float, raw: np.ndarray, raw_cut: float) -> dict:
    group = times // DAY
    views = {key: np.zeros(len(y), dtype=bool)
             for key in ("daily_top_k_transactions", "daily_top_k_unique_entities", "prior_day_threshold")}
    views.update({"fixed_probability": p >= fixed, "fixed_uncalibrated": raw >= raw_cut})
    view = pd.Series(group)
    last = fixed
    daily = []
    card_discovery = []
    for key, indices in view.groupby(view, sort=True).indices.items():
        order = indices[np.argsort(-p[indices], kind="stable")]
        cap = min(50, len(order))
        views["daily_top_k_transactions"][order[:cap]] = True
        if entities is not None:
            first = ~pd.Series(entities[order]).duplicated().to_numpy()
            representatives = order[first][:cap]
            views["daily_top_k_unique_entities"][representatives] = True
            # A reviewed card is a true discovery if any of its transactions
            # in the completed day was fraudulent, independently of the representative.
            flagged = np.isin(entities[indices], entities[representatives])
            fraudulent = y[indices] == 1
            card_discovery.append({
                "reviewed": len(representatives),
                "positive_cards": int(len(np.unique(entities[indices[fraudulent]]))),
                "detected_cards": int(len(np.unique(entities[indices[flagged & fraudulent]]))),
                "fraud_transactions": int((flagged & fraudulent).sum()),
                "detected_amount": float((amount[indices]*fraudulent*flagged).sum()) if amount is not None else 0,
            })
        views["prior_day_threshold"][indices] = p[indices] >= last
        last = float(np.quantile(p[indices], .92))
        daily.append({"day": int(key), **{name: int(selected[indices].sum()) for name, selected in views.items()}})
    result = {
        "policies": {
            name: {"reviewed": int(selected.sum()), "precision": float(y[selected].mean()) if selected.any() else 0,
                   "recall": float(y[selected].sum() / y.sum()), "review_share": float(selected.mean()),
                   "fpr": float(selected[y == 0].mean()),
                   "amount_recall": float((amount * y * selected).sum()/(amount*y).sum()) if amount is not None else None,
                   "daily_workload_std": float(np.std([row[name] for row in daily]))}
            for name, selected in views.items()
        },
        "daily": daily,
        "protocol": "daily top-K uses completed batches; prior-day threshold uses only earlier scores",
    }
    daily_precision = float(np.mean([float(y[views["daily_top_k_transactions"] & (group == day)].mean())
                                     for day in pd.unique(group)]))
    result["policies"]["daily_top_k_transactions"]["mean_daily_precision"] = daily_precision
    if card_discovery:
        totals = pd.DataFrame(card_discovery).sum()
        result["policies"]["daily_top_k_unique_entities"].update(
            precision=float(totals["detected_cards"] / totals["reviewed"]),
            recall=float(totals["detected_cards"] / totals["positive_cards"]),
            mean_daily_card_precision=float(np.mean([item["detected_cards"]/item["reviewed"] for item in card_discovery])),
            fraud_transaction_recall=float(totals["fraud_transactions"] / y.sum()),
            amount_recall=float(totals["detected_amount"] / (amount*y).sum()) if amount is not None else None,
        )
    else:
        del result["policies"]["daily_top_k_unique_entities"]
    return result


def baseline(name: str) -> dict:
    for folder in (Path("reports/reference"), Path("data/research/history")):
        path = folder / ARCHIVED[name] / "metrics.json"
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if "benchmark_protocol" not in record:
                return record
    raise FileNotFoundError(f"missing immutable observed split for {name}")


def search_space(trial: optuna.Trial, name: str) -> dict:
    params = {
        "trees": trial.suggest_int("trees", 65, 175, step=5),
        "depth": trial.suggest_int("depth", 3, 8),
        "rate": trial.suggest_float("rate", .035, .16, log=True),
        "leaves": trial.suggest_int("leaves", 12, 38),
        "leaf": trial.suggest_int("leaf", 5, 38),
        "rows": trial.suggest_float("rows", .68, 1.0),
        "cols": trial.suggest_float("cols", .65, 1.0),
        "reg": trial.suggest_float("reg", .25 if name != "logistic" else .002, 10, log=True),
        "alpha": trial.suggest_float("alpha", .001, 2, log=True),
        "imbalance": trial.suggest_categorical("imbalance", ["none", "mild", "inverse", "under", "over"]),
        "early_stop": trial.suggest_categorical("early_stop", [False, True]),
    }
    return params


def available_sets(name: str, groups: dict[str, list[str]]) -> dict[str, list[str]]:
    full = [item for columns in groups.values() for item in columns]
    sets = {"combined": full}
    if name == "ieee":
        selections = {"core": ("core",), "raw": ("core", "raw"),
                      "identity_device": ("core", "raw", "identity_device"),
                      "entity": ("core", "raw", "entity"), "temporal": ("core", "temporal")}
    elif name == "elliptic_tx":
        selections = {"local": ("local",), "causal_graph": ("local", "graph"),
                      "participant_history": ("local", "participant_history")}
    else:
        selections = {"core": (next(iter(groups)),), **{
            f"without_{family}": tuple(key for key in groups if key != family)
            for family in list(groups)[1:]
        }}
    sets.update({key: [feature for family in families for feature in groups[family]]
                 for key, families in selections.items()})
    return sets


def check_ensembles(x: pd.DataFrame, y: np.ndarray, folds: list[Fold], cols: list[str],
                    members: list[str], seed: int, cap: int, ram: float, log: list[dict]) -> dict:
    oof: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    for index, f in enumerate(folds):
        cut = slice(f.validate_start, f.validate_end)
        val = x.iloc[cut].loc[:, cols]
        predictions = []
        for member in members:
            memory_check(ram, log, f"ensemble:{index+1}:{member}")
            fit = fit_model(x, y, f, cols, member, {}, seed, cap)
            predictions.append(positive_probability(fit, val))
            del fit
        oof.append(np.column_stack(predictions))
        targets.append(y[cut])
    baseline = [rank_metrics(target, matrix[:, 0]) for target, matrix in zip(targets, oof, strict=True)]
    means = float(np.mean([row["ap"] for row in baseline]))
    averages = {}
    for weight in (.25, .50, .75):
        values = [rank_metrics(target, matrix @ np.array([weight, 1-weight]))
                  for target, matrix in zip(targets, oof, strict=True)]
        ap = np.asarray([row["ap"] for row in values])
        recall = float(np.mean([row["recall_at_fpr_01"] for row in values]))
        averages[str(weight)] = {"ap": float(ap.mean()), "ap_std": float(ap.std()), "recall_at_fpr_01": recall,
                                 "objective": float(ap.mean() - .15*ap.std() + .02*recall), "folds": values,
                                 "stable_gain": bool(ap.mean() >= means + .005 and
                                                     np.all(ap >= [row["ap"]-.015 for row in baseline]))}
    stack = []
    for index in range(1, len(folds)):
        actual, previous = np.concatenate(targets[:index]), np.vstack(oof[:index])
        meta = LogisticRegression().fit(previous, actual)
        score = rank_metrics(targets[index], positive_probability(meta, oof[index]))
        stack.append(score | {"single_model_ap": baseline[index]["ap"]})
    return {"members": members, "single_model_ap": means, "averages": averages, "chronological_stacking": stack}


def experiments(args: argparse.Namespace) -> None:
    settings = Settings()
    name = args.dataset.replace("-", "_")
    old = baseline(name)
    holdout_time = int(old["split"]["test"]["first_time"])
    log: list[dict] = []
    memory_check(args.ram_limit, log, "input")
    fingerprint = digest_sources(name, args.input)
    delay = args.label_delay_days*DAY if name == "handbook" else 0
    source, metadata = prepare(name, args.input, args.cache, delay, fingerprint)
    memory_check(args.ram_limit, log, "prepared")
    n_folds, cap, trials = PROFILES[args.profile]
    if name == "handbook" and args.profile == "standard":
        cap = 90000
    times, y = source["_time"].to_numpy(), source["_label"].to_numpy()
    x = source[[column for column in source if not column.startswith("_")]]
    hold_index = int(np.searchsorted(times, holdout_time))
    if (len(y)-hold_index != old["split"]["test"]["n"] or
            int(y[hold_index:].sum()) != old["split"]["test"]["positives"]):
        raise ValueError("retrospective evaluation rows or class counts diverge from immutable observations")
    walk, fit, policy, holdout = temporal_partitions(times, holdout_time, delay, n_folds, args.rolling)
    sets = available_sets(name, metadata["families"])
    settings_dict = {"schema": SCHEMA, "protocol": PROTOCOL, "fingerprint": fingerprint, "profile": args.profile,
                     "seed": args.seed, "delay": delay, "cap": cap, "folds": [asdict(item) for item in walk],
                     "fit": asdict(fit), "policy": [policy.start, policy.stop], "holdout_time": holdout_time,
                     "columns": sets["combined"], "costs": asdict(Costs())}
    study_id = hashlib.sha256(json.dumps(settings_dict, sort_keys=True).encode()).hexdigest()[:18]
    output = args.cache / study_id
    output.mkdir(parents=True, exist_ok=True)
    comparison_file = output / "development.json"
    comparison = json.loads(comparison_file.read_text(encoding="utf-8")) if comparison_file.exists() else {}
    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment(f"{name}_temporal")
    cursor = output / "run.json"
    run_settings = ({"run_id": json.loads(cursor.read_text())["run_id"]} if cursor.is_file()
                    else {"run_name": f"{name}-{args.profile}-{study_id}"})
    with mlflow.start_run(**run_settings) as run:
        run_id = run.info.run_id
        write_json(cursor, {"run_id": run_id})
        write_json(output / "configuration.json", {**settings_dict, **metadata})
        mlflow.log_artifact(str(output / "configuration.json"))
        mlflow.log_params({"seed": args.seed, "dataset_fingerprint": fingerprint, "feature_schema": SCHEMA,
                           "profile": args.profile, "protocol": PROTOCOL, "delay": delay, "fit_cap": cap,
                           **{package: version(package) for package in ("scikit-learn", "lightgbm", "catboost",
                                                                        "optuna", "pandas", "numpy")}})

        def checkpoint(label: str, model: str, group: str, params: dict) -> dict:
            if label not in comparison:
                result = walk_score(x, y, walk, model, sets[group], params, args.seed, cap, log, args.ram_limit, times)
                value = result | {"algorithm": model, "feature_set": group, "parameters": params}
                comparison[label] = value
                write_json(comparison_file, comparison)
                with mlflow.start_run(run_name=label, nested=True):
                    mlflow.log_params({"algorithm": model, "feature_set": group, **params})
                    mlflow.log_metrics({key: value[key] for key in ("ap", "ap_std", "objective", "duration_seconds")})
                logger.info("%s %s development AP %.4f", name, label, result["ap"])
            return comparison[label]

        for model in ALGORITHMS:
            checkpoint(model, model, "combined", {})
        for feature_set in sets:
            if feature_set != "combined":
                checkpoint(f"features_{feature_set}", "lightgbm", feature_set, {})
        best_algorithm = max(ALGORITHMS, key=lambda model: comparison[model]["objective"])
        best_feature_set = max(
            ("combined", *(group for group in sets if group != "combined")),
            key=lambda key: comparison["lightgbm" if key == "combined" else f"features_{key}"]["objective"],
        )
        for method in ("none", "inverse", "under", "over"):
            checkpoint(f"imbalance_{method}", best_algorithm, best_feature_set, {"imbalance": method})
        storage = f"sqlite:///{(output / 'optuna.sqlite').resolve().as_posix()}"
        study = optuna.create_study(study_name=study_id, direction="maximize", storage=storage,
                                    sampler=optuna.samplers.TPESampler(seed=args.seed), load_if_exists=True)

        def objective(trial: optuna.Trial) -> float:
            model = trial.suggest_categorical("algorithm", [best_algorithm, "lightgbm"] if best_algorithm != "lightgbm"
                                             else ["lightgbm", "xgboost"])
            return checkpoint(f"trial_{trial.number}", model, best_feature_set, search_space(trial, model))["objective"]

        complete = sum(trial.state == optuna.trial.TrialState.COMPLETE for trial in study.trials)
        if complete < trials:
            study.optimize(objective, n_trials=trials-complete, n_jobs=1)
        if name == "ieee":
            ensemble_file = output / "ensemble.json"
            if ensemble_file.exists():
                investigation = json.loads(ensemble_file.read_text(encoding="utf-8"))
            else:
                members = sorted(ALGORITHMS, key=lambda model: comparison[model]["objective"], reverse=True)[:2]
                investigation = check_ensembles(x, y, walk, sets[best_feature_set], members, args.seed, cap,
                                                args.ram_limit, log)
                write_json(ensemble_file, investigation)
            for weight, result in investigation["averages"].items():
                if result["stable_gain"]:
                    comparison[f"average_{weight}"] = result | {
                        "algorithm": "weighted_average", "feature_set": best_feature_set,
                        "parameters": {"members": investigation["members"], "weight": float(weight)},
                    }
            write_json(comparison_file, comparison)
            mlflow.log_artifact(str(ensemble_file))
        if name == "handbook":
            weekly_file = output / "handbook-weekly.json"
            if not weekly_file.exists():
                weekly = handbook_weekly(times, fit.validate_start, delay)
                inputs = (x, y, weekly)
                findings = {candidate: walk_score(*inputs, candidate, sets["combined"], {}, args.seed, cap,
                                                 log, args.ram_limit, times)
                            for candidate in ("logistic", "random_forest")}
                write_json(weekly_file, {"folds": [asdict(fold) for fold in weekly], "metrics": findings})
            mlflow.log_artifact(str(weekly_file))
        mlflow.log_artifact(str(comparison_file))
        winning = max(comparison, key=lambda key: comparison[key]["objective"])
        winner = comparison[winning]
        if not args.finalize:
            print(json.dumps({"dataset": name, "run_id": run_id, "selection": winning,
                              "development_ap": winner["ap"], "checkpoint": str(output)}, indent=2))
            return
        finalize(args, name, settings, run_id, output, source, metadata, x, y, times, fit, policy, holdout,
                 walk, sets, comparison, winning, log, old, study_id)


def finalize(args: argparse.Namespace, name: str, settings: Settings, run_id: str, output: Path, source: pd.DataFrame,
             metadata: dict, x: pd.DataFrame, y: np.ndarray, times: np.ndarray, fit: Fold, policy: slice, holdout: slice,
             walk: list[Fold], sets: dict, comparison: dict, winning: str, log: list[dict], old: dict, study_id: str) -> None:
    report_root = settings.report_dir / name
    report_dir = report_root / run_id
    report_dir.mkdir(parents=True, exist_ok=True)
    lock = args.cache / f"{name}-{metadata['fingerprint'][:16]}-retrospective.json"
    if lock.exists() and json.loads(lock.read_text())["study"] != study_id:
        raise ValueError("this previously observed holdout already has a frozen benchmark evaluation")
    existing = report_dir / "metrics.json"
    if existing.exists():
        if name == "elliptic_wallet":
            write_json(report_root / "latest.json", json.loads(existing.read_text(encoding="utf-8")))
        print(f"Reused frozen report {existing}")
        return
    raw_fit = perf_counter()
    memory_check(args.ram_limit, log, "final fit")
    candidate = comparison[winning]
    estimator = candidate["algorithm"]
    columns = sets[candidate["feature_set"]]
    cap = 90000 if name == "handbook" and args.profile == "standard" else PROFILES[args.profile][1]
    bundle = output / "frozen.joblib"
    if bundle.exists():
        frozen = joblib.load(bundle)
        model, calibrator = frozen["model"], frozen["calibrator"]
        calibration_name, calibration = frozen["calibration_name"], frozen["calibration"]
    else:
        model = fit_model(x, y, fit, columns, estimator, candidate["parameters"], args.seed, cap, times)
        cal = slice(fit.validate_start, fit.validate_end)
        cal_raw = positive_probability(model, x.iloc[cal].loc[:, columns])
        cal_y = y[cal]
        mid = len(cal_y)//2
        mid = int(np.searchsorted(times[cal], times[cal][mid], side="left"))
        gap = args.label_delay_days*DAY if name == "handbook" else 0
        inner_end = int(np.searchsorted(times[cal], times[cal][mid] - gap, side="left"))
        calibration = {}
        for method in ("uncalibrated", "platt", "isotonic"):
            if len(set(cal_y[:inner_end])) == len(set(cal_y[mid:])) == 2:
                reference = fit_calibrator(method, cal_raw[:inner_end], cal_y[:inner_end])
                calibration[method] = calibration_errors(cal_y[mid:], adjust(reference, cal_raw[mid:]))
        calibration_name = min(calibration, key=lambda method: calibration[method]["log_loss"]) if calibration else "uncalibrated"
        calibrator = fit_calibrator(calibration_name, cal_raw, cal_y)
        frozen = {"model": model, "calibrator": calibrator, "features": columns, "training_seconds": perf_counter()-raw_fit,
                  "source_fingerprint": metadata["fingerprint"], "calibration_name": calibration_name,
                  "calibration": calibration, "schema": SCHEMA, "candidate": winning}
        temporary = output / "frozen.tmp"
        joblib.dump(frozen, temporary, compress=3)
        temporary.replace(bundle)
    costs = Costs()
    amount = source["_amount"].to_numpy(dtype=float) if "_amount" in source else None
    proxy_amounts = amount if amount is not None else np.full(len(y), costs.missing_amount_proxy)
    policy_raw = positive_probability(model, x.iloc[policy].loc[:, columns])
    policy_scores = adjust(calibrator, policy_raw)
    thresholds, grid = optimize(y[policy], proxy_amounts[policy], policy_scores, costs)
    write_json(output / "frozen-policy.json", {
        "candidate": winning, "calibration": calibration_name, "thresholds": thresholds.model_dump(),
    })
    write_json(lock, {"study": study_id, "run_id": run_id, "cutoff": int(times[holdout][0])})
    pd.DataFrame(grid).to_csv(report_dir / "thresholds.csv", index=False)
    memory_check(args.ram_limit, log, "retrospective scoring")
    predictions_file = output / "retrospective.parquet"
    if predictions_file.exists():
        hold_raw = pd.read_parquet(predictions_file, columns=["raw"])["raw"].to_numpy()
    else:
        hold_raw = positive_probability(model, x.iloc[holdout].loc[:, columns])
        pending = output / "retrospective.tmp"
        pd.DataFrame({"raw": hold_raw}).to_parquet(pending, index=False)
        pending.replace(predictions_file)
    scores = adjust(calibrator, hold_raw)
    held_y = y[holdout]
    latency = measure_latency(lambda features: adjust(calibrator, positive_probability(model, features)),
                              x.iloc[holdout].loc[:, columns])
    result = evaluate(held_y, amount[holdout] if amount is not None else None,
                      scores, thresholds, costs, latency, True)
    result.update(thresholds=thresholds.model_dump(), validation_cost=grid[0]["estimated_loss"],
                  validation_pr_auc=float(average_precision_score(y[policy], policy_scores)),
                  fixed_fpr_recall=fixed_fpr(y[policy], policy_scores, held_y, scores),
                  **calibration_errors(held_y, scores))
    result["prevalence"] = held_y.mean()
    result["ap_lift"] = result["pr_auc"] / held_y.mean()
    result["class_score_quantiles"] = {
        str(label): np.quantile(scores[held_y == label], [.05, .25, .5, .75, .95]).tolist() for label in (0, 1)
    }
    result.update(review_capacity(held_y, scores))
    period = times[holdout] if name.startswith("elliptic") else times[holdout] // (7 * DAY)
    breakdown = {"time": performance_by(period, held_y, scores),
                 "segment": performance_by(source["_segment"].iloc[holdout].fillna("missing").astype(str).to_numpy(), held_y, scores)}
    audit = audit_features(x, y, times, {"fit": slice(fit.train_start, fit.train_end),
                                        "calibration": slice(fit.validate_start, fit.validate_end),
                                        "policy": policy, "test": holdout})
    audit.update(breakdown=breakdown, inventory=metadata["inventory"], memory=log)
    policy_flags = policy_scores >= thresholds.review
    audit["score_drift"] = {
        "policy": {str(label): np.quantile(policy_scores[y[policy] == label], [.05, .25, .5, .75, .95]).tolist()
                   for label in (0, 1)},
        "test": result["class_score_quantiles"],
        "policy_calibration": calibration_errors(y[policy], policy_scores),
        "holdout_calibration": calibration_errors(held_y, scores),
        "policy_flagged_rate": float(policy_flags.mean()),
        "holdout_flagged_rate": float((scores >= thresholds.review).mean()),
    }
    if name.startswith("elliptic"):
        cohorts = pd.DataFrame({"time": times, "label": y}).groupby("time")["label"].agg(["size", "sum"])
        audit["step_class_counts"] = {str(item.Index): {"labeled": int(item.size), "illicit": int(item.sum)}
                                       for item in cohorts.itertuples()}
    classified = scores >= thresholds.review
    evidence = pd.DataFrame({"time": times[holdout], "label": held_y, "probability": scores,
                             "segment": source["_segment"].iloc[holdout].fillna("missing").astype(str).to_numpy()})
    examples = pd.concat([evidence.loc[condition].sort_values("probability", ascending=ascending).head(8)
                          .assign(kind=key)
                          for key, condition, ascending in (
                              ("true_positive", classified & (held_y == 1), False),
                              ("false_positive", classified & (held_y == 0), False),
                              ("false_negative", ~classified & (held_y == 1), True),
                          )], ignore_index=True)
    examples.to_csv(report_dir / "error_examples.csv", index=False)
    policies = {}
    if name == "handbook":
        raw_threshold, _ = optimize(y[policy], proxy_amounts[policy], policy_raw, costs)
        policies = workload_policies(times[holdout], source["_entity"].iloc[holdout].to_numpy(),
                                     held_y, scores, amount[holdout], thresholds.review, hold_raw, raw_threshold.review)
        pd.DataFrame(policies["daily"]).to_csv(report_dir / "review_workload.csv", index=False)
    importance = pd.Series(0.0, index=columns, dtype=float)
    def coefficients(fitted: Any) -> np.ndarray:
        core = fitted.steps[-1][1] if hasattr(fitted, "steps") else fitted
        if hasattr(core, "feature_importances_"):
            return core.feature_importances_
        if hasattr(core, "coef_"):
            return np.abs(core.coef_).ravel()
        return np.zeros(len(columns))

    if isinstance(model, AveragingClassifier):
        parts = [coefficients(member) for member in (model.first, model.second)]
        importance[:] = sum(weight * part / max(part.sum(), 1e-12)
                            for weight, part in zip((model.weight, 1-model.weight), parts, strict=True))
    else:
        importance[:] = coefficients(model)
    report = {
        "dataset": name, "provenance": old["provenance"], "target": old["target"], "run_id": run_id, "seed": args.seed,
        "selected": estimator, "metrics": {estimator: result}, "cost_assumptions": asdict(costs),
        "benchmark_protocol": "previously_observed_retrospective_holdout", "prospective_selection": PROTOCOL,
        "features": columns, "feature_schema": SCHEMA, "parameters": candidate["parameters"],
        "development_comparison": comparison, "selection_candidate": winning, "calibration": calibration,
        "calibration_selected": calibration_name, "total_rows": len(y), "total_positives": int(y.sum()),
        "prevalence": float(y.mean()), "training_seconds": frozen["training_seconds"],
        "environment": {"platform": platform.platform(), "cpu_threads": 1, "python": platform.python_version()},
        "split": {name: {key: audit["splits"][part][key] for key in ("positives", "first_time", "last_time")} |
                        {"n": audit["splits"][part]["rows"]}
                  for name, part in (("train", "fit"), ("calibration", "calibration"),
                                     ("policy_validation", "policy"), ("test", "test"))},
        "folds": [asdict(item) for item in walk],
        "ablations": [{"feature_set": value["feature_set"], "development_ap": value["ap"], "ap_std": value["ap_std"]}
                      for key, value in comparison.items() if key.startswith("features_") or key == "lightgbm"],
        "review_policies": policies.get("policies"),
    }
    for key, filename in (("weekly_validation", "handbook-weekly.json"), ("ensemble_investigation", "ensemble.json")):
        if (experiment_file := output / filename).is_file():
            report[key] = json.loads(experiment_file.read_text(encoding="utf-8"))
    save_plots(report_dir, held_y, {estimator: scores}, {estimator: result}, estimator, importance,
               ("Estimator importance", "Coefficient magnitude or tree importance"))
    diagnostics_figures(report_dir, held_y, scores, pd.DataFrame(grid), audit, breakdown, policies.get("daily", []))
    development = x.iloc[policy].loc[:, columns]
    sample = development.sample(min(len(development), 256), random_state=args.seed)
    tree_shap(report_dir, model, sample)
    importance.rename("model_importance").to_csv(report_dir / "importance.csv")
    pd.DataFrame([{key: value for key, value in row.items() if key not in {"folds", "parameters"}} | {"candidate": k}
                  for k, row in comparison.items()]).to_csv(report_dir / "comparison.csv", index=False)
    write_json(report_dir / "audit.json", audit)
    write_json(report_dir / "metrics.json", report)
    mlflow.log_artifact(str(bundle), artifact_path="benchmark_model")
    mlflow.log_artifacts(str(report_dir), artifact_path="evaluation")
    mlflow.log_metrics({"retrospective_ap": result["pr_auc"], "retrospective_roc_auc": result["roc_auc"],
                        "retrospective_f1": result["f1"], "development_ap": candidate["ap"]})
    if name == "elliptic_wallet":
        write_json(report_root / "latest.json", report)
    print(f"{name} {estimator}: retrospective AP {result['pr_auc']:.4f}, ROC {result['roc_auc']:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=("ieee", "handbook", "elliptic-tx", "elliptic-wallet"))
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("data/research"))
    parser.add_argument("--profile", choices=tuple(PROFILES), default="quick")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-delay-days", type=int, default=7)
    parser.add_argument("--ram-limit", type=float, default=87.5)
    parser.add_argument("--rolling", action="store_true")
    parser.add_argument("--finalize", action="store_true", help="Freeze selection and report the previously observed holdout")
    args = parser.parse_args()
    if not 70 <= args.ram_limit <= 90 or args.label_delay_days < 0:
        parser.error("memory limit must be 70–90 percent and label delay must be nonnegative")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    with threadpool_limits(limits=1), monitor_memory(args.cache / f"{args.dataset}-{args.profile}-ram.jsonl"):
        experiments(args)


if __name__ == "__main__":
    main()
