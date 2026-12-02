"""Train frozen public-benchmark predictors under explicit feature availability protocols."""

import argparse
import gc
import hashlib
import json
import logging
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter, sleep
from typing import Any

import joblib
import mlflow
import numpy as np
import pandas as pd
import psutil
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from .benchmark_features import SCHEMA, Matrix, Protocol, elliptic_matrix, handbook_matrix, ieee_matrix
from .config import Settings
from .domain import Thresholds
from .evaluation import save_plots, write_json
from .models import positive_probability
from .policy import Costs, evaluate, fixed_fpr, optimize
from .research import adjust, digest_sources, fit_calibrator, memory_check, monitor_memory, rank_metrics
from .research_features import DAY

LOGGER = logging.getLogger(__name__)
TEMPORAL_BOUNDARIES = {"ieee": 13_151_880, "handbook": 1_535_980_156}


@dataclass(frozen=True)
class Window:
    fit_start: int
    fit_end: int
    score_start: int
    score_end: int


def splits(name: str, mode: Protocol, times: np.ndarray) -> tuple[list[Window], Window, int, str]:
    """Return clock boundaries. All cohorts use left-closed, right-open intervals."""
    start, last = int(times[0]), int(times[-1])+1

    def date(value: str) -> int:
        return int(pd.Timestamp(value, tz="UTC").timestamp())

    if name == "elliptic_tx":
        gap = int(mode == "temporal")
        description = "Elliptic time steps 1–34 / 35–49; temporal protocol embargoes one fit snapshot"
        return [Window(1, 23-gap, 23, 29), Window(1, 29-gap, 29, 35)], Window(1, 35-gap, 35, 50), gap, description
    if name == "handbook" and mode == "reference":
        score_dates = [date("2018-07-04"), date("2018-07-18")]
        dev = [Window(when-14*DAY, when-7*DAY, when, when+7*DAY) for when in score_dates]
        final = Window(date("2018-07-25"), date("2018-08-01"), date("2018-08-08"), date("2018-08-15"))
        return dev, final, 7*DAY, "Handbook July 25–31 fit, seven-day delay, August 8–14 assessment"
    if name == "ieee" and mode == "reference":
        end = int(times[int(.75*len(times))])
        gap = 0
        description = "chronological 75/25 local split described by Deotte; competition test labels are unavailable"
    else:
        end = TEMPORAL_BOUNDARIES[name]
        gap = 7*DAY
        description = "later chronological holdout with a seven-day training-label embargo"
    first_window, second_window = [start+int((end-start)*part) for part in (.59, .78)]
    history = (95*DAY if name == "handbook" else end-start)
    development = [Window(max(start, first_window-history), first_window-gap, first_window, second_window),
                   Window(max(start, second_window-history), second_window-gap, second_window, end)]
    return development, Window(max(start, end-history), end-gap, end, last), gap, description


def preflight(label: str, ceiling: float) -> None:
    available = psutil.virtual_memory().available / 2**30
    if available < 4 and sys.platform == "win32":
        # Histograms and mmap pages from the previous fit can remain resident.
        # Release this worker's resident cache before checking real host headroom again.
        import ctypes

        gc.collect()
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        kernel.K32EmptyWorkingSet.argtypes = (ctypes.c_void_p,)
        kernel.K32EmptyWorkingSet(kernel.GetCurrentProcess())
        available = psutil.virtual_memory().available / 2**30
    deadline = perf_counter() + 30
    while available < 4 and perf_counter() < deadline:
        sleep(1)
        available = psutil.virtual_memory().available / 2**30
    if available < 4:
        raise MemoryError(f"{label}: {available:.2f} GiB available, 4 GiB minimum. Completed checkpoints are reusable.")
    memory_check(ceiling, [], label)


def storage(dataset: str, mode: Protocol, path: Path, root: Path, fingerprint: str) -> tuple:
    folder = root / "features" / f"{dataset}-{mode}-{SCHEMA}-{fingerprint[:16]}"
    folder.mkdir(parents=True, exist_ok=True)
    values, events_file, manifest = folder / "x.npy", folder / "events.parquet", folder / "schema.json"
    if not all(item.is_file() for item in (values, events_file, manifest)):
        build = {"ieee": ieee_matrix, "handbook": handbook_matrix, "elliptic_tx": elliptic_matrix}[dataset]
        prepared: Matrix = build(path, mode, root.parent, fingerprint)
        if not prepared.features.columns.is_unique:
            raise ValueError("benchmark column names must be unique")
        if len(prepared.features) != len(prepared.events):
            raise ValueError("feature and outcome rows do not match")
        metadata = {"features": list(prepared.features.columns), "provenance": prepared.provenance,
                    "availability": prepared.availability, "fingerprint": fingerprint, "schema": SCHEMA}
        temporary = folder / "x.tmp"
        matrix = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=prepared.features.shape)
        for first in range(0, len(matrix), 32768):
            batch = prepared.features.iloc[first:first+32768].to_numpy(dtype=np.float32)
            matrix[first:first+len(batch)] = np.where(np.isfinite(batch), batch, np.nan)
        matrix.flush()
        del matrix
        temporary.replace(values)
        prepared.events.to_parquet(events_file, index=False, compression="zstd")
        write_json(manifest, metadata)
        del prepared
        gc.collect()
    return np.load(values, mmap_mode="r"), pd.read_parquet(events_file), json.loads(manifest.read_text(encoding="utf-8"))


def delayed_risk(keys: pd.Series, times: np.ndarray, labels: np.ndarray, first: int, last: int,
                 fit_end: int, delay: int, windows: tuple[int, ...]) -> np.ndarray:
    """Create risk/count pairs using only outcomes from the allowed fit prefix."""
    result = np.zeros((last-first, 2*len(windows)), dtype=np.float32)
    for members in keys.groupby(keys, sort=False, observed=True).indices.values():
        known = members[members < fit_end]
        query = members[(members >= first) & (members < last)]
        if not len(known) or not len(query):
            continue
        known_time = times[known]
        clock = times[query]-delay
        right = np.searchsorted(known_time, clock, side="left")
        counts = np.r_[0, labels[known].cumsum(dtype=np.int64)]
        for j, seconds in enumerate(windows):
            left = np.searchsorted(known_time, clock-seconds, side="left")
            size = right-left
            result[query-first, 2*j] = (counts[right]-counts[left])/np.maximum(size, 1)
            result[query-first, 2*j+1] = size
    return result


def active_card_mask(events: pd.DataFrame, window: Window, score: slice, delay: int) -> np.ndarray:
    known = events.loc[events["label"].eq(1) & events["time"].between(
        window.fit_start, window.score_start, inclusive="left"), ["entity", "time"]]
    # The Handbook removes cards already confirmed compromised at each day's opening.
    first_confirmation = (((known["time"] // DAY) + 1) * DAY + delay).groupby(known["entity"]).min()
    candidate_days = (events["time"].iloc[score] // DAY * DAY).to_numpy()
    confirmed = events["entity"].iloc[score].map(first_confirmation).fillna(np.inf).to_numpy()
    return confirmed > candidate_days


def partition(x: np.ndarray, events: pd.DataFrame, span: slice, fit_end: int, lag: int,
              dataset: str, recipe: str, published_features: list[str],
              scratch: Path | None = None) -> tuple[np.ndarray, list[str]]:
    if recipe == "no_history_labels" or dataset == "elliptic_tx":
        return x[span], published_features
    times, y = events["time"].to_numpy(), events["label"].to_numpy()
    groups = ("context",) if dataset == "handbook" else ("entity", "context")
    day_windows = (1, 7, 30) if dataset == "handbook" else (14, 60)
    risk = [delayed_risk(events[group], times, y, span.start, span.stop, fit_end, lag,
                         tuple(day*DAY for day in day_windows)) for group in groups]
    names = [f"{group}_{day}d_confirmed_{kind}" for group in groups for day in day_windows for kind in ("rate", "count")]
    columns = [*published_features, *names]
    if scratch is None:
        return np.column_stack((x[span], *risk)), columns
    output = np.lib.format.open_memmap(scratch, mode="w+", dtype=np.float32,
                                       shape=(span.stop-span.start, len(columns)))
    base_columns = x.shape[1]
    for first in range(0, len(output), 32768):
        end = min(first+32768, len(output))
        output[first:end, :base_columns] = x[span.start+first:span.start+end]
        column = base_columns
        for values in risk:
            next_column = column+values.shape[1]
            output[first:end, column:next_column] = values[first:end]
            column = next_column
    output.flush()
    del output
    return np.load(scratch, mmap_mode="r"), columns


def candidates(dataset: str, mode: Protocol) -> dict:
    if dataset == "ieee":
        return {
            "lightgbm": {"algorithm": "lightgbm", "trees": 280, "leaves": 63, "depth": 11},
            "lightgbm_regularized": {"algorithm": "lightgbm", "trees": 340, "leaves": 31, "depth": 9, "reg": 5.0},
            "xgboost": {"algorithm": "xgboost", "trees": 190, "depth": 8, "columns": .45},
        } | ({"lightgbm_delayed": {"algorithm": "lightgbm", "trees": 310, "leaves": 63, "depth": 10,
                                  "features": "delayed"}} if mode == "temporal" else {})
    if dataset == "handbook":
        return {
            "handbook_tree": {"algorithm": "decision_tree", "depth": 2, "features": "delayed"},
            "lightgbm": {"algorithm": "lightgbm", "trees": 220, "leaves": 31, "depth": 7, "features": "delayed"},
            "lightgbm_regularized": {"algorithm": "lightgbm", "trees": 260, "leaves": 20, "depth": 5, "reg": 4,
                                      "features": "delayed"},
            "xgboost": {"algorithm": "xgboost", "trees": 145, "depth": 5, "columns": .84, "features": "delayed"},
            "lightgbm_behavior": {"algorithm": "lightgbm", "trees": 230, "leaves": 24, "depth": 6},
        }
    return {
        "weber_random_forest": {"algorithm": "random_forest", "trees": 50,
                                 "columns": 50 if mode == "reference" else "sqrt",
                                 "depth": None, "leaf": 1},
        "random_forest": {"algorithm": "random_forest", "trees": 110, "columns": "sqrt", "depth": 18},
        "lightgbm": {"algorithm": "lightgbm", "trees": 170, "leaves": 23, "depth": 7},
        "xgboost": {"algorithm": "xgboost", "trees": 195, "depth": 6, "columns": .8},
    }


def estimator(spec: dict, seed: int, trees: int | None = None) -> Any:
    name = spec["algorithm"]
    count = trees or spec.get("trees", 100)
    if name == "random_forest":
        return make_pipeline(SimpleImputer(strategy="constant", fill_value=-1, keep_empty_features=True),
                             RandomForestClassifier(n_estimators=count, max_features=spec.get("columns", "sqrt"),
                                                    max_depth=spec["depth"], min_samples_leaf=spec.get("leaf", 4),
                                                    n_jobs=1, random_state=seed))
    if name == "decision_tree":
        return make_pipeline(SimpleImputer(strategy="constant", fill_value=0, keep_empty_features=True),
                             DecisionTreeClassifier(max_depth=spec["depth"], random_state=seed))
    if name == "lightgbm":
        return LGBMClassifier(n_estimators=count, num_leaves=spec["leaves"], max_depth=spec["depth"], learning_rate=.055,
                              subsample=.85, subsample_freq=1, colsample_bytree=.72, reg_lambda=spec.get("reg", 2.0),
                              min_child_samples=30, max_bin=63, deterministic=True, force_col_wise=True,
                              verbosity=-1, n_jobs=1, random_state=seed)
    return XGBClassifier(n_estimators=count, max_depth=spec["depth"], learning_rate=.055, subsample=.85,
                         colsample_bytree=spec.get("columns", .7), reg_lambda=spec.get("reg", 3.0), min_child_weight=5,
                         max_bin=96, tree_method="hist", eval_metric="aucpr", n_jobs=1, random_state=seed)


def train(model: Any, spec: dict, tx: np.ndarray, ty: np.ndarray,
          vx: np.ndarray | None = None, vy: np.ndarray | None = None) -> tuple[Any, int | None]:
    name = spec["algorithm"]
    if vx is not None and name == "lightgbm":
        model.fit(tx, ty, eval_set=[(vx, vy)], eval_metric="average_precision",
                  callbacks=[early_stopping(25, verbose=False), log_evaluation(0)])
        return model, model.best_iteration_ or None
    if vx is not None and name == "xgboost":
        model.set_params(early_stopping_rounds=25)
        model.fit(tx, ty, eval_set=[(vx, vy)], verbose=False)
        return model, model.best_iteration + 1
    model.fit(tx, ty)
    return model, None


def predict(model: Any, matrix: np.ndarray) -> np.ndarray:
    return np.concatenate([positive_probability(model, matrix[lo:lo+32768])
                           for lo in range(0, len(matrix), 32768)]).astype(np.float64, copy=False)


def median_latency(model: Any, matrix: np.ndarray) -> float:
    positive_probability(model, matrix[:1])
    samples = []
    for row in range(min(30, len(matrix))):
        tick = perf_counter()
        positive_probability(model, matrix[row:row+1])
        samples.append((perf_counter()-tick)*1000)
    return float(np.median(samples))


def threshold_for_f1(y: np.ndarray, prediction: np.ndarray) -> float:
    p, r, thresholds = precision_recall_curve(y, prediction)
    f1 = 2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1], 1e-12)
    return float(thresholds[np.argmax(f1)])


def choose(oof: dict[str, list[np.ndarray]], y: np.ndarray, folds: list[slice], candidates_meta: dict) -> dict:
    compare = {}
    for key, values in oof.items():
        compare[key] = [rank_metrics(y[cut], value) for cut, value in zip(folds, values, strict=True)]
    def quality(rows: list[dict]) -> float:
        ap = [item["ap"] for item in rows]
        return float(np.mean(ap) - .10*np.std(ap))

    ordered = sorted(compare, key=lambda key: quality(compare[key]), reverse=True)
    best, runner_up = ordered[:2]
    weights = {best: 1.0}
    evaluation = compare[best]
    for alpha in (.25, .50, .75):
        metrics = [rank_metrics(y[cut], alpha*a+(1-alpha)*b)
                   for cut, a, b in zip(folds, oof[best], oof[runner_up], strict=True)]
        if quality(metrics) >= quality(evaluation)+.002 and all(
            item["ap"] >= original["ap"]-.01 for item, original in zip(metrics, compare[best], strict=True)
        ):
            evaluation = metrics
            weights = {best: alpha, runner_up: 1-alpha}
    return {"weights": weights, "candidate_folds": compare, "selection_folds": evaluation,
            "fit_counts": candidates_meta}


def _ranges(window: Window, times: np.ndarray) -> tuple[slice, slice]:
    a, b, c, d = np.searchsorted(times, [window.fit_start, window.fit_end, window.score_start, window.score_end])
    if not a < b <= c < d:
        raise ValueError(f"invalid clock partition {window}")
    return slice(int(a), int(b)), slice(int(c), int(d))


def run(dataset: str, mode: Protocol, source: Path, cache: Path, seed: int, ram: float) -> dict:
    preflight("feature preparation", ram)
    cache.mkdir(parents=True, exist_ok=True)
    fingerprint = digest_sources(dataset, source)
    matrix, events, metadata = storage(dataset, mode, source, cache, fingerprint)
    y, times = events["label"].to_numpy(), events["time"].to_numpy()
    published = metadata["features"]
    dev, final, delay, description = splits(dataset, mode, times)
    specs = candidates(dataset, mode)
    key = hashlib.sha256(json.dumps({"schema": SCHEMA, "dataset": dataset, "protocol": mode, "source": fingerprint,
                                    "seed": seed, "specs": specs, "development": [asdict(f) for f in dev],
                                    "final": asdict(final)}, sort_keys=True).encode()).hexdigest()[:20]
    work = cache / key
    work.mkdir(parents=True, exist_ok=True)
    ready = work / "complete.json"
    if ready.is_file():
        return json.loads(ready.read_text(encoding="utf-8"))
    cfg = Settings()
    mlflow.set_tracking_uri(cfg.mlflow_uri)
    mlflow.set_experiment(f"{dataset}_{mode}_benchmark")
    cursor = work / "tracking.json"
    previous = json.loads(cursor.read_text(encoding="utf-8")) if cursor.exists() else {}
    with mlflow.start_run(**previous) as tracked:
        run_id = tracked.info.run_id
        write_json(cursor, {"run_id": run_id})
        mlflow.log_params({"seed": seed, "fingerprint": fingerprint, "protocol": mode, "schema": SCHEMA,
                           "label_delay": delay, "feature_count": len(published), "cpu_workers": 1})
        oof: dict[str, list[np.ndarray]] = {name: [] for name in specs}
        iterations: dict[str, list[int | None]] = {name: [] for name in specs}
        for i, window in enumerate(dev):
            fit, assess = _ranges(window, times)
            registry_end = assess.start if dataset == "handbook" and mode == "reference" else fit.stop
            for name, spec in specs.items():
                record = work / f"dev-{i}-{name}.npz"
                if not record.is_file():
                    preflight(f"development {i+1} {name}", ram)
                    recipe = spec.get("features", "no_history_labels")
                    a, _ = partition(matrix, events, fit, registry_end, delay, dataset, recipe, published, work / "fit.npy")
                    b, _ = partition(matrix, events, assess, registry_end, delay, dataset, recipe, published, work / "score.npy")
                    preflight(f"fit {i+1} {name}", ram)
                    fitted, rounds = train(estimator(spec, seed), spec, a, y[fit], b, y[assess])
                    p = predict(fitted, b)
                    del fitted, a, b
                    gc.collect()
                    temporary = record.with_suffix(".tmp.npz")
                    np.savez_compressed(temporary, p=p, rounds=rounds or 0)
                    temporary.replace(record)
                    LOGGER.info("%s %s fold %d %s AP %.4f", dataset, mode, i+1, name, average_precision_score(y[assess], p))
                with np.load(record) as saved:
                    oof[name].append(saved["p"])
                    iterations[name].append(int(saved["rounds"]) or None)
        valid_slices = [_ranges(window, times)[1] for window in dev]
        selection = choose(oof, y, valid_slices, iterations)
        selection["specs"] = specs
        write_json(work / "selection.json", selection)
        fit, assess = _ranges(final, times)
        registry_end = assess.start if dataset == "handbook" and mode == "reference" else fit.stop
        dev_y = np.concatenate([y[cut] for cut in valid_slices])
        dev_p = np.concatenate([sum(weight*oof[name][i] for name, weight in selection["weights"].items())
                                for i in range(len(dev))])
        # Fit calibration and decision cutoffs on different development blocks,
        # then persist the decisions before generating any holdout predictions.
        cut = len(y[valid_slices[0]])
        calibration = fit_calibrator("platt", dev_p[:cut], dev_y[:cut])
        validation_y, validation_p = dev_y[cut:], adjust(calibration, dev_p[cut:])
        cost = Costs()
        spend = events["amount"].to_numpy() if "amount" in events else None
        validation_amount = spend[valid_slices[-1]] if spend is not None else np.full(len(validation_y), cost.missing_amount_proxy)
        policy, _ = optimize(validation_y, validation_amount, validation_p, cost)
        cutoff = threshold_for_f1(validation_y, validation_p)
        write_json(work / "frozen_policy.json", {"weights": selection["weights"], "threshold": cutoff,
                                                "cost_policy": policy.model_dump()})
        scores = []
        names = {}
        fixed = []
        for candidate in selection["weights"]:
            spec = specs[candidate]
            recipe = spec.get("features", "no_history_labels")
            artifact = work / f"{candidate}.joblib"
            iterations_found = [count for count in iterations[candidate] if count]
            best_rounds = int(np.median(iterations_found)) if iterations_found else None
            if not artifact.is_file():
                preflight(f"final {candidate}", ram)
                inputs, _ = partition(matrix, events, fit, registry_end, delay, dataset, recipe, published, work / "fit.npy")
                preflight(f"final fit {candidate}", ram)
                fitted, _ = train(estimator(spec, seed, best_rounds), spec, inputs, y[fit])
                joblib.dump(fitted, artifact.with_suffix(".tmp"), compress=3)
                artifact.with_suffix(".tmp").replace(artifact)
                del inputs, fitted
                gc.collect()
            values, names[candidate] = partition(matrix, events, assess, registry_end, delay, dataset, recipe, published,
                                                work / "score.npy")
            model = joblib.load(artifact)
            score_file = work / f"assessment-{candidate}.npy"
            if not score_file.exists():
                checkpoint = score_file.with_suffix(".tmp.npy")
                np.save(checkpoint, predict(model, values), allow_pickle=False)
                checkpoint.replace(score_file)
            p = np.load(score_file, allow_pickle=False)
            fixed.append(median_latency(model, values))
            scores.append(selection["weights"][candidate]*p)
            del model, values
            gc.collect()
            mlflow.log_artifact(str(artifact), artifact_path="models")
        model_name = next(iter(selection["weights"])) if len(selection["weights"]) == 1 else "weighted_ensemble"
        p = sum(scores)
        probability = adjust(calibration, p)
        evaluation = evaluate(y[assess], spend[assess] if spend is not None else None, probability,
                              Thresholds(review=cutoff, block=1), cost, sum(fixed), True)
        evaluation.update(threshold=float(cutoff), raw_ap=float(average_precision_score(y[assess], p)),
                          fpr_at_threshold=float(evaluation["false_positive_rate"]),
                          fixed_probability_f1=float(f1_score(y[assess], p >= .5, zero_division=0)),
                          fixed_fpr_recall=fixed_fpr(validation_y, validation_p, y[assess], probability),
                          cost_policy=evaluate(y[assess], spend[assess] if spend is not None else None, probability,
                                               policy, cost, sum(fixed), True))
        if dataset == "elliptic_tx":
            late = times[assess] >= 43
            evaluation["time_43_plus"] = rank_metrics(y[assess][late], probability[late]) | {
                "n": int(late.sum()), "f1": float(f1_score(y[assess][late], probability[late] >= cutoff, zero_division=0))
            }
        report = {
            "dataset": dataset, "provenance": metadata["provenance"], "target": "illicit Bitcoin transaction" if dataset == "elliptic_tx" else "transaction fraud",
            "run_id": run_id, "selected": model_name, "benchmark_protocol": mode, "protocol_description": description,
            "evaluation_scope": "retrospective labeled holdout; no independent external labels",
            "feature_availability": metadata["availability"], "feature_schema": SCHEMA, "candidate_models": selection,
            "features": list(dict.fromkeys(feature for columns in names.values() for feature in columns)),
            "member_features": names, "metrics": {model_name: evaluation}, "cost_assumptions": asdict(cost),
            "calibration_selected": "platt_first_development_window",
            "total_rows": len(y), "split": {name: {"n": len(y[span]), "positives": int(y[span].sum()),
                                                   "first_time": int(times[span][0]), "last_time": int(times[span][-1])}
                                              for name, span in {"train": fit, "calibration": valid_slices[0],
                                                                 "policy_validation": valid_slices[1], "test": assess}.items()},
            "development_comparison": {
                key: {"ap": float(np.mean([entry["ap"] for entry in rows])),
                      "roc_auc": float(np.mean([entry["roc_auc"] for entry in rows]))}
                for key, rows in selection["candidate_folds"].items()
            },
        }
        reference_key = {"elliptic_tx": "weber_random_forest", "handbook": "handbook_tree"}.get(dataset)
        if mode == "reference" and reference_key is not None:
            spec = specs[reference_key]
            recipe = spec.get("features", "no_history_labels")
            check_model = work / f"{reference_key}.joblib"
            if not check_model.exists():
                inputs, _ = partition(matrix, events, fit, registry_end, delay, dataset, recipe, published, work / "fit.npy")
                preflight(f"published baseline {reference_key}", ram)
                model, _ = train(estimator(spec, seed), spec, inputs, y[fit])
                joblib.dump(model, check_model.with_suffix(".tmp"), compress=3)
                check_model.with_suffix(".tmp").replace(check_model)
                del model, inputs
                gc.collect()
                mlflow.log_artifact(str(check_model), artifact_path="models")
            check_values, _ = partition(matrix, events, assess, registry_end, delay, dataset, recipe, published,
                                        work / "score.npy")
            check_scores = predict(joblib.load(check_model), check_values)
            del check_values
            eligible = active_card_mask(events, final, assess, delay) if dataset == "handbook" else np.ones(len(check_scores), dtype=bool)
            actual, scored = y[assess][eligible], check_scores[eligible]
            report["reference_check"] = rank_metrics(actual, scored) | {
                "model": reference_key, "threshold": .5, "f1": float(f1_score(actual, scored >= .5, zero_division=0)),
                "n": len(actual), "positives": int(actual.sum()),
                "eligibility": "already confirmed compromised cards excluded" if dataset == "handbook" else "all labeled transactions",
            }
        saved = cfg.report_dir / dataset / run_id
        saved.mkdir(parents=True, exist_ok=True)
        feature_model = joblib.load(work / f"{next(iter(selection['weights']))}.joblib")
        if hasattr(feature_model, "steps"):
            feature_model = feature_model.steps[-1][1]
        importance = pd.Series(feature_model.feature_importances_, index=next(iter(names.values())))
        save_plots(saved, y[assess], {model_name: probability}, report["metrics"], model_name, importance,
                   ("Estimator importance", "Tree importance"))
        importance.rename("importance").to_csv(saved / "importance.csv")
        pd.DataFrame(report["development_comparison"]).T.to_csv(saved / "comparison.csv", index_label="candidate")
        write_json(saved / "metrics.json", report)
        package = work / "calibration.joblib"
        joblib.dump({"calibrator": calibration, "threshold": cutoff, "cost_thresholds": policy,
                     "weights": selection["weights"], "columns": names, "schema": SCHEMA}, package, compress=3)
        mlflow.log_artifact(str(package), artifact_path="models")
        mlflow.log_artifact(str(work / "selection.json"))
        mlflow.log_artifacts(str(saved), artifact_path="evaluation")
        mlflow.log_metrics({key: evaluation[key] for key in ("pr_auc", "roc_auc", "f1")})
    write_json(ready, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["ieee", "handbook", "elliptic_tx"], required=True)
    parser.add_argument("--protocol", choices=["reference", "temporal"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path("data/research/benchmark-v3"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ram-limit", type=float, default=87.5)
    args = parser.parse_args()
    if not 70 <= args.ram_limit <= 90:
        parser.error("memory ceiling must be between 70 and 90 percent")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    with threadpool_limits(limits=1), monitor_memory(args.cache / f"{args.dataset}-{args.protocol}-ram.jsonl"):
        result = run(args.dataset, args.protocol, args.input, args.cache, args.seed, args.ram_limit)
    models = result["metrics"][result["selected"]]
    print(f"{args.dataset}/{args.protocol} {result['selected']} "
          f"AP={models['pr_auc']:.5f} ROC-AUC={models['roc_auc']:.5f} F1={models['f1']:.5f}")


if __name__ == "__main__":
    main()
