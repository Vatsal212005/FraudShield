from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def review_capacity(y: np.ndarray, scores: np.ndarray) -> dict:
    precision, recall, _ = precision_recall_curve(y, scores)
    order = np.argsort(-scores, kind="stable")
    return {
        "precision_at_recall": {str(target): float(precision[recall >= target].max()) for target in (.25, .50, .80)},
        "ranked_capacity": {
            str(rate): {"reviewed": k, "precision": float(y[order[:k]].mean()),
                        "recall": float(y[order[:k]].sum() / y.sum())}
            for rate in (.01, .02, .05, .08) if (k := max(1, int(rate * len(y))))
        },
    }


def diagnostics_figures(output: Path, y: np.ndarray, p: np.ndarray, grid: pd.DataFrame,
                        audit: dict, breakdown: dict, daily: list[dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    for label, name in ((0, "Negative"), (1, "Positive")):
        axes[0, 0].hist(p[y == label], bins=np.linspace(0, 1, 31), density=True, histtype="step", label=name)
    axes[0, 0].set(title="Retrospective score distributions", xlabel="Risk probability", ylabel="Density")
    axes[0, 0].legend()
    groups = grid.groupby("review", as_index=False)["estimated_loss"].min()
    axes[0, 1].plot(groups["review"], groups["estimated_loss"])
    axes[0, 1].set(title="Validation cost by review cutoff", xlabel="Review cutoff", ylabel="Estimated cost")
    if breakdown["time"]:
        perf = pd.DataFrame(breakdown["time"]).T
        axis = axes[1, 0]
        axis.plot(np.arange(len(perf)), perf["ap"], marker="o", label="Average precision")
        axis.plot(np.arange(len(perf)), perf["prevalence"], marker=".", label="Prevalence")
        axis.set(title="Retrospective performance by period", xlabel="Period", ylabel="Rate")
        axis.legend()
    if daily:
        series = pd.DataFrame(daily).set_index("day")
        series[["daily_top_k_transactions", "fixed_probability", "prior_day_threshold"]].plot(ax=axes[1, 1])
        axes[1, 1].set(title="Review workload", xlabel="Day", ylabel="Flagged transactions")
    else:
        fit, test = audit["splits"]["fit"], audit["splits"]["test"]
        diffs = {key: abs(test["median"][key] - value) /
                 max(abs(fit["p95"][key] - fit["p05"][key]), 1e-3)
                 for key, value in fit["median"].items() if None not in (
                     value, test["median"][key], fit["p95"][key], fit["p05"][key],
                 )}
        pd.Series(diffs, dtype=float).nlargest(8).sort_values().plot.barh(ax=axes[1, 1])
        axes[1, 1].set(title="Largest normalized median shifts", xlabel="Shift / fit 90% range")
    fig.savefig(output / "operating_diagnostics.png", dpi=135)
    plt.close(fig)


def tree_shap(output: Path, model: Any, development: pd.DataFrame) -> pd.Series | None:
    """Compute normalized absolute SHAP importance on a bounded development sample."""
    import shap

    if hasattr(model, "first") and hasattr(model, "second"):
        return None
    if hasattr(model, "steps"):
        features = model[:-1].transform(development)
        tree = model[-1]
    else:
        features, tree = development, model
    if hasattr(tree, "get_booster"):
        from xgboost import DMatrix

        scores = tree.get_booster().predict(DMatrix(features), pred_contribs=True)[:, :-1]
    elif type(tree).__module__.split(".")[0] == "catboost":
        from catboost import Pool

        scores = tree.get_feature_importance(Pool(features), type="ShapValues")[:, :-1]
    elif type(tree).__module__.split(".")[0] in {"lightgbm", "sklearn"} and hasattr(tree, "feature_importances_"):
        scores = shap.TreeExplainer(tree).shap_values(features, check_additivity=False)
        if isinstance(scores, list):
            scores = scores[-1]
        if scores.ndim == 3:
            scores = scores[:, :, 1]
    else:
        return None
    summary = pd.Series(np.abs(scores).mean(axis=0), index=development.columns, name="mean_absolute_shap")
    summary.to_csv(output / "shap_importance.csv")
    fig, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    summary.nlargest(15).sort_values().plot.barh(ax=axis)
    axis.set(title="SHAP importance on development records", xlabel="Mean absolute SHAP contribution")
    fig.savefig(output / "shap_summary.png", dpi=135)
    plt.close(fig)
    return summary
