import json
from pathlib import Path
from uuid import uuid4

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_plots(
    output: Path, labels: NDArray, scores: dict[str, NDArray],
    metrics: dict[str, dict], selected: str, importance: pd.Series,
    importance_label: tuple[str, str] = ("Permutation importance", "Test average precision decrease"),
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")
    for name, probabilities in scores.items():
        precision, recall, _ = precision_recall_curve(labels, probabilities)
        axes[0].plot(recall, precision, label=name)
        fpr, tpr, _ = roc_curve(labels, probabilities)
        axes[1].plot(fpr, tpr)
        if metrics[name]["brier"] is not None:
            fraction, mean = calibration_curve(labels, probabilities, n_bins=8, strategy="quantile")
            axes[2].plot(mean, fraction, marker=".")
    axes[0].axhline(labels.mean(), color="gray", linestyle="--")
    axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision–recall")
    axes[0].legend(fontsize=7)
    axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    axes[2].set(xlabel="Mean predicted probability", ylabel="Observed positive fraction", title="Calibration")
    for axis in axes[1:]:
        axis.plot([0, 1], [0, 1], "--", color="gray")
    fig.savefig(output / "curves.png", dpi=145)
    plt.close(fig)
    for name, result in metrics.items():
        fig, axis = plt.subplots(figsize=(4, 4), layout="constrained")
        ConfusionMatrixDisplay(np.asarray(result["confusion_matrix"]),
                               display_labels=["negative", "positive"]).plot(ax=axis, colorbar=False)
        axis.set_title(name)
        fig.savefig(output / f"confusion_{name}.png", dpi=140)
        plt.close(fig)
    fig, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    importance.nlargest(15).sort_values().plot.barh(ax=axis)
    axis.set(xlabel=importance_label[1], title=f"{importance_label[0]} · {selected}")
    fig.savefig(output / "importance.png", dpi=145)
    plt.close(fig)
