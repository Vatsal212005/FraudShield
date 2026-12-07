from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .domain import Thresholds


@dataclass(frozen=True)
class Costs:
    missed_fraction: float = 1.0
    false_decline: float = 18.0
    review_cost: float = 3.0
    review_recovery: float = 0.8
    review_capacity: float = 0.08
    precision_k: int = 50
    missing_amount_proxy: float = 100.0

    def __post_init__(self) -> None:
        if (
            not 0 <= self.missed_fraction <= 1 or not 0 <= self.review_capacity <= 1
            or not 0 <= self.review_recovery <= 1 or self.precision_k < 1
            or self.false_decline < 0 or self.review_cost < 0 or self.missing_amount_proxy <= 0
        ):
            raise ValueError("invalid cost assumptions")


def decisions(scores: NDArray, thresholds: Thresholds) -> NDArray:
    return np.where(scores >= thresholds.block, 2, np.where(scores >= thresholds.review, 1, 0))


def financial_loss(labels: NDArray, amounts: NDArray, actions: NDArray, costs: Costs) -> float:
    missed = amounts * labels * np.choose(actions, [1.0, 1 - costs.review_recovery, 0.0])
    declines = ((labels == 0) & (actions == 2)).sum()
    reviews = (actions == 1).sum()
    return float(missed.sum() * costs.missed_fraction + declines * costs.false_decline + reviews * costs.review_cost)


def optimize(
    labels: NDArray, amounts: NDArray, scores: NDArray, costs: Costs
) -> tuple[Thresholds, list[dict[str, float]]]:
    grid = np.unique(np.r_[0.0, np.quantile(scores, np.linspace(0, 1, 41)), 1.0])
    order = np.argsort(scores, kind="stable")
    prefix_fraud_amount = np.r_[0.0, np.cumsum(amounts[order] * labels[order], dtype=np.float64)]
    prefix_legitimate = np.r_[0, np.cumsum(1 - labels[order], dtype=np.int64)]
    prefix_positive = np.r_[0, np.cumsum(labels[order], dtype=np.int64)]
    boundaries = np.searchsorted(scores[order], grid, side="left")
    options = []
    for review_index, review in enumerate(grid):
        approved = boundaries[review_index]
        for block_index in range(review_index, len(grid)):
            first_block = boundaries[block_index]
            review_count = first_block - approved
            review_rate = review_count / len(labels)
            if review_rate <= costs.review_capacity:
                approved_exposure = prefix_fraud_amount[approved]
                review_exposure = prefix_fraud_amount[first_block] - approved_exposure
                missed = (approved_exposure + review_exposure * (1 - costs.review_recovery)) * costs.missed_fraction
                false_declines = prefix_legitimate[-1] - prefix_legitimate[first_block]
                tp = prefix_positive[-1] - prefix_positive[approved]
                fn = prefix_positive[approved]
                fp = prefix_legitimate[-1] - prefix_legitimate[approved]
                options.append({
                    "review": float(review), "block": float(grid[block_index]), "review_rate": review_rate,
                    "block_rate": (len(labels) - first_block) / len(labels),
                    "estimated_loss": float(missed + false_declines * costs.false_decline + review_count * costs.review_cost),
                    "flag_precision": float(tp / (tp + fp)) if tp + fp else 0.0,
                    "flag_recall": float(tp / (tp + fn)) if tp + fn else 0.0,
                    "flag_f1": float(2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 0.0,
                })
    options.sort(key=lambda row: (row["estimated_loss"], row["block_rate"], row["review_rate"]))
    best = options[0]
    return Thresholds(review=best["review"], block=best["block"]), options


def fixed_fpr(
    validation_y: NDArray, validation_scores: NDArray, test_y: NDArray, test_scores: NDArray,
    targets: tuple[float, ...] = (0.001, 0.01, 0.05),
) -> list[dict]:
    validation_fpr, _, thresholds = roc_curve(validation_y, validation_scores, drop_intermediate=False)
    test_fpr, test_tpr, _ = roc_curve(test_y, test_scores, drop_intermediate=False)
    results = []
    for target in targets:
        index = np.flatnonzero(validation_fpr <= target)[-1]
        threshold = thresholds[index]
        positives = test_scores >= threshold
        results.append({
            "target_fpr": target,
            "test_roc_recall_at_target_fpr": float(test_tpr[test_fpr <= target].max()),
            "validation_threshold": float(threshold) if np.isfinite(threshold) else None,
            "validation_fpr": float(validation_fpr[index]),
            "test_recall_at_validation_threshold": float(positives[test_y == 1].mean()),
            "test_fpr_at_validation_threshold": float(positives[test_y == 0].mean()),
        })
    return results


def evaluate(
    labels: NDArray, actual_amounts: NDArray | None, scores: NDArray,
    thresholds: Thresholds, costs: Costs, inference_ms: float, calibrated: bool,
) -> dict:
    action = decisions(scores, thresholds)
    flagged = action > 0
    tn, fp, fn, tp = confusion_matrix(labels, flagged, labels=[0, 1]).ravel().tolist()
    review_k = min(costs.precision_k, len(labels))
    highest = np.argsort(-scores, kind="stable")[:review_k]
    loss_amounts = actual_amounts if actual_amounts is not None else np.full(len(labels), costs.missing_amount_proxy)
    fraud_amount_recall = None
    if actual_amounts is not None and (actual_amounts * labels).sum():
        fraud_amount_recall = float((actual_amounts * labels * flagged).sum() / (actual_amounts * labels).sum())
    return {
        "n": len(labels), "positives": int(labels.sum()),
        "precision": float(precision_score(labels, flagged, zero_division=0)),
        "recall": float(recall_score(labels, flagged, zero_division=0)),
        "f1": float(f1_score(labels, flagged, zero_division=0)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "false_positive_rate": fp / (fp + tn),
        "false_negative_rate": fn / (fn + tp),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "fraud_amount_recall": fraud_amount_recall,
        "estimated_loss": financial_loss(labels, loss_amounts, action, costs) if actual_amounts is not None else None,
        "estimated_proxy_cost": financial_loss(labels, loss_amounts, action, costs) if actual_amounts is None else None,
        "precision_at_k": float(labels[highest].mean()), "review_k": review_k,
        "inference_ms": inference_ms, "brier": float(brier_score_loss(labels, scores)) if calibrated else None,
        "review_rate": float(np.mean(action == 1)), "block_rate": float(np.mean(action == 2)),
        "approved_count": int((action == 0).sum()),
        "review_count": int((action == 1).sum()),
        "blocked_count": int((action == 2).sum()),
        "approve_all_cost": financial_loss(labels, loss_amounts, np.zeros_like(labels), costs),
    }
