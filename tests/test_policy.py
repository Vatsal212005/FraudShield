import numpy as np
import pytest

from fraudshield.domain import Decision, Thresholds
from fraudshield.policy import Costs, evaluate, fixed_fpr, optimize


def test_validation_policy_respects_review_capacity_and_metrics_have_known_values():
    scores = np.array([0.01, 0.04, 0.35, 0.52, 0.87, 0.99])
    amounts = np.array([40.0, 50.0, 100.0, 20.0, 200.0, 500.0])
    labels = np.array([0, 1, 0, 0, 1, 1])
    costs = Costs(review_capacity=0.34, precision_k=2)
    _, candidates = optimize(labels, amounts, scores, costs)
    assert candidates[0]["estimated_loss"] <= candidates[-1]["estimated_loss"]
    assert max(row["review_rate"] for row in candidates) <= costs.review_capacity
    fixed = Thresholds(review=0.50, block=0.90)
    assert fixed.decide(0.50) == Decision.manual_review
    assert fixed.decide(0.90) == Decision.block
    result = evaluate(labels, amounts, scores, fixed, costs, 1.0, True)
    assert result["confusion_matrix"] == [[2, 1], [1, 2]]
    assert result["precision_at_k"] == 1
    assert result["fraud_amount_recall"] == pytest.approx(700 / 750)
    assert result["estimated_loss"] == pytest.approx(96)


def test_fixed_fpr_threshold_is_selected_on_validation_and_realized_fpr_can_shift():
    labels = np.array([0, 0, 1, 1])
    validation_scores = np.array([0.2, 0.5, 0.9, 0.95])
    test_scores = np.array([0.7, 0.94, 0.6, 0.99])
    report = fixed_fpr(labels, validation_scores, labels, test_scores, targets=(0.01,))[0]
    assert report["validation_threshold"] == 0.9
    assert report["validation_fpr"] == 0
    assert report["test_fpr_at_validation_threshold"] == 0.5
    assert report["test_recall_at_validation_threshold"] == 0.5
    assert report["test_roc_recall_at_target_fpr"] == 0.5
