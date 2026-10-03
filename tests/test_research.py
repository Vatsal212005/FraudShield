import numpy as np
import pandas as pd
import pytest

from fraudshield.models import positive_probability
from fraudshield.research import calibration_errors, fit_calibrator, temporal_partitions, workload_policies
from fraudshield.research_features import bounded_history, ieee_research, pair_history


def test_positive_column_follows_estimator_classes():
    class DescendingClasses:
        classes_ = np.array([1, 0])

        def predict_proba(self, x):
            return np.array([[.82, .18], [.03, .97]])

    np.testing.assert_array_equal(positive_probability(DescendingClasses(), None), [.82, .03])
    with pytest.raises(ValueError):
        positive_probability(DescendingClasses(), None, 2)


def test_registry_delay_and_unavailable_outcomes():
    times = np.array([0, 2, 2, 4, 6, 8])
    keys = pd.Series(["a"] * len(times))
    values = np.array([4, 3, 8, 9, 7, 3])
    registry = np.array([1, 0, -1, -1, -1, -1])
    output = bounded_history(keys, times, values, "term", {"window": 30}, labels=registry, delay=2, median=True)
    assert output["term_prior_count"].tolist() == [0, 1, 1, 3, 4, 5]
    np.testing.assert_allclose(output["term_confirmed_rate"], [0, 0, 0, 1/11, 1/12, 1/12])
    np.testing.assert_allclose(output["term_median"], [0, 4, 4, 4, 6, 7])


def test_approximate_entity_history_excludes_simultaneous_events():
    owners = pd.Series(["a", "a", "a", "b", "a"])
    partners = pd.Series(["1", "2", "3", "2", "2"])
    times = np.array([1, 2, 2, 2, 3])
    assert pair_history(owners, partners, times).tolist() == [0, 1, 1, 0, 3]


@pytest.mark.parametrize("rolling", [False, True])
def test_temporal_protocol_never_crosses_embargo_or_holdout(rolling):
    times = np.repeat(np.arange(100), 3)
    folds, fit, policy, hold = temporal_partitions(times, holdout_time=85, embargo=3, folds=3, rolling=rolling)
    for fold in [*folds, fit]:
        assert times[fold.train_end-1] + 3 < times[fold.validate_start]
        assert times[fold.validate_end-1] < 85
    assert times[policy.stop-1] + 3 < times[hold.start]
    assert times[fit.validate_end-1] + 3 < times[policy.start]
    assert (folds[-1].train_start > 0) == rolling


def test_probability_diagnostics_and_rolling_policy():
    y = np.array([0, 1, 0, 1])
    p = np.array([.1, .8, .2, .6])
    assert calibration_errors(y, p)["brier"] > 0
    assert fit_calibrator("isotonic", p, y).predict([.1, .8]).tolist() == [0, 1]
    times = np.array([1, 2, 86401, 86402])
    policies = workload_policies(times, np.array([1, 1, 2, 2]), y, p, None, .5, p, .5)
    assert policies["policies"]["daily_top_k_unique_entities"]["precision"] == 1
    assert policies["daily"][1]["prior_day_threshold"] == 0
    swapped = np.array([.9, .1, .8, .1])
    card_policy = workload_policies(times, np.array([1, 1, 2, 2]), y, swapped, None, .5, swapped, .5)
    assert card_policy["policies"]["daily_top_k_unique_entities"]["precision"] == 1
    assert card_policy["policies"]["daily_top_k_unique_entities"]["mean_daily_card_precision"] == 1


def test_ieee_identity_matches_transaction_even_when_rows_are_permuted(tmp_path):
    frame = pd.DataFrame({
        "TransactionID": [70, 9, 101], "TransactionDT": [20, 10, 30], "isFraud": [1, 0, 0],
        "TransactionAmt": [7, 9, 10], "ProductCD": ["W", "C", "W"], "card1": [1, 1, 2],
        "card2": [2, 2, 3], "card3": [3, 3, 3], "card4": ["visa"]*3, "card5": [5, 5, 8],
        "card6": ["debit"]*3, "addr1": [12, 12, 34], "addr2": [9, 9, 9],
        "P_emaildomain": ["gmail.com"]*3, "R_emaildomain": ["yahoo.com"]*3,
        "D1": [10, 13, 23], "V1": [1, 1, 0],
    })
    identity = pd.DataFrame({
        "TransactionID": [101, 70], "DeviceInfo": ["devicec", "devicea"], "DeviceType": ["mobile", "desktop"],
        "id_30": ["android", "windows"], "id_31": ["chrome", "firefox"],
    })
    frame.to_csv(tmp_path / "train_transaction.csv", index=False)
    identity.to_csv(tmp_path / "train_identity.csv", index=False)
    data = ieee_research(tmp_path)
    assert data.source["identity_matches"] == 2
    assert data.frame["_label"].tolist() == [0, 1, 0]
    assert data.frame["DeviceInfo_missing"].tolist() == [1, 0, 0]
    assert data.frame["entity_prior_count"].tolist() == [0, 1, 0]
    assert "D1" not in data.frame and "V1" not in data.frame


def test_graph_ancestor_predictions_ignore_newer_children():
    pytest.importorskip("torch_geometric")
    import torch

    from fraudshield.graph_research import Detector, snapshot

    times = np.array([1, 1, 2, 3])
    edges = np.array([[0, 1, 2], [1, 2, 3]])
    values = np.arange(12, dtype=np.float32).reshape((4, 3))
    early = snapshot(times, edges, values, 1)
    later = snapshot(times, edges, values, 3)
    for kind in ("sage", "gcn", "gat"):
        torch.manual_seed(42)
        fitted = Detector(kind, 3).eval()
        with torch.no_grad():
            torch.testing.assert_close(fitted(*early), fitted(*later)[:2], atol=1e-6, rtol=1e-5)
