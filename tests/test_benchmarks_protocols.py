import numpy as np
import pandas as pd

from fraudshield.benchmark_features import ELLIPTIC_EVENT_FIELDS, prefix_numeric
from fraudshield.benchmarks import delayed_risk, partition, splits, threshold_for_f1


def test_reference_handbook_dates_match_the_published_weeks():
    t = pd.date_range("2018-04-01", "2018-09-30", freq="h", tz="UTC")
    _, final, lag, _ = splits("handbook", "reference", t.to_numpy(dtype="datetime64[s]").astype("int64"))
    dates = pd.to_datetime([final.fit_start, final.fit_end, final.score_start, final.score_end], unit="s", utc=True)
    assert dates.strftime("%Y-%m-%d").tolist() == ["2018-07-25", "2018-08-01", "2018-08-08", "2018-08-15"]
    assert lag == 7*86400


def test_reference_and_temporal_elliptic_keep_the_same_assessment_steps():
    t = np.arange(1, 50)
    ref_dev, ref, _, _ = splits("elliptic_tx", "reference", t)
    strict_dev, strict, lag, _ = splits("elliptic_tx", "temporal", t)
    assert ref.score_start == strict.score_start == 35 and ref.score_end == strict.score_end == 50
    assert strict.fit_end == ref.fit_end-1 and lag == 1
    assert all(w.fit_end <= w.score_start for w in (*ref_dev, *strict_dev))
    assert "out_txs_degree" not in ELLIPTIC_EVENT_FIELDS


def test_benchmark_registry_ignores_future_and_scoring_labels():
    t = np.array([0, 1, 2, 4, 7])
    keys = pd.Series(["x"] * len(t))
    y = np.array([1, 0, 1, 1, 0])
    a = delayed_risk(keys, t, y, 0, len(t), 2, 2, (10,))
    y[2:] = 1-y[2:]
    b = delayed_risk(keys, t, y, 0, len(t), 2, 2, (10,))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a[:, 1], [0, 0, 0, 2, 2])
    np.testing.assert_array_equal(a[:, 0], [0, 0, 0, .5, .5])


def test_published_approximate_account_statistics_exclude_current_and_tied_rows():
    keys = pd.Series([1, 1, 1, 1])
    times = np.array([0, 1, 1, 2])
    features = pd.DataFrame({"value": [8, 14, 10, 50]})
    calculated = prefix_numeric(keys, times, features, "account")
    np.testing.assert_allclose(calculated["account_value_mean"], [np.nan, 8, 8, 32/3], rtol=1e-6)
    assert threshold_for_f1(np.array([0, 1, 0, 1]), np.array([.15, .8, .2, .9])) == .8


def test_disk_backed_delayed_features_match_the_in_memory_matrix(tmp_path):
    x = np.arange(10, dtype=np.float32).reshape((5, 2))
    events = pd.DataFrame({"time": [1, 30, 34, 40, 60], "context": ["t", "z", "t", "t", "z"],
                           "label": [1, 0, 1, 1, 0]})
    args = (x, events, slice(2, 5), 2, 10, "handbook", "delayed", ["a", "b"])
    inline, columns = partition(*args)
    mapped, mapped_columns = partition(*args, scratch=tmp_path / "window.npy")
    assert isinstance(mapped, np.memmap) and mapped_columns == columns
    np.testing.assert_array_equal(mapped, inline)
