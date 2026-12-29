import numpy as np
import pytest

from fraudstream.config import DAYS, DATA_END_DAY, FEATURE_NAMES, PROMOTION_WINDOW, TEST_WINDOW, V1_SPLIT, V2_SPLIT
from fraudstream.evaluate import money_cost
from fraudstream.model import THRESHOLD_GRID, best_threshold
from fraudstream.pipeline import fit
from fraudstream.splits import is_mature, window


def test_configured_splits_are_mature_and_ordered():
    for split in (V1_SPLIT, V2_SPLIT):
        assert split["fit"][1] == split["calib"][0]
        assert split["calib"][1] == split["thr"][0]
        assert is_mature(split["thr"][1], split["as_of"])
    assert is_mature(PROMOTION_WINDOW[1], V2_SPLIT["as_of"])
    assert is_mature(TEST_WINDOW[1], DATA_END_DAY)
    assert TEST_WINDOW[0] >= PROMOTION_WINDOW[1] and TEST_WINDOW[1] <= DAYS


def test_window_rejects_immature_labels(frame):
    with pytest.raises(ValueError):
        window(frame, 0, 40, as_of_day=45)  # labels of day-39 payments may arrive up to day 46


def test_window_selects_by_event_time_and_label_arrival(frame):
    rows = window(frame, 10, 20, as_of_day=40)
    assert rows.event_ts.min() >= 10 * 86_400
    assert rows.event_ts.max() < 20 * 86_400
    assert (rows.label_ts <= 40 * 86_400).all()


def test_probabilities_are_calibrated_into_unit_interval(frame, champion):
    p = champion.probability(window(frame, *V1_SPLIT["thr"], V1_SPLIT["as_of"]))
    assert p.min() >= 0 and p.max() <= 1
    assert 0 <= champion.threshold <= 1


def test_threshold_minimises_money_cost():
    p = np.array([0.9, 0.8, 0.1, 0.05])
    amounts = np.array([100, 50_000, 2_000, 300])
    y = np.array([1, 0, 1, 0])
    t = best_threshold(p, amounts, y)
    costs = [money_cost(amounts, y, p >= g) for g in THRESHOLD_GRID]
    assert money_cost(amounts, y, p >= t) == min(costs)


def test_reasons_are_consistent_with_the_raw_score(frame, champion):
    X = window(frame, *V1_SPLIT["thr"], V1_SPLIT["as_of"])[FEATURE_NAMES].iloc[:5]
    contrib = champion.booster.predict(X, pred_contrib=True)
    raw = champion.booster.predict(X, raw_score=True)
    assert np.allclose(contrib.sum(axis=1), raw, atol=1e-6)
    assert len(champion.reasons(X.iloc[[0]])) <= 3


def test_fit_is_reproducible(frame):
    a = fit(frame, V1_SPLIT, "a")
    b = fit(frame, V1_SPLIT, "b")
    X = window(frame, *V1_SPLIT["thr"], V1_SPLIT["as_of"])
    assert np.allclose(a.probability(X), b.probability(X))
    assert a.threshold == b.threshold
