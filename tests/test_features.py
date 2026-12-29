from fraudstream.config import DAY, FEATURE_NAMES, HORIZON
import pytest

from fraudstream.features import FeatureState, UnknownPayment, apply, feature_vector, step

T = 10 * DAY


def get(vec, name):
    return vec[FEATURE_NAMES.index(name)]


def test_window_is_open_on_the_left():
    # an event exactly 60 s old is outside the 1-minute window, one second newer is inside
    vec = feature_vector([(T - 60, 100, "m1"), (T - 59, 200, "m2")], [], T, 5)
    assert get(vec, "cnt_1m") == 1
    assert get(vec, "sum_cents_1m") == 200
    assert get(vec, "cnt_1h") == 2


def test_future_events_are_excluded():
    vec = feature_vector([(T + 10, 100, "m1")], [], T, 5)
    assert get(vec, "cnt_7d") == 0
    assert get(vec, "secs_since_last") == HORIZON


def test_distinct_merchants_counts_unique_ids():
    vec = feature_vector([(T - 5, 1, "m1"), (T - 4, 1, "m1"), (T - 3, 1, "m2")], [], T, 5)
    assert get(vec, "cnt_1m") == 3
    assert get(vec, "dist_merch_1m") == 2


def test_time_since_last_uses_newest_prior_event():
    vec = feature_vector([(T - 300, 1, "a"), (T - 100, 1, "b")], [], T, 5)
    assert get(vec, "secs_since_last") == 100


def test_no_history_gives_horizon():
    assert get(feature_vector((), (), T, 5), "secs_since_last") == HORIZON


def test_fraud_label_counts_only_inside_seven_days():
    vec = feature_vector((), [T - DAY, T - 8 * DAY], T, 5)
    assert get(vec, "fraud_labels_7d") == 1


def test_label_is_invisible_until_it_arrives():
    state = FeatureState()
    pay_a = {"rec_type": "payment", "is_duplicate": 0, "payment_id": "a", "customer_id": "c",
             "merchant_id": "m", "amount_cents": 100, "event_ts": T, "arrival_ts": T}
    label_a = {"rec_type": "label", "is_duplicate": 0, "payment_id": "a", "customer_id": "c", "event_ts": T,
               "arrival_ts": T + 500, "is_fraud": 1}
    pay_b = {**pay_a, "payment_id": "b", "event_ts": T + 10, "arrival_ts": T + 10}
    pay_c = {**pay_a, "payment_id": "c2", "event_ts": T + 20, "arrival_ts": T + 600}
    step(state, pay_a)
    before = step(state, pay_b)
    step(state, label_a)
    after = step(state, pay_c)
    assert get(before, "fraud_labels_7d") == 0
    assert get(after, "fraud_labels_7d") == 1


def test_duplicate_payment_changes_nothing():
    state = FeatureState()
    pay = {"rec_type": "payment", "is_duplicate": 0, "payment_id": "a", "customer_id": "c", "merchant_id": "m",
           "amount_cents": 100, "event_ts": T, "arrival_ts": T}
    apply(state, pay)
    digest = state.digest()
    apply(state, {**pay, "is_duplicate": 1, "arrival_ts": T + 60})
    assert state.digest() == digest


def _label_state():
    state = FeatureState()
    apply(state, {"rec_type": "payment", "is_duplicate": 0, "payment_id": "a", "customer_id": "c",
                  "merchant_id": "m", "amount_cents": 100, "event_ts": T, "arrival_ts": T})
    return state


def test_repeated_label_changes_nothing():
    state = _label_state()
    assert state.add_label("a", True, T + 1) == "applied"
    digest = state.digest()
    assert state.add_label("a", True, T + 2) == "unchanged"
    assert state.digest() == digest
    assert get(state.vector("c", T + 10, 5), "fraud_labels_7d") == 1


def test_correction_removes_the_earlier_fraud_label():
    state = _label_state()
    state.add_label("a", True, T + 1)
    assert state.add_label("a", False, T + 2) == "corrected"
    assert get(state.vector("c", T + 10, 5), "fraud_labels_7d") == 0


def test_label_for_unknown_payment_is_rejected():
    with pytest.raises(UnknownPayment):
        _label_state().add_label("nope", True, T + 1)
