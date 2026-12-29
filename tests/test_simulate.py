from fraudstream.config import DAY, MAX_LABEL_DELAY, MAX_LATENESS, PATTERN_START_DAY
from fraudstream.simulate import simulate


def test_simulation_is_deterministic():
    a = simulate(n_customers=30, days=40)
    b = simulate(n_customers=30, days=40)
    assert a.equals(b)


def test_new_pattern_absent_before_its_start_day(records):
    mule = records[records.pattern == "mule_cashout"]
    assert len(mule) > 0
    assert mule.event_ts.min() >= PATTERN_START_DAY * DAY


def test_lateness_and_label_delay_are_bounded(records):
    pays = records[(records.rec_type == "payment") & (records.is_duplicate == 0)]
    lateness = pays.arrival_ts - pays.event_ts
    assert lateness.min() >= 0
    assert lateness.max() <= MAX_LATENESS
    labels = records[records.rec_type == "label"].merge(pays[["payment_id", "event_ts"]], on="payment_id", suffixes=("", "_p"))
    delay = labels.arrival_ts - labels.event_ts_p
    assert delay.min() >= DAY
    assert delay.max() <= MAX_LABEL_DELAY


def test_duplicates_repeat_a_payment_id_and_arrive_later(records):
    dups = records[records.is_duplicate == 1]
    assert len(dups) > 0
    originals = records[(records.is_duplicate == 0) & (records.rec_type == "payment")].set_index("payment_id")
    first = originals.loc[dups.payment_id.iloc[0]]
    assert dups.iloc[0].arrival_ts > first.arrival_ts


def test_stream_is_in_arrival_order_with_contiguous_seq(records):
    assert (records.seq.to_numpy() == range(len(records))).all()
    assert records.arrival_ts.is_monotonic_increasing
