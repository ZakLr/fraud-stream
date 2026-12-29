import numpy as np

from fraudstream.config import FEATURE_NAMES
from fraudstream.offline import build_offline

FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_NAMES)}
from fraudstream.parity import parity


def test_online_and_offline_agree_on_every_payment(records):
    result = parity(records)
    assert result["payments"] > 1000
    assert result["mismatched_payments"] == 0
    assert result["max_abs_diff"] == 0


def test_leaky_build_differs_from_honest_build(records):
    honest = build_offline(records)
    leaky = build_offline(records, leaky=True).reindex(honest.index)
    differs = (honest.to_numpy() != leaky.to_numpy()).any(axis=1)
    assert differs.sum() > 0
    assert np.all(leaky["fraud_labels_7d"].to_numpy() >= honest["fraud_labels_7d"].to_numpy())


def _row(seq, rec_type, pid, event, arrival, fraud=0):
    return {"seq": seq, "rec_type": rec_type, "payment_id": pid, "customer_id": "c1", "merchant_id": "m1",
            "amount_cents": 100, "event_ts": event, "arrival_ts": arrival, "is_fraud": fraud, "is_duplicate": 0}


def test_parity_holds_with_label_repeats_and_corrections():
    from fraudstream.config import DAY
    from fraudstream.features import FeatureState, step
    import pandas as pd

    t = 1_000
    rows = [
        _row(0, "payment", "A", t, t),
        _row(1, "label", "A", t, t + DAY, fraud=1),  # A is fraud
        _row(2, "payment", "B", t + DAY + 10, t + DAY + 10),  # sees A as fraud
        _row(3, "label", "A", t, t + 2 * DAY, fraud=0),  # correction: A is legit
        _row(4, "label", "A", t, t + 2 * DAY + 1, fraud=0),  # repeat: no change
        _row(5, "payment", "C", t + 2 * DAY + 20, t + 2 * DAY + 20),  # sees A as legit
    ]
    records = pd.DataFrame(rows)
    result = parity(records)
    assert result["mismatched_payments"] == 0
    state = FeatureState()
    feats = {r["payment_id"]: step(state, r) for r in rows}
    assert feats["B"][FEATURE_INDEX["fraud_labels_7d"]] == 1
    assert feats["C"][FEATURE_INDEX["fraud_labels_7d"]] == 0
