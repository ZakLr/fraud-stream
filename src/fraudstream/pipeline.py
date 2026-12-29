"""Training: frame assembly and fitting a model from a time split, using labels known at its as-of day."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURE_NAMES, SEED
from .model import Bundle, best_threshold, fit_booster, fit_platt
from .offline import build_offline
from .splits import window

REFERENCE_ROWS = 5000


def build_frame(records: pd.DataFrame, leaky: bool = False) -> pd.DataFrame:
    """One row per unique payment: event and arrival times, label arrival, amount, pattern, features."""
    pays = records[(records.rec_type == "payment") & (records.is_duplicate == 0)]
    # amount_cents comes from the feature table (it is also a feature), so it is not repeated here
    pays = pays.set_index("payment_id")[["customer_id", "event_ts", "arrival_ts", "pattern", "is_fraud"]]
    label_ts = records[records.rec_type == "label"].set_index("payment_id")["arrival_ts"].rename("label_ts")
    return pays.join(build_offline(records, leaky=leaky)).join(label_ts)


def fit(frame: pd.DataFrame, split: dict, version: str) -> Bundle:
    """Fit on `fit`, calibrate on `calib`, choose the threshold by money cost on `thr`."""
    as_of = split["as_of"]
    fit_rows = window(frame, *split["fit"], as_of)
    calib = window(frame, *split["calib"], as_of)
    thr = window(frame, *split["thr"], as_of)

    booster = fit_booster(fit_rows, fit_rows["is_fraud"].to_numpy())
    platt = fit_platt(booster, calib, calib["is_fraud"].to_numpy())
    reference = calib[FEATURE_NAMES].sample(min(len(calib), REFERENCE_ROWS), random_state=SEED)
    bundle = Bundle(version, booster, platt, 0.0, reference, np.empty(0), as_of)
    bundle.reference_scores = bundle.probability(reference)
    bundle.threshold = best_threshold(
        bundle.probability(thr), thr["amount_cents"].to_numpy(), thr["is_fraud"].to_numpy()
    )
    return bundle
