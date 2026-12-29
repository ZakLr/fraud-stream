"""Checks that the live path and the offline path give the same feature value for every payment."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .features import online_features
from .offline import build_offline


def parity(records: pd.DataFrame) -> dict:
    online = online_features(records)
    offline = build_offline(records).reindex(online.index)  # a missing offline row counts as a mismatch
    a = online.to_numpy().astype(float)
    b = offline.to_numpy().astype(float)
    differs = ~(a == b)  # NaN in b compares unequal, so it is counted
    return {
        "payments": int(len(online)),
        "mismatched_payments": int(differs.any(axis=1).sum()),
        "mismatched_values": int(differs.sum()),
        "max_abs_diff": float(np.nanmax(np.abs(a - b))) if a.size else 0.0,
    }
