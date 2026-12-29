"""Time windows for fitting, calibration, thresholds and tests. Labels must be mature at the as-of day."""

from __future__ import annotations

import pandas as pd

from .config import DAY, MAX_LABEL_DELAY


def is_mature(end_day: int, as_of_day: int) -> bool:
    """True when every label of a payment in the window has arrived by as_of_day."""
    return end_day * DAY + MAX_LABEL_DELAY <= as_of_day * DAY


def window(frame: pd.DataFrame, start_day: int, end_day: int, as_of_day: int) -> pd.DataFrame:
    """Payments with event time in [start, end) days and labels known at as_of."""
    if not is_mature(end_day, as_of_day):
        raise ValueError(f"window ends day {end_day}: labels are not mature at day {as_of_day}")
    mask = (
        (frame["event_ts"] >= start_day * DAY)
        & (frame["event_ts"] < end_day * DAY)
        & (frame["label_ts"] <= as_of_day * DAY)
    )
    return frame[mask]
