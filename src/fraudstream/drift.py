"""Population stability index (PSI) for features and scores."""

from __future__ import annotations

import numpy as np

EPS = 1e-6


def psi(reference, current, bins: int = 10) -> float:
    """PSI of current against reference, using reference deciles as bins.

    A constant reference has no interior cut points, so every value falls in one bin and PSI is 0.
    """
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    if ref.size == 0 or cur.size == 0:
        raise ValueError("PSI needs non-empty samples")
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    if inner.size == 0:
        return 0.0
    r = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=inner.size + 1) / ref.size
    c = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=inner.size + 1) / cur.size
    r = np.clip(r, EPS, None)
    c = np.clip(c, EPS, None)
    return float(np.sum((c - r) * np.log(c / r)))
