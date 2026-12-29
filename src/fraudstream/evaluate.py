"""Metrics: PR-AUC, recall at a fixed review rate, money cost (review fee plus missed fraud), and the rule baseline."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .config import REVIEW_COST_CENTS, REVIEW_RATE, RULE_AMOUNT_CENTS, RULE_TXN_1H


def pr_auc(y, p) -> float:
    return float(average_precision_score(np.asarray(y).astype(int), np.asarray(p)))


def recall_at_rate(y, p, rate: float = REVIEW_RATE) -> float:
    """Share of fraud caught when only the top `rate` share of payments is reviewed."""
    y = np.asarray(y).astype(bool)
    p = np.asarray(p)
    if not y.any():
        return 0.0
    k = max(1, math.ceil(rate * len(p)))
    top = np.argsort(-p, kind="stable")[:k]
    return float(y[top].sum() / y.sum())


def money_cost(amounts, y, reviewed) -> int:
    """Cents: review fee for every reviewed payment, plus the amount of every fraud that was not reviewed."""
    amounts = np.asarray(amounts, dtype=np.int64)
    y = np.asarray(y).astype(bool)
    reviewed = np.asarray(reviewed).astype(bool)
    return int(REVIEW_COST_CENTS * reviewed.sum() + amounts[y & ~reviewed].sum())


def rule_reviewed(X: pd.DataFrame) -> np.ndarray:
    """Baseline: review large payments and bursts of five or more payments in the last hour."""
    return ((X["amount_cents"] >= RULE_AMOUNT_CENTS) | (X["cnt_1h"] >= RULE_TXN_1H)).to_numpy()
