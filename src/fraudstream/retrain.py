"""Retraining check: the candidate replaces the champion only if it costs less money on a later window it was not fitted on."""

from __future__ import annotations

import pandas as pd

from .evaluate import money_cost, pr_auc, recall_at_rate
from .model import Bundle
from .splits import window


def evaluate(rows: pd.DataFrame, bundle: Bundle) -> dict:
    p = bundle.probability(rows)
    y = rows["is_fraud"].to_numpy()
    reviewed = p >= bundle.threshold
    return {
        "model_version": bundle.model_version,
        "threshold": bundle.threshold,
        "pr_auc": pr_auc(y, p),
        "recall_at_review_rate": recall_at_rate(y, p),
        "reviewed": int(reviewed.sum()),
        "money_cost_cents": money_cost(rows["amount_cents"].to_numpy(), y, reviewed),
    }


def promote(champion_cost: int, candidate_cost: int) -> bool:
    """Strictly cheaper in money. A tie keeps the champion."""
    return candidate_cost < champion_cost


def check(frame: pd.DataFrame, champion: Bundle, candidate: Bundle, window_days: tuple[int, int]) -> dict:
    rows = window(frame, window_days[0], window_days[1], candidate.as_of)
    champ = evaluate(rows, champion)
    cand = evaluate(rows, candidate)
    return {
        "window_days": list(window_days),
        "champion": champ,
        "candidate": cand,
        "promoted": promote(champ["money_cost_cents"], cand["money_cost_cents"]),
    }
