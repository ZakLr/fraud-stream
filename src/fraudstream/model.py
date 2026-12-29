"""LightGBM scorer, Platt calibration, and the review threshold chosen by money cost."""

from __future__ import annotations

import pickle
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .config import FEATURE_NAMES, REVIEW_COST_CENTS, SEED

PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 50,
    "feature_fraction": 0.9,
    "bagging_fraction": 0.9,
    "bagging_freq": 1,
    "seed": SEED,
    "deterministic": True,
    "num_threads": 1,
    "verbose": -1,
}
ROUNDS = 300
TOP_REASONS = 3
THRESHOLD_GRID = np.linspace(0.0, 1.0, 1001)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


@dataclass
class Bundle:
    model_version: str
    booster: lgb.Booster
    platt: LogisticRegression
    threshold: float
    reference: pd.DataFrame  # calibration-window sample: the PSI baseline for each feature
    reference_scores: np.ndarray  # the same sample scored: the PSI baseline for scores
    as_of: int  # day the labels were frozen for this model

    def probability(self, X: pd.DataFrame) -> np.ndarray:
        """Calibrated probability of fraud."""
        z = _logit(self.booster.predict(X[FEATURE_NAMES])).reshape(-1, 1)
        return self.platt.predict_proba(z)[:, 1]

    def reasons(self, X: pd.DataFrame) -> list[dict]:
        """Top features that pushed one payment towards fraud, as raw LightGBM log-odds contributions."""
        X = X[FEATURE_NAMES]
        contrib = self.booster.predict(X, pred_contrib=True)[0][:-1]
        top = np.argsort(-contrib)[:TOP_REASONS]
        return [
            {
                "feature": FEATURE_NAMES[i],
                "value": int(X.iloc[0, i]),
                "log_odds_contribution": round(float(contrib[i]), 4),
            }
            for i in top
            if contrib[i] > 0
        ]


def fit_booster(X: pd.DataFrame, y: np.ndarray) -> lgb.Booster:
    return lgb.train(PARAMS, lgb.Dataset(X[FEATURE_NAMES], label=y), num_boost_round=ROUNDS)


def fit_platt(booster: lgb.Booster, X: pd.DataFrame, y: np.ndarray) -> LogisticRegression:
    """Platt scaling on a window the booster was not fitted on."""
    z = _logit(booster.predict(X[FEATURE_NAMES])).reshape(-1, 1)
    return LogisticRegression().fit(z, y)


def best_threshold(p: np.ndarray, amounts: np.ndarray, y: np.ndarray) -> float:
    """Threshold on the calibrated probability that minimises review fee plus missed fraud (cents)."""
    fraud = np.asarray(y).astype(bool)
    amounts = np.asarray(amounts, dtype=np.int64)
    cost = np.empty(len(THRESHOLD_GRID))
    for i, t in enumerate(THRESHOLD_GRID):
        reviewed = p >= t
        cost[i] = REVIEW_COST_CENTS * reviewed.sum() + amounts[fraud & ~reviewed].sum()
    return float(THRESHOLD_GRID[int(np.argmin(cost))])


def save_bundle(bundle: Bundle, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(bundle, f)


def load_bundle(path: str) -> Bundle:
    with open(path, "rb") as f:
        return pickle.load(f)  # local artifact written by save_bundle
