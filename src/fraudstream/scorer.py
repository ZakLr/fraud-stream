"""Live scoring: feature state, calibrated probability, decision, reasons, shadow score, drift, write-ahead logging."""

from __future__ import annotations

import threading
from collections import deque

import numpy as np
import pandas as pd

from .config import FEATURE_NAMES, FEATURE_VERSION, PSI_ALERT
from .drift import psi
from .features import FeatureState, LabelMismatch, UnknownPayment, apply
from .model import Bundle, load_bundle
from .recovery import restore
from .store import Store

DRIFT_EVERY = 500  # scored payments between drift checks
LIVE_WINDOW = 2000  # recent live vectors kept for drift


class Conflict(Exception):
    """The payment id is already in the state but no decision was stored for it."""


class Scorer:
    def __init__(self, store_path: str, model_path: str, shadow_path: str | None = None) -> None:
        self.store = Store(store_path)
        self.state: FeatureState = restore(self.store)
        self.next_seq = self.store.last_seq() + 1
        self.bundle: Bundle = load_bundle(model_path)
        self.shadow: Bundle | None = load_bundle(shadow_path) if shadow_path else None
        self.lock = threading.Lock()
        self.live: deque = deque(maxlen=LIVE_WINDOW)
        self.live_scores: deque = deque(maxlen=LIVE_WINDOW)
        self.scored = 0
        self.alerts = 0
        self.drift: dict = {"checked": False}

    def score(self, p: dict) -> dict:
        with self.lock:
            pid = p["payment_id"]
            if pid in self.state.payment_ids:
                cached = self.state.decisions.get(pid)
                if cached is None:
                    raise Conflict(f"payment {pid} is recorded without a stored decision")
                return {**cached, "duplicate": True}

            vec = self.state.vector(p["customer_id"], p["event_ts"], p["amount_cents"])
            X = pd.DataFrame([vec], columns=FEATURE_NAMES)
            prob = float(self.bundle.probability(X)[0])
            resp = {
                "payment_id": pid,
                "score": prob,
                "decision": "review" if prob >= self.bundle.threshold else "approve",
                "threshold": self.bundle.threshold,
                "top_reasons": self.bundle.reasons(X),
                "model_version": self.bundle.model_version,
                "feature_version": FEATURE_VERSION,
                "shadow_score": float(self.shadow.probability(X)[0]) if self.shadow else None,
                "duplicate": False,
            }
            rec = {
                "seq": self.next_seq,
                "rec_type": "payment",
                "payment_id": pid,
                "customer_id": p["customer_id"],
                "merchant_id": p["merchant_id"],
                "amount_cents": p["amount_cents"],
                "event_ts": p["event_ts"],
                "arrival_ts": p["arrival_ts"],
                "is_duplicate": 0,
            }
            self._commit(rec, {"rec": rec, "features": vec, "response": resp})
            self._observe(vec, prob)
            return resp

    def label(self, p: dict) -> dict:
        """Idempotent by payment id. Only a new or changed label is logged and applied."""
        with self.lock:
            pid, new = p["payment_id"], int(p["is_fraud"])
            if pid not in self.state.payment_ids:
                raise UnknownPayment(pid)
            if (p["customer_id"], p["event_ts"]) != self.state.payment_meta[pid]:
                raise LabelMismatch(f"label for {pid} disagrees with the stored payment")
            old = self.state.labels.get(pid)
            if old is not None and old[0] == new:
                return {"payment_id": pid, "is_fraud": bool(new), "status": "unchanged"}
            rec = {
                "seq": self.next_seq,
                "rec_type": "label",
                "payment_id": pid,
                "customer_id": p["customer_id"],
                "event_ts": p["event_ts"],
                "arrival_ts": p["arrival_ts"],
                "is_fraud": new,
                "is_duplicate": 0,
            }
            self._commit(rec, {"rec": rec, "features": None})
            status = "applied" if old is None else "corrected"
            return {"payment_id": pid, "is_fraud": bool(new), "status": status}

    def _commit(self, rec: dict, body: dict) -> None:
        """Write ahead: the log row is durable before the in-memory state changes."""
        self.store.append([(rec["seq"], body)])
        apply(self.state, rec, body.get("response"))
        self.next_seq += 1

    def _observe(self, vec: list[int], prob: float) -> None:
        self.live.append(vec)
        self.live_scores.append(prob)
        self.scored += 1
        if self.scored % DRIFT_EVERY == 0:
            self._check_drift()

    def _check_drift(self) -> None:
        live = np.asarray(self.live)
        features = {name: psi(self.bundle.reference[name], live[:, i]) for i, name in enumerate(FEATURE_NAMES)}
        score = psi(self.bundle.reference_scores, np.asarray(self.live_scores))
        alert = max(max(features.values()), score) > PSI_ALERT
        self.alerts += int(alert)
        self.drift = {
            "checked": True,
            "scored": self.scored,
            "feature_psi": features,
            "score_psi": score,
            "alert": alert,
            "alerts_total": self.alerts,
        }
