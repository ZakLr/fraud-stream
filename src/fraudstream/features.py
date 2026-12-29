"""The feature definition and the online state. offline.py must reproduce feature_vector exactly (see parity.py)."""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field

import pandas as pd

from .config import DAY, EVICT_AFTER, FEATURE_NAMES, HORIZON, HOUR, WINDOWS


class UnknownPayment(Exception):
    """A label arrived for a payment the state has never seen."""


class LabelMismatch(Exception):
    """A label's customer or event time disagrees with the stored payment."""


@dataclass
class _Customer:
    payments: deque = field(default_factory=deque)  # (event_ts, amount_cents, merchant_id), arrival order
    fraud_labels: deque = field(default_factory=deque)  # event_ts of payments later confirmed as fraud


def feature_vector(payments, fraud_times, t: int, amount_cents: int) -> list[int]:
    """Features for a payment at event time t. Only events in (t - window, t] count."""
    recent = [p for p in payments if t - HORIZON < p[0] <= t]
    out: list[int] = []
    for width in WINDOWS.values():
        win = [p for p in recent if p[0] > t - width]
        out += [len(win), sum(p[1] for p in win), len({p[2] for p in win})]
    last = max((p[0] for p in recent), default=None)
    out.append(HORIZON if last is None else t - last)
    out += [amount_cents, (t % DAY) // HOUR]
    out.append(sum(1 for e in fraud_times if t - HORIZON < e <= t))
    return out


class FeatureState:
    """Per-customer state built from records in arrival order."""

    def __init__(self) -> None:
        self.customers: dict[str, _Customer] = {}
        self.payment_ids: set[str] = set()
        self.decisions: dict[str, dict] = {}  # payment_id -> response, only when the service scored it
        self.payment_meta: dict[str, tuple[str, int]] = {}  # payment_id -> (customer_id, event_ts)
        self.labels: dict[str, tuple[int]] = {}  # payment_id -> (is_fraud,): the current label, one per payment
        self.clock = 0  # newest arrival_ts seen

    def vector(self, customer_id: str, event_ts: int, amount_cents: int) -> list[int]:
        cust = self.customers.get(customer_id)
        if cust is None:
            return feature_vector((), (), event_ts, amount_cents)
        return feature_vector(cust.payments, cust.fraud_labels, event_ts, amount_cents)

    def add_payment(self, payment_id, customer_id, event_ts, amount_cents, merchant_id, arrival_ts) -> None:
        cust = self._touch(customer_id, arrival_ts)
        cust.payments.append((event_ts, amount_cents, merchant_id))
        self.payment_ids.add(payment_id)
        self.payment_meta[payment_id] = (customer_id, event_ts)

    def add_label(self, payment_id: str, is_fraud: bool, arrival_ts: int) -> str:
        """Set the label of a payment. Returns applied, corrected or unchanged; only the first two change state.

        The customer and event time come from the stored payment, so a label cannot move a payment elsewhere.
        """
        if payment_id not in self.payment_ids:
            raise UnknownPayment(payment_id)
        customer_id, event_ts = self.payment_meta[payment_id]
        old = self.labels.get(payment_id)
        new = int(bool(is_fraud))
        if old is not None and old[0] == new:
            return "unchanged"
        cust = self._touch(customer_id, arrival_ts)
        if old is not None and old[0] == 1:
            cust.fraud_labels.remove(event_ts)  # one entry per fraud label; same event_ts means same window
        if new:
            cust.fraud_labels.append(event_ts)
        self.labels[payment_id] = (new,)
        return "applied" if old is None else "corrected"

    def _touch(self, customer_id: str, arrival_ts: int) -> _Customer:
        self.clock = max(self.clock, arrival_ts)
        cust = self.customers.setdefault(customer_id, _Customer())
        cutoff = self.clock - EVICT_AFTER
        # shortcut: pops from the front only, so a dead entry behind a live one stays until the front clears.
        # Reads still filter by time, so results are exact. Upgrade to a sorted structure if memory matters.
        while cust.payments and cust.payments[0][0] < cutoff:
            cust.payments.popleft()
        while cust.fraud_labels and cust.fraud_labels[0] < cutoff:
            cust.fraud_labels.popleft()
        return cust

    def digest(self) -> str:
        h = hashlib.sha256(repr(self.clock).encode())
        for cid in sorted(self.customers):
            cust = self.customers[cid]
            h.update(repr((cid, list(cust.payments), list(cust.fraud_labels))).encode())
        h.update(repr(sorted(self.payment_ids)).encode())
        h.update(repr(sorted(self.labels.items())).encode())
        return h.hexdigest()


def apply(state: FeatureState, rec: dict, response: dict | None = None) -> None:
    """Change state by one record. Duplicate payments change nothing."""
    if rec["rec_type"] == "label":
        state.add_label(rec["payment_id"], rec["is_fraud"], rec["arrival_ts"])
    elif not rec["is_duplicate"]:
        state.add_payment(
            rec["payment_id"], rec["customer_id"], rec["event_ts"], rec["amount_cents"], rec["merchant_id"],
            rec["arrival_ts"],
        )
        if response is not None:
            state.decisions[rec["payment_id"]] = response


def step(state: FeatureState, rec: dict) -> list[int] | None:
    """Features for a payment as of its arrival (None for labels and duplicates), then apply the record."""
    feats = None
    if rec["rec_type"] == "payment" and not rec["is_duplicate"]:
        feats = state.vector(rec["customer_id"], rec["event_ts"], rec["amount_cents"])
    apply(state, rec)
    return feats


def online_features(records: pd.DataFrame) -> pd.DataFrame:
    """Live-path feature values for every unique payment, indexed by payment_id."""
    state = FeatureState()
    rows: dict[str, list[int]] = {}
    for rec in records.to_dict("records"):
        feats = step(state, rec)
        if feats is not None:
            rows[rec["payment_id"]] = feats
    return pd.DataFrame.from_dict(rows, orient="index", columns=FEATURE_NAMES).astype("int64")
