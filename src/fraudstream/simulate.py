"""Synthetic card payments with a fixed seed. The data is fake: nothing here describes real payments."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DAY, DAYS, HOUR, MAX_LABEL_DELAY, MAX_LATENESS, PATTERN_START_DAY, SEED

LATE_MERCHANTS = 40  # only the new mule pattern pays these merchants
RISKY_MERCHANTS = 10
RISKY_SHARE = 0.01  # share of legit payments routed to a risky merchant
RISKY_FRAUD = 0.5  # share of those payments that are fraud
CARD_TESTING_RATE = 0.0008  # per customer per day
TAKEOVER_RATE = 0.0006
MULE_RATE = 0.0008  # per customer per day, only from PATTERN_START_DAY
LATE_SHARE = 0.03
DUPLICATE_SHARE = 0.01

COLUMNS = [
    "seq",
    "rec_type",
    "payment_id",
    "customer_id",
    "merchant_id",
    "device_id",
    "amount_cents",
    "event_ts",
    "arrival_ts",
    "is_fraud",
    "pattern",
    "is_duplicate",
]


def simulate(
    n_customers: int = 1000,
    n_merchants: int = 400,
    days: int = DAYS,
    seed: int = SEED,
    pattern_start_day: int = PATTERN_START_DAY,
) -> pd.DataFrame:
    """Return the record stream in arrival order: payments, duplicate payments and delayed labels."""
    rng = np.random.default_rng(seed)
    common = np.arange(n_merchants - LATE_MERCHANTS)
    late = np.arange(n_merchants - LATE_MERCHANTS, n_merchants)
    risky = rng.choice(common, RISKY_MERCHANTS, replace=False)
    favourites = rng.choice(common, (n_customers, 5))
    typical = rng.lognormal(3.5, 0.6, n_customers)  # euros
    rate = rng.gamma(2.0, 0.25, n_customers)  # payments per day
    rows: list[tuple] = []

    def new_device() -> int:
        return -(len(rows) + 1)  # negative ids never clash with customer ids

    def emit(cust, t, euros, merchant, device, fraud, pattern) -> None:
        rows.append((int(cust), int(merchant), int(device), max(1, round(euros * 100)), int(t), int(fraud), pattern))

    for cust in range(n_customers):
        for t in np.sort(rng.uniform(0, days * DAY, rng.poisson(rate[cust] * days))).astype(np.int64):
            amount = typical[cust] * rng.lognormal(0, 0.5)
            if rng.random() < RISKY_SHARE:
                fraud = rng.random() < RISKY_FRAUD
                emit(cust, t, amount, rng.choice(risky), cust, fraud, "collusive_merchant" if fraud else "legit")
            else:
                merchant = favourites[cust, rng.integers(5)] if rng.random() < 0.8 else rng.choice(common)
                device = new_device() if rng.random() < 0.02 else cust
                emit(cust, t, amount, merchant, device, 0, "legit")

    for cust, day in np.argwhere(rng.random((n_customers, days)) < CARD_TESTING_RATE):
        device, t = new_device(), day * DAY + int(rng.integers(DAY))
        for _ in range(int(rng.integers(5, 13))):
            emit(cust, t, rng.uniform(0.5, 3.0), rng.choice(common), device, 1, "card_testing")
            t += int(rng.integers(20, 90))

    for cust, day in np.argwhere(rng.random((n_customers, days)) < TAKEOVER_RATE):
        t = day * DAY + int(rng.integers(HOUR, 5 * HOUR))
        amount = typical[cust] * rng.uniform(4, 8)
        emit(cust, t, amount, rng.choice(common), new_device(), 1, "account_takeover")

    active = np.arange(days) >= pattern_start_day
    mule = (rng.random((n_customers, days)) < MULE_RATE) & active[None, :]
    for cust, day in np.argwhere(mule):
        device, t = new_device(), day * DAY + int(rng.integers(DAY))
        for _ in range(int(rng.integers(3, 5))):
            emit(cust, t, typical[cust] * rng.uniform(1.5, 3.0), rng.choice(late), device, 1, "mule_cashout")
            t += int(rng.integers(600, 1800))

    df = pd.DataFrame(
        rows, columns=["customer", "merchant", "device", "amount_cents", "event_ts", "is_fraud", "pattern"]
    )
    is_late = rng.random(len(df)) < LATE_SHARE
    lateness = np.where(is_late, rng.integers(60, MAX_LATENESS + 1, len(df)), rng.integers(0, 31, len(df)))
    df["payment_id"] = [f"p{i:07d}" for i in range(len(df))]
    df["event_ts"] = df["event_ts"].astype(np.int64)
    df["arrival_ts"] = df["event_ts"] + lateness
    df["rec_type"] = "payment"
    df["is_duplicate"] = 0

    dup = df[rng.random(len(df)) < DUPLICATE_SHARE].copy()
    dup["arrival_ts"] = dup["arrival_ts"] + rng.integers(60, 1800, len(dup))
    dup["is_duplicate"] = 1

    labels = df.copy()
    labels["rec_type"] = "label"
    labels["arrival_ts"] = df["event_ts"] + rng.integers(DAY, MAX_LABEL_DELAY + 1, len(df))

    out = pd.concat([df, dup, labels], ignore_index=True)
    out["rec_order"] = (out["rec_type"] == "label").astype(int)
    out = out.sort_values(["arrival_ts", "rec_order", "payment_id"], kind="stable").reset_index(drop=True)
    out.insert(0, "seq", np.arange(len(out)))
    out["customer_id"] = "c" + out["customer"].astype(str).str.zfill(5)
    out["merchant_id"] = "m" + out["merchant"].astype(str).str.zfill(3)
    out["device_id"] = out["device"].astype(str)
    return out[COLUMNS]
