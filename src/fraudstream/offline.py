"""Point-in-time features built in DuckDB. Mirrors features.feature_vector. leaky=True is the bug we measure."""

from __future__ import annotations

import duckdb
import pandas as pd

from .config import FEATURE_NAMES, HORIZON, WINDOWS


def build_offline(records: pd.DataFrame, leaky: bool = False) -> pd.DataFrame:
    """Honest build: a record counts only if it arrived before the payment (seq order).

    leaky=True ignores arrival order and label maturity, so it sees the payment's own
    label and labels that arrive days later. It is the classic target-leak bug.
    """
    pays = records[(records.rec_type == "payment") & (records.is_duplicate == 0)]
    pays = pays[["payment_id", "customer_id", "merchant_id", "amount_cents", "event_ts", "seq"]]
    labels = records[records.rec_type == "label"][["payment_id", "customer_id", "event_ts", "seq", "is_fraud"]]
    con = duckdb.connect()
    con.register("pays", pays)
    con.register("labels", labels)

    arrived_before = "TRUE" if leaky else "q.seq < p.seq"
    label_arrived_before = "TRUE" if leaky else "l.seq < p.seq"  # a label counts once it has arrived
    if leaky:
        arrived_before = "q.payment_id <> p.payment_id"

    cols = []
    for name, width in WINDOWS.items():
        inside = f"q.event_ts > p.event_ts - {width}"
        cols += [
            f"COUNT(CASE WHEN {inside} THEN 1 END) AS cnt_{name}",
            f"COALESCE(SUM(CASE WHEN {inside} THEN q.amount_cents END), 0)::BIGINT AS sum_cents_{name}",
            f"COUNT(DISTINCT CASE WHEN {inside} THEN q.merchant_id END) AS dist_merch_{name}",
        ]
    feat_sql = f"""
        SELECT p.payment_id,
               COALESCE(p.event_ts - MAX(q.event_ts), {HORIZON}) AS secs_since_last,
               p.amount_cents AS amount_cents,
               CAST(FLOOR((p.event_ts % 86400) / 3600) AS BIGINT) AS hour,
               {", ".join(cols)}
        FROM pays p LEFT JOIN pays q
          ON q.customer_id = p.customer_id AND {arrived_before}
         AND q.event_ts <= p.event_ts AND q.event_ts > p.event_ts - {HORIZON}
        GROUP BY p.payment_id, p.event_ts, p.amount_cents
    """
    # the label in force for each earlier payment is its latest label record that has arrived
    label_sql = f"""
        WITH seen AS (
          SELECT p.payment_id AS pid, l.payment_id AS qid, l.is_fraud,
                 ROW_NUMBER() OVER (PARTITION BY p.payment_id, l.payment_id ORDER BY l.seq DESC) AS rn
          FROM pays p JOIN labels l
            ON l.customer_id = p.customer_id AND {label_arrived_before}
           AND l.event_ts <= p.event_ts AND l.event_ts > p.event_ts - {HORIZON}
        )
        SELECT pid AS payment_id, COUNT(*) AS fraud_labels_7d
        FROM seen WHERE rn = 1 AND is_fraud = 1 GROUP BY pid
    """
    lab = con.execute(label_sql).fetchdf()
    feats = con.execute(feat_sql).fetchdf().merge(lab, on="payment_id", how="left")
    feats["fraud_labels_7d"] = feats["fraud_labels_7d"].fillna(0)
    con.close()
    return feats.set_index("payment_id")[FEATURE_NAMES].astype("int64")
