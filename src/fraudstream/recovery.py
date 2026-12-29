"""Ingest records through the write-ahead log, and rebuild state from snapshot plus log after a crash."""

from __future__ import annotations

from .features import FeatureState, apply, step
from .store import Store

FLUSH_EVERY = 100  # records per committed batch
SNAPSHOT_EVERY = 20  # batches per snapshot, i.e. one snapshot per 2000 records


def restore(store: Store) -> FeatureState:
    """Load the newest snapshot, then replay the log entries written after it."""
    seq, state = store.load_snapshot()
    for _, body in store.log_after(seq):
        apply(state, body["rec"], body.get("response"))
    return state


def ingest(
    store: Store,
    state: FeatureState,
    records: list[dict],
    stop: int | None = None,
    flush_every: int = FLUSH_EVERY,
    snapshot_every: int = SNAPSHOT_EVERY,
) -> None:
    """Process records after the last logged seq. Each batch is committed before its snapshot is taken."""
    end = len(records) if stop is None else stop
    pending: list[tuple[int, dict]] = []
    batches = 0
    for rec in records[store.last_seq() + 1 : end]:
        feats = step(state, rec)
        pending.append((rec["seq"], {"rec": rec, "features": feats}))
        if len(pending) == flush_every:
            store.append(pending)
            pending = []
            batches += 1
            if batches % snapshot_every == 0:
                store.save_snapshot(rec["seq"], state)
    if pending:
        store.append(pending)
