"""Step 3: start a worker process, kill it mid-stream, recover from disk, and check every feature value."""

import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from _common import DATA, ROOT, bootstrap, write_report

bootstrap()

from fraudstream.features import FeatureState, step  # noqa: E402
from fraudstream.recovery import ingest, restore  # noqa: E402
from fraudstream.store import Store  # noqa: E402

KILL_AT_SHARE = 0.6


def reference_run(rows: list[dict]) -> tuple[dict, str]:
    """Uninterrupted run: feature value of every payment, and the final state digest."""
    state = FeatureState()
    feats = {}
    for rec in rows:
        vec = step(state, rec)
        if vec is not None:
            feats[rec["payment_id"]] = vec
    return feats, state.digest()


def main() -> None:
    rows = pd.read_pickle(DATA / "records.pkl").to_dict("records")
    ref_feats, ref_digest = reference_run(rows)

    store_path = DATA / "recovery_store.sqlite"
    for suffix in ("", "-wal", "-shm"):
        Path(str(store_path) + suffix).unlink(missing_ok=True)
    records_path = DATA / "records.pkl"
    kill_at = int(len(rows) * KILL_AT_SHARE)

    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.Popen(
        [sys.executable, "-m", "fraudstream.crash_worker", "--store", str(store_path), "--records", str(records_path)],
        cwd=str(ROOT),
        env=env,
    )
    started = time.time()
    probe = Store(str(store_path))
    while probe.last_seq() < kill_at and proc.poll() is None and time.time() - started < 80:
        time.sleep(0.05)
    worker_finished_first = proc.poll() is not None
    proc.kill()  # our own child process only
    proc.wait()
    killed_after_seq = probe.last_seq()
    probe.close()

    store = Store(str(store_path))
    snapshot_seq = store.load_snapshot()[0]
    replayed = killed_after_seq - snapshot_seq
    recovered = restore(store)
    ingest(store, recovered, rows)

    logged = {}
    for _, body in store.log_after(-1):
        rec = body["rec"]
        if rec["rec_type"] == "payment" and not rec["is_duplicate"]:
            logged[rec["payment_id"]] = body["features"]
    mismatches = sum(1 for pid, vec in ref_feats.items() if logged.get(pid) != vec)
    store.close()

    write_report(
        "recovery.json",
        {
            "records_total": len(rows),
            "kill_requested_at_seq": kill_at,
            "worker_finished_before_kill": worker_finished_first,
            "killed_after_logged_seq": killed_after_seq,
            "snapshot_seq": snapshot_seq,
            "entries_replayed_from_log": replayed,
            "payments_checked": len(ref_feats),
            "feature_mismatches_after_recovery": mismatches,
            "state_digest_matches_uninterrupted_run": recovered.digest() == ref_digest,
            "seconds": round(time.time() - started, 1),
        },
    )


if __name__ == "__main__":
    main()
