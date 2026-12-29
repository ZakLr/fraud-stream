"""Step 4: real HTTP service on port 8108. Replays the stream after the warm-up point and times POST /score."""

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

from _common import DATA, MODELS, ROOT, bootstrap, write_report

bootstrap()

from fraudstream.config import TEST_WINDOW  # noqa: E402
from fraudstream.features import FeatureState  # noqa: E402
from fraudstream.model import load_bundle  # noqa: E402
from fraudstream.recovery import ingest  # noqa: E402
from fraudstream.store import Store  # noqa: E402

PORT = 8108
REQUESTS_LIMIT = 3000
DAY = 86_400


def payment_body(rec: dict) -> dict:
    return {
        "payment_id": rec["payment_id"],
        "customer_id": rec["customer_id"],
        "merchant_id": rec["merchant_id"],
        "amount_cents": int(rec["amount_cents"]),
        "event_ts": int(rec["event_ts"]),
        "arrival_ts": int(rec["arrival_ts"]),
    }


def label_body(rec: dict) -> dict:
    return {
        "payment_id": rec["payment_id"],
        "customer_id": rec["customer_id"],
        "event_ts": int(rec["event_ts"]),
        "arrival_ts": int(rec["arrival_ts"]),
        "is_fraud": bool(rec["is_fraud"]),
    }


def main() -> None:
    rows = pd.read_pickle(DATA / "records.pkl").to_dict("records")
    champion = load_bundle(str(MODELS / "champion.pkl"))
    shadow_name = "v1.pkl" if champion.model_version == "v2" else "v2.pkl"
    start_seq = next(r["seq"] for r in rows if r["arrival_ts"] >= TEST_WINDOW[0] * DAY)

    store_path = DATA / "http_store.sqlite"
    for suffix in ("", "-wal", "-shm"):
        Path(str(store_path) + suffix).unlink(missing_ok=True)
    warm = Store(str(store_path))
    ingest(warm, FeatureState(), rows, stop=start_seq)  # history before the test window
    warm.close()

    frame = pd.read_pickle(DATA / "frame.pkl")  # honest offline features (from step 1)
    offline_prob = dict(zip(frame.index, champion.probability(frame)))

    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT / "src"),
        "FRAUD_STORE": str(store_path),
        "FRAUD_MODEL": str(MODELS / "champion.pkl"),
        "FRAUD_SHADOW": str(MODELS / shadow_name),
    }
    log = open(DATA / "uvicorn.log", "w", encoding="utf-8")
    server = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "fraudstream.service:create_app_from_env", "--factory",
         "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
        cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    client = httpx.Client(base_url=f"http://127.0.0.1:{PORT}", timeout=30)
    try:
        deadline = time.time() + 60
        while True:
            try:
                if client.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if time.time() > deadline or server.poll() is not None:
                raise RuntimeError("service did not start on port 8108")
            time.sleep(0.5)

        latencies, mismatches, duplicates_ok, dup_seen, labels = [], 0, 0, 0, 0
        checked = 0
        sent = 0
        started = time.perf_counter()
        for rec in rows[start_seq:]:
            if sent >= REQUESTS_LIMIT:
                break
            if rec["rec_type"] == "label":
                client.post("/labels", json=label_body(rec)).raise_for_status()
                labels += 1
            else:
                t = time.perf_counter()
                resp = client.post("/score", json=payment_body(rec))
                latencies.append(time.perf_counter() - t)
                resp.raise_for_status()
                body = resp.json()
                if rec["is_duplicate"]:
                    dup_seen += 1
                    duplicates_ok += int(body["duplicate"] is True)
                elif abs(body["score"] - offline_prob[rec["payment_id"]]) > 1e-9:
                    mismatches += 1
                else:
                    checked += 1
            sent += 1
        elapsed = time.perf_counter() - started
        drift = client.get("/drift").json()
    finally:
        server.kill()  # our own child process only
        server.wait()
        log.close()
        client.close()

    lat_ms = np.asarray(latencies) * 1000
    write_report(
        "http.json",
        {
            "port": PORT,
            "client": "httpx, one keep-alive connection, sequential, same machine",
            "score_requests": len(latencies),
            "label_requests": labels,
            "duplicate_requests_checked": dup_seen,
            "duplicates_returned_cached_decision": duplicates_ok,
            "latency_ms": {
                "p50": round(float(np.percentile(lat_ms, 50)), 2),
                "p95": round(float(np.percentile(lat_ms, 95)), 2),
                "p99": round(float(np.percentile(lat_ms, 99)), 2),
            },
            "throughput_requests_per_s": round((len(latencies) + labels) / elapsed, 1),
            "drift_endpoint": {k: drift.get(k) for k in ("scored", "score_psi", "alert", "alerts_total")},
            "score_mismatches_vs_offline": mismatches,
            "scores_compared": checked,
        },
    )


if __name__ == "__main__":
    main()
