# Design notes

[Back to the README](../README.md)

## Design decisions

1. **One feature definition, two executors.** The online path is Python code over per-customer deques. The offline path is SQL in DuckDB. Both follow the same rules: a record counts only if it arrived earlier (sequence order), and only events in `(t - window, t]` count. Trade-off: two implementations must agree. `parity.py` and `tests/test_parity.py` check every payment, so a drift between the two shows up as a failing number, not as a silent bias.
2. **Write-ahead log plus snapshots, not an in-memory store.** Each record is committed to SQLite before the state changes. A snapshot is taken every 2,000 records. Recovery loads the snapshot and replays the log. Trade-off: each `POST /score` pays one SQLite commit, which is part of the latency above. Records not yet flushed (at most 100 in the ingest path) are reprocessed after a crash, which is safe because replay is deterministic.
3. **Money cost, not accuracy, sets the threshold.** The threshold is the one that minimises review fees plus missed fraud on a validation window. Probabilities come from Platt scaling fitted on a window that the booster never saw. Trade-off: the threshold depends on the assumed review fee (150 cents, in `config.py`). A different fee gives a different threshold, and the fee here is an assumption, not a measured cost.

## Limits

- Synthetic data only. The fraud rates, patterns and label delays are chosen by the author. Real card fraud looks different.
- Devices are generated but not used as features. A new-device signal would need a device-first-seen state.
- Labels are not checked against any real case system. A repeated label changes nothing, a corrected label is applied once, and a label for an unknown payment gets a 404.
- In-memory state lives in one process. The service runs with one worker. There is no shared state across replicas.
- The eviction in `features.py` pops from the front of each deque only. Results stay exact because every read filters by time, but memory can hold dead entries longer than needed.
- Latency numbers come from one client on one machine. They are not a load test.
- The Docker image has not been built or tested yet.
