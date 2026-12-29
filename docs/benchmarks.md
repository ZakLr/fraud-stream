# Benchmarks

[Back to the README](../README.md)

## Results (synthetic data, held-out test window days 95 to 110)

Test set: 7,765 payments, 204 fraud. Fixed seed, one run. All numbers come from the files in `reports/`.

| Measure | v1 (champion before retrain) | v2 (retrained, promoted) | Source |
|---|---|---|---|
| PR-AUC | 0.735 | 0.784 | `offline.json` |
| Recall at 2% of payments reviewed | 0.681 | 0.721 | `offline.json` |
| Money cost, EUR (review fee plus missed fraud) | 6,181.28 | 3,377.43 | `offline.json` |
| Money saved vs rule baseline, EUR (rule cost 5,667.06) | -514.22 | +2,289.63 | `offline.json` |
| New pattern `mule_cashout`, share reviewed | 0 of 25 | 16 of 25 | `offline.json` |

- Retraining check, window days 89 to 95: v1 PR-AUC 0.624, cost 4,681.38 EUR; v2 PR-AUC 0.713, cost 2,364.48 EUR. v2 promoted (`train.json`).
- Leaky feature build (same recipe, arrival order and label maturity ignored): test PR-AUC 0.952 against 0.735 honest. That is +0.217 points, or 1.30 times the honest score (`offline.json`).
- Parity, online against offline: 0 mismatched values out of 61,909 payments, max difference 0 (`offline.json`).
- Crash recovery: worker killed after logged position 75,999. Snapshot at 73,999, so 2,000 log entries were replayed. 0 feature mismatches across 61,909 payments, and the final state digest equals an uninterrupted run (`recovery.json`).
- HTTP on port 8108, one keep-alive connection, sequential, same machine: 1,473 `POST /score` and 1,527 `POST /labels`. Score latency p50 12.32 ms, p95 19.88 ms, p99 29.58 ms. 124.2 requests per second across both endpoints. 1,455 scores match the offline model to 1e-9. 18 duplicates returned the stored decision (`http.json`). Latency varies between runs; earlier runs gave p50 12.58 to 14.52 ms and p99 36 to 56 ms.
- Drift on the test window: score PSI 0.0056, highest feature PSI 0.0077. No alert fired, which means this synthetic test window did not drift in its inputs (`offline.json`, `http.json`).

Weak results, not tuned away:
- v2 sends 439 test payments to review, v1 sends 133, because v2's money-based threshold is lower. Part of the gain in caught fraud comes from more reviews. The fair comparison at an equal review rate is the 2% row: 0.721 against 0.681.
- v1 costs more money than the rule baseline on the test window. Its threshold was chosen on days 36 to 43 and was not re-tuned on the test window.
- The new pattern has only 25 payments in the test window. The 0.64 recall for v2 rests on 16 of them.
- Drift PSI never crossed 0.25 on the test window, so the alert path is covered by unit tests, not by a real drift event in the data.
