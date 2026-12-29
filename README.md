# fraud-stream

**Score card payments as they arrive, with the same features in training and live.**

[![ci](https://github.com/ZakLr/fraud-stream/actions/workflows/ci.yml/badge.svg)](https://github.com/ZakLr/fraud-stream/actions/workflows/ci.yml) ![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-0f766e) [![MIT license](https://img.shields.io/badge/license-MIT-0f766e)](LICENSE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/overview-dark.svg">
  <img alt="A new fraud pattern: 0 of 25 caught by the first model, 16 of 25 after retraining" src="docs/images/overview-light.svg">
</picture>

Many fraud models look good in training and fail live, because the live features are computed in a different way. fraud-stream computes them twice, once in the live service and once in SQL for training, and checks that both match on every payment.

- **Real-time scoring** with the main reasons for each decision.
- **Messy events are handled.** Late events, repeated events and corrected fraud labels are counted once.
- **Crash recovery.** The service rebuilds its exact state from a log.
- **Retraining with a gate.** A new model goes live only if it costs less money on later data.
- **Drift checks** on the inputs and the scores.

## Quickstart

```bash
git clone https://github.com/ZakLr/fraud-stream && cd fraud-stream
pip install -e ".[dev]"
python demo.py        # simulates the payments, trains two models, about 10 seconds
```

Run every step, including the live service:

```bash
python bench/01_train.py && python bench/02_offline.py
python bench/03_recovery.py      # kills the worker, then compares its state
python bench/04_http.py          # scores payments over HTTP
```

## How it works

```mermaid
flowchart LR
  G[Seeded synthetic stream] --> W[Write-ahead log, SQLite]
  W --> O[Online features, in-memory state]
  G --> D[Offline features, DuckDB point-in-time]
  O --> P{Parity check}
  D --> P
  D --> T[Train, calibrate, threshold by money]
  T --> API[FastAPI POST /score]
  O --> API
```

## Results

All payments are synthetic, so these numbers do not transfer to real cards.

| Test | Result |
|---|---|
| Live features against training features | 0 differences in 61,909 payments |
| Fraud caught when 2% of payments are reviewed | 68% before retraining, 72% after |
| State after a crash | identical to a run without a crash |
| Time to score one payment over HTTP | 12.3 ms median, 29.6 ms p99 |

**A mistake worth showing:** if the training data ignores when each label arrived, the score (PR-AUC) jumps from 0.735 to 0.952. It looks great and it is wrong. [All benchmarks](docs/benchmarks.md)

## Project structure

```text
src/fraudstream/      simulator, features, model, scorer, API, drift, recovery
bench/                train, evaluate, crash test, HTTP test
reports/              benchmark output, as JSON
docs/                 benchmarks, design notes, images
tests/                48 tests
```

## Good to know

One process, synthetic data, and a review cost that I chose (EUR 1.50). The second model also sends more payments to review, which explains part of its gain. [Design notes and limits](docs/design.md)

MIT license. Made by [Zakaria Lourghi](https://github.com/ZakLr).
