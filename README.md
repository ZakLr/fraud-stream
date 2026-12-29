<p align="center">
  <img src="docs/images/banner.svg" alt="fraud-stream. A heron picks one red card out of a river of payment cards">
</p>

<p align="center"><b>Score card payments as they arrive, with the same features in training and live.</b></p>

<p align="center"><a href="#try-it">Try it</a> &nbsp;·&nbsp; <a href="#how-it-works">How it works</a> &nbsp;·&nbsp; <a href="#does-it-work">Does it work?</a> &nbsp;·&nbsp; <a href="docs/design.md">Design notes</a></p>

<p align="center"><a href="https://github.com/ZakLr/fraud-stream/actions/workflows/ci.yml"><img src="https://github.com/ZakLr/fraud-stream/actions/workflows/ci.yml/badge.svg" alt="ci"></a> <img src="https://img.shields.io/badge/python-3.11%2B-0f766e" alt="Python 3.11+"> <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0f766e" alt="MIT license"></a></p>

Many fraud models look great in training and then fail in real life. Often the model is fine. The numbers it receives live are just not the numbers it learned from.

fraud-stream computes every feature twice, once live and once in SQL for training, and compares them payment by payment.

- **Scores in real time**, and gives the main reasons for each score.
- **Handles messy events.** Late, repeated or corrected? Each one counts once.
- **Survives a crash.** It rebuilds its exact state from a log.
- **Retrains with a gate.** A new model goes live only if it saves money on later data.
- **Notices drift** in the inputs and the scores.

<img src="docs/images/demo.svg" alt="Animated terminal showing real output from the project, shortened">

## Try it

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

<img src="docs/images/how-it-works.svg" alt="Live and training features are computed separately and compared before scoring and retraining">

## Does it work?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/results-dark.svg">
  <img alt="A new fraud pattern: 0 of 25 caught by the first model, 16 of 25 after retraining" src="docs/images/results-light.svg">
</picture>

All payments are synthetic, so these numbers do not transfer to real cards.

| Test | Result |
|---|---|
| Live features against training features | 0 differences in 61,909 payments |
| Fraud caught when 2% of payments are reviewed | 68% before retraining, 72% after |
| State after a crash | identical to a run without a crash |
| Time to score one payment over HTTP | 12.3 ms median, 29.6 ms p99 |

**A mistake worth showing:** if the training data ignores when each label arrived, the score (PR-AUC) jumps from 0.735 to 0.952. It looks great and it is wrong. [All benchmarks](docs/benchmarks.md)

## What's in the box

```text
src/fraudstream/      simulator, features, model, scorer, API, drift, recovery
bench/                train, evaluate, crash test, HTTP test
reports/              benchmark output, as JSON
docs/                 benchmarks, design notes, images
tests/                48 tests
```

## Good to know

One process, synthetic data, and a review cost that I chose (EUR 1.50). The second model also sends more payments to review, which explains part of its gain. The full list is in the [design notes](docs/design.md).

Found a bug? [Open an issue](https://github.com/ZakLr/fraud-stream/issues), I'd like to see it.

---

<p align="center">Made by <a href="https://github.com/ZakLr">Zakaria Lourghi</a> · MIT license</p>
