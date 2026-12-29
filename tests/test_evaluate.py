from dataclasses import replace

import pandas as pd

from fraudstream.config import RULE_AMOUNT_CENTS
from fraudstream.drift import psi
from fraudstream.evaluate import money_cost, recall_at_rate, rule_reviewed
from fraudstream.retrain import check, promote


def test_money_cost_counts_review_fees_and_missed_fraud():
    # two reviews at 150 cents each, plus the unreviewed fraud of 300 cents
    assert money_cost([100, 200, 300], [1, 0, 1], [1, 1, 0]) == 2 * 150 + 300


def test_recall_at_review_rate_uses_top_scores():
    assert recall_at_rate([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.1], rate=0.5) == 0.5


def test_rule_baseline_flags_large_amounts_and_bursts():
    X = pd.DataFrame({"amount_cents": [RULE_AMOUNT_CENTS, 100, 100], "cnt_1h": [0, 5, 4]})
    assert rule_reviewed(X).tolist() == [True, True, False]


def test_psi_is_zero_for_identical_samples(records):
    values = records["amount_cents"].to_numpy()[:5000]
    assert psi(values, values) < 1e-9


def test_psi_flags_a_shift():
    ref = [1.0, 2.0, 3.0, 4.0, 5.0] * 200
    assert psi(ref, [x + 3.0 for x in ref]) > 0.25


def test_psi_rejects_empty_samples():
    try:
        psi([], [1.0])
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_promotion_needs_strictly_lower_money_cost():
    assert promote(100, 99) is True
    assert promote(100, 100) is False


def test_identical_candidate_is_not_promoted(frame, champion):
    result = check(frame, champion, replace(champion, as_of=102), (89, 95))
    assert result["promoted"] is False
