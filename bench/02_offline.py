"""Step 2: held-out metrics, money vs rule baseline, new pattern, parity, leaky-build inflation, drift."""

import time

import pandas as pd

from _common import DATA, MODELS, bootstrap, write_report

bootstrap()

from fraudstream.config import DATA_END_DAY, FEATURE_NAMES, TEST_WINDOW, V1_SPLIT  # noqa: E402
from fraudstream.drift import psi  # noqa: E402
from fraudstream.evaluate import money_cost, pr_auc, rule_reviewed  # noqa: E402
from fraudstream.model import load_bundle  # noqa: E402
from fraudstream.parity import parity  # noqa: E402
from fraudstream.pipeline import build_frame, fit  # noqa: E402
from fraudstream.retrain import evaluate  # noqa: E402
from fraudstream.splits import window  # noqa: E402


def summarise(bundle, rows) -> dict:
    out = evaluate(rows, bundle)
    rule = rule_reviewed(rows)
    y = rows["is_fraud"].to_numpy()
    out["rule_money_cost_cents"] = money_cost(rows["amount_cents"].to_numpy(), y, rule)
    out["money_saved_vs_rule_cents"] = out["rule_money_cost_cents"] - out["money_cost_cents"]
    return out


def main() -> None:
    t0 = time.time()
    records = pd.read_pickle(DATA / "records.pkl")
    frame = pd.read_pickle(DATA / "frame.pkl")
    v1 = load_bundle(str(MODELS / "v1.pkl"))
    v2 = load_bundle(str(MODELS / "v2.pkl"))
    champion = load_bundle(str(MODELS / "champion.pkl"))
    test = window(frame, *TEST_WINDOW, DATA_END_DAY)

    models = {}
    for bundle in (v1, v2):
        models[bundle.model_version] = summarise(bundle, test)

    mule = test.pattern.to_numpy() == "mule_cashout"
    new_pattern = {}
    for bundle in (v1, v2):
        p = bundle.probability(test)
        reviewed = p >= bundle.threshold
        new_pattern[bundle.model_version] = {
            "mule_payments_in_test": int(mule.sum()),
            "mule_recall_at_threshold": round(float(reviewed[mule].mean()), 4),
        }

    # leaky build: identical model recipe, feature table built with arrival order and label maturity ignored
    leaky_frame = build_frame(records, leaky=True)
    leaky_fit = fit(leaky_frame, V1_SPLIT, "v1-leaky")
    leaky_test = window(leaky_frame, *TEST_WINDOW, DATA_END_DAY)
    honest_row = models["v1"]
    leaky_row = summarise(leaky_fit, leaky_test)
    honest_pr = honest_row["pr_auc"]
    leaky_pr = leaky_row["pr_auc"]

    # drift of the champion's inputs and scores on the test window, against its calibration sample
    feature_psi = {
        name: round(psi(champion.reference[name], test[name]), 4) for name in FEATURE_NAMES
    }
    score_psi = round(psi(champion.reference_scores, champion.probability(test)), 4)

    write_report(
        "offline.json",
        {
            "test_window_days": list(TEST_WINDOW),
            "test_payments": int(len(test)),
            "test_fraud": int(test.is_fraud.sum()),
            "review_rate": 0.02,
            "models": models,
            "champion": champion.model_version,
            "new_pattern": new_pattern,
            "parity_all_payments": parity(records),
            "leaky_build": {
                "honest_pr_auc": round(honest_pr, 4),
                "leaky_pr_auc": round(leaky_pr, 4),
                "inflation_points": round(leaky_pr - honest_pr, 4),
                "inflation_ratio": round(leaky_pr / honest_pr, 2),
                "leaky_recall_at_review_rate": round(leaky_row["recall_at_review_rate"], 4),
                "honest_recall_at_review_rate": round(honest_row["recall_at_review_rate"], 4),
                "pr_auc_check": round(pr_auc(leaky_test.is_fraud, leaky_fit.probability(leaky_test)), 4),
            },
            "drift_test_window": {"feature_psi": feature_psi, "score_psi": score_psi},
            "seconds": round(time.time() - t0, 1),
        },
    )


if __name__ == "__main__":
    main()
