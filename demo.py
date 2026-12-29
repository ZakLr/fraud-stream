"""One command, under 30 seconds, no Ollama, no files written: a small synthetic stream, old and retrained model, headline numbers.

Synthetic data only. The numbers say nothing about real card payments.
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from fraudstream.config import DATA_END_DAY, TEST_WINDOW, V1_SPLIT, V2_SPLIT  # noqa: E402
from fraudstream.evaluate import money_cost, pr_auc, recall_at_rate, rule_reviewed  # noqa: E402
from fraudstream.parity import parity  # noqa: E402
from fraudstream.pipeline import build_frame, fit  # noqa: E402
from fraudstream.simulate import simulate  # noqa: E402
from fraudstream.splits import window  # noqa: E402


def main() -> None:
    t0 = time.time()
    records = simulate()
    frame = build_frame(records)
    test = window(frame, *TEST_WINDOW, DATA_END_DAY)

    y = test["is_fraud"].to_numpy()
    amounts = test["amount_cents"].to_numpy()
    cost_rule = money_cost(amounts, y, rule_reviewed(test))
    mule = (test["pattern"] == "mule_cashout").to_numpy()

    print("SYNTHETIC DATA. Not a benchmark of real payments.")
    print(f"stream records: {len(records)}, test payments: {len(test)}, test fraud: {int(y.sum())}")
    for name, split in (("v1, before the new fraud pattern", V1_SPLIT), ("v2, retrained", V2_SPLIT)):
        model = fit(frame, split, name)
        p = model.probability(test)
        reviewed = p >= model.threshold
        saved = (cost_rule - money_cost(amounts, y, reviewed)) / 100
        print(f"{name}: PR-AUC {pr_auc(y, p):.3f}, recall at 2% review {recall_at_rate(y, p):.3f}, "
              f"sent to review {int(reviewed.sum())}, new pattern caught {int((reviewed & mule).sum())} of {int(mule.sum())}, "
              f"saved vs rule EUR {saved:.2f}")
    check = parity(records)
    print(f"online vs offline feature mismatches: {check['mismatched_payments']} of {check['payments']} payments")
    print(f"done in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
