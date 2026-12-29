"""Step 1: simulate the stream, fit the champion (v1) and the retrained candidate (v2), run the promotion check."""

import time

from _common import DATA, MODELS, ensure_dirs, bootstrap, write_report

bootstrap()

from fraudstream.config import PROMOTION_WINDOW, V1_SPLIT, V2_SPLIT  # noqa: E402
from fraudstream.model import save_bundle  # noqa: E402
from fraudstream.pipeline import build_frame, fit  # noqa: E402
from fraudstream.retrain import check  # noqa: E402
from fraudstream.simulate import simulate  # noqa: E402


def main() -> None:
    ensure_dirs()
    t0 = time.time()
    records = simulate()
    records.to_pickle(DATA / "records.pkl")
    frame = build_frame(records)
    frame.to_pickle(DATA / "frame.pkl")
    v1 = fit(frame, V1_SPLIT, "v1")
    v2 = fit(frame, V2_SPLIT, "v2")
    promotion = check(frame, v1, v2, PROMOTION_WINDOW)
    champion = v2 if promotion["promoted"] else v1
    save_bundle(v1, str(MODELS / "v1.pkl"))
    save_bundle(v2, str(MODELS / "v2.pkl"))
    save_bundle(champion, str(MODELS / "champion.pkl"))

    payments = records[(records.rec_type == "payment") & (records.is_duplicate == 0)]
    write_report(
        "train.json",
        {
            "stream_records": int(len(records)),
            "unique_payments": int(len(payments)),
            "duplicate_payment_records": int((records.is_duplicate == 1).sum()),
            "fraud_payments": int(payments.is_fraud.sum()),
            "fraud_rate": round(float(payments.is_fraud.mean()), 5),
            "payments_by_pattern": {k: int(v) for k, v in payments[payments.is_fraud == 1].pattern.value_counts().items()},
            "v1": {"as_of_day": v1.as_of, "threshold": v1.threshold, "split": V1_SPLIT},
            "v2": {"as_of_day": v2.as_of, "threshold": v2.threshold, "split": V2_SPLIT},
            "promotion_check": promotion,
            "champion": champion.model_version,
            "seconds": round(time.time() - t0, 1),
        },
    )


if __name__ == "__main__":
    main()
