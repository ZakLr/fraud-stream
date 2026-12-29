"""Constants shared by the online and offline paths. Editing one changes both."""

FEATURE_VERSION = "fv1"
SEED = 20260101
HOUR = 3_600
DAY = 86_400

WINDOWS = {"1m": 60, "1h": HOUR, "24h": DAY, "7d": 7 * DAY}
HORIZON = 7 * DAY  # longest window; time_since_last is capped here
MAX_LATENESS = 6 * HOUR  # a payment reaches the stream at most this long after its event
MAX_LABEL_DELAY = 7 * DAY  # a fraud label reaches the stream at most this long after its payment
EVICT_AFTER = 8 * DAY  # state older than this, by arrival clock, is dropped (> HORIZON + MAX_LATENESS)

FEATURE_NAMES = [f"{kind}_{w}" for w in WINDOWS for kind in ("cnt", "sum_cents", "dist_merch")] + [
    "secs_since_last",
    "amount_cents",
    "hour",
    "fraud_labels_7d",
]

# Timeline in days. The simulator starts a new fraud pattern on PATTERN_START_DAY.
DAYS = 120
PATTERN_START_DAY = 60
DATA_END_DAY = DAYS + 7  # every label has arrived by this day
V1_SPLIT = {"fit": (0, 30), "calib": (30, 36), "thr": (36, 43), "as_of": 50}
V2_SPLIT = {"fit": (0, 75), "calib": (75, 82), "thr": (82, 89), "as_of": 102}
PROMOTION_WINDOW = (89, 95)
TEST_WINDOW = (95, 110)

REVIEW_COST_CENTS = 150  # fixed cost of one manual review
REVIEW_RATE = 0.02  # recall is reported at this share of payments reviewed
RULE_AMOUNT_CENTS = 30_000
RULE_TXN_1H = 5
PSI_ALERT = 0.25
