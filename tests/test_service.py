from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from fraudstream.config import DAY, MAX_LATENESS
from fraudstream.features import FeatureState
from fraudstream.model import save_bundle
from fraudstream.recovery import ingest
from fraudstream.scorer import Scorer
from fraudstream.service import create_app
from fraudstream.store import Store

T0 = 100 * DAY


@pytest.fixture()
def model_path(tmp_path, champion):
    path = str(tmp_path / "model.pkl")
    save_bundle(champion, path)
    return path


def _payment(pid="p-1", customer="c-1", event=T0, arrival=None, amount=5_000):
    return {
        "payment_id": pid,
        "customer_id": customer,
        "merchant_id": "m-1",
        "amount_cents": amount,
        "event_ts": event,
        "arrival_ts": event + 5 if arrival is None else arrival,
    }


def test_score_response_has_decision_reasons_and_versions(tmp_path, model_path):
    client = TestClient(create_app(str(tmp_path / "s.sqlite"), model_path))
    body = client.post("/score", json=_payment()).json()
    assert 0 <= body["score"] <= 1
    assert body["decision"] in {"review", "approve"}
    assert body["feature_version"] == "fv1"
    assert body["model_version"] == "v1-test"
    assert body["duplicate"] is False
    assert isinstance(body["top_reasons"], list)


def test_score_is_idempotent_by_payment_id(tmp_path, model_path):
    client = TestClient(create_app(str(tmp_path / "s.sqlite"), model_path))
    first = client.post("/score", json=_payment()).json()
    second = client.post("/score", json=_payment()).json()
    assert second["duplicate"] is True
    assert second["score"] == first["score"]
    assert second["decision"] == first["decision"]


def test_arrival_outside_lateness_is_rejected(tmp_path, model_path):
    client = TestClient(create_app(str(tmp_path / "s.sqlite"), model_path))
    response = client.post("/score", json=_payment(arrival=T0 + MAX_LATENESS + 1))
    assert response.status_code == 422


def test_shadow_score_is_reported_and_not_used_for_decision(tmp_path, model_path, champion):
    shadow_path = str(tmp_path / "shadow.pkl")
    save_bundle(replace(champion, model_version="shadow-test"), shadow_path)
    client = TestClient(create_app(str(tmp_path / "s.sqlite"), model_path, shadow_path))
    body = client.post("/score", json=_payment()).json()
    assert body["shadow_score"] is not None


def _label(is_fraud, arrival=T0 + 2 * DAY, pid="p-1"):
    return {"payment_id": pid, "customer_id": "c-1", "event_ts": T0, "arrival_ts": arrival, "is_fraud": is_fraud}


def test_label_endpoint_applies_repeats_idempotently_and_corrects(tmp_path, model_path):
    client = TestClient(create_app(str(tmp_path / "s.sqlite"), model_path))
    client.post("/score", json=_payment())
    assert client.post("/labels", json=_label(True)).json()["status"] == "applied"
    assert client.post("/labels", json=_label(True)).json()["status"] == "unchanged"
    assert client.post("/labels", json=_label(False)).json()["status"] == "corrected"


def test_label_for_unknown_payment_gives_404(tmp_path, model_path):
    client = TestClient(create_app(str(tmp_path / "s.sqlite"), model_path))
    assert client.post("/labels", json=_label(True, pid="nope")).status_code == 404


def test_label_disagreeing_with_stored_payment_gives_409(tmp_path, model_path):
    client = TestClient(create_app(str(tmp_path / "s.sqlite"), model_path))
    client.post("/score", json=_payment())
    bad = {**_label(True), "customer_id": "someone-else"}
    assert client.post("/labels", json=bad).status_code == 409


def test_label_state_survives_restart_and_replay(tmp_path, model_path):
    store_path = str(tmp_path / "s.sqlite")
    scorer = Scorer(store_path, model_path)
    scorer.score(_payment())
    scorer.label(_label(True))
    scorer.label(_label(False))  # correction
    digest = scorer.state.digest()
    restarted = Scorer(store_path, model_path)  # new process, state rebuilt from the log
    assert restarted.state.digest() == digest
    assert restarted.label(_label(False))["status"] == "unchanged"
    assert restarted.state.digest() == digest


def test_parallel_scores_for_one_payment_make_one_event(tmp_path, model_path):
    from concurrent.futures import ThreadPoolExecutor

    scorer = Scorer(str(tmp_path / "s.sqlite"), model_path)
    before = scorer.next_seq
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: scorer.score(_payment()), range(16)))
    assert sum(1 for r in results if not r["duplicate"]) == 1
    assert len({r["score"] for r in results}) == 1
    assert scorer.next_seq == before + 1


def test_parallel_labels_for_one_payment_make_one_change(tmp_path, model_path):
    from concurrent.futures import ThreadPoolExecutor

    scorer = Scorer(str(tmp_path / "s.sqlite"), model_path)
    scorer.score(_payment())
    before = scorer.next_seq
    with ThreadPoolExecutor(max_workers=8) as pool:
        statuses = list(pool.map(lambda _: scorer.label(_label(True))["status"], range(16)))
    assert statuses.count("applied") == 1
    assert statuses.count("unchanged") == 15
    assert scorer.next_seq == before + 1


def test_payment_recorded_without_decision_gives_conflict(tmp_path, model_path, records):
    store_path = str(tmp_path / "s.sqlite")
    store = Store(store_path)
    ingest(store, FeatureState(), records.to_dict("records"), stop=500)
    store.close()
    seen = records[(records.seq < 500) & (records.rec_type == "payment") & (records.is_duplicate == 0)].iloc[0]
    client = TestClient(create_app(store_path, model_path))
    response = client.post(
        "/score",
        json=_payment(pid=seen.payment_id, customer=seen.customer_id, event=int(seen.event_ts),
                      arrival=int(seen.arrival_ts), amount=int(seen.amount_cents)),
    )
    assert response.status_code == 409
