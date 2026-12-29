from fraudstream.features import FeatureState, step
from fraudstream.recovery import ingest, restore
from fraudstream.store import Store


def _reference_digest(records):
    state = FeatureState()
    for rec in records.to_dict("records"):
        step(state, rec)
    return state.digest()


def test_restore_from_log_only_matches_live_state(tmp_path, records):
    rows = records.iloc[:3000].to_dict("records")
    store = Store(str(tmp_path / "s.sqlite"))
    state = FeatureState()
    ingest(store, state, rows, snapshot_every=10**9)
    assert store.load_snapshot()[0] == -1  # no snapshot: recovery replays the whole log
    assert restore(store).digest() == state.digest()


def test_crash_then_recover_continues_identically(tmp_path, records):
    rows = records.to_dict("records")
    store = Store(str(tmp_path / "s.sqlite"))
    ingest(store, FeatureState(), rows, stop=1500, snapshot_every=1)  # 15 batches, last one snapshotted
    assert store.load_snapshot()[0] == 1499
    recovered = restore(store)  # the crashed in-memory state is gone; only disk remains
    ingest(store, recovered, rows)
    assert store.last_seq() == len(rows) - 1
    assert recovered.digest() == _reference_digest(records)


def test_empty_store_restores_empty_state(tmp_path):
    store = Store(str(tmp_path / "empty.sqlite"))
    state = restore(store)
    assert store.last_seq() == -1
    assert state.payment_ids == set()
