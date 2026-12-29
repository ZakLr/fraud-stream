"""SQLite write-ahead log and snapshots. The log is the source of truth; a snapshot caches state at one log position."""

from __future__ import annotations

import json
import pickle
import sqlite3

from .features import FeatureState


class Store:
    def __init__(self, path: str) -> None:
        self.db = sqlite3.connect(path, check_same_thread=False)  # callers serialise access with a lock
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS event_log (seq INTEGER PRIMARY KEY, body TEXT NOT NULL)")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS snapshot (id INTEGER PRIMARY KEY CHECK (id = 1), seq INTEGER NOT NULL, "
            "state BLOB NOT NULL)"
        )
        self.db.commit()

    def last_seq(self) -> int:
        (value,) = self.db.execute("SELECT COALESCE(MAX(seq), -1) FROM event_log").fetchone()
        return int(value)

    def append(self, entries: list[tuple[int, dict]]) -> None:
        """Write entries and commit. Returns only after the rows are durable."""
        self.db.executemany(
            "INSERT INTO event_log (seq, body) VALUES (?, ?)", [(seq, json.dumps(body)) for seq, body in entries]
        )
        self.db.commit()

    def log_after(self, seq: int) -> list[tuple[int, dict]]:
        rows = self.db.execute("SELECT seq, body FROM event_log WHERE seq > ? ORDER BY seq", (seq,))
        return [(int(s), json.loads(body)) for s, body in rows]

    def save_snapshot(self, seq: int, state: FeatureState) -> None:
        self.db.execute("INSERT OR REPLACE INTO snapshot (id, seq, state) VALUES (1, ?, ?)", (seq, pickle.dumps(state)))
        self.db.commit()

    def load_snapshot(self) -> tuple[int, FeatureState]:
        row = self.db.execute("SELECT seq, state FROM snapshot WHERE id = 1").fetchone()
        if row is None:
            return -1, FeatureState()
        return int(row[0]), pickle.loads(row[1])  # local file written by this code only

    def close(self) -> None:
        self.db.close()
