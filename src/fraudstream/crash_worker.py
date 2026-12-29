"""Child process for the recovery benchmark. It ingests the record stream until the parent kills it."""

from __future__ import annotations

import argparse

import pandas as pd

from .recovery import ingest, restore
from .store import Store


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--store", required=True)
    parser.add_argument("--records", required=True)
    args = parser.parse_args()
    records = pd.read_pickle(args.records).to_dict("records")
    store = Store(args.store)
    ingest(store, restore(store), records)
    store.close()


if __name__ == "__main__":
    main()
