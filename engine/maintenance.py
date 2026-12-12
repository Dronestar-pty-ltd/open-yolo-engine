# SPDX-License-Identifier: AGPL-3.0-only
"""Prune retained job data while the service is stopped."""
import argparse
import fcntl
import os
from pathlib import Path
import time

from .store import Store


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("ENGINE_DATA_DIR", "/data")))
    parser.add_argument("--older-than-days", type=int, required=True)
    parser.add_argument("--include-models", action="store_true")
    args = parser.parse_args()
    root = args.data_dir.resolve()
    if args.older_than_days < 1:
        parser.error("retention must be at least one day")
    if not (root / "jobs.sqlite3").is_file():
        parser.error("data directory does not contain an engine database")
    with (root / "worker.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, "Stop the engine before pruning its data volume.\n")
        store = Store(root)
        cutoff = time.time() - args.older_than_days * 86400
        store.mark_expired(cutoff, args.include_models)
        print(f"jobs_pruned={store.purge_pending(root / 'jobs')}")


if __name__ == "__main__":
    main()
