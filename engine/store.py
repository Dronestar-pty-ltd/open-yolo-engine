# SPDX-License-Identifier: AGPL-3.0-only
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

class Store:
    def __init__(self, root: Path):
        self.db = root / "jobs.sqlite3"
        with self.conn() as c:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, owner TEXT NOT NULL, kind TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL, updated REAL NOT NULL, error TEXT)")
            c.execute("CREATE INDEX IF NOT EXISTS queue_idx ON jobs(status,created)")

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.db, timeout=15)
        c.row_factory = sqlite3.Row
        try:
            with c:
                yield c
        finally:
            c.close()

    def create(self, job_id, owner, kind, max_active):
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            if c.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0] >= max_active:
                return False
            t = time.time()
            c.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,NULL)", (job_id, owner, kind, "queued", t, t))
            return True

    def get(self, job_id, owner):
        with self.conn() as c:
            r = c.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
            return dict(r) if r else None

    def list_models(self, owner):
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM jobs WHERE owner=? AND kind='training' AND status='succeeded' ORDER BY created", (owner,))]

    def claim(self):
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            r = c.execute("SELECT * FROM jobs WHERE status='queued' ORDER BY created,id LIMIT 1").fetchone()
            if r:
                c.execute("UPDATE jobs SET status='running',updated=? WHERE id=?", (time.time(), r["id"]))
                return dict(r)
        return None

    def finish(self, job_id, status, error=None):
        with self.conn() as c:
            c.execute("UPDATE jobs SET status=?,updated=?,error=? WHERE id=? AND status='running'", (status, time.time(), error, job_id))

    def recover(self):
        with self.conn() as c:
            c.execute("UPDATE jobs SET status='failed',updated=?,error='interrupted_execution' WHERE status='running'", (time.time(),))
