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
            c.execute("""CREATE TABLE IF NOT EXISTS submissions (
                owner TEXT NOT NULL, kind TEXT NOT NULL, key TEXT NOT NULL,
                fingerprint TEXT NOT NULL, job_id TEXT NOT NULL,
                PRIMARY KEY (owner,kind,key)
            )""")
            c.execute("""CREATE TABLE IF NOT EXISTS attempts (
                id TEXT PRIMARY KEY, job_id TEXT NOT NULL UNIQUE, worker TEXT NOT NULL,
                device TEXT NOT NULL, started REAL NOT NULL, heartbeat REAL NOT NULL, ended REAL
            )""")
            c.execute("CREATE INDEX IF NOT EXISTS job_history ON jobs(owner, created DESC, id DESC)")

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.db, timeout=15)
        c.row_factory = sqlite3.Row
        try:
            with c:
                yield c
        finally:
            c.close()

    def create(self, job_id, owner, kind, max_active, *, max_owner_active=None, key=None, fingerprint=None):
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            if key is not None:
                row = c.execute("SELECT fingerprint,job_id FROM submissions WHERE owner=? AND kind=? AND key=?",
                                (owner, kind, key)).fetchone()
                if row:
                    if row["fingerprint"] != fingerprint:
                        raise ValueError("idempotency key already used for a different request")
                    return row["job_id"]
            if c.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running','cancelling')").fetchone()[0] >= max_active:
                return False
            if max_owner_active is not None and c.execute(
                "SELECT COUNT(*) FROM jobs WHERE owner=? AND status IN ('queued','running','cancelling')", (owner,)
            ).fetchone()[0] >= max_owner_active:
                return False
            t = time.time()
            c.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,NULL)", (job_id, owner, kind, "queued", t, t))
            if key is not None:
                c.execute("INSERT INTO submissions VALUES (?,?,?,?,?)", (owner, kind, key, fingerprint, job_id))
            return True

    def get(self, job_id, owner):
        with self.conn() as c:
            r = c.execute("SELECT * FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
            return dict(r) if r else None

    def exists(self, job_id):
        with self.conn() as c:
            return c.execute("SELECT 1 FROM jobs WHERE id=?", (job_id,)).fetchone() is not None

    def list_models(self, owner):
        with self.conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM jobs WHERE owner=? AND kind='training' AND status='succeeded' ORDER BY created", (owner,))]

    def list_jobs(self, owner, kind, status, before, limit):
        terms, args = ["owner=?", "status!='purging'"], [owner]
        if kind:
            terms.append("kind=?")
            args.append(kind)
        if status:
            terms.append("status=?")
            args.append(status)
        if before:
            terms.append("(created,id) < (?,?)")
            args.extend(before)
        with self.conn() as c:
            return [dict(row) for row in c.execute(
                f"SELECT * FROM jobs WHERE {' AND '.join(terms)} ORDER BY created DESC,id DESC LIMIT ?",
                (*args, limit))]

    def claim(self, kinds=None, *, attempt=None, worker=None, device="cpu"):
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            clause = f" AND kind IN ({','.join('?' for _ in kinds)})" if kinds else ""
            r = c.execute("SELECT * FROM jobs WHERE status='queued'" + clause + " ORDER BY created,id LIMIT 1",
                          kinds or ()).fetchone()
            if r:
                now = time.time()
                c.execute("UPDATE jobs SET status='running',updated=? WHERE id=?", (now, r["id"]))
                if attempt:
                    c.execute("INSERT INTO attempts VALUES (?,?,?,?,?,?,NULL)",
                              (attempt, r["id"], worker, device, now, now))
                return dict(r)
        return None

    def heartbeat(self, job_id):
        with self.conn() as c:
            c.execute("UPDATE attempts SET heartbeat=? WHERE job_id=? AND ended IS NULL", (time.time(), job_id))

    def attempt(self, job_id):
        with self.conn() as c:
            row = c.execute("SELECT id,device,started,heartbeat,ended FROM attempts WHERE job_id=?",
                            (job_id,)).fetchone()
            return dict(row) if row else None

    def finish(self, job_id, status, error=None):
        with self.conn() as c:
            now = time.time()
            changed = c.execute("UPDATE jobs SET status=?,updated=?,error=? WHERE id=? AND status='running'",
                                (status, now, error, job_id)).rowcount
            if changed:
                c.execute("UPDATE attempts SET ended=? WHERE job_id=?", (now, job_id))
            return bool(changed)

    def request_cancellation(self, job_id, owner):
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            row = c.execute("SELECT status FROM jobs WHERE id=? AND owner=?", (job_id, owner)).fetchone()
            if row and row["status"] in {"queued", "running"}:
                c.execute("UPDATE jobs SET status='cancelling',updated=? WHERE id=?", (time.time(), job_id))
            return row["status"] if row else None

    def finish_cancellation(self, job_id):
        with self.conn() as c:
            c.execute("UPDATE jobs SET status='cancelled',updated=? WHERE id=? AND status='cancelling'",
                      (time.time(), job_id))
            c.execute("UPDATE attempts SET ended=? WHERE job_id=? AND ended IS NULL", (time.time(), job_id))

    def recover(self):
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            interrupted = c.execute("SELECT id,status FROM jobs WHERE status IN ('running','cancelling')").fetchall()
            c.execute("UPDATE jobs SET status='failed',updated=?,error='interrupted_execution' WHERE status='running'", (time.time(),))
            c.execute("UPDATE attempts SET ended=? WHERE ended IS NULL", (time.time(),))
            return [dict(row) for row in interrupted]

    def mark_deleted(self, job_id, owner):
        with self.conn() as c:
            return bool(c.execute("""UPDATE jobs SET status='purging' WHERE id=? AND owner=?
                AND (status IN ('failed','cancelled') OR (status='succeeded' AND kind IN ('evaluation','validation')))""",
                (job_id, owner)).rowcount)

    def mark_expired(self, cutoff, include_models):
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            if include_models and c.execute("""SELECT 1 FROM jobs WHERE kind IN ('inference','evaluation')
                AND status IN ('queued','running','cancelling') LIMIT 1""").fetchone():
                raise ValueError("finish or cancel pending inference before purging models")
            where = """updated < ? AND status IN ('succeeded','failed','cancelled')
                AND (? OR kind!='training' OR status!='succeeded')"""
            return c.execute(f"UPDATE jobs SET status='purging' WHERE {where}",
                             (cutoff, include_models)).rowcount

    def purge_pending(self, directory, job_id=None):
        import shutil

        with self.conn() as c:
            condition = " AND id=?" if job_id else ""
            rows = c.execute("SELECT id FROM jobs WHERE status='purging'" + condition,
                             (job_id,) if job_id else ()).fetchall()
        for (job_id,) in rows:
            if len(job_id) != 32 or any(ch not in "0123456789abcdef" for ch in job_id):
                raise ValueError("invalid job ID in persistent state")
            try:
                shutil.rmtree(directory / job_id)
            except FileNotFoundError:
                pass
            with self.conn() as c:
                c.execute("DELETE FROM submissions WHERE job_id=?", (job_id,))
                c.execute("DELETE FROM attempts WHERE job_id=?", (job_id,))
                c.execute("DELETE FROM jobs WHERE id=? AND status='purging'", (job_id,))
        return len(rows)
