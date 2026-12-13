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
            c.execute("CREATE TABLE IF NOT EXISTS model_references (job_id TEXT PRIMARY KEY, model_id TEXT NOT NULL)")
            c.execute("CREATE INDEX IF NOT EXISTS model_references_by_model ON model_references(model_id)")
            c.execute("CREATE TABLE IF NOT EXISTS retired_models (model_id TEXT PRIMARY KEY, retired REAL NOT NULL, cleaned INTEGER NOT NULL DEFAULT 0)")
            c.execute("CREATE TABLE IF NOT EXISTS input_reservations (job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, size INTEGER NOT NULL)")
            c.execute("CREATE INDEX IF NOT EXISTS input_reservations_by_owner ON input_reservations(owner)")

    @contextmanager
    def conn(self):
        c = sqlite3.connect(self.db, timeout=15)
        c.row_factory = sqlite3.Row
        try:
            with c:
                yield c
        finally:
            c.close()

    def create(self, job_id, owner, kind, max_active, *, max_owner_active=None, key=None, fingerprint=None,
               model_id=None, input_size=0, input_quota=None):
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            if key is not None:
                row = c.execute("SELECT fingerprint,job_id FROM submissions WHERE owner=? AND kind=? AND key=?",
                                (owner, kind, key)).fetchone()
                if row:
                    if row["fingerprint"] != fingerprint:
                        raise ValueError("idempotency key already used for a different request")
                    return row["job_id"]
            if model_id is not None and not c.execute("""SELECT 1 FROM jobs WHERE id=? AND owner=?
                AND kind='training' AND status='succeeded'
                AND NOT EXISTS (SELECT 1 FROM retired_models WHERE model_id=jobs.id)""", (model_id, owner)).fetchone():
                raise LookupError("model not found")
            if c.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running','cancelling')").fetchone()[0] >= max_active:
                return False
            if max_owner_active is not None and c.execute(
                "SELECT COUNT(*) FROM jobs WHERE owner=? AND status IN ('queued','running','cancelling')", (owner,)
            ).fetchone()[0] >= max_owner_active:
                return False
            if input_quota is not None and input_size + c.execute(
                "SELECT COALESCE(SUM(size), 0) FROM input_reservations WHERE owner=?", (owner,),
            ).fetchone()[0] > input_quota:
                raise OverflowError("job input quota exceeded")
            t = time.time()
            c.execute("INSERT INTO jobs VALUES (?,?,?,?,?,?,NULL)", (job_id, owner, kind, "queued", t, t))
            if key is not None:
                c.execute("INSERT INTO submissions VALUES (?,?,?,?,?)", (owner, kind, key, fingerprint, job_id))
            if model_id is not None:
                c.execute("INSERT INTO model_references VALUES (?,?)", (job_id, model_id))
            if input_size:
                c.execute("INSERT INTO input_reservations VALUES (?,?,?)", (job_id, owner, input_size))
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
            return [dict(r) for r in c.execute("""SELECT * FROM jobs WHERE owner=? AND kind='training'
                AND status='succeeded' AND NOT EXISTS (SELECT 1 FROM retired_models WHERE model_id=jobs.id)
                ORDER BY created""", (owner,))]

    def retired(self, model_id):
        with self.conn() as c:
            return c.execute("SELECT 1 FROM retired_models WHERE model_id=?", (model_id,)).fetchone() is not None

    def retire_model(self, model_id, owner):
        with self.conn() as c:
            c.execute("BEGIN IMMEDIATE")
            current = c.execute("""SELECT status FROM jobs WHERE id=? AND owner=? AND kind='training'""",
                                (model_id, owner)).fetchone()
            if current is None or current["status"] != "succeeded":
                raise LookupError("model not found")
            # Older job rows lacked a reference index. Require those active jobs to finish too.
            active = c.execute("""SELECT 1 FROM jobs LEFT JOIN model_references ON job_id=jobs.id
                WHERE owner=? AND kind IN ('inference','evaluation') AND status IN ('queued','running','cancelling')
                AND (model_id=? OR job_id IS NULL) LIMIT 1""", (owner, model_id)).fetchone()
            if active:
                return False
            c.execute("INSERT OR IGNORE INTO retired_models(model_id,retired) VALUES (?,?)", (model_id, time.time()))
        return True

    def clean_retired(self, directory, model_id=None):
        condition = " AND model_id=?" if model_id else ""
        with self.conn() as c:
            pending = c.execute("SELECT model_id FROM retired_models WHERE cleaned=0" + condition + " LIMIT 16",
                                (model_id,) if model_id else ()).fetchall()
        for (identifier,) in pending:
            if len(identifier) != 32 or any(ch not in "0123456789abcdef" for ch in identifier):
                raise ValueError("invalid model ID in persistent state")
            for name in ("model.pt", "last.pt"):
                (directory / identifier / name).unlink(missing_ok=True)
            with self.conn() as c:
                c.execute("UPDATE retired_models SET cleaned=1 WHERE model_id=?", (identifier,))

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

    def dead_worker_jobs(self, worker):
        with self.conn() as c:
            return [dict(row) for row in c.execute("""SELECT jobs.id,jobs.status FROM jobs
                JOIN attempts ON jobs.id=attempts.job_id WHERE worker=? AND ended IS NULL
                AND status IN ('running','cancelling')""", (worker,))]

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
                c.execute("DELETE FROM input_reservations WHERE job_id=?", (job_id,))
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
            c.execute("DELETE FROM input_reservations WHERE job_id=?", (job_id,))

    def release_input(self, job_id):
        with self.conn() as c:
            c.execute("DELETE FROM input_reservations WHERE job_id=?", (job_id,))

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
                AND (status IN ('failed','cancelled') OR (status='succeeded' AND kind IN ('evaluation','validation','inference')))""",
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
                c.execute("DELETE FROM model_references WHERE job_id=?", (job_id,))
                c.execute("DELETE FROM input_reservations WHERE job_id=?", (job_id,))
                c.execute("DELETE FROM retired_models WHERE model_id=?", (job_id,))
                c.execute("DELETE FROM jobs WHERE id=? AND status='purging'", (job_id,))
        return len(rows)
