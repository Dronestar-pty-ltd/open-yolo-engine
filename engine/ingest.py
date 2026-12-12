# SPDX-License-Identifier: AGPL-3.0-only
"""Owner-scoped, resumable local dataset upload storage."""
import hashlib
import time
from uuid import uuid4

from .dataset import file_digest


class UploadConflict(ValueError):
    pass


class UploadStore:
    def __init__(self, store, directory, limit):
        self.store, self.directory, self.limit = store, directory, limit
        directory.mkdir(mode=0o700, exist_ok=True)
        with store.conn() as connection:
            connection.execute("""CREATE TABLE IF NOT EXISTS uploads (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, size INTEGER NOT NULL,
                sha256 TEXT NOT NULL, offset INTEGER NOT NULL DEFAULT 0,
                state TEXT NOT NULL DEFAULT 'pending', updated REAL NOT NULL
            )""")

    def create(self, owner, size, digest):
        identifier = uuid4().hex
        with self.store.conn() as connection:
            connection.execute("BEGIN IMMEDIATE")
            count, reserved = connection.execute(
                "SELECT COUNT(*),COALESCE(SUM(size),0) FROM uploads WHERE owner=?", (owner,)).fetchone()
            if count >= 16 or reserved + size > self.limit:
                raise UploadConflict("staged dataset quota exceeded")
            connection.execute("INSERT INTO uploads(id,owner,size,sha256,updated) VALUES (?,?,?,?,?)",
                               (identifier, owner, size, digest, time.time()))
        return self.get(owner, identifier)

    def get(self, owner, identifier):
        with self.store.conn() as connection:
            return self._get(connection, owner, identifier)

    def _get(self, connection, owner, identifier):
        row = connection.execute("SELECT id,size,sha256,offset,state,updated FROM uploads WHERE owner=? AND id=?",
                                 (owner, identifier)).fetchone()
        if row is None:
            raise LookupError("upload not found")
        return dict(row)

    def append(self, owner, identifier, offset, digest, chunk):
        if hashlib.sha256(chunk).hexdigest() != digest:
            raise UploadConflict("chunk checksum mismatch")
        path = self.directory / identifier
        with self.store.conn() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self._get(connection, owner, identifier)
            end = offset + len(chunk)
            if row["state"] != "pending" or offset != row["offset"] or end > row["size"]:
                raise UploadConflict("upload state, offset or length conflict")
            # A crash can leave bytes beyond the last committed offset.
            with path.open("r+b" if path.exists() else "xb") as stream:
                if stream.seek(0, 2) < offset:
                    raise UploadConflict("uploaded data is incomplete on disk")
                stream.truncate(offset)
                stream.seek(offset)
                stream.write(chunk)
                stream.flush()
                import os
                os.fsync(stream.fileno())
            connection.execute("UPDATE uploads SET offset=?,updated=? WHERE id=?", (end, time.time(), identifier))
        return self.get(owner, identifier)

    def complete(self, owner, identifier):
        row = self.get(owner, identifier)
        if row["state"] == "ready":
            return row
        if row["state"] != "pending" or row["offset"] != row["size"]:
            raise UploadConflict("upload is incomplete")
        try:
            valid = file_digest(self.directory / identifier) == row["sha256"]
        except FileNotFoundError as exc:
            raise UploadConflict("uploaded data is unavailable") from exc
        with self.store.conn() as connection:
            connection.execute("UPDATE uploads SET state=?,updated=? WHERE owner=? AND id=? AND state='pending'",
                               ("ready" if valid else "invalid", time.time(), owner, identifier))
        if not valid:
            raise UploadConflict("dataset checksum mismatch")
        return self.get(owner, identifier)

    def delete(self, owner, identifier):
        with self.store.conn() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._get(connection, owner, identifier)
            connection.execute("DELETE FROM uploads WHERE owner=? AND id=?", (owner, identifier))
            (self.directory / identifier).unlink(missing_ok=True)

    def recover(self):
        with self.store.conn() as connection:
            cutoff = time.time() - 86400
            stale = [tuple(row) for row in connection.execute("SELECT owner,id FROM uploads WHERE updated < ?", (cutoff,))]
        for owner, identifier in stale:
            self.delete(owner, identifier)
