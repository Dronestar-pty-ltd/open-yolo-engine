# SPDX-License-Identifier: AGPL-3.0-only
"""Owner-scoped, resumable local dataset upload storage."""
import hashlib
import errno
import fcntl
import os
import shutil
import sys
import time
from contextlib import contextmanager
from uuid import uuid4


class UploadConflict(ValueError):
    pass


def materialize_staged(source, destination):
    """Clone a ready upload using a new inode when supported, falling back to copying bytes."""
    with destination.open("xb") as output:
        if sys.platform == "linux":
            try:
                fcntl.ioctl(output.fileno(), 0x40049409, source.fileno())  # FICLONE
                return
            except OSError as exc:
                if exc.errno not in {errno.EXDEV, errno.EINVAL, errno.ENOTTY, errno.ENOSYS, errno.EOPNOTSUPP}:
                    raise
        shutil.copyfileobj(source, output, length=1024**2)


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
                os.fsync(stream.fileno())
            connection.execute("UPDATE uploads SET offset=?,updated=? WHERE id=?", (end, time.time(), identifier))
        return self.get(owner, identifier)

    def complete(self, owner, identifier):
        with self.open_upload(owner, identifier, pending=True) as (stream, row):
            if row["state"] == "ready":
                return row
            valid = hashlib.file_digest(stream, "sha256").hexdigest() == row["sha256"]
        with self.store.conn() as connection:
            connection.execute("BEGIN IMMEDIATE")
            current = self._get(connection, owner, identifier)
            if current["state"] == "pending":
                if valid:
                    (self.directory / identifier).chmod(0o400)
                connection.execute("UPDATE uploads SET state=?,updated=? WHERE owner=? AND id=?",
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
        self.expire(limit=256)

    def expire(self, *, age=86400, limit=16):
        with self.store.conn() as connection:
            connection.execute("BEGIN IMMEDIATE")
            stale = connection.execute("SELECT id FROM uploads WHERE updated < ? ORDER BY updated LIMIT ?",
                                       (time.time() - age, limit)).fetchall()
            for (identifier,) in stale:
                (self.directory / identifier).unlink(missing_ok=True)
                connection.execute("DELETE FROM uploads WHERE id=?", (identifier,))
        return len(stale)

    @contextmanager
    def open_upload(self, owner, identifier, *, pending=False):
        """Pin an authorized, complete inode so concurrent deletion cannot change its bytes."""
        with self.store.conn() as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = self._get(connection, owner, identifier)
            complete_pending = pending and row["state"] == "pending" and row["offset"] == row["size"]
            if row["state"] != "ready" and not complete_pending:
                raise UploadConflict("upload must be completed")
            try:
                stream = (self.directory / identifier).open("rb")
            except FileNotFoundError as exc:
                raise UploadConflict("uploaded data is unavailable") from exc
            connection.execute("UPDATE uploads SET updated=? WHERE id=?", (time.time(), identifier))
        with stream:
            yield stream, row
