# SPDX-License-Identifier: AGPL-3.0-only
"""Probe the native isolation policy using only disposable local files."""
from pathlib import Path
import os
import socket
import tempfile

from engine.sandbox import confine


def denied(operation):
    try:
        operation()
    except PermissionError:
        return
    raise AssertionError("restricted operation was allowed")


def main():
    with tempfile.TemporaryDirectory(dir="/data") as root:
        path = Path(root)
        job = path / "job"
        job.mkdir()
        foreign = path / "foreign"
        foreign.write_text("unrelated synthetic file")
        checkpoint = path / "checkpoint.pt"
        checkpoint.write_bytes(b"synthetic test artifact")
        pid = os.fork()
        if pid == 0:
            confine(job, checkpoint)
            assert checkpoint.read_bytes() == b"synthetic test artifact"
            (job / "result").write_text("allowed")
            denied(foreign.read_text)
            denied(lambda: foreign.write_text("denied"))
            denied(lambda: checkpoint.write_bytes(b"denied"))
            denied(lambda: os.kill(os.getppid(), 0))
            with socket.socket() as net:
                denied(lambda: net.bind(("127.0.0.1", 0)))
            os._exit(0)
        _, status = os.waitpid(pid, 0)
        assert status == 0 and (job / "result").read_text() == "allowed"
    print("LANDLOCK_WORKER_BOUNDARY=PASS")


if __name__ == "__main__":
    main()
