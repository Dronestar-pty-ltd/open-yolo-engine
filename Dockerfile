# SPDX-License-Identifier: AGPL-3.0-only
ARG RUNTIME=cpu
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS base
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=false YOLO_OFFLINE=true ENGINE_DATA_DIR=/data HOME=/data
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 engine && useradd --uid 10001 --gid 10001 --home-dir /data --no-create-home engine \
    && mkdir -p /app /data && chown 10001:10001 /data
WORKDIR /app

FROM base AS cpu-dependencies
ARG TARGETARCH
RUN --mount=type=bind,source=locks,target=/locks,readonly \
    cp "/locks/cpu-${TARGETARCH}.txt" /app/requirements.lock \
    && if [ -d /locks/wheels ]; then set -- --no-index --find-links /locks/wheels; \
       else set -- --extra-index-url https://download.pytorch.org/whl/cpu; fi \
    && python -m pip install --timeout 60 --retries 4 --no-cache-dir --require-hashes --only-binary=:all: "$@" -r /app/requirements.lock \
    && python -m pip check
ENV ENGINE_DEVICE=cpu

FROM base AS cuda-dependencies
ARG TARGETARCH
RUN --mount=type=bind,source=locks,target=/locks,readonly \
    cp "/locks/cuda-${TARGETARCH}.txt" /app/requirements.lock \
    && if [ -d /locks/wheels ]; then set -- --no-index --find-links /locks/wheels; \
       else set -- --extra-index-url https://download.pytorch.org/whl/cu130; fi \
    && python -m pip install --timeout 60 --retries 4 --no-cache-dir --require-hashes --only-binary=:all: "$@" -r /app/requirements.lock \
    && python -m pip check
ENV ENGINE_DEVICE=0

FROM ${RUNTIME}-dependencies AS runtime
ARG SOURCE_REVISION
ARG SOURCE_ARCHIVE_SHA256
ARG SOURCE_MANIFEST_SHA256
LABEL org.opencontainers.image.revision=$SOURCE_REVISION
RUN --mount=type=bind,source=.,target=/source,readonly python - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

values = {key.lower(): os.getenv(key, "") for key in (
    "SOURCE_REVISION", "SOURCE_ARCHIVE_SHA256", "SOURCE_MANIFEST_SHA256",
)}
if any(values.values()):
    for key, value in values.items():
        if not re.fullmatch(r"[0-9a-f]{40}" if key == "source_revision" else r"[0-9a-f]{64}", value):
            raise SystemExit("incomplete or invalid pinned source inputs")
    source = Path("/source")
    manifest = source / "SHA256SUMS"
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != values["source_manifest_sha256"]:
        raise SystemExit("unexpected source manifest digest")
    subprocess.run(["sha256sum", "--strict", "--quiet", "-c", "SHA256SUMS"], cwd=source, check=True)
    expected = {line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
    actual = {entry.relative_to(source).as_posix() for entry in source.rglob("*") if entry.is_file()}
    if {name for name in actual if not name.startswith("locks/wheels/")} != expected | {"SHA256SUMS"}:
        raise SystemExit("unexpected files in pinned source context")
    Path("/app/build-provenance.json").write_text(json.dumps(values, sort_keys=True) + "\n")
PY
COPY engine ./engine
COPY client ./client
COPY examples ./examples
COPY tests ./tests
COPY docs ./docs
COPY README.md LICENSE CHANGELOG.md ./
USER 10001:10001
EXPOSE 8080
VOLUME ["/data"]
HEALTHCHECK --interval=30s --timeout=3s CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/ready', timeout=2).close()"]
ENTRYPOINT ["python", "-m", "uvicorn", "engine.app:factory", "--factory", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]
