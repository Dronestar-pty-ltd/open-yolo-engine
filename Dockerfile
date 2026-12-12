# SPDX-License-Identifier: AGPL-3.0-only
FROM python:3.12-slim-bookworm
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 YOLO_AUTOINSTALL=false ENGINE_DATA_DIR=/data ENGINE_DEVICE=cpu HOME=/data
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 engine && useradd --uid 10001 --gid 10001 --home-dir /data --no-create-home engine \
    && mkdir -p /app /data && chown 10001:10001 /data
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url "$TORCH_INDEX" \
    && python -m pip install --no-cache-dir -r requirements.txt && python -m pip check
COPY engine ./engine
COPY client ./client
COPY examples ./examples
COPY tests ./tests
COPY docs ./docs
COPY README.md LICENSE CHANGELOG.md ./
USER 10001:10001
EXPOSE 8080
VOLUME ["/data"]
ENTRYPOINT ["python", "-m", "uvicorn", "engine.app:factory", "--factory", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-access-log"]
