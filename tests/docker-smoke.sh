#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Execute only on an authorised disposable Linux Docker host.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v docker >/dev/null || { echo 'BLOCKED: Docker unavailable' >&2; exit 2; }
docker info >/dev/null || { echo 'BLOCKED: Docker daemon unavailable' >&2; exit 2; }
runtime="${SMOKE_RUNTIME:-cpu}"
platform="${SMOKE_PLATFORM:-}"
device=cpu
build_args=()
gpu_args=()
source_url="${SMOKE_SOURCE_URL:-https://example.org/disposable-synthetic-test}"
source_args=(-e "ENGINE_SOURCE_URL=$source_url")
provenance_args=()
if [ -n "${SMOKE_SOURCE_REVISION:-}" ]; then
  : "${SMOKE_SOURCE_ARCHIVE:?supply the exact source archive for this pinned run}"
  sha256sum -c SHA256SUMS
  python3 - "$SMOKE_SOURCE_ARCHIVE" "$SMOKE_SOURCE_REVISION" <<'PY'
import hashlib, pathlib, sys, tarfile
with tarfile.open(sys.argv[1]) as archive:
    expected = {line.split("  ", 1)[1] for line in pathlib.Path("SHA256SUMS").read_text().splitlines()}
    actual = set()
    for member in archive:
        path = pathlib.PurePosixPath(member.name)
        if not path.parts or not path.parts[0].endswith("-" + sys.argv[2]) or ".." in path.parts:
            raise SystemExit("archive root is not pinned to the selected revision")
        if member.isdir():
            continue
        if not member.isfile():
            raise SystemExit("archive contains a non-file source entry")
        name = pathlib.PurePosixPath(*path.parts[1:]).as_posix()
        if name in actual or name not in expected | {"SHA256SUMS"}:
            raise SystemExit("unexpected or duplicate source archive path")
        with archive.extractfile(member) as source, pathlib.Path(name).open("rb") as context:
            if hashlib.file_digest(source, "sha256").digest() != hashlib.file_digest(context, "sha256").digest():
                raise SystemExit("build context differs from the corresponding source archive")
        actual.add(name)
    if actual != expected | {"SHA256SUMS"}:
        raise SystemExit("incomplete corresponding source archive")
PY
  archive_hash="$(sha256sum "$SMOKE_SOURCE_ARCHIVE" | cut -d ' ' -f 1)"
  manifest_hash="$(sha256sum SHA256SUMS | cut -d ' ' -f 1)"
  provenance_args=(--build-arg "SOURCE_REVISION=$SMOKE_SOURCE_REVISION"
                   --build-arg "SOURCE_ARCHIVE_SHA256=$archive_hash"
                   --build-arg "SOURCE_MANIFEST_SHA256=$manifest_hash")
fi
if [ "$runtime" = cuda ]; then
  platform="${platform:-linux/amd64}"
  [ "$(uname -sm)" = "Linux x86_64" ] || { echo 'BLOCKED: CUDA requires an isolated native AMD64 Linux host' >&2; exit 2; }
  [ -n "${SMOKE_GPU:-}" ] || { echo 'BLOCKED: select an authorized NVIDIA device with SMOKE_GPU' >&2; exit 2; }
  [[ "$SMOKE_GPU" =~ ^([0-9]+|(GPU|MIG)-[A-Fa-f0-9-]+)$ ]] || { echo 'Select exactly one NVIDIA device' >&2; exit 2; }
  device=0
  gpu_args=(--gpus "device=$SMOKE_GPU" -e CUDA_VISIBLE_DEVICES=0)
  build_args=(--build-arg RUNTIME=cuda)
elif [ "$runtime" != cpu ]; then
  echo 'Invalid SMOKE_RUNTIME' >&2; exit 2
fi
if [ -n "$platform" ]; then
  build_args+=(--platform "$platform")
fi
if [ "$platform" = linux/amd64 ] && [ "$(uname -sm)" != "Linux x86_64" ] && [ "${SMOKE_ALLOW_EMULATION:-0}" != 1 ]; then
  echo 'BLOCKED: native AMD64 Linux host unavailable' >&2; exit 2
fi
# Random identities and returned IDs restrict cleanup to owned resources.
suffix="$(python3 -c 'import secrets; print(secrets.token_hex(8))')"
key="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
other="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
tag="open-yolo-engine-smoke:$suffix"
volume="oye-smoke-$suffix"
container=""; volume_created=""; image_created=""; php_fixture=""
cleanup() {
  rc=$?
  trap - EXIT
  set +e
  failed=0
  if [ -n "$container" ]; then
    if [ "$rc" -ne 0 ]; then
      docker logs "$container" 2>&1
      docker exec "$container" find /data/jobs -name execution.log -print -exec cat '{}' ';'
    fi
    docker rm -f "$container" >/dev/null || failed=1
  fi
  if [ -n "$volume_created" ]; then docker volume rm "$volume_created" >/dev/null || failed=1; fi
  if [ -n "$image_created" ]; then docker image rm "$tag" >/dev/null || failed=1; fi
  if [ -n "$php_fixture" ]; then rm -rf -- "$php_fixture" || failed=1; fi
  unset key other
  if [ "$failed" -ne 0 ]; then echo 'CLEANUP=FAIL' >&2; exit 3; fi
  echo 'CLEANUP=PASS'
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'BUILD: isolated %s candidate %s on %s\n' "$runtime" "$tag" "$(uname -sm)"
uname -sr
docker version --format 'DOCKER_SERVER={{.Server.Version}}'
lscpu | awk -F: '/^Architecture:|^Model name:|^CPU\(s\):/ {print}'
if [ "$runtime" = cuda ]; then
  command -v nvidia-smi >/dev/null && command -v nvidia-container-cli >/dev/null || {
    echo 'BLOCKED: NVIDIA driver or Container Toolkit unavailable' >&2; exit 2;
  }
  nvidia-smi -i "$SMOKE_GPU" --query-gpu=uuid,name,driver_version,memory.total,memory.free --format=csv
  nvidia-container-cli --version
fi
docker build "${build_args[@]}" "${provenance_args[@]}" --tag "$tag" .
image_created="$(docker image inspect --format '{{.Id}}' "$tag")"
printf 'IMAGE_ID=%s\n' "$image_created"
volume_created="$(docker volume create --label "open-yolo-smoke=$suffix" "$volume")"
container="$(docker run -d --init --network none --cap-drop ALL --security-opt no-new-privileges --read-only --tmpfs /tmp:rw,size=512m --memory "${SMOKE_MEMORY:-3g}" --cpus 4 --pids-limit 512 --shm-size 512m \
    "${gpu_args[@]}" "${source_args[@]}" -v "$volume_created:/data" \
    -e ENGINE_API_KEYS="{\"synthetic\":\"$key\",\"second\":\"$other\"}" -e "ENGINE_DEVICE=$device" \
    -e "ENGINE_CPU_INFERENCE_WORKERS=${SMOKE_CPU_INFERENCE_WORKERS:-0}" \
    -e "ENGINE_WORKER_SANDBOX=${SMOKE_SANDBOX:-dedicated}" -e ENGINE_TIMEOUT_SECONDS=900 "$tag")"
running_image="$(docker inspect --format '{{.Image}}' "$container")"
[ "$running_image" = "$image_created" ]
printf 'RUNNING_IMAGE_ID=%s\n' "$running_image"
wait_ready() {
  for attempt in $(seq 1 60); do
    if docker exec "$container" python -c 'import urllib.request; assert urllib.request.urlopen("http://127.0.0.1:8080/ready",timeout=2).status==200' >/dev/null 2>&1; then return 0; fi
    if [ "$(docker inspect --format '{{.State.Running}}' "$container")" != true ]; then break; fi
    printf 'Waiting for isolated API startup (%s/60)\n' "$attempt"
    sleep 2
  done
  echo 'FAIL: service did not become ready' >&2
  return 1
}
wait_ready
if [ -n "${SMOKE_SOURCE_REVISION:-}" ]; then
  [ "$(docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$tag")" = "$SMOKE_SOURCE_REVISION" ]
  docker exec "$container" python -c '
import json, os, sys, urllib.request
with urllib.request.urlopen("http://127.0.0.1:8080/source", timeout=3) as response:
    body = json.load(response)
    wanted = dict(zip(("source_revision", "source_archive_sha256", "source_manifest_sha256"), sys.argv[1:]))
    assert body["revision"] == wanted["source_revision"]
    assert body["build_provenance"] == wanted
    assert body["corresponding_source"] == os.environ["ENGINE_SOURCE_URL"]
    assert response.headers["Link"] == "<" + body["corresponding_source"] + ">; rel=\"source\""
print("PINNED_SOURCE_OFFER=" + json.dumps(wanted))
' "$SMOKE_SOURCE_REVISION" "$archive_hash" "$manifest_hash"
fi
if [ -n "${SMOKE_EVIDENCE_DIR:-}" ]; then
  mkdir -p "$SMOKE_EVIDENCE_DIR"
  (umask 077
   docker image inspect --format '{{json .Id}}' "$image_created" >"$SMOKE_EVIDENCE_DIR/image-id.json"
   docker exec "$container" python -m pip inspect --local >"$SMOKE_EVIDENCE_DIR/python-inventory.json"
   docker exec "$container" cat /etc/os-release >"$SMOKE_EVIDENCE_DIR/image-os-release.txt"
   docker exec "$container" sha256sum /app/requirements.lock >"$SMOKE_EVIDENCE_DIR/dependency-lock.sha256"
   docker exec "$container" python -c 'import urllib.request, sys; sys.stdout.buffer.write(urllib.request.urlopen("http://127.0.0.1:8080/openapi.json", timeout=5).read())' >"$SMOKE_EVIDENCE_DIR/openapi.json"
   printf 'binary_package\tbinary_version\tsource_package\tsource_version\n' >"$SMOKE_EVIDENCE_DIR/system-packages.tsv"
   docker exec "$container" dpkg-query -W -f '${binary:Package}\t${Version}\t${source:Package}\t${source:Version}\n' >>"$SMOKE_EVIDENCE_DIR/system-packages.tsv")
fi
if [ -n "${SMOKE_VFR_FILE:-}" ]; then
  : "${SMOKE_VFR_TIMESTAMPS:?expected probe timestamps are required}"
  # Docker's copy API refuses writes into a read-only root filesystem even at a tmpfs mount.
  write_tmp='import sys, shutil; out=open(sys.argv[1], "wb"); shutil.copyfileobj(sys.stdin.buffer, out); out.close()'
  docker exec -i "$container" python -c "$write_tmp" /tmp/road-a-vfr.mp4 < "$SMOKE_VFR_FILE"
  docker exec -i "$container" python -c "$write_tmp" /tmp/road-a-vfr.json < "$SMOKE_VFR_TIMESTAMPS"
fi
if [ "${SMOKE_SANDBOX:-dedicated}" = landlock ]; then
  docker exec "$container" python -m tests.sandbox_probe
fi
# Confirm runtime exists, then execute actual native training and image/video inference.
docker exec "$container" python -c 'import platform, ultralytics, torch, torchvision; print("PYTHON="+platform.python_version(),"ULTRALYTICS="+ultralytics.__version__,"TORCH="+torch.__version__,"TORCHVISION="+torchvision.__version__,"CUDA="+str(torch.version.cuda))'
if [ "$runtime" = cuda ]; then
  docker exec "$container" nvidia-smi --query-gpu=uuid,name,driver_version,memory.total --format=csv
  docker exec "$container" python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count() == 1'
fi
docker exec --workdir /tmp -e PYTHONPATH=/app -e ENGINE_DEVICE=999 "$container" python -c '
from engine.runtime import init_backend
from engine.failures import Failure, JobError
try:
    init_backend()
except JobError as exc:
    assert exc.code == Failure.CUDA_UNAVAILABLE
    print("INVALID_CUDA_SELECTION=PASS")
else:
    raise AssertionError("invalid CUDA selection accepted")
'
printf 'RUNNING: native synthetic training, image inference and video inference\n'
docker exec -e SMOKE_TOKEN="$key" -e SMOKE_OTHER_TOKEN="$other" -e "SMOKE_EXPECTED_DEVICE=$device" \
    -e "SMOKE_AMP=${SMOKE_AMP:-0}" -e "SMOKE_VFR=${SMOKE_VFR_FILE:+1}" \
    -e "SMOKE_INTERRUPT=${SMOKE_INTERRUPT:-0}" "$container" python -m tests.real_smoke
docker restart --time 25 "$container" >/dev/null
wait_ready
docker exec -e SMOKE_TOKEN="$key" "$container" python -m tests.real_smoke --verify-restart
optional_failed=0
if [ "${SMOKE_LEARN:-0}" = 1 ]; then
  docker exec -e SMOKE_TOKEN="$key" "$container" python -m tests.real_smoke --learn || optional_failed=1
fi
if [ "${SMOKE_SCALES:-0}" = 1 ]; then
  docker exec -e SMOKE_TOKEN="$key" -e "SMOKE_EXPECTED_DEVICE=$device" -e "SMOKE_AMP=${SMOKE_AMP:-0}" \
    "$container" python -m tests.real_smoke --scales || optional_failed=1
fi
if [ "${SMOKE_MULTITILE:-0}" = 1 ]; then
  docker exec -e SMOKE_TOKEN="$key" "$container" python -m tests.real_smoke --multitile || optional_failed=1
fi
if [ -n "${SMOKE_PHP_IMAGE:-}" ]; then
  php_fixture="$(mktemp -d)"
  docker exec "$container" python -m examples.make_demo /data/smoke-php
  docker cp "$container:/data/smoke-php/." "$php_fixture"
  chmod a+rx "$php_fixture"
  docker run --rm --pull=never --network "container:$container" --cap-drop ALL \
    --security-opt no-new-privileges --read-only --pids-limit 64 --memory 256m --user 10001:10001 \
    --tmpfs /tmp:rw,size=64m -e SMOKE_TOKEN="$other" -v "$PWD/clients/php:/source:ro" \
    -v "$PWD/tests/php-smoke.php:/test.php:ro" -v "$php_fixture:/fixtures:ro" \
    "$SMOKE_PHP_IMAGE" php /test.php || optional_failed=1
fi
[ "$optional_failed" -eq 0 ] || exit 1
printf 'NATIVE_SMOKE=PASS\n'
