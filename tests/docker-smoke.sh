#!/usr/bin/env bash
# SPDX-License-Identifier: AGPL-3.0-only
# Execute only on an authorised disposable Linux Docker host.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v docker >/dev/null || { echo 'BLOCKED: Docker unavailable' >&2; exit 2; }
docker info >/dev/null || { echo 'BLOCKED: Docker daemon unavailable' >&2; exit 2; }
# Random identities and returned IDs restrict cleanup to owned resources.
suffix="$(python3 -c 'import secrets; print(secrets.token_hex(8))')"
key="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
tag="open-yolo-engine-smoke:$suffix"
volume="oye-smoke-$suffix"
container=""; volume_created=""; image_created=""
cleanup() {
  rc=$?
  trap - EXIT
  set +e
  failed=0
  if [ -n "$container" ]; then
    if [ "$rc" -ne 0 ]; then docker logs "$container" 2>&1 | tail -n 80; fi
    docker rm -f "$container" >/dev/null || failed=1
  fi
  if [ -n "$volume_created" ]; then docker volume rm "$volume_created" >/dev/null || failed=1; fi
  if [ -n "$image_created" ]; then docker image rm "$tag" >/dev/null || failed=1; fi
  unset key
  if [ "$failed" -ne 0 ]; then echo 'CLEANUP=FAIL' >&2; exit 3; fi
  echo 'CLEANUP=PASS'
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'BUILD: isolated CPU candidate %s\n' "$tag"
docker build --tag "$tag" .
image_created="$(docker image inspect --format '{{.Id}}' "$tag")"
printf 'IMAGE_ID=%s\n' "$image_created"
volume_created="$(docker volume create --label "open-yolo-smoke=$suffix" "$volume")"
container="$(docker run -d --init --network none --cap-drop ALL --security-opt no-new-privileges --read-only --tmpfs /tmp:rw,size=2g --memory 8g --cpus 4 --pids-limit 512 --shm-size 512m \
    -v "$volume_created:/data" -e ENGINE_API_KEYS="{\"synthetic\":\"$key\"}" -e ENGINE_SOURCE_URL=https://example.org/disposable-synthetic-test -e ENGINE_TIMEOUT_SECONDS=900 "$tag")"
ready=0
for attempt in $(seq 1 45); do
  if docker exec "$container" python -c 'import urllib.request; assert urllib.request.urlopen("http://127.0.0.1:8080/health",timeout=2).status==200' >/dev/null 2>&1; then ready=1; break; fi
  if [ "$(docker inspect --format '{{.State.Running}}' "$container")" != true ]; then break; fi
  printf 'Waiting for isolated API startup (%s/45)\n' "$attempt"
  sleep 2
done
[ "$ready" -eq 1 ] || { echo 'FAIL: service did not become healthy' >&2; exit 1; }
# Confirm runtime exists, then execute actual native training and image/video inference.
docker exec "$container" python -c 'import ultralytics, torch; print("ULTRALYTICS="+ultralytics.__version__,"TORCH="+torch.__version__)'
printf 'RUNNING: native synthetic training, image inference and video inference\n'
docker exec -e SMOKE_TOKEN="$key" "$container" python -m tests.real_smoke
printf 'NATIVE_SMOKE=PASS\n'
