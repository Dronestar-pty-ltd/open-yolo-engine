# Deployment

Build with Docker BuildKit and a Linux container runtime. The CPU build uses a pinned multi-platform base image and hash-locked Python wheels for Linux ARM64 and x86-64. Debian system packages are resolved at build time. The candidate CUDA 13.0 build uses the Linux x86-64 lock and is selected with `--platform=linux/amd64 --build-arg RUNTIME=cuda`. Allocate one NVIDIA device explicitly and expose it as device 0 within the container. A compatible NVIDIA driver and Container Toolkit are required. Review [validation status](VALIDATION.md) before operating any build.

```sh
docker build -t open-yolo-engine:dev .
SMOKE_LEARN=1 bash tests/docker-smoke.sh
```

On the target platform, an optional offline wheel cache can be prepared in `locks/wheels` using the matching lock and `pip download --require-hashes --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cpu`. When this directory is present the Docker build uses it without contacting a Python package index. The base image and Debian packages still follow their own acquisition paths.

Configure unique credentials and an exact corresponding-source URL. See [runtime security](SECURITY.md) for all environment settings. For local trials, use the smoke script, which uses a dedicated volume, a read-only container filesystem, capped resources and a network-disabled runtime. For service operation, use a network policy that permits inbound API traffic and denies unapproved outbound traffic. Mount only the engine data volume, use TLS at ingress, set a proxy upload limit, and apply a storage quota and ingestion rate limit. The application runs as UID and GID 10001. Set container restart grace to at least 25 seconds.

Stop the service before pruning retained jobs. Mount the same data volume as the engine user and run `python -m engine.maintenance --older-than-days 30` using the engine image entry point override. By default, the command removes old inference and unsuccessful training jobs, including their stored idempotency keys. `--include-models` also removes old trained models and requires that no inference jobs are pending. Back up the offline volume if retained artifacts are needed.

Run native acceptance on a disposable Linux target. For AMD64 CPU use `SMOKE_PLATFORM=linux/amd64 SMOKE_SCALES=1 bash tests/docker-smoke.sh`. On an authorized dedicated AMD64 NVIDIA test host select the actual device with `SMOKE_GPU` and run `SMOKE_RUNTIME=cuda SMOKE_GPU=0 SMOKE_SCALES=1 bash tests/docker-smoke.sh`. Repeat separately with `SMOKE_AMP=1` to check mixed precision.

For a pinned run, set `SMOKE_SOURCE_REVISION` to the tested commit, `SMOKE_SOURCE_URL` to its HTTPS source URL and `SMOKE_SOURCE_ARCHIVE` to the downloaded archive with its original commit-specific root directory. The harness compares the build context to the archive and passes the verified manifest and archive digests to Docker. The build verifies the manifest before embedding its provenance. The running API exposes that record through `/source`. A build without embedded provenance reports a null record even if an operator configures a revision.

See [workers and resource policy](WORKERS.md) for dedicated CPU pools and memory limits. Keep one instance and volume per trust boundary.
