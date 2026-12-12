# Validation record — 0.1.0 development candidate

## Executed checks

Disposable Linux container, Python 3.13.5, CPU PyTorch 2.10.0+cpu already present. The service and client tests use temporary storage and synthetic fixtures. No external data, shared database, deployed service or cloud resources were used.

| Check | Result |
| --- | --- |
| `python -m pytest -q -p no:cacheprovider tests/test_contracts.py tests/test_runtime_adapter.py` | PASS: 20 tests, 2 WebSockets deprecation warnings. |
| Actual HTTP transport: client to a loopback Uvicorn listener | PASS; native model calls replaced by an explicit test double. |
| Dataset archive, malformed annotations, ownership checks, failed model registration, restart state, source notice, API configuration | PASS. |
| Actual image and AVI decoding, timestamp sampling and prediction serialization | PASS using fake model outputs, not measured detection. |
| Real native subprocess with dependency unavailable | PASS fail-closed; no checkpoint or successful model registration. |
| Python source AST, package metadata and shell syntax | PASS. |
| MIT client wheel creation and licence file | PASS. |
| Docker smoke entry point | BLOCKED: Docker CLI/daemon unavailable (exit 2 before resource creation). |
| Native YOLOv8 scratch training and real inference | NOT RUN: pinned Ultralytics and additional dependencies not installed; upstream package download failed. |
| NVIDIA GPU, complete dependency lock, container image build, model quality | NOT RUN. |
| External deployment / corresponding-source verification | NOT RUN. |

The mock model tests exercise application contracts; they do not prove YOLOv8 training accuracy, runtime compatibility or a successful model artifact produced by Ultralytics. The installed test Python/PyTorch versions differ from the intended Docker build. The native adapter is a source candidate pending actual dependency resolution and runtime acceptance.

## Repeatable validation

Run contract tests in an isolated Python environment with the dependencies and `requirements-dev.txt` installed:

```bash
python -m pytest -q -p no:cacheprovider tests/test_contracts.py tests/test_runtime_adapter.py
bash -n tests/docker-smoke.sh
```

`test_missing_backend_fails_closed` is conditional on Ultralytics not being installed. If it is installed, that one test skips; use the native smoke instead. The synthetic real smoke must execute against an authorised disposable Linux Docker environment:

```bash
bash tests/docker-smoke.sh
```

It builds the CPU image, runs one independent service on a fresh volume with runtime network disabled and no exposed port, invokes genuine native training, then image and video inference through the client. The native smoke requires a non-empty measured model checkpoint, native validation metrics, successful model lookup, and correctly structured image and sampled video results. It does not impose an accuracy threshold on a one-epoch synthetic trial. It removes its own container, named volume and image tag. Docker base images and build caches may remain; the script never prunes unrelated resources. The test is not a deployment mechanism.

## Remaining release work

1. Verify pinned upstream distributions and resolve platform-specific complete dependency locks; generate notices, SBOM and vulnerability results.
2. Run the native scratch CPU smoke. Inspect the full execution logs and verify actual registered artifact and result. Repeat on an explicitly authorised isolated NVIDIA runtime with driver/CUDA compatibility and no CPU fallback.
3. Exercise realistic annotated and held-out synthetic or approved evaluation datasets, model-size variants, video limits, failure/restart behaviour, volume retention and quotas. Add idempotency, cancellation, deletion/retention automation and production-grade native sandboxing before broad multi-client use.
4. Publish exact corresponding source, confirm model-weight policy and legal obligations for the operating model, and verify deployment and user-visible source offers. Do not publish customer data or activate production until the appropriate release gates are met.
