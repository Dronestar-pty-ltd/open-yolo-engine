# Open YOLO Engine

A standalone, self-hosted, general-purpose computer vision training and inference service. It implements a versioned HTTP API for native Ultralytics YOLOv8 object detection. Clients can submit labelled datasets, wait for training, register remote model references, and process images or video. The service is not tied to any particular application. The independent HTTP client is MIT-licensed; the server is AGPL-3.0-only.

**Development candidate 0.1.0. Not a production release.** Native runtime, Docker image, dependency closure and GPU acceptance are not yet verified. The first scope is YOLOv8 detection (n/s/m/l/x), scratch initialization, and image or sampled video inference. No pretrained checkpoints, segmentation, model export, remote URL input or live streaming. Licensing of trained models and corresponding source remains an explicit release gate.

## Architecture

```text
Any HTTP client
    |  REST /v1, multipart files and JSON
    v
FastAPI + bearer credentials + SQLite job/model state
    |  single durable worker, per-job directory, subprocess deadline
    v
Native YOLOv8 trainer / predictor
    |  private checkpoint + metrics / prediction NDJSON
    v
Authenticated polling and retrieval
```

There are no consumer-specific dependencies. The engine owns training, inference and checkpoint integrity. Callers own dataset construction and interpretation of prediction data. The persistent volume belongs to the engine; consumers have no filesystem access.

## Documentation

- [API reference](docs/API.md) and generated OpenAPI (`/openapi.json`)
- [Dataset format and example](docs/DATASET.md)
- [Python HTTP client](client/README.md)
- [Security and deployment configuration](docs/SECURITY.md)
- [Licensing and corresponding-source policy](docs/LICENSING.md)
- [Validation and release checklist](docs/VALIDATION.md)
- [Change history](CHANGELOG.md)

## Disposable CPU trial

Requires a disposable Linux Docker environment with network access for the image build and sufficient memory/disk. Do not use a host that contains or shares sensitive workloads. The provided smoke test builds the candidate, starts it with network disabled and synthetic data only, checks native training, image inference and video inference, and removes the exact temporary resources it created. It never uses customer data or downloads model weights at runtime.

```bash
bash tests/docker-smoke.sh
```

For manual local development, use Python 3.12 and an isolated virtual environment. Install the server dependencies and a matching PyTorch/torchvision CPU or CUDA build; `Dockerfile` documents the initial direct pins. Configure environment variables listed in `docs/SECURITY.md`, generate synthetic input with `python -m examples.make_demo /tmp/demo`, and run `python -m uvicorn engine.app:factory --factory --host 127.0.0.1 --port 8080 --workers 1`. Install the independent client with `python -m pip install ./client`. Expose only behind a suitably secured reverse proxy after acceptance.

The GPU candidate is the same source with `TORCH_INDEX=https://download.pytorch.org/whl/cu128` and compatible NVIDIA Container Toolkit / driver; set `ENGINE_DEVICE=0` and explicitly assign a GPU. This is an untested build target, not verified CUDA support.

## Licence

AGPL-3.0-only for the server and its corresponding source, except `client/` (MIT). See [LICENSING](docs/LICENSING.md). The AGPL licence is not a claim of rights in external datasets or a blanket exemption for consumers. Do not publish customer data or private artifacts. The operator must provide the required corresponding source and resolve model-weight licensing before external deployment.
