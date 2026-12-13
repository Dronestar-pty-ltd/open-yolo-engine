# Validation

The test runs below used a disposable Ubuntu 24.04 ARM64 virtual machine with Docker, synthetic inputs and private test volumes. The CPU runtime containers had networking disabled and ran as a non-root user. No cloud services or private datasets were used.

## Baseline 0.1.0

The source checksum and every entry in its manifest verified. The original contract and adapter suite passed 20 tests with one warning in 2.82 seconds. The original native CPU Docker smoke passed with Ultralytics 8.3.235 and PyTorch 2.7.1+cpu. It trained YOLOv8n for one epoch, registered a checkpoint and executed image and sampled-video inference from the Python client. The original smoke cleaned up its container and volume.

The prior development record in the initial commit describes its separate test environment and did not execute native training.

## Development version 0.2.0.dev0

| Check | Result |
| --- | --- |
| Contract and adapter suite | 26 passed with one dependency deprecation warning. This includes the COCO conversion, tiling reconciliation, per-client quotas and retention store tests. |
| CPU image | Built on Linux ARM64 with the verified offline Python wheel cache. Image manifest digest `sha256:6c8e129921597392e4cce068428198ecfecea7c37c76a631189f7d8e6d8082d2`. Runtime confirmed Ultralytics 8.3.235 and PyTorch 2.13.0+cpu. |
| Native training and inference | YOLOv8n, YOLOv8s, YOLOv8m, YOLOv8l and YOLOv8x each passed scratch training and image inference. The YOLOv8n smoke additionally validated checkpoint reload, image archives, tiled images and sampled video. |
| Job integrity | The real service passed duplicate-submit handling, cross-client checks, failed-job and cancellation cleanup, and restart persistence. |
| Clients | Python and PHP passed native HTTP flows. The standalone Python wheel installed and imported in a clean Python image with no engine or ML packages. |
| Dependency inventories | Hash-locked Linux ARM64 and x86-64 CPU and x86-64 CUDA wheels. The ARM64 image also has a measured Debian inventory. |

## Held-out synthetic detection

A separate YOLOv8n run used 48 training images and 12 validation images for 60 epochs. The evaluation drew 12 different images with a separate seed and checked their image hashes against both development splits. Using a confidence threshold of 0.25, the model detected all 12 rectangles with 12 returned detections. Mean best IoU was 0.946 and precision at IoU ≥ 0.5 was 1.0. Native validation mAP50 was 0.995 and mAP50–95 was 0.910. The figures apply to the synthetic rectangle task.

## Repeatable checks

Run the contract tests in an isolated Python 3.12 environment using the HTTP, image and test dependencies. The missing-backend test is conditional on the absence of Ultralytics.

```sh
python -m pytest -q -p no:cacheprovider tests/test_contracts.py tests/test_runtime_adapter.py tests/test_advanced.py
bash -n tests/docker-smoke.sh
```

Run the native checks on an isolated Linux Docker host.

```sh
bash tests/docker-smoke.sh
SMOKE_LEARN=1 SMOKE_SCALES=1 bash tests/docker-smoke.sh
```

The default smoke checks dataset upload, scratch training, checkpoint reloading, image batch, tiling, video, cross-client isolation, failure, cancellation and persistence across a service restart. `SMOKE_LEARN=1` separately evaluates 12 held-out synthetic images. The held-out gate requires at least 9 correct matches at IoU ≥ 0.5 and precision ≥ 0.75. `SMOKE_SCALES=1` adds scratch training and image inference for the other four YOLOv8 scales. The one-epoch runs assess runtime compatibility.

Set `SMOKE_PHP_IMAGE` to a locally available PHP 8.2+ CLI image with cURL and JSON to exercise the independent PHP client. The PHP container joins the network-disabled service namespace and mounts only checked-in client code and synthetic fixtures. The script removes its own service container, named volume, test tag and PHP fixtures. Docker build cache and pre-existing images are managed independently.

## Release gates

- Execute the CUDA build and acceptance on an authorised isolated NVIDIA host with confirmed device placement.
- Verify the Linux x86-64 build at runtime. The Python lock resolves for that platform.
- Complete image-level and CUDA dependency audits, pin system package inputs, and commission a job isolation and rate-limit policy appropriate for production workloads.
- Verify the exact publicly retrievable corresponding source for a released image and complete the model-weight and downstream licensing review.
- Validate real aerial workloads with approved data and evaluate scale, resource exhaustion, retention and workload recovery under load.

## 0.3.0 development checks

The previous development revision was rerun in an isolated Linux ARM64 guest. The original 26 tests and native CPU training/inference smoke passed. A development run then exercised staged upload and evaluation, native tiled training and video inference, simultaneous CPU training and inference, structured rejection and cancellation, restart persistence, and PHP evaluation over HTTP. The subsequent contract suite including the boundary-box comparison passed 31 tests.

The AMD64 and CUDA acceptance modes explicitly refused to start on the ARM64 guest. Record positive acceptance only after real execution on the applicable architecture and device. The development branches carry candidate changes while the stable release gates remain open.

## Candidate acceptance extensions

The native harness verifies held-out classification, renamed-data rejection, ordinary and tiled prediction parity, and post-restart retention. Use `SMOKE_INTERRUPT=1` on the disposable Linux system to interrupt the test's specific native training process. Use `SMOKE_MULTITILE=1` for the controlled 512-pixel, three-class learning comparison. Its predeclared thresholds are held-out mAP50 ≥ 0.30, recall ≥ 0.25 and at least one correct detection per class for each configuration. Its log includes dataset and checkpoint hashes, split derivation, grouped recall counts, native metrics, timing and memory measurements.

With `pycocotools` installed in an independent test environment, run `python -m pytest -q tests/test_coco_reference.py` to compare the supported 101-point AP calculation against COCOeval on the included fixtures.
