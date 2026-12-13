# Change log

## 0.3.0.dev1

- Checkpoint-bound dataset membership with exact decoded-pixel, tile and group leakage checks.
- Shared inference and evaluation detection settings, policy and prediction hashes, and confidence-threshold analysis.
- Native result validation, model retirement, active-input reservations, staged data re-verification and periodic cleanup.
- Startup device preflight, recovery of exited execution lanes and build-embedded source provenance for pinned images.

## 0.3.0.dev0

- Asynchronous labelled evaluation and dataset validation, with independent confidence-ranked AP and operating-point metrics.
- Durable job listing, attempt heartbeats, structured failures, staged upload recovery and optional dedicated CPU pools.
- Split-integrity checks, deterministic training tile derivation, video tiling and per-frame timestamp provenance.
- Shared CPU/CUDA acceptance harness, CUDA device evidence and an opt-in offline mixed-precision probe.

## 0.2.0.dev0

- Durable idempotent submissions, per-client queue limits, model checkpoint verification, per-epoch progress, cancellation and offline retention.
- COCO detection conversion, optional test split, configurable training options and best/final checkpoints.
- Image archive inference, image tiling, class filters, JSON and NDJSON predictions.
- Hash-locked Python dependencies for Linux CPU images and a pinned multi-platform Python base image.

## 0.1.0 — development candidate

- Initial standalone FastAPI service with versioned REST routes and generated OpenAPI.
- Persistent owner-scoped job and model state, single worker and native subprocess execution.
- Native scratch YOLOv8 detection configuration; strict data-only ZIP materialization; image and sampled video inference.
- Checkpoint checksum and prediction result metadata; no weight upload/export.
- Independently licensed HTTP client, synthetic example, source offer, contract tests and native smoke entry point.
- Real backend, Docker build, transitive dependency lock, GPU, accuracy and production acceptance remain open.
