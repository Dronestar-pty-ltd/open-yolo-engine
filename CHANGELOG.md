# Change log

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
