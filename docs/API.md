# HTTP API v1 (0.1.0 development candidate)

All `/v1/` endpoints require `Authorization: Bearer <token>`. TLS is mandatory across untrusted networks. Each configured client ID owns its own jobs, model references, and results. A request for another client's resource is answered with 404. This is application-level access control, not isolation of untrusted native code or a shared host. See `SECURITY.md`.

The service generates an OpenAPI schema at `GET /openapi.json` and documentation at `/docs`. Every supported operation is described below. The JSON contract is versioned under `/v1`; result objects additionally carry `schema_version: "1"`.

| Method | Path | Function |
| --- | --- | --- |
| GET | `/health` | Process liveness, not model readiness. |
| GET | `/ready` | Whether the runtime package is installed; does not certify successful execution. |
| GET | `/source` | Corresponding-source URL and licence. |
| GET | `/v1/capabilities` | Configured device, architectures, input types and limits. |
| POST | `/v1/training/jobs` | Submit a dataset archive and training settings. |
| POST | `/v1/inference/jobs` | Submit an image/video and a previously trained model ID. |
| GET | `/v1/jobs/{job_id}` | Poll durable execution state. |
| GET | `/v1/jobs/{job_id}/result` | Get successful result metadata. |
| GET | `/v1/jobs/{job_id}/predictions` | Stream successful inference predictions (NDJSON). |
| GET | `/v1/models` | List caller-owned successful training artifacts. |
| GET | `/v1/models/{model_id}` | Read metadata of one model. |

## Training

`multipart/form-data` with fields `dataset` (one ZIP file) and `config` (one JSON string). Use a normal bounded Content-Length upload; chunked uploads are rejected. ZIP content must follow the documented format in `DATASET.md`.

```json
{"architecture":"yolov8n","classes":["rectangle"],"epochs":50,"image_size":640,"batch":8,"seed":0,"initialization":"scratch"}
```

| Field | Meaning and limits |
| --- | --- |
| architecture | `yolov8n`, `yolov8s`, `yolov8m`, `yolov8l`, `yolov8x`; default `yolov8n`. |
| classes | Required ordered list of unique class names; class indices start at zero. 1 to 1000 names, each up to 120 characters. |
| epochs | Integer 1–1000; default 50. |
| image_size | Integer multiple of 32, 64–2048; default 640. |
| batch | Integer 1–128; default 8. |
| seed | Integer 0–2147483647; default 0. |
| initialization | Only `scratch`. No URLs, paths, checkpoints, user YAML, or arbitrary framework arguments accepted. |

Response status 202: job object with `id`, `kind`, `status`, `created`, `updated`, `error`. IDs are lowercase 32-hex strings. Timestamps are Unix seconds; error is null or a stable error code. A successful training job ID is also its `model_id`.

```bash
curl --fail-with-body -H "Authorization: Bearer $VISION_TOKEN" \
  -F 'config={"classes":["rectangle"],"architecture":"yolov8n","epochs":50}' \
  -F 'dataset=@dataset.zip' "$VISION_URL/v1/training/jobs"
```

The engine creates its own trusted dataset YAML, initialises native YOLOv8 from architecture YAML, trains and validates. A job succeeds only after a non-empty model artifact is produced and its SHA-256 is verified. The result contains `schema_version`, `model_id`, `architecture`, `task`, `initialization`, ordered `classes`, `model_sha256`, `dataset_sha256`, `dataset_summary` (train/val image and per-class object counts), `metrics` (finite native metrics), `training_config`, `device` and `weights_export_enabled:false`. Checkpoints remain on the service; no checkpoint download endpoint is provided.

## Image and video inference

`multipart/form-data` with fields `media` (one file) and `config` (JSON string).

```json
{"model_id":"0123456789abcdef0123456789abcdef","media_type":"video","confidence":0.25,"iou":0.7,"image_size":640,"frame_stride":2,"max_frames":1000,"max_detections":300}
```

| Field | Meaning and limits |
| --- | --- |
| model_id | Required successful model belonging to this client. |
| media_type | `image` (JPEG/PNG), or `video` (local MP4/MOV/AVI accepted by decoder); default `image`. |
| confidence | 0–1 inclusive; default 0.25. |
| iou | Greater than zero, at most one; default 0.7. |
| image_size | Multiple of 32, 64–2048; default 640. |
| frame_stride | Sample every Nth decoded frame from frame 0; 1–10000, default 1. |
| max_frames | Maximum returned sampled frames, 1–10000, default 1000. |
| max_detections | Per-frame cap, 1–1000, default 300. |

```bash
curl --fail-with-body -H "Authorization: Bearer $VISION_TOKEN" \
  -F "config={\"model_id\":\"$MODEL_ID\",\"media_type\":\"image\"}" \
  -F 'media=@image.png' "$VISION_URL/v1/inference/jobs"
```

Poll the job until terminal. Successful result: `schema_version`, `model_id`, `media_type`, `frames_processed`, `truncated`, `predictions_format:"jsonl"`, `predictions_sha256`, `timestamp_basis:"nominal_frame_rate"`, `device`. The `predictions` endpoint returns one JSON object per line in decoded frame order. A frame with no predictions has an empty `detections` array. Example (illustrative, not measured model output):

```json
{"frame_index":0,"timestamp_ms":0,"image_width":1920,"image_height":1080,"detections":[{"class_id":0,"label":"rectangle","confidence":0.91,"bbox":{"x":100.5,"y":210.0,"width":42.0,"height":30.0}}]}
```

Coordinates refer to original decoded image dimensions in pixels, with origin at top-left. `x,y` are the top-left corner, `width,height` are extents. Image index and timestamp are zero. Video indices are zero-based decoded frame numbers; milliseconds are derived from nominal FPS, not frame presentation timestamps (variable-frame-rate precision is not supported). A truncated result explicitly reports the configured sampling/decode cap; it must not be presented as full-file inference. No live stream URLs, tracking, segmentation, geospatial logic or annotated video rendering in this version.

## Polling, errors, resource handling

States: `queued` -> `running` -> `succeeded` or `failed`. A server restart marks interrupted running jobs failed instead of silently replaying them. Queued jobs survive a restart. A `failed` job contains a generic error code; the operator can inspect private execution logs. A result is unavailable until a job succeeds. Client examples: `client/README.md`.

- 401: invalid or missing bearer token; 404: missing or not owned; 409: job not succeeded; 411: bounded Content-Length required; 413: upload limit; 422: invalid configuration; 429: queue capacity reached. Invalid dataset contents fail the asynchronous job, not the initial transport request.
- No automatic retries for job POSTs, which are not yet idempotent; a client must persist its job ID. Do not blindly resubmit on a transport timeout.
- No model upload, download, cancel/delete, resume, pagination, callbacks, or webhook delivery in this initial release. These are subsequent contract additions. Store and enforce external retention and storage limits until deletion/quotas are implemented.
- Source URL is provided at `/source` and in the `Link` response header. See `LICENSING.md`.
