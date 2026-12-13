# HTTP API v1

All `/v1/` endpoints require `Authorization: Bearer <token>`. TLS is mandatory across untrusted networks. Each configured client ID owns its own jobs, model references, and results. A request for another client's resource is answered with 404. This is application-level access control, not isolation of untrusted native code or a shared host. See `SECURITY.md`.

The service generates an OpenAPI schema at `GET /openapi.json` and documentation at `/docs`. Every supported operation is described below. The JSON contract is versioned under `/v1`; result objects additionally carry `schema_version: "1"`.

| Method | Path | Function |
| --- | --- | --- |
| GET | `/health` | Process liveness, not model readiness. |
| GET | `/ready` | Storage, workers, dependency imports and startup allocation on the configured device. |
| GET | `/source` | Corresponding-source URL and licence. |
| GET | `/v1/capabilities` | Configured device, architectures, input types and limits. |
| POST | `/v1/training/jobs` | Submit a dataset archive and training settings. |
| POST | `/v1/inference/jobs` | Submit an image/video and a previously trained model ID. |
| GET | `/v1/jobs/{job_id}` | Poll durable execution state. |
| GET | `/v1/jobs/{job_id}/progress` | Read the latest saved training epoch metrics. |
| POST | `/v1/jobs/{job_id}/cancel` | Cancel a queued or running job. |
| GET | `/v1/jobs/{job_id}/result` | Get successful result metadata. |
| GET | `/v1/jobs/{job_id}/predictions` | Stream predictions as NDJSON or a JSON array. |
| GET | `/v1/models` | List caller-owned successful training artifacts. |
| GET | `/v1/models/{model_id}` | Read metadata of one model. |
| DELETE | `/v1/models/{model_id}` | Retire a model without active jobs and remove its checkpoints. |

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
| dataset_format | `yolo` (default) or `coco`. See [dataset layouts](DATASET.md). |
| optimizer | Optional `SGD`, `Adam`, `AdamW`, `RMSProp` or `auto`. |
| learning_rate | Optional initial rate in (0, 1]. Requires an explicit optimizer such as `AdamW`. |
| patience | Optional early-stopping patience in epochs, 0–1000. Use 0 to disable. |
| augmentation | Optional object with `horizontal_flip`, `vertical_flip`, `mosaic`, `scale` and `translate` values in [0, 1]. When omitted, the native defaults apply. |

Response status 202: job object with `id`, `kind`, `status`, `created`, `updated`, `error`. IDs are lowercase 32-hex strings. Timestamps are Unix seconds; error is null or a stable error code. A successful training job ID is also its `model_id`.

```bash
curl --fail-with-body -H "Authorization: Bearer $VISION_TOKEN" \
  -F 'config={"classes":["rectangle"],"architecture":"yolov8n","epochs":50}' \
  -F 'dataset=@dataset.zip' "$VISION_URL/v1/training/jobs"
```

The engine creates a trusted dataset YAML and trains the selected architecture from scratch. The result contains `schema_version`, `model_id`, `architecture`, `task`, `initialization`, ordered `classes`, `model_sha256` (best checkpoint), `last_sha256` (final checkpoint), `dataset_sha256`, per-split `dataset_summary`, `metrics` from the best-checkpoint evaluation, `epochs_completed`, `last_epoch_metrics`, `training_config`, `device` and `weights_export_enabled:false`. Checkpoints remain in the engine volume.

## Image and video inference

`multipart/form-data` with fields `media` (one file) and `config` (JSON string).

```json
{"model_id":"0123456789abcdef0123456789abcdef","media_type":"video","confidence":0.25,"iou":0.7,"image_size":640,"frame_stride":2,"max_frames":1000,"max_detections":300}
```

| Field | Meaning and limits |
| --- | --- |
| model_id | Required successful model belonging to this client. |
| media_type | `image` (JPEG/PNG, default), `images` (flat ZIP of JPEG/PNG), or `video` (local MP4/MOV/AVI accepted by decoder). |
| confidence | 0–1 inclusive; default 0.25. |
| iou | Greater than zero, at most one; default 0.7. |
| image_size | Multiple of 32, 64–2048; default 640. |
| frame_stride | Sample every Nth decoded frame from frame 0; 1–10000, default 1. |
| max_frames | Maximum returned sampled frames, 1–10000, default 1000. |
| max_detections | Per-frame cap, 1–1000, default 300. |
| classes | Optional list of unique zero-based class IDs from this model. |
| tile_size | Optional multiple of 32 from 128 to 2048 for images or video frames. |
| tile_overlap | Optional overlap in pixels, from 0 through 1024 and less than `tile_size`. Default 0. |

```bash
curl --fail-with-body -H "Authorization: Bearer $VISION_TOKEN" \
  -F "config={\"model_id\":\"$MODEL_ID\",\"media_type\":\"image\"}" \
  -F 'media=@image.png' "$VISION_URL/v1/inference/jobs"
```

Poll the job until terminal. The result contains `schema_version`, `model_id`, `model_sha256`, `media_type`, `frames_processed`, `truncated`, `predictions_format:"jsonl"`, `predictions_sha256`, `timestamp_basis`, `device`, `checkpoint_load_seconds`, `frames_per_second` and `elapsed_seconds`. By default, `predictions` returns one JSON object per line. Set `?format=json` for a JSON array with identical records. A frame with no predictions has an empty `detections` array.

```json
{"frame_index":0,"timestamp_ms":0,"image_width":1920,"image_height":1080,"detections":[{"class_id":0,"label":"rectangle","confidence":0.91,"bbox":{"x":100.5,"y":210.0,"width":42.0,"height":30.0}}]}
```

Coordinates use original decoded pixels and a top-left origin. `x,y` locate the top-left corner and `width,height` give its size. Batch images include `image_name`, use the ZIP entry order and set timestamps to zero. An image ZIP can contain at most 256 flat, uniquely named files with 32 MiB per file and 512 MiB expanded total. The `max_frames` option caps batch and sampled-video results. Tiled results add `tiles_processed`. Video indices are zero-based. Each frame declares its timestamp source. `truncated:true` means the configured sampling or decode cap limited the result.

## Polling, errors, resource handling

Jobs move from `queued` to `running`, then `succeeded` or `failed`. Cancellation moves through `cancelling` to `cancelled` after cleanup. Cancelling a job already cancelled returns its state. Cancelling a succeeded or failed job returns HTTP 409. The progress endpoint returns `{"id":"…","status":"running","progress":{"epochs_completed":1,"epochs_requested":50,"metrics":{}}}` once an epoch has been saved. `progress` is null before the first epoch and for inference jobs.

On restart, interrupted running jobs become failed, interrupted cancellations complete, and queued jobs remain eligible to run. Terminal errors use stable codes and private execution logs remain operator-accessible. See the [Python client examples](../client/README.md).

- 401: invalid or missing bearer token; 404: missing or not owned; 409: job not succeeded; 411: bounded Content-Length required; 413: upload limit; 422: invalid configuration; 429: queue capacity reached. Invalid dataset contents fail the asynchronous job, not the initial transport request.
- Supply `Idempotency-Key` on a job submission to make retries safe. Use 1–128 ASCII letters, digits, dots, underscores, tildes or dashes. Reuse the key with identical media and validated configuration to retrieve the original job ID. A changed request with the same key returns 409. Keys are scoped to client ID and job kind and persist until the corresponding job is pruned.
- The [deployment guide](DEPLOYMENT.md) describes operator-side storage and retention controls.
- Source URL is provided at `/source` and in the `Link` response header. See `LICENSING.md`.

## Evaluation, validation and queue administration

- `POST /v1/evaluation/jobs` accepts multipart `dataset` and JSON `config`. Set `model_id`, choose a split and pass the shared detection settings. Results include the effective policy, its digest, a prediction-sequence digest and the data provenance classification. See [evaluation](EVALUATION.md).
- `POST /v1/datasets/validation/jobs` accepts the same multipart fields with `classes` and optional `dataset_format`. The completed result contains the archive hash and split summary.
- `GET /v1/jobs` accepts optional `kind`, `status`, `limit` and opaque `cursor`. Follow `next_cursor` in the returned page to continue the same filtered listing.
- `GET /v1/resources` describes configured worker pools and limits. `GET /v1/jobs/{job_id}/resources` returns the attempt and any measured usage for the caller's job.
- `DELETE /v1/jobs/{job_id}` removes failed and cancelled jobs and successful inference, evaluation and validation jobs. It returns 204. Once deletion completes, the submission key may be reused. Deliberate resubmission while retaining the old job uses a new key. Check the original job or key before retrying an ambiguous submission.
- `DELETE /v1/models/{model_id}` returns 409 while inference or evaluation is active. After retirement the model is unavailable for new jobs. Training metadata and its private dataset provenance follow the training job retention policy.
- The progress response includes `stage` and `stale`. Training snapshots contain a timestamp, elapsed time, the latest sampled batch and learning rate, and separate completed-epoch and final metrics when available.
- Job failure `error` is a stable code such as `invalid_dataset`, `invalid_annotations`, `dataset_limit_exceeded`, `missing_class_coverage`, `duplicate_dataset_split_content`, `runtime_unavailable`, `cuda_unavailable`, `cuda_out_of_memory`, `cpu_memory_exhausted`, `storage_quota_exceeded`, `checkpoint_missing`, `checkpoint_integrity_failure`, `training_failed`, `evaluation_failed`, `inference_failed`, `media_decoding_failed`, `job_timeout`, `interrupted_execution` or `execution_failed`. Configuration errors carry a code in the 422 response detail. Operator diagnostics stay in the protected job log.

## Resumable local dataset uploads

Create a staging record with `POST /v1/uploads` and JSON `size` in bytes and the complete `sha256`. Send raw chunks of up to 8 MiB to `PATCH /v1/uploads/{id}`, setting `Upload-Offset` to the committed byte offset and `Upload-Sha256` to the chunk's hexadecimal digest. A stale offset or checksum mismatch returns 409. Read the authoritative offset with `GET /v1/uploads/{id}` after a lost response.

Use `POST /v1/uploads/{id}/complete` to verify the complete file and mark it ready. Submit it with `POST /v1/uploads/{id}/jobs/{kind}` and the corresponding JSON job configuration. The engine verifies the staged archive again before admission. Use an `Idempotency-Key` to recover an ambiguous submission. Delete the staging record with `DELETE /v1/uploads/{id}` after admission, or to abandon it. The engine cleans up uploads inactive for a day at startup and periodically while running. This API transfers bytes from the caller.

Video jobs support `tile_size`, `tile_overlap`, `tile_limit`, `tile_candidate_limit` and `max_video_seconds`. Frame results distinguish `container_pts` and `nominal_frame_rate` in milliseconds.
