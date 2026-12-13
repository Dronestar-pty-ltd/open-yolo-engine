# Open YOLO Engine HTTP client

This separately licensed MIT component uses only the documented HTTP API. It has no dependency on the server package, Ultralytics, PyTorch, model checkpoints, or private service implementation details.

Install from source: `python -m pip install ./client`.

```python
from open_yolo_client import Client
import os

with Client(os.environ['VISION_URL'], os.environ['VISION_TOKEN']) as client:
    job = client.train('dataset.zip', classes=['rectangle'], architecture='yolov8n', epochs=50)
    model = client.wait(job['id'])
    job = client.infer('image.png', model_id=model['model_id'], media_type='image')
    result = client.wait(job['id'])
    for frame in client.predictions(job['id']):
        print(frame)
```

See the [HTTP API reference](../docs/API.md) for protocol details. The client requires HTTPS by default. Use `allow_local_http=True` for loopback development tests. Supply credentials at runtime.

Use `status(job_id)` or `progress(job_id)` to poll without blocking and `cancel(job_id)` to request cancellation. `wait()` raises `JobCancelled` on cancellation or `JobFailed` on an execution failure. HTTP errors retain the HTTPX exception and response. `predictions()` streams NDJSON records and `predictions_json()` loads a JSON array.

The client uses the versioned `/v1` routes. `capabilities()` reports available input and dataset types and `openapi()` returns the server contract. The client retries a JSON GET once after a transport error. To retry a submission after an uncertain transport failure, supply the same `idempotency_key`, unchanged settings and identical file bytes. Keep the returned job ID to resume polling.

The MIT licence applies only to the client component. It does not grant any rights in the server, upstream model software, weights, or model exports. See `LICENSE` in this directory.

Use `evaluate()` and `validate_dataset()` for asynchronous dataset operations. The `jobs()`, `job_resources()`, `resources()` and `delete_job()` methods cover job management. A failed wait exposes `JobFailed.code` and `JobFailed.job_id`. For large archives, use `start_upload()`, `upload_chunk()`, `upload_status()`, `complete_upload()`, `submit_upload()` and `delete_upload()`. See [the API reference](../docs/API.md) for limits and retry semantics.

Use `client.delete_job(job_id)` to remove an eligible terminal job and `client.delete_model(model_id)` to retire an unused model. Evaluation results include the effective detection policy and held-out classification.
