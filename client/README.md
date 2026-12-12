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

See `../docs/API.md` for protocol details. The client requires HTTPS by default. Explicitly pass `allow_local_http=True` only for loopback development tests. API credentials are caller-supplied, never bundled. The client does not automatically retry job submissions. Preserve the returned job ID to resume polling after a network interruption.

The MIT licence applies only to the client component. It does not grant any rights in the server, upstream model software, weights, or model exports. See `LICENSE` in this directory.
