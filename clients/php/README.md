# Open YOLO Engine PHP HTTP client

This MIT-licensed client uses PHP 8.2 or later, cURL, JSON and the public HTTP API. It works independently from the server package and machine-learning runtime.

To use the client from a local source checkout, include `src/HttpError.php` and `src/Client.php`. The included Composer manifest also provides PSR-4 autoloading for the `OpenYoloEngine` namespace.

```php
<?php
require __DIR__ . '/src/HttpError.php';
require __DIR__ . '/src/Client.php';

use OpenYoloEngine\Client;

$client = new Client(getenv('VISION_URL'), getenv('VISION_TOKEN'), timeout: 120);
$training = $client->train('dataset.zip', [
    'classes' => ['rectangle'],
    'architecture' => 'yolov8n',
    'epochs' => 50,
]);
$model = $client->wait($training['id']);
$inference = $client->infer('picture.png', ['model_id' => $model['model_id']]);
$client->wait($inference['id']);
foreach ($client->predictions($inference['id']) as $frame) {
    echo json_encode($frame, JSON_THROW_ON_ERROR) . PHP_EOL;
}
```

Use `status()` or `progress()` for polling, `cancel()` for cancellation, and `models()` to list registered models. `predictions()` reads NDJSON records from a temporary file, which the client closes after iteration. `predictionsJson()` returns the JSON array in memory. `HttpError` exposes the HTTP status and response body. The client requires HTTPS by default and supports explicit loopback HTTP for tests.

The client makes one HTTP attempt per request. Retry a job submission with the same optional idempotency key and identical settings and file bytes if the outcome of the first attempt is uncertain. Keep the job ID to resume polling.

See the [API reference](../../docs/API.md) and the [MIT licence](LICENSE).

Use `evaluate()` and `validateDataset()` for asynchronous dataset operations. The `jobs()`, `jobResources()`, `resources()` and `deleteJob()` methods cover job management. For large archives, use `startUpload()`, `uploadChunk()`, `uploadStatus()`, `completeUpload()`, `submitUpload()` and `deleteUpload()`. [Upload semantics and limits](../../docs/API.md)

Use `$client->deleteJob($jobId)` to remove an eligible terminal job and `$client->deleteModel($modelId)` to retire an unused model. Evaluation results include the effective detection policy and held-out classification.
