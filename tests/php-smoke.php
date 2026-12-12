<?php
// SPDX-License-Identifier: AGPL-3.0-only
declare(strict_types=1);
require '/source/src/HttpError.php';
require '/source/src/Client.php';

use OpenYoloEngine\Client;
use OpenYoloEngine\HttpError;
function check(bool $condition): void {
    if (!$condition) {
        throw new RuntimeException('PHP HTTP acceptance failed');
    }
}
$client = new Client('http://127.0.0.1:8080', getenv('SMOKE_TOKEN'), 30, true);
$bad = new Client('http://127.0.0.1:8080', str_repeat('a', 40), 30, true);
try {
    $bad->models();
    throw new RuntimeException('Bad API key accepted');
} catch (HttpError $error) {
    check($error->status === 401);
}
check($client->source()['license'] === 'AGPL-3.0-only');
check($client->ready()['runtime_package_present']);
check(isset($client->openApi()['paths']['/v1/jobs/{job_id}/progress']));
$a = ['classes' => ['rectangle'], 'epochs' => 1, 'image_size' => 64, 'batch' => 2];
$j = $client->train('/fixtures/dataset.zip', $a, 'php-check');
check($j['id'] === $client->train('/fixtures/dataset.zip', $a, 'php-check')['id']);
$model = $client->wait($j['id'], 150, 0.5);
check($client->progress($j['id'])['progress']['epochs_completed'] === 1);
check($model['model_sha256'] === $client->model($model['model_id'])['model_sha256']);
$assessment = $client->evaluate('/fixtures/dataset.zip', [
    'model_id' => $model['model_id'], 'split' => 'val', 'image_size' => 64,
]);
$metrics = $client->wait($assessment['id'], 60, 0.5);
check($metrics['images'] === 4 && $metrics['model_sha256'] === $model['model_sha256']);
check(isset($metrics['metrics']['f1']));
check(count($client->jobs(['kind' => 'evaluation', 'limit' => 1])['jobs']) === 1);
$client->deleteJob($assessment['id']);
$j = $client->infer('/fixtures/image.png', ['model_id' => $model['model_id'], 'image_size' => 64]);
check($client->wait($j['id'], 60, 0.5)['frames_processed'] === 1);
$frames = iterator_to_array($client->predictions($j['id']));
check($frames === $client->predictionsJson($j['id']) && $frames[0]['image_width'] === 96);
echo "PHP_NATIVE_HTTP_CLIENT=PASS\n";
