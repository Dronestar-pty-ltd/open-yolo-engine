<?php
// SPDX-License-Identifier: MIT
declare(strict_types=1);

namespace OpenYoloEngine;

final class Client
{
    private string $baseUrl;

    public function __construct(
        string $baseUrl,
        private readonly string $token,
        private readonly float $timeout = 120,
        bool $allowLocalHttp = false,
    ) {
        $parts = parse_url($baseUrl);
        $scheme = $parts['scheme'] ?? '';
        $host = $parts['host'] ?? '';
        $loopback = in_array($host, ['127.0.0.1', 'localhost', '[::1]'], true);
        if (!$host || isset($parts['user']) || isset($parts['pass']) || isset($parts['query']) || isset($parts['fragment'])
            || preg_match('/[\x00-\x20\x7f]/', $baseUrl)
            || ($scheme !== 'https' && !($allowLocalHttp && $scheme === 'http' && $loopback))) {
            throw new \InvalidArgumentException('Supply an HTTPS service URL or explicitly allow loopback HTTP');
        }
        if (!is_finite($timeout) || $timeout <= 0 || $timeout > 86400 || !preg_match('/^[\x21-\x7e]+$/D', $token)) {
            throw new \InvalidArgumentException('Invalid connection timeout or bearer token');
        }
        $this->baseUrl = rtrim($baseUrl, '/');
    }

    public function health(): array { return $this->json('/health'); }
    public function ready(): array { return $this->json('/ready'); }
    public function source(): array { return $this->json('/source'); }
    public function capabilities(): array { return $this->json('/v1/capabilities'); }
    public function openApi(): array { return $this->json('/openapi.json'); }
    public function models(): array { return $this->json('/v1/models'); }
    public function model(string $id): array { return $this->json('/v1/models/' . self::id($id)); }
    public function status(string $id): array { return $this->json('/v1/jobs/' . self::id($id)); }
    public function progress(string $id): array { return $this->json('/v1/jobs/' . self::id($id) . '/progress'); }
    public function result(string $id): array { return $this->json('/v1/jobs/' . self::id($id) . '/result'); }
    public function cancel(string $id): array { return $this->json('/v1/jobs/' . self::id($id) . '/cancel', 'POST'); }

    public function train(string $archive, array $config, ?string $key = null): array
    {
        return $this->upload('training', 'dataset', $archive, $config, $key);
    }

    public function infer(string $media, array $config, ?string $key = null): array
    {
        return $this->upload('inference', 'media', $media, $config, $key);
    }

    public function wait(string $id, float $timeout = 3600, float $interval = 2): array
    {
        if (!is_finite($timeout) || !is_finite($interval) || $timeout <= 0 || $interval <= 0) {
            throw new \InvalidArgumentException('Polling limits must be finite and positive');
        }
        $deadline = hrtime(true) / 1e9 + $timeout;
        do {
            $row = $this->status($id);
            if ($row['status'] === 'succeeded') {
                return $this->result($id);
            }
            if (in_array($row['status'], ['failed', 'cancelled'], true)) {
                throw new \RuntimeException('Job ' . $row['status'] . (isset($row['error']) ? ' (' . $row['error'] . ')' : ''));
            }
            $remaining = $deadline - hrtime(true) / 1e9;
            if ($remaining > 0) {
                usleep((int) (min($interval, $remaining, 60) * 1e6));
            }
        } while (hrtime(true) / 1e9 < $deadline);
        throw new \RuntimeException('Job still pending. Keep its ID to resume polling.');
    }

    public function predictionsJson(string $id): array
    {
        return $this->json('/v1/jobs/' . self::id($id) . '/predictions?format=json');
    }

    public function predictions(string $id): \Generator
    {
        $file = tmpfile();
        if ($file === false) {
            throw new \RuntimeException('Could not create a temporary prediction file');
        }
        try {
            $this->request('/v1/jobs/' . self::id($id) . '/predictions', 'GET', null, null, $file);
            rewind($file);
            while (($line = fgets($file)) !== false) {
                if (trim($line) !== '') {
                    yield json_decode($line, true, flags: JSON_THROW_ON_ERROR);
                }
            }
        } finally {
            fclose($file);
        }
    }

    private static function id(string $id): string
    {
        if (!preg_match('/^[0-9a-f]{32}$/D', $id)) {
            throw new \InvalidArgumentException('Invalid job or model ID');
        }
        return $id;
    }

    private function upload(string $kind, string $field, string $path, array $config, ?string $key): array
    {
        if (!is_file($path) || !is_readable($path)) {
            throw new \InvalidArgumentException('Select a readable local file');
        }
        if ($key !== null && !preg_match('/^[A-Za-z0-9._~-]{1,128}$/D', $key)) {
            throw new \InvalidArgumentException('Invalid idempotency key');
        }
        return $this->json("/v1/$kind/jobs", 'POST', [
            'config' => json_encode((object) $config, JSON_THROW_ON_ERROR),
            $field => new \CURLFile($path, 'application/octet-stream', 'upload'),
        ], $key);
    }

    private function json(string $path, string $method = 'GET', ?array $fields = null, ?string $key = null): array
    {
        return json_decode($this->request($path, $method, $fields, $key), true, flags: JSON_THROW_ON_ERROR);
    }

    private function request(string $path, string $method, ?array $fields, ?string $key, $file = null): string
    {
        $curl = curl_init($this->baseUrl . $path);
        $headers = ['Authorization: Bearer ' . $this->token];
        if ($key !== null) {
            $headers[] = 'Idempotency-Key: ' . $key;
        }
        $options = [
            CURLOPT_HTTPHEADER => $headers,
            CURLOPT_CUSTOMREQUEST => $method,
            CURLOPT_FOLLOWLOCATION => false,
            CURLOPT_PROXY => '',
            CURLOPT_CONNECTTIMEOUT_MS => (int) ceil(min(15, $this->timeout) * 1000),
            CURLOPT_TIMEOUT_MS => (int) ceil($this->timeout * 1000),
            CURLOPT_RETURNTRANSFER => $file === null,
        ];
        if ($fields !== null) {
            $options[CURLOPT_POSTFIELDS] = $fields;
        }
        if ($file !== null) {
            $options[CURLOPT_FILE] = $file;
        }
        curl_setopt_array($curl, $options);
        try {
            $body = curl_exec($curl);
            if ($body === false) {
                throw new \RuntimeException('HTTP transport failed: ' . curl_error($curl));
            }
            $status = curl_getinfo($curl, CURLINFO_RESPONSE_CODE);
            if ($status < 200 || $status >= 300) {
                if ($file !== null) {
                    rewind($file);
                    $body = stream_get_contents($file, 16384);
                }
                throw new HttpError($status, (string) $body);
            }
            return $file === null ? $body : '';
        } finally {
            curl_close($curl);
        }
    }
}
