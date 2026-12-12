<?php
// SPDX-License-Identifier: MIT
declare(strict_types=1);

namespace OpenYoloEngine;

final class HttpError extends \RuntimeException
{
    public function __construct(public readonly int $status, public readonly string $response)
    {
        parent::__construct("Open YOLO Engine returned HTTP $status");
    }
}
