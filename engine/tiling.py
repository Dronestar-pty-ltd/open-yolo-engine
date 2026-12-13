# SPDX-License-Identifier: AGPL-3.0-only
"""Deterministic training dataset derivation."""
import hashlib
import io
import json
import random

from PIL import Image
import yaml

from .dataset import file_digest, pixel_digest, read_boxes
from .failures import Failure, JobError


def tile_origins(length, size, step, limit=64):
    edge = max(0, length - size)
    positions = range(0, edge + 1, step)
    if len(positions) + (positions[-1] != edge) > limit:
        raise JobError(Failure.DATASET_LIMIT, "tile count exceeds limit")
    return [*positions, edge] if positions[-1] != edge else list(positions)


def visible_boxes(boxes, width, height, region, settings):
    left, top, right, bottom = region
    tw, th = right - left, bottom - top
    retained = []
    for index, (cls, x, y, w, h) in enumerate(boxes):
        x0, y0 = (x - w/2) * width, (y - h/2) * height
        x1, y1 = (x + w/2) * width, (y + h/2) * height
        a, b, c, d = max(left, x0), max(top, y0), min(right, x1), min(bottom, y1)
        dw, dh = c - a, d - b
        if dw <= 1e-6 or dh <= 1e-6:
            continue
        if min(dw, dh) < settings.minimum_box_pixels or dw * dh / (w * width * h * height) < settings.minimum_visible:
            # Dropping just this label would create an unlabelled visible object.
            return None
        retained.append((index, cls, ((a + c)/2 - left)/tw, ((b + d)/2 - top)/th, dw/tw, dh/th))
    return retained


def derive(data, destination, manifest, classes, settings, seed):
    rng = random.Random(seed)
    digest = hashlib.sha256()
    settings_json = json.dumps(settings.model_dump(), sort_keys=True, separators=(",", ":"))
    size = len(settings_json) + 1
    summary = {}
    with manifest.open("xb") as trace:
        header = (settings_json + "\n").encode()
        trace.write(header)
        digest.update(header)
        for split in ("train", "val"):
            counts = [0] * len(classes)
            stats = {"images": 0, "negative_images": 0, "discarded_partial_tiles": 0,
                     "discarded_negative_tiles": 0, "objects_per_class": counts}
            image_dir = destination / "images" / split
            labels_dir = destination / "labels" / split
            image_dir.mkdir(parents=True)
            labels_dir.mkdir(parents=True)
            for source in sorted((data / "images" / split).iterdir()):
                original = data / "labels" / split / (source.stem + ".txt")
                boxes = read_boxes(original, len(classes))
                image_sha, label_sha = file_digest(source), file_digest(original)
                with Image.open(source) as image:
                    width, height = image.size
                    xs = tile_origins(width, settings.width, settings.width - settings.overlap, settings.max_tiles_per_image)
                    ys = tile_origins(height, settings.height, settings.height - settings.overlap, settings.max_tiles_per_image)
                    if len(xs) * len(ys) > settings.max_tiles_per_image:
                        raise JobError(Failure.DATASET_LIMIT, "derived tile count exceeds per-image limit")
                    for y in ys:
                        for x in xs:
                            region = (x, y, min(x + settings.width, width), min(y + settings.height, height))
                            transformed = visible_boxes(boxes, width, height, region, settings)
                            if transformed is None:
                                stats["discarded_partial_tiles"] += 1
                                continue
                            if not transformed and rng.random() >= settings.negative_fraction:
                                stats["discarded_negative_tiles"] += 1
                                continue
                            name = f'{stats["images"]:08d}'
                            buffer = io.BytesIO()
                            tile = image.crop(region).convert("RGB")
                            tile.save(buffer, format="PNG")
                            png = buffer.getvalue()
                            label = "".join(f"{cls} {cx:.12g} {cy:.12g} {w:.12g} {h:.12g}\n"
                                            for _, cls, cx, cy, w, h in transformed).encode()
                            record = (json.dumps({
                                "split": split, "image": source.name, "image_sha256": image_sha,
                                "source_labels_sha256": label_sha, "tile": name, "bounds": region,
                                "source_box_indices": [b[0] for b in transformed],
                                "tile_sha256": hashlib.sha256(png).hexdigest(),
                                "tile_pixels_sha256": pixel_digest(tile),
                                "tile_labels_sha256": hashlib.sha256(label).hexdigest(),
                            }, sort_keys=True, separators=(",", ":")) + "\n").encode()
                            size += len(png) + len(label) + len(record)
                            if size > settings.max_derived_bytes or stats["images"] >= 50000:
                                raise JobError(Failure.DATASET_LIMIT, "derived dataset exceeds storage or file limit")
                            (image_dir / (name + ".png")).write_bytes(png)
                            (labels_dir / (name + ".txt")).write_bytes(label)
                            trace.write(record)
                            digest.update(record)
                            stats["images"] += 1
                            stats["negative_images"] += not transformed
                            for _, cls, *_ in transformed:
                                counts[cls] += 1
            if not all(counts):
                raise JobError(Failure.MISSING_COVERAGE, "tiling removed required class coverage")
            summary[split] = stats
    config = destination / "data.yaml"
    config.write_text(yaml.safe_dump({"path": str(destination), "train": "images/train",
                                     "val": "images/val", "names": classes}), encoding="utf-8")
    return config, {"splits": summary, "manifest_sha256": digest.hexdigest(), "bytes": size}
