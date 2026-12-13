# SPDX-License-Identifier: AGPL-3.0-only
"""Native synthetic learning comparison run against the isolated HTTP service."""
from collections import defaultdict
import hashlib
import io
import json
import random
import time
import zipfile

from PIL import Image, ImageDraw

from engine.evaluation import box_iou

CLASSES = ["rectangle", "ellipse", "triangle"]
COLORS = ["#f9473c", "#1dd46e", "#4b79ff"]
SIZE = 512
SEEDS = {"train": 48381, "val": 59237, "test": 75139}
EPOCHS = 72
IMAGE_SIZE = 256
MIN_MAP50, MIN_RECALL = 0.30, 0.25


def fixture(archive, splits):
    with zipfile.ZipFile(archive, "w") as output:
        catalog = {}
        for split, count in splits:
            rng = random.Random(SEEDS[split])
            for index in range(count):
                name = f"{index:03d}.png"
                background = Image.new("RGB", (32, 32))
                background.putdata([tuple(rng.randrange(15, 77) for _ in range(3)) for _ in range(32**2)])
                image = background.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
                draw = ImageDraw.Draw(image)
                labels, boxes = [], []
                if index % 7:
                    for obj in range(7):
                        cls = (index + obj) % len(CLASSES)
                        width = rng.randrange(20, 42) if obj < 4 else rng.randrange(49, 78)
                        height = rng.randrange(22, 45) if obj < 4 else rng.randrange(47, 75)
                        x = (obj % 3) * 145 + rng.randrange(30, 92)
                        y = (obj // 3) * 149 + rng.randrange(20, 99)
                        if obj == 5:
                            x, y = 249 - width // 2, 259 - height // 2
                        if obj == 6:
                            x, y = 248, 275
                        bounds = (x, y, x + width - 1, y + height - 1)
                        if cls == 0:
                            draw.rectangle(bounds, fill=COLORS[cls])
                        elif cls == 1:
                            draw.ellipse(bounds, fill=COLORS[cls])
                        else:
                            draw.polygon([(x + width//2, y), (x, y + height - 1),
                                          (x + width - 1, y + height - 1)], fill=COLORS[cls])
                        labels.append(f"{cls} {(x+width/2)/SIZE} {(y+height/2)/SIZE} {width/SIZE} {height/SIZE}\n")
                        boxes.append((cls, {"x": x, "y": y, "width": width, "height": height}))
                encoded = io.BytesIO()
                image.save(encoded, format="PNG")
                output.writestr(f"images/{split}/{name}", encoded.getvalue())
                output.writestr(f"labels/{split}/{name[:-4]}.txt", "".join(labels))
                catalog[name] = boxes
    return catalog


def recall_by_group(predictions, catalog):
    groups = defaultdict(lambda: {"annotations": 0, "true_positives": 0})
    for image in predictions:
        truth = catalog[image["image_name"]]
        matched = set()
        for detection in sorted(image["detections"], key=lambda row: -row["confidence"]):
            if detection["confidence"] < 0.1:
                continue
            iou, index = max(((box_iou(box, detection["bbox"]), index)
                              for index, (cls, box) in enumerate(truth)
                              if cls == detection["class_id"] and index not in matched), default=(0, -1))
            if iou >= .5:
                matched.add(index)
        for index, (_, box) in enumerate(truth):
            size = "small" if box["width"] * box["height"] < 32**2 else (
                "medium" if box["width"] * box["height"] < 64**2 else "large")
            boundary = any(box[axis] < edge < box[axis] + box[dimension]
                           for axis, dimension in (("x", "width"), ("y", "height")) for edge in (128, 256, 384))
            for key in (size, "boundary" if boundary else "interior"):
                groups[key]["annotations"] += 1
                groups[key]["true_positives"] += index in matched
    return dict(groups)


def run(client, root):
    training, evaluation, batch = (root / name for name in ("training.zip", "test.zip", "images.zip"))
    fixture(training, [("train", 24), ("val", 8)])
    catalog = fixture(evaluation, [("test", 10)])
    with zipfile.ZipFile(evaluation) as original, zipfile.ZipFile(batch, "w") as output:
        for name in sorted(catalog):
            output.writestr(name, original.read("images/test/" + name))
    print("MULTITILE_FIXTURE=" + json.dumps({
        "seeds": SEEDS, "epochs": EPOCHS, "image_size": IMAGE_SIZE,
        "mAP50_minimum": MIN_MAP50, "recall_minimum": MIN_RECALL,
        "training_sha256": hashlib.sha256(training.read_bytes()).hexdigest(),
        "evaluation_sha256": hashlib.sha256(evaluation.read_bytes()).hexdigest(),
    }), flush=True)
    models = {}
    for tiled in (False, True):
        started = time.monotonic()
        job = client.train(training, classes=CLASSES, epochs=EPOCHS, image_size=IMAGE_SIZE, batch=8, seed=5,
                           optimizer="AdamW", learning_rate=.003, patience=0,
                           augmentation={"horizontal_flip": .5, "mosaic": 0, "scale": .1, "translate": .03},
                           tiles={"width": 256, "height": 256, "overlap": 128, "minimum_visible": .45,
                                  "minimum_box_pixels": 7, "negative_fraction": .7} if tiled else None)
        model = client.wait(job["id"], timeout=850, poll=3)
        models[tiled] = model
        if tiled:
            for split in ("train", "val"):
                assert model["derivation"]["splits"][split]["images"] > model["dataset_summary"][split]["images"]
                assert model["derivation"]["splits"][split]["discarded_partial_tiles"] > 0
        print("MULTITILE_TRAINING=" + json.dumps({
            "tiled": tiled, "seconds": time.monotonic() - started, "model_sha256": model["model_sha256"],
            "membership_sha256": model["membership_sha256"], "usage": model["resource_usage"],
            "derivation": model["derivation"], "validation_metrics": model["metrics"],
        }), flush=True)
    scores = []
    for tiled_training, tiled_inference in ((False, False), (True, False), (True, True)):
        config = {"model_id": models[tiled_training]["model_id"], "image_size": IMAGE_SIZE,
                  "tile_merge": "edge_containment"}
        if tiled_inference:
            config.update(tile_size=256, tile_overlap=128)
        job = client.evaluate(evaluation, **config, confidence_floor=.001, confidence=.1)
        assessed = client.wait(job["id"], timeout=120, poll=1)
        assert assessed["classification"] == "verified_held_out"
        job = client.infer(batch, **config, media_type="images", confidence=.001)
        inference = client.wait(job["id"], timeout=120, poll=1)
        assert inference["detection_sequence_sha256"] == assessed["detection_sequence_sha256"]
        frames = list(client.predictions(job["id"]))
        metrics = assessed["metrics"]
        scores.append(metrics["map50"] >= MIN_MAP50 and metrics["recall"] >= MIN_RECALL
                      and all(row["true_positives"] > 0 for row in metrics["per_class"]))
        print("MULTITILE_COMPARISON=" + json.dumps({
            "tiled_training": tiled_training, "tiled_inference": tiled_inference, "metrics": metrics,
            "seconds": assessed["elapsed_seconds"], "inference_usage": inference["resource_usage"],
            "group_counts": recall_by_group(frames, catalog),
        }), flush=True)
    assert all(scores), "at least one configuration fell below the predeclared synthetic learning threshold"
