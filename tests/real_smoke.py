# SPDX-License-Identifier: AGPL-3.0-only
"""Exercises the real backend through HTTP in a disposable isolated container."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time
import zipfile

import cv2
import httpx

from client.open_yolo_client import Client, JobCancelled, JobFailed
from engine.runtime import overlap
from examples.make_demo import make_demo, rectangle
from PIL import Image

SUMMARY = Path("/data/synthetic-smoke.json")
EXPECTED_METRICS = {"metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"}


def wait_for_running(client, job_id):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        status = client.status(job_id)["status"]
        if status == "running":
            return
        assert status == "queued", status
        time.sleep(0.1)
    raise TimeoutError("job never started")


def smoke(client, other, root):
    ds, image = make_demo(root)
    settings = dict(classes=["rectangle"], architecture="yolov8n", epochs=1, image_size=64, batch=2)
    job = client.train(ds, idempotency_key="native-smoke-training", **settings)
    assert client.train(ds, idempotency_key="native-smoke-training", **settings)["id"] == job["id"]
    trained = client.wait(job["id"], timeout=210, poll=1)
    model_id = trained["model_id"]
    assert trained["dataset_summary"]["train"]["images"] == 8
    assert EXPECTED_METRICS <= trained["metrics"].keys()
    assert client.progress(job["id"])["progress"]["epochs_completed"] == 1
    assert client.model(model_id) == trained
    artifact = SUMMARY.parent / "jobs" / model_id / "model.pt"
    with artifact.open("rb") as fh:
        assert hashlib.file_digest(fh, "sha256").hexdigest() == trained["model_sha256"]
    from ultralytics import YOLO
    assert YOLO(str(artifact), task="detect").names == {0: "rectangle"}

    job = client.infer(image, model_id=model_id, image_size=64, confidence=0.0)
    image_result = client.wait(job["id"], timeout=75, poll=1)
    assert image_result["model_sha256"] == trained["model_sha256"]
    frames = list(client.predictions(job["id"]))
    assert frames == client.predictions_json(job["id"])
    assert len(frames) == image_result["frames_processed"] == 1
    assert frames[0]["image_width"] == frames[0]["image_height"] == 96

    large = root / "large.png"
    with Image.open(image) as sample:
        sample.resize((192, 128)).save(large)
    batch = root / "images.zip"
    with zipfile.ZipFile(batch, "w") as archive:
        archive.write(large, "wide.png")
        archive.write(image, "small.png")
    tiled = client.infer(batch, model_id=model_id, media_type="images", image_size=64,
                         tile_size=128, tile_overlap=32, confidence=0.0)
    assert client.wait(tiled["id"], timeout=75, poll=1)["frames_processed"] == 2
    batch_frames = client.predictions_json(tiled["id"])
    assert [f["image_name"] for f in batch_frames] == ["wide.png", "small.png"]
    assert [f["tiles_processed"] for f in batch_frames] == [2, 1]
    assert batch_frames[0]["image_width"] == 192

    path = root / "video.avi"
    im = cv2.imread(str(image))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (96, 96))
    assert writer.isOpened()
    try:
        for _ in range(6):
            writer.write(im)
    finally:
        writer.release()
    job = client.infer(path, model_id=model_id, media_type="video", image_size=64,
                       frame_stride=2, max_frames=3, confidence=0.0, classes=[0])
    result = client.wait(job["id"], timeout=75, poll=1)
    frames = list(client.predictions(job["id"]))
    assert result["frames_processed"] == 3
    assert [frame["frame_index"] for frame in frames] == [0, 2, 4]
    assert [frame["timestamp_ms"] for frame in frames] == [0, 400, 800]
    assert other.models() == []
    for call, argument in ((other.model, model_id), (other.progress, model_id), (other.predictions_json, job["id"])):
        try:
            call(argument)
        except httpx.HTTPStatusError as exc:
            assert exc.response.status_code == 404
        else:
            raise AssertionError("resource exposed across clients")

    invalid = root / "invalid.zip"
    invalid.write_bytes(b"invalid synthetic archive")
    failed = client.train(invalid, **settings)
    try:
        client.wait(failed["id"], timeout=45, poll=0.5)
    except JobFailed:
        assert client.status(failed["id"])["status"] == "failed"
    else:
        raise AssertionError("malformed dataset succeeded")
    interrupted = client.train(ds, **(settings | {"epochs": 500}))
    wait_for_running(client, interrupted["id"])
    assert client.cancel(interrupted["id"])["status"] in {"cancelling", "cancelled"}
    try:
        client.wait(interrupted["id"], timeout=30, poll=0.5)
    except JobCancelled:
        assert client.status(interrupted["id"])["status"] == "cancelled"
    else:
        raise AssertionError("cancelled training returned a model")
    assert [model["model_id"] for model in client.models()] == [model_id]
    for row in (failed, interrupted):
        folder = SUMMARY.parent / "jobs" / row["id"]
        assert not any((folder / name).exists() for name in ("input.zip", "dataset", "runs", "model.pt"))
    SUMMARY.write_text(json.dumps({"model_id": model_id, "model_sha256": trained["model_sha256"],
                                   "inference_job_id": job["id"]}))
    print("NATIVE_MODEL=" + json.dumps({"architecture": trained["architecture"], "device": trained["device"],
          "model_sha256": trained["model_sha256"], "metrics": trained["metrics"],
          "last_epoch_metrics": trained["last_epoch_metrics"]}), flush=True)
    print("REAL_NATIVE_TRAIN_IMAGE_VIDEO_FAILURE_CANCEL_ISOLATION=PASS", flush=True)


def verify_restart(client):
    evidence = json.loads(SUMMARY.read_text())
    assert client.model(evidence["model_id"])["model_sha256"] == evidence["model_sha256"]
    assert len(list(client.predictions(evidence["inference_job_id"]))) == 3
    print("NATIVE_RESTART_PERSISTENCE=PASS", flush=True)


def learn(client, root):
    ds, _ = make_demo(root, train_count=48, val_count=12)
    with zipfile.ZipFile(ds) as archive:
        development_images = {hashlib.sha256(archive.read(name)).digest() for name in archive.namelist()
                              if name.endswith(".png")}
    rng = random.Random(29)
    held_out = []
    for index in range(12):
        image, box = rectangle(rng)
        path = root / f"test-{index}.png"
        image.save(path)
        digest = hashlib.sha256(path.read_bytes()).digest()
        assert digest not in development_images, "held-out image duplicated"
        development_images.add(digest)
        held_out.append((path, box))
    job = client.train(ds, classes=["rectangle"], epochs=60, image_size=96, batch=8, optimizer="AdamW",
                       learning_rate=0.003, patience=0,
                       augmentation={"horizontal_flip": 0.5, "mosaic": 0, "scale": 0.15, "translate": 0.05})
    print("HELD_OUT_TRAINING_SUBMITTED=" + job["id"], flush=True)
    model = client.wait(job["id"], timeout=800, poll=3)
    correct, returned = 0, 0
    ious = []
    for path, expected in held_out:
        job = client.infer(path, model_id=model["model_id"], image_size=96, confidence=0.25)
        client.wait(job["id"], timeout=60, poll=0.5)
        prediction, = client.predictions(job["id"])
        assert (prediction["image_width"], prediction["image_height"]) == (96, 96)
        detections = prediction["detections"]
        for row in detections:
            assert row["class_id"] == 0 and row["label"] == "rectangle"
            box = row["bbox"]
            assert 0 <= box["x"] <= box["x"] + box["width"] <= 96
            assert 0 <= box["y"] <= box["y"] + box["height"] <= 96
        best = max((overlap(expected, row["bbox"]) for row in detections), default=0)
        ious.append(best)
        correct += best >= 0.5
        returned += len(detections)
    precision = correct / max(1, returned)
    print("HELD_OUT_RESULT=" + json.dumps({"images": len(held_out), "matches_iou50": correct,
          "detections": returned, "precision_iou50": precision, "mean_best_iou": sum(ious) / len(ious),
          "native_validation": model["metrics"]}), flush=True)
    assert correct >= 9 and precision >= 0.75, "held-out detection acceptance failed"

def scales(client, root):
    dataset, image = make_demo(root)
    for scale in ("s", "m", "l", "x"):
        arch = "yolov8" + scale
        job = client.train(dataset, architecture=arch, classes=["rectangle"], epochs=1, image_size=64,
                           batch=2, optimizer="SGD")
        model = client.wait(job["id"], timeout=540, poll=2)
        assert EXPECTED_METRICS <= model["metrics"].keys()
        prediction = client.infer(image, model_id=model["model_id"], image_size=64, confidence=0.0)
        result = client.wait(prediction["id"], timeout=60, poll=1)
        assert result["frames_processed"] == 1 and result["model_sha256"] == model["model_sha256"]
        print("NATIVE_SCALE=" + arch + " PASS " + model["model_sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-restart", action="store_true")
    mode.add_argument("--learn", action="store_true")
    mode.add_argument("--scales", action="store_true")
    args = parser.parse_args()
    url = os.environ.get("SMOKE_URL", "http://127.0.0.1:8080")
    assert httpx.URL(url).host in {"127.0.0.1", "localhost", "::1"}, "smoke is loopback only"
    with tempfile.TemporaryDirectory() as temp, Client(url, os.environ["SMOKE_TOKEN"], allow_local_http=True) as client:
        if args.verify_restart:
            verify_restart(client)
        elif args.learn:
            learn(client, Path(temp))
        elif args.scales:
            scales(client, Path(temp))
        else:
            with Client(url, os.environ["SMOKE_OTHER_TOKEN"], allow_local_http=True) as other:
                smoke(client, other, Path(temp))


if __name__ == "__main__":
    main()
