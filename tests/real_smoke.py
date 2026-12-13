# SPDX-License-Identifier: AGPL-3.0-only
"""Exercises the real backend through HTTP in a disposable isolated container."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import random
import signal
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
    settings = dict(classes=["rectangle"], architecture="yolov8n", epochs=1, image_size=64, batch=2,
                    tiles={"width": 128, "height": 128}, mixed_precision=os.getenv("SMOKE_AMP") == "1")
    job = client.train(ds, idempotency_key="native-smoke-training", **settings)
    assert client.train(ds, idempotency_key="native-smoke-training", **settings)["id"] == job["id"]
    trained = client.wait(job["id"], timeout=210, poll=1)
    model_id = trained["model_id"]
    verify_device(trained)
    assert trained["precision"] == ("cuda_amp" if settings["mixed_precision"] else "float32")
    assert trained["dataset_summary"]["train"]["images"] == 8
    assert trained["derivation"]["splits"]["train"]["images"] == 8
    assert len(trained["membership_sha256"]) == 64
    assert EXPECTED_METRICS <= trained["metrics"].keys()
    assert client.progress(job["id"])["progress"]["epochs_completed"] == 1
    assert client.model(model_id) == trained
    artifact = SUMMARY.parent / "jobs" / model_id / "model.pt"
    with artifact.open("rb") as fh:
        assert hashlib.file_digest(fh, "sha256").hexdigest() == trained["model_sha256"]
    with artifact.with_name("last.pt").open("rb") as fh:
        assert hashlib.file_digest(fh, "sha256").hexdigest() == trained["last_sha256"]
    from ultralytics import YOLO
    assert YOLO(str(artifact), task="detect").names == {0: "rectangle"}

    job = client.infer(image, model_id=model_id, image_size=64, confidence=0.0)
    image_result = client.wait(job["id"], timeout=75, poll=1)
    verify_device(image_result)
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
    if os.getenv("SMOKE_VFR") == "1":
        from math import isclose
        expected = json.loads(Path("/tmp/road-a-vfr.json").read_text())
        video = client.infer("/tmp/road-a-vfr.mp4", model_id=model_id, media_type="video", image_size=64,
                             tile_size=128, frame_stride=2)
        measured = client.wait(video["id"], timeout=90, poll=.5)
        records = client.predictions_json(video["id"])
        assert measured["timestamp_basis"] == "container_pts"
        assert [f["frame_index"] for f in records] == list(range(0, len(expected), 2))
        assert all(isclose(f["timestamp_ms"], want, abs_tol=1) for f, want in zip(records, expected[::2]))
        print("VARIABLE_FRAME_RATE=" + json.dumps([f["timestamp_ms"] for f in records]), flush=True)

    path = root / "video.avi"
    im = cv2.imread(str(large))
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (192, 128))
    assert writer.isOpened()
    try:
        for _ in range(6):
            writer.write(im)
    finally:
        writer.release()
    job = client.infer(path, model_id=model_id, media_type="video", image_size=64,
                       frame_stride=2, max_frames=3, confidence=0.0, classes=[0], tile_size=128)
    result = client.wait(job["id"], timeout=75, poll=1)
    frames = list(client.predictions(job["id"]))
    assert result["frames_processed"] == 3
    assert [frame["frame_index"] for frame in frames] == [0, 2, 4]
    assert [frame["timestamp_ms"] for frame in frames] == [0, 400, 800]
    assert all(frame["tiles_processed"] == 2 and frame["timestamp_source"] in
               {"container_pts", "nominal_frame_rate"} for frame in frames)
    inference_id = job["id"]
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
    except JobFailed as exc:
        assert client.status(failed["id"])["status"] == "failed"
        assert exc.code == "invalid_dataset"
    else:
        raise AssertionError("malformed dataset succeeded")
    interrupted = client.train(ds, **(settings | {"epochs": 500}))
    wait_for_running(client, interrupted["id"])
    if any(worker["kinds"] == ["inference"] for worker in client.resources()["workers"]):
        simultaneous = client.infer(image, model_id=model_id, image_size=64)
        report = client.wait(simultaneous["id"], timeout=60, poll=.5)
        assert client.status(interrupted["id"])["status"] == "running"
        print("CONCURRENT_INFERENCE=" + json.dumps({
            "load_seconds": report["checkpoint_load_seconds"], "frames_per_second": report["frames_per_second"],
            "resource_usage": report["resource_usage"],
        }), flush=True)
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
    client.delete_job(failed["id"])
    assert client.resources()["workers"]
    assert client.job_resources(model_id)["attempt"]["ended"] is not None
    assert client.jobs(kind="training", limit=1)["jobs"]

    eval_archive = root / "held-out.zip"
    img, box = rectangle(random.Random(271))
    with zipfile.ZipFile(eval_archive, "w") as z:
        buffer = io.BytesIO()
        img.save(buffer, format="PNG")
        z.writestr("images/test/positive.png", buffer.getvalue())
        x, y, w, h = (box[k] for k in ("x", "y", "width", "height"))
        z.writestr("labels/test/positive.txt", f"0 {(x+w/2)/96} {(y+h/2)/96} {w/96} {h/96}")
        buffer = io.BytesIO()
        Image.new("RGB", (96, 96)).save(buffer, format="PNG")
        z.writestr("images/test/negative.png", buffer.getvalue())
        z.writestr("labels/test/negative.txt", "")
    blob = eval_archive.read_bytes()
    upload = client.start_upload(len(blob), hashlib.sha256(blob).hexdigest())["id"]
    cut = len(blob)//2
    client.upload_chunk(upload, 0, blob[:cut])
    assert client.upload_status(upload)["offset"] == cut
    client.upload_chunk(upload, cut, blob[cut:])
    assert client.complete_upload(upload)["state"] == "ready"
    eval_cfg = {"model_id": model_id, "split": "test", "image_size": 64, "tile_size": 128,
                "tile_merge": "edge_containment", "confidence_floor": 0.001}
    evaluation = client.submit_upload(upload, "evaluation", **eval_cfg)
    assessed = client.wait(evaluation["id"], timeout=90, poll=.5)
    assert assessed["images"] == 2 and assessed["annotations"] == 1
    assert assessed["dataset_sha256"] == hashlib.sha256(blob).hexdigest()
    assert assessed["model_sha256"] == trained["model_sha256"]
    assert assessed["classification"] == "verified_held_out"
    ordered_batch = root / "held-out-images.zip"
    with zipfile.ZipFile(ordered_batch, "w") as out, zipfile.ZipFile(eval_archive) as original:
        for name in ("negative.png", "positive.png"):
            out.writestr(name, original.read("images/test/" + name))
    for tiles in (None, 128):
        config = {"model_id": model_id, "image_size": 64, "tile_size": tiles, "tile_merge": "edge_containment"}
        if tiles is None:
            plain = client.evaluate(eval_archive, confidence_floor=0.001, **config)
            assessment = client.wait(plain["id"], timeout=90, poll=.5)
        else:
            assessment = assessed
        parity = client.infer(ordered_batch, media_type="images", confidence=0.001, **config)
        predictions = client.wait(parity["id"], timeout=90, poll=.5)
        assert predictions["detection_policy_sha256"] == assessment["detection_policy_sha256"]
        assert predictions["detection_sequence_sha256"] == assessment["detection_sequence_sha256"]
        print("PREDICTION_PARITY=" + json.dumps({"tiles": tiles, "policy": assessment["detection_policy_sha256"],
                                               "predictions": assessment["detection_sequence_sha256"]}), flush=True)
    for split, expected in (("train", "training_set"), ("val", "validation_set")):
        submitted = client.evaluate(ds, model_id=model_id, split=split, image_size=64)
        assert client.wait(submitted["id"], timeout=90, poll=.5)["classification"] == expected
    leaked = root / "leaked.zip"
    with zipfile.ZipFile(ds) as original, zipfile.ZipFile(leaked, "w") as out:
        name = next(name for name in original.namelist() if name.startswith("images/train/"))
        out.writestr("images/test/renamed.png", original.read(name))
        out.writestr("labels/test/renamed.txt", original.read(name.replace("images/", "labels/").replace(".png", ".txt")))
    rejected = client.evaluate(leaked, model_id=model_id, image_size=64)
    try:
        client.wait(rejected["id"], timeout=90, poll=.5)
    except JobFailed as exc:
        assert exc.code == "evaluation_leakage"
    else:
        raise AssertionError("a renamed training image passed held-out evaluation")
    print("MODEL_DATASET_PROVENANCE=PASS", flush=True)
    assert {"map50", "map50_95", "precision", "recall", "f1", "per_class"} <= assessed["metrics"].keys()
    client.delete_upload(upload)
    if os.getenv("SMOKE_INTERRUPT") == "1":
        interrupt_native(client, ds, settings)
    check = client.validate_dataset(ds, classes=["rectangle"])
    assert client.wait(check["id"], timeout=60, poll=.5)["dataset_summary"]["val"]["images"] == 4
    SUMMARY.write_text(json.dumps({"model_id": model_id, "model_sha256": trained["model_sha256"],
                                   "inference_job_id": inference_id}))
    print("NATIVE_EVALUATION=" + json.dumps(assessed["metrics"]), flush=True)
    print("NATIVE_MODEL=" + json.dumps({"architecture": trained["architecture"], "device": trained["device"],
          "model_sha256": trained["model_sha256"], "metrics": trained["metrics"],
          "last_epoch_metrics": trained["last_epoch_metrics"], "resource_usage": trained["resource_usage"]}), flush=True)
    print("REAL_NATIVE_TRAIN_IMAGE_VIDEO_FAILURE_CANCEL_ISOLATION=PASS", flush=True)


def verify_device(result):
    expected = os.getenv("SMOKE_EXPECTED_DEVICE", "cpu")
    evidence = result["resource_usage"]
    assert result["device"] == expected
    if expected == "cpu":
        assert evidence["device_type"] == "cpu"
    else:
        assert evidence["device_type"] == "cuda" and evidence["logical_index"] == 0
        assert evidence["peak_allocated_bytes"] > 0 and evidence["torch_cuda"]


def verify_restart(client):
    evidence = json.loads(SUMMARY.read_text())
    assert client.model(evidence["model_id"])["model_sha256"] == evidence["model_sha256"]
    assert len(list(client.predictions(evidence["inference_job_id"]))) == 3
    print("NATIVE_RESTART_PERSISTENCE=PASS", flush=True)
    client.delete_job(evidence["inference_job_id"])
    client.delete_model(evidence["model_id"])
    assert client.models() == []
    model = SUMMARY.parent / "jobs" / evidence["model_id"]
    assert (model / "dataset-membership.jsonl").is_file()
    assert not any((model / name).exists() for name in ("model.pt", "last.pt"))
    print("NATIVE_RETENTION=PASS", flush=True)


def interrupt_native(client, archive, config):
    submitted = client.train(archive, **(config | {"epochs": 200}))
    identifier = submitted["id"]
    job_path = SUMMARY.parent / "jobs" / identifier
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        snapshot = client.progress(identifier)["progress"]
        if snapshot and snapshot["stage"] == "training":
            for child in Path("/proc").glob("[0-9]*/cmdline"):
                try:
                    arguments = child.read_bytes().split(b"\0")
                    if b"engine.runtime" not in arguments or os.fsencode(job_path) not in arguments:
                        continue
                    fd = os.pidfd_open(int(child.parent.name))
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    continue
                try:
                    signal.pidfd_send_signal(fd, signal.SIGKILL)
                finally:
                    os.close(fd)
                try:
                    client.wait(identifier, timeout=30, poll=.5)
                except JobFailed as exc:
                    assert exc.code == "interrupted_execution"
                    assert not any((job_path / name).exists() for name in ("model.pt", "input.zip", "dataset", "runs"))
                    print("NATIVE_PROCESS_INTERRUPTION=" + json.dumps({"stage": "training", "code": exc.code}), flush=True)
                    return
                raise AssertionError("killed native process published success")
        time.sleep(.2)
    raise TimeoutError("could not locate active native training process")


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
        amp = os.getenv("SMOKE_AMP") == "1"
        job = client.train(dataset, architecture=arch, classes=["rectangle"], epochs=1, image_size=64,
                           batch=2, optimizer="SGD", mixed_precision=amp)
        model = client.wait(job["id"], timeout=540, poll=2)
        verify_device(model)
        assert model["precision"] == ("cuda_amp" if amp else "float32")
        assert EXPECTED_METRICS <= model["metrics"].keys()
        prediction = client.infer(image, model_id=model["model_id"], image_size=64, confidence=0.0)
        result = client.wait(prediction["id"], timeout=60, poll=1)
        verify_device(result)
        assert result["frames_processed"] == 1 and result["model_sha256"] == model["model_sha256"]
        print("NATIVE_SCALE=" + arch + " PASS " + model["model_sha256"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-restart", action="store_true")
    mode.add_argument("--learn", action="store_true")
    mode.add_argument("--scales", action="store_true")
    mode.add_argument("--multitile", action="store_true")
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
        elif args.multitile:
            from tests.multitile_learning import run
            run(client, Path(temp))
        else:
            with Client(url, os.environ["SMOKE_OTHER_TOKEN"], allow_local_http=True) as other:
                smoke(client, other, Path(temp))


if __name__ == "__main__":
    main()
