# SPDX-License-Identifier: AGPL-3.0-only
"""Real native YOLOv8 execution. This module runs only in a job subprocess."""
import argparse
import hashlib
import json
import math
from numbers import Real
import os
from pathlib import Path
import shutil
import stat
import time
import zipfile
from .contracts import Train, Predict
from .dataset import IMAGE_EXTS, NAME, materialize

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def finite_metrics(obj):
    return {str(k): float(v) for k, v in obj.items() if isinstance(v, Real) and math.isfinite(float(v))}

def init_backend():
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    config_root = Path.cwd() / "ultralytics-config"
    config_root.mkdir(mode=0o700, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(config_root)
    from ultralytics import YOLO, settings
    from ultralytics.utils import USER_CONFIG_DIR
    if not USER_CONFIG_DIR.is_relative_to(config_root):
        raise RuntimeError("Ultralytics settings directory escaped the job")
    settings.update({"sync": False})
    # Dataset validation requests these exact local filenames even when plots are disabled.
    # Use the font shipped with Matplotlib to keep training independent of network assets.
    import matplotlib
    font = Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"
    for name in ("Arial.ttf", "Arial.Unicode.ttf"):
        target = USER_CONFIG_DIR / name
        if not target.exists():
            target.symlink_to(font)
    import torch
    device = os.environ.get("ENGINE_DEVICE", "cpu")
    if device != "cpu" and (not device.isdigit() or not torch.cuda.is_available() or int(device) >= torch.cuda.device_count()):
        raise RuntimeError("configured CUDA device unavailable")
    return YOLO, device

def training(job, req):
    cfg = Train.model_validate(req["config"])
    data, summary = materialize(job / "input.zip", job / "dataset", cfg.classes, dataset_format=cfg.dataset_format)
    YOLO, device = init_backend()
    model = YOLO(cfg.architecture + ".yaml", task="detect")
    def on_epoch(trainer):
        write_json(job / "progress.json", {
            "epochs_completed": trainer.epoch + 1, "epochs_requested": cfg.epochs,
            "metrics": finite_metrics({**trainer.label_loss_items(trainer.tloss), **trainer.metrics}),
        })
    model.add_callback("on_model_save", on_epoch)
    options = {name: value for name, value in {
        "lr0": cfg.learning_rate, "optimizer": cfg.optimizer, "patience": cfg.patience,
    }.items() if value is not None}
    if cfg.augmentation:
        options.update(fliplr=cfg.augmentation.horizontal_flip, flipud=cfg.augmentation.vertical_flip,
                       mosaic=cfg.augmentation.mosaic, scale=cfg.augmentation.scale,
                       translate=cfg.augmentation.translate)
    result = model.train(data=str(data), epochs=cfg.epochs, imgsz=cfg.image_size, batch=cfg.batch,
                         seed=cfg.seed, pretrained=False, device=device, workers=0, amp=False,
                         plots=False, cache=False, save=True, project=str(job / "runs"), name="train",
                         exist_ok=False, **options)
    check_cuda(model.trainer, device)
    best = Path(model.trainer.best)
    if not best.is_file() or not best.stat().st_size:
        raise RuntimeError("trainer returned no best checkpoint")
    checkpoint = job / "model.pt"
    shutil.copyfile(best, checkpoint)
    last = job / "last.pt"
    shutil.copyfile(model.trainer.last, last)
    if not last.stat().st_size:
        raise RuntimeError("trainer returned an empty final checkpoint")
    loaded = YOLO(str(checkpoint), task="detect")
    if list(loaded.names.values()) != cfg.classes:
        raise RuntimeError("checkpoint class mapping differs from training request")
    metrics = finite_metrics(result.results_dict)
    progress = json.loads((job / "progress.json").read_text())
    if not metrics:
        raise RuntimeError("trainer returned no finite validation metrics")
    return {"schema_version": "1", "model_id": req["job_id"], "architecture": cfg.architecture,
            "task": "object_detection", "initialization": "scratch", "classes": cfg.classes,
            "model_sha256": sha256(checkpoint), "last_sha256": sha256(last),
            "dataset_sha256": sha256(job / "input.zip"), "epochs_completed": progress["epochs_completed"],
            "last_epoch_metrics": progress["metrics"],
            "dataset_summary": summary, "metrics": metrics, "training_config": cfg.model_dump(),
            "device": device, "weights_export_enabled": False}

def check_cuda(runtime, device):
    if device != "cpu" and runtime.device.type != "cuda":
        raise RuntimeError("native execution did not use CUDA")

def frame_result(model, source, cfg, device, frame_index, timestamp_ms):
    result = model.predict(source=source, imgsz=cfg.image_size, conf=cfg.confidence, iou=cfg.iou,
                           max_det=cfg.max_detections, classes=cfg.classes, device=device, verbose=False, save=False)[0]
    if device != "cpu":
        check_cuda(model.predictor, device)
    h, w = result.orig_shape
    boxes = []
    for row, score, cls in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.cls.cpu().tolist()):
        x1,y1,x2,y2 = map(float,row); index = int(cls)
        boxes.append({"class_id": index, "label": str(result.names[index]), "confidence": float(score),
                      "bbox": {"x": x1, "y": y1, "width": x2-x1, "height": y2-y1}})
    return {"frame_index": frame_index, "timestamp_ms": timestamp_ms, "image_width": w, "image_height": h, "detections": boxes}

def overlap(a, b):
    width = max(0, min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"]))
    height = max(0, min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"]))
    intersection = width * height
    union = a["width"] * a["height"] + b["width"] * b["height"] - intersection
    return intersection / union if union > 0 else 0

def tile_origins(length, size, step):
    edge = max(0, length - size)
    origins = range(0, edge + 1, step)
    if len(origins) > 64:
        raise ValueError("image exceeds the 64-tile limit")
    return [*origins, edge] if origins[-1] != edge else list(origins)

def tiled_frame(model, frame, cfg, device, index):
    height, width = frame.shape[:2]
    size = cfg.tile_size
    step = size - cfg.tile_overlap
    xs = tile_origins(width, size, step)
    ys = tile_origins(height, size, step)
    if len(xs) * len(ys) > 64:
        raise ValueError("image exceeds the 64-tile limit")
    candidates = []
    for y in ys:
        for x in xs:
            tile = frame[y:y + size, x:x + size]
            result = frame_result(model, tile, cfg, device, 0, 0)
            for detection in result["detections"]:
                detection["bbox"]["x"] += x
                detection["bbox"]["y"] += y
                candidates.append(detection)
            if len(candidates) > 8192:
                raise ValueError("image exceeds the 8192 tile candidate detection limit")
    selected = []
    by_class = {}
    for detection in sorted(candidates, key=lambda row: -row["confidence"]):
        boxes = by_class.setdefault(detection["class_id"], [])
        if any(overlap(detection["bbox"], box) > cfg.iou for box in boxes):
            continue
        boxes.append(detection["bbox"])
        selected.append(detection)
        if len(selected) == cfg.max_detections:
            break
    return {"frame_index": index, "timestamp_ms": 0, "image_width": width, "image_height": height,
            "detections": selected, "tiles_processed": len(xs) * len(ys)}

def decode_image(source):
    import cv2
    import numpy as np
    from PIL import Image

    with Image.open(source) as im:
        if im.format not in {"JPEG", "PNG"} or im.width * im.height > Image.MAX_IMAGE_PIXELS:
            raise ValueError("unsupported or oversized image")
        return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)

def image_entries(archive):
    entries = archive.infolist()
    if not 1 <= len(entries) <= 256 or sum(e.file_size for e in entries) > 512 * 1024**2:
        raise ValueError("image archive exceeds limits or is empty")
    seen = set()
    for entry in entries:
        name = entry.filename
        mode = (entry.external_attr >> 16) & 0o170000
        if (not NAME.fullmatch(name) or name.casefold() in seen or Path(name).suffix.lower() not in IMAGE_EXTS
                or mode not in (0, stat.S_IFREG) or entry.file_size > 32 * 1024**2):
            raise ValueError("invalid image archive entry")
        seen.add(name.casefold())
    return entries

def inference(job, req):
    import cv2
    cfg = Predict.model_validate(req["config"])
    checkpoint = Path(req["checkpoint"])
    if not checkpoint.is_file() or sha256(checkpoint) != req["checkpoint_sha256"]:
        raise RuntimeError("checkpoint checksum mismatch")
    YOLO, device = init_backend()
    model = YOLO(str(checkpoint), task="detect")
    started = time.monotonic()
    count = 0; truncated = False
    with (job / "predictions.jsonl").open("x", encoding="utf-8") as out:
        def emit(frame, index, timestamp, *, name=None):
            nonlocal count
            result = (tiled_frame(model, frame, cfg, device, index) if cfg.tile_size else
                      frame_result(model, frame, cfg, device, index, timestamp))
            if name is not None:
                result["image_name"] = name
            out.write(json.dumps(result, allow_nan=False) + "\n")
            count += 1
        if cfg.media_type == "image":
            emit(decode_image(job / "input.media"), 0, 0)
        elif cfg.media_type == "images":
            with zipfile.ZipFile(job / "input.media") as archive:
                entries = image_entries(archive)
                for index, entry in enumerate(entries[:cfg.max_frames]):
                    with archive.open(entry) as source:
                        emit(decode_image(source), index, 0, name=entry.filename)
                truncated = len(entries) > cfg.max_frames
        else:
            with (job / "input.media").open("rb") as media:
                header=media.read(16)
            if not (header[4:8] == b"ftyp" or (header[:4] == b"RIFF" and header[8:12] == b"AVI ")):
                raise ValueError("only local MP4/MOV or AVI containers are accepted")
            # Byte content is validated by the decoder; no URLs or camera streams accepted.
            cap = cv2.VideoCapture(str(job / "input.media"))
            try:
                if not cap.isOpened():
                    raise ValueError("invalid or unsupported video")
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not math.isfinite(fps) or fps <= 0:
                    raise ValueError("video frame rate unavailable")
                index = 0
                while True:
                    if index >= 100000:
                        truncated = True; break
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame.shape[0] * frame.shape[1] > 50_000_000:
                        raise ValueError("oversized video frame")
                    if index % cfg.frame_stride == 0:
                        if count >= cfg.max_frames:
                            truncated = True; break
                        emit(frame, index, round(index * 1000 / fps, 3))
                    index += 1
            finally:
                cap.release()
    if count == 0:
        raise ValueError("no decodable frames")
    return {"schema_version": "1", "model_id": cfg.model_id, "media_type": cfg.media_type,
            "frames_processed": count, "truncated": truncated, "predictions_format": "jsonl", "predictions_sha256": sha256(job / "predictions.jsonl"),
            "timestamp_basis": "nominal_frame_rate", "device": device, "elapsed_seconds": time.monotonic() - started,
            "model_sha256": req["checkpoint_sha256"]}

def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def main():
    p = argparse.ArgumentParser(); p.add_argument("job", type=Path); a = p.parse_args()
    job = a.job.resolve(); os.chdir(job)
    req = json.loads((job / "request.json").read_text())
    result = training(job, req) if req["kind"] == "training" else inference(job, req)
    write_json(job / "result.json", result)

if __name__ == "__main__":
    main()
