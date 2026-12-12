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
from .contracts import Train, Predict
from .dataset import materialize

def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def finite_metrics(obj):
    return {str(k): float(v) for k, v in obj.items() if isinstance(v, Real) and math.isfinite(float(v))}

def init_backend():
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = str(Path.cwd() / "ultralytics-config")
    from ultralytics import YOLO, settings
    settings.update({"sync": False})
    import torch
    device = os.environ.get("ENGINE_DEVICE", "cpu")
    if device != "cpu" and (not device.isdigit() or not torch.cuda.is_available() or int(device) >= torch.cuda.device_count()):
        raise RuntimeError("configured CUDA device unavailable")
    return YOLO, device

def training(job, req):
    cfg = Train.model_validate(req["config"])
    data, summary = materialize(job / "input.zip", job / "dataset", cfg.classes)
    YOLO, device = init_backend()
    model = YOLO(cfg.architecture + ".yaml", task="detect")
    result = model.train(data=str(data), epochs=cfg.epochs, imgsz=cfg.image_size, batch=cfg.batch,
                         seed=cfg.seed, pretrained=False, device=device, workers=0, amp=False,
                         plots=False, cache=False, save=True, project=str(job / "runs"), name="train", exist_ok=False)
    best = Path(model.trainer.best)
    if not best.is_file() or not best.stat().st_size:
        raise RuntimeError("trainer returned no best checkpoint")
    checkpoint = job / "model.pt"
    shutil.copyfile(best, checkpoint)
    metrics = finite_metrics(result.results_dict)
    return {"schema_version": "1", "model_id": req["job_id"], "architecture": cfg.architecture,
            "task": "object_detection", "initialization": "scratch", "classes": cfg.classes,
            "model_sha256": sha256(checkpoint), "dataset_sha256": sha256(job / "input.zip"),
            "dataset_summary": summary, "metrics": metrics, "training_config": cfg.model_dump(),
            "device": device, "weights_export_enabled": False}

def frame_result(model, source, cfg, device, frame_index, timestamp_ms):
    result = model.predict(source=source, imgsz=cfg.image_size, conf=cfg.confidence, iou=cfg.iou,
                           max_det=cfg.max_detections, device=device, verbose=False, save=False)[0]
    h, w = result.orig_shape
    boxes = []
    for row, score, cls in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.cls.cpu().tolist()):
        x1,y1,x2,y2 = map(float,row); index = int(cls)
        boxes.append({"class_id": index, "label": str(result.names[index]), "confidence": float(score),
                      "bbox": {"x": x1, "y": y1, "width": x2-x1, "height": y2-y1}})
    return {"frame_index": frame_index, "timestamp_ms": timestamp_ms, "image_width": w, "image_height": h, "detections": boxes}

def inference(job, req):
    import cv2
    from PIL import Image
    cfg = Predict.model_validate(req["config"])
    checkpoint = Path(req["checkpoint"])
    if sha256(checkpoint) != req["checkpoint_sha256"]:
        raise RuntimeError("checkpoint checksum mismatch")
    YOLO, device = init_backend()
    model = YOLO(str(checkpoint), task="detect")
    count = 0; truncated = False
    with (job / "predictions.jsonl").open("x", encoding="utf-8") as out:
        def emit(frame, index, timestamp):
            nonlocal count
            out.write(json.dumps(frame_result(model, frame, cfg, device, index, timestamp), allow_nan=False) + "\n")
            count += 1
        if cfg.media_type == "image":
            with Image.open(job / "input.media") as im:
                if im.format not in {"JPEG", "PNG"} or im.width * im.height > Image.MAX_IMAGE_PIXELS:
                    raise ValueError("unsupported or oversized image")
                import numpy as np
                frame = cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
            emit(frame, 0, 0)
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
            "timestamp_basis": "nominal_frame_rate", "device": device}

def main():
    p = argparse.ArgumentParser(); p.add_argument("job", type=Path); a = p.parse_args()
    job = a.job.resolve(); os.chdir(job)
    req = json.loads((job / "request.json").read_text())
    result = training(job, req) if req["kind"] == "training" else inference(job, req)
    tmp = job / "result.tmp"; tmp.write_text(json.dumps(result, allow_nan=False), encoding="utf-8"); tmp.replace(job / "result.json")

if __name__ == "__main__":
    main()
