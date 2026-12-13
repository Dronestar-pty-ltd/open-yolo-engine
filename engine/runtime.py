# SPDX-License-Identifier: AGPL-3.0-only
"""Real native YOLOv8 execution. This module runs only in a job subprocess."""
import argparse
from collections import defaultdict
import errno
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
import signal
import sys
from .contracts import DatasetSpec, DetectionPolicy, EffectiveDetectionPolicy, Evaluate, Train, Predict
from .dataset import IMAGE_EXTS, NAME, materialize, read_boxes
from .evaluation import box_iou as overlap, calculate
from .failures import Failure, JobError
from .provenance import classify_evaluation, write_membership
from .tiling import derive, tile_origins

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
        raise JobError(Failure.CUDA_UNAVAILABLE, "configured CUDA device unavailable")
    return YOLO, device

def prepare_dataset(job, classes, dataset_format, evaluation_split=None, membership=None):
    try:
        return materialize(job / "input.zip", job / "dataset", classes,
                           dataset_format=dataset_format, evaluation_split=evaluation_split, membership=membership)
    except JobError:
        raise
    except (ValueError, TypeError, KeyError, zipfile.BadZipFile, OSError) as exc:
        if isinstance(exc, OSError) and exc.errno in {errno.ENOSPC, errno.EDQUOT}:
            raise
        raise JobError(Failure.INVALID_DATASET, "dataset rejected") from exc


def device_evidence(device):
    import resource

    usage = {}
    if sys.platform == "linux":
        usage["peak_resident_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    if device == "cpu":
        return {"device_type": "cpu", **usage}
    import torch
    index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(index)
    evidence = {"device_type": "cuda", "logical_index": index, "device_name": properties.name,
                "torch_cuda": torch.version.cuda, "total_bytes": properties.total_memory,
                "allocated_bytes": torch.cuda.memory_allocated(index),
                "reserved_bytes": torch.cuda.memory_reserved(index),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(index)}
    try:
        evidence["utilization_percent"] = torch.cuda.utilization(index)
    except (RuntimeError, ImportError, AttributeError):
        pass
    return evidence


def offline_amp_check(model):
    import torch
    device = next(model.parameters()).device
    flags = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        sample = torch.linspace(0, 1, 3 * 64 * 64, device=device).reshape(1, 3, 64, 64)
        with torch.inference_mode():
            normal = model(sample)[0].float()
            with torch.autocast("cuda"):
                mixed = model(sample)[0].float()
        if not torch.isfinite(mixed).all() or not torch.allclose(normal, mixed, atol=0.5, rtol=0.05):
            raise JobError(Failure.TRAINING, "mixed-precision synthetic forward check failed")
        return True
    finally:
        for module, training in flags:
            module.training = training


def configure_confined_label_scans():
    from concurrent.futures import ThreadPoolExecutor
    from ultralytics.data import dataset

    class LabelScanPool(ThreadPoolExecutor):
        def imap(self, func, iterable):
            return self.map(func, iterable)

    # Ultralytics 8.3.235 creates a POSIX semaphore for this scan even with zero
    # data loader processes. The scan only needs ordered thread mapping.
    dataset.ThreadPool = LabelScanPool


def training(job, req):
    cfg = Train.model_validate(req["config"])
    progress_path = job / "progress.json"
    started = time.monotonic()
    snapshot = {"epochs_requested": cfg.epochs, "epochs_completed": 0, "estimated_remaining_seconds": None}
    def emit(stage, **values):
        snapshot.update(values)
        write_json(progress_path, {**snapshot, "stage": stage, "timestamp": time.time(),
                                   "elapsed_seconds": time.monotonic() - started})

    emit("validating_input")
    membership = []
    data, summary = prepare_dataset(job, cfg.classes, cfg.dataset_format, membership=membership)
    emit("preparing_dataset")
    derivation = None
    if cfg.tiles:
        data, derivation = derive(data.parent, job / "derived", job / "tile-manifest.jsonl",
                                  cfg.classes, cfg.tiles, cfg.seed)
    emit("initialising_model")
    YOLO, device = init_backend()
    if os.getenv("ENGINE_WORKER_SANDBOX") == "landlock":
        configure_confined_label_scans()
    if cfg.mixed_precision:
        if device == "cpu":
            raise JobError(Failure.CUDA_UNAVAILABLE, "mixed precision requires CUDA")
        # Ultralytics' default AMP probe may load pretrained assets.
        import ultralytics.engine.trainer
        ultralytics.engine.trainer.check_amp = offline_amp_check
    model = YOLO(cfg.architecture + ".yaml", task="detect")
    interval = float(os.getenv("ENGINE_TELEMETRY_INTERVAL_SECONDS", "2"))
    completed, epoch_batches, last_sample, images = 0, 0, 0.0, 0
    epoch_times = []
    epoch_start = time.monotonic()
    def start_epoch(trainer):
        nonlocal epoch_batches, epoch_start
        epoch_batches, epoch_start = 0, time.monotonic()
        emit("training", current_epoch=trainer.epoch + 1)

    def on_batch(trainer):
        nonlocal completed, epoch_batches, last_sample
        completed += 1
        epoch_batches += 1
        now = time.monotonic()
        if now - last_sample < interval:
            return
        last_sample = now
        check_cuda(trainer, device)
        emit("training", batch={"current": epoch_batches, "total": len(trainer.train_loader),
                                "completed": completed, "loss": finite_metrics(trainer.label_loss_items(trainer.loss_items)),
                                "learning_rate": [float(group["lr"]) for group in trainer.optimizer.param_groups]},
             resources=device_evidence(device))

    def on_epoch(trainer):
        nonlocal images
        elapsed = time.monotonic() - epoch_start
        epoch_times.append(elapsed)
        images += len(trainer.train_loader.dataset)
        remaining = max(0, cfg.epochs - trainer.epoch - 1)
        estimate = remaining * sum(epoch_times) / len(epoch_times) if len(epoch_times) >= 2 else None
        emit("saving_checkpoints", epochs_completed=trainer.epoch + 1,
             estimated_remaining_seconds=estimate,
             images_processed=images, epoch_images_per_second=len(trainer.train_loader.dataset) / max(elapsed, 1e-6),
             metrics=finite_metrics({**trainer.label_loss_items(trainer.tloss), **trainer.metrics}))

    for event, callback in (("on_train_epoch_start", start_epoch), ("on_train_batch_end", on_batch),
                            ("on_model_save", on_epoch),
                            ("on_train_epoch_end", lambda _: emit("validating_epoch"))):
        model.add_callback(event, callback)
    options = {name: value for name, value in {
        "lr0": cfg.learning_rate, "optimizer": cfg.optimizer, "patience": cfg.patience,
    }.items() if value is not None}
    if cfg.augmentation:
        options.update(fliplr=cfg.augmentation.horizontal_flip, flipud=cfg.augmentation.vertical_flip,
                       mosaic=cfg.augmentation.mosaic, scale=cfg.augmentation.scale,
                       translate=cfg.augmentation.translate)
    result = model.train(data=str(data), epochs=cfg.epochs, imgsz=cfg.image_size, batch=cfg.batch,
                         seed=cfg.seed, pretrained=False, device=device, workers=0, amp=cfg.mixed_precision,
                         plots=False, cache=False, save=True, project=str(job / "runs"), name="train",
                         exist_ok=False, **options)
    check_cuda(model.trainer, device)
    resources = device_evidence(device)
    precision = "float32"
    if cfg.mixed_precision:
        if not model.trainer.scaler.is_enabled():
            raise JobError(Failure.TRAINING, "requested mixed precision was not used by the native trainer")
        precision = "cuda_amp"
    emit("evaluating_model", resources=resources)
    best = Path(model.trainer.best)
    if not best.is_file() or not best.stat().st_size:
        raise JobError(Failure.CHECKPOINT_MISSING, "trainer returned no best checkpoint")
    checkpoint = job / "model.pt"
    shutil.copyfile(best, checkpoint)
    last = job / "last.pt"
    shutil.copyfile(model.trainer.last, last)
    if not last.stat().st_size:
        raise JobError(Failure.CHECKPOINT_MISSING, "trainer returned an empty final checkpoint")
    loaded = YOLO(str(checkpoint), task="detect")
    if list(loaded.names.values()) != cfg.classes:
        raise JobError(Failure.CHECKPOINT_INTEGRITY, "checkpoint class mapping differs from training request")
    metrics = finite_metrics(result.results_dict)
    progress = json.loads((job / "progress.json").read_text())
    if not metrics:
        raise RuntimeError("trainer returned no finite validation metrics")
    emit("registering_model", final_metrics=metrics, estimated_remaining_seconds=0)
    model_sha = sha256(checkpoint)
    dataset_sha = sha256(job / "input.zip")
    membership_sha = write_membership(job, {
        "model_sha256": model_sha, "dataset_sha256": dataset_sha, "dataset_format": cfg.dataset_format,
        "classes": cfg.classes, "preparation": {"seed": cfg.seed, "tiles": cfg.tiles.model_dump() if cfg.tiles else None},
        "derivation": derivation,
    }, membership, derivation)
    return {"schema_version": "1", "model_id": req["job_id"], "architecture": cfg.architecture,
            "task": "object_detection", "initialization": "scratch", "classes": cfg.classes,
            "model_sha256": model_sha, "last_sha256": sha256(last),
            "dataset_sha256": dataset_sha, "membership_sha256": membership_sha,
            "epochs_completed": progress["epochs_completed"],
            "last_epoch_metrics": progress["metrics"],
            "dataset_summary": summary, "metrics": metrics, "training_config": cfg.model_dump(),
            "device": device, "resource_usage": resources, "derivation": derivation,
            "precision": precision,
            "weights_export_enabled": False}

def check_cuda(runtime, device):
    if device != "cpu" and runtime.device.type != "cuda":
        raise JobError(Failure.CUDA_UNAVAILABLE, "native execution did not use CUDA")

def frame_result(model, source, cfg, device, frame_index, timestamp_ms):
    result = model.predict(source=source, imgsz=cfg.image_size, conf=cfg.confidence, iou=cfg.iou,
                           max_det=cfg.max_detections, classes=cfg.classes, device=device, verbose=False, save=False)[0]
    if device != "cpu":
        check_cuda(model.predictor, device)
    h, w = result.orig_shape
    boxes = []
    for row, score, cls in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist(), result.boxes.cls.cpu().tolist()):
        x1,y1,x2,y2 = map(float,row); index = int(cls)
        if x2 <= x1 or y2 <= y1:
            continue  # Clipping a native detection can collapse it at the image border.
        boxes.append({"class_id": index, "label": str(result.names[index]), "confidence": float(score),
                      "bbox": {"x": x1, "y": y1, "width": x2-x1, "height": y2-y1}})
    return {"frame_index": frame_index, "timestamp_ms": timestamp_ms, "image_width": w, "image_height": h, "detections": boxes}

def edge_duplicate(clipped, complete):
    width = min(clipped["x"] + clipped["width"], complete["x"] + complete["width"]) - max(clipped["x"], complete["x"])
    height = min(clipped["y"] + clipped["height"], complete["y"] + complete["height"]) - max(clipped["y"], complete["y"])
    area = clipped["width"] * clipped["height"]
    return (area > 0 and area <= complete["width"] * complete["height"]
            and max(0, width) * max(0, height) >= 0.9 * area)


def tiled_frame(model, frame, cfg, device, index, timestamp=0):
    height, width = frame.shape[:2]
    size = cfg.tile_size
    step = size - cfg.tile_overlap
    xs = tile_origins(width, size, step, cfg.tile_limit)
    ys = tile_origins(height, size, step, cfg.tile_limit)
    if len(xs) * len(ys) > cfg.tile_limit:
        raise JobError(Failure.DATASET_LIMIT, "frame exceeds tile limit")
    candidates = []
    for y in ys:
        for x in xs:
            tile = frame[y:y + size, x:x + size]
            result = frame_result(model, tile, cfg, device, 0, 0)
            for detection in result["detections"]:
                box = detection["bbox"]
                th, tw = tile.shape[:2]
                clipped = ((x > 0 and box["x"] <= 1) or (y > 0 and box["y"] <= 1)
                           or (x+tw < width and box["x"]+box["width"] >= tw-1)
                           or (y+th < height and box["y"]+box["height"] >= th-1))
                box["x"] += x
                box["y"] += y
                candidates.append((detection, clipped, (x, y)))
            if len(candidates) > cfg.tile_candidate_limit:
                raise JobError(Failure.DATASET_LIMIT, "frame exceeds tile candidate detection limit")
    selected = []
    by_class = {}
    edge_merge = cfg.tile_merge == "edge_containment"
    ordered = sorted(candidates, key=lambda row: (edge_merge and row[1], -row[0]["confidence"]))
    for detection, clipped, origin in ordered:
        boxes = by_class.setdefault(detection["class_id"], [])
        if any(overlap(detection["bbox"], kept) > cfg.iou or
               (edge_merge and clipped and not kept_clipped and origin != kept_origin
                and edge_duplicate(detection["bbox"], kept))
               for kept, kept_clipped, kept_origin in boxes):
            continue
        boxes.append((detection["bbox"], clipped, origin))
        selected.append(detection)
        if len(selected) == cfg.max_detections:
            break
    selected.sort(key=lambda row: -row["confidence"])
    return {"frame_index": index, "timestamp_ms": timestamp, "image_width": width, "image_height": height,
            "detections": selected, "tiles_processed": len(xs) * len(ys)}

def decode_image(source):
    import cv2
    import numpy as np
    from PIL import Image

    try:
        with Image.open(source) as im:
            if im.format not in {"JPEG", "PNG"} or im.width * im.height > Image.MAX_IMAGE_PIXELS:
                raise ValueError("unsupported or oversized image")
            return cv2.cvtColor(np.asarray(im.convert("RGB")), cv2.COLOR_RGB2BGR)
    except (ValueError, OSError, Image.DecompressionBombError) as exc:
        raise JobError(Failure.MEDIA, "image could not be decoded within limits") from exc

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

def load_checkpoint(req):
    checkpoint = Path(req["checkpoint"])
    if not checkpoint.is_file():
        raise JobError(Failure.CHECKPOINT_MISSING, "checkpoint missing")
    if sha256(checkpoint) != req["checkpoint_sha256"]:
        raise JobError(Failure.CHECKPOINT_INTEGRITY, "checkpoint checksum mismatch")
    YOLO, device = init_backend()
    return YOLO(str(checkpoint), task="detect"), device


def policy_metadata(cfg, confidence_floor):
    policy = EffectiveDetectionPolicy(
        **cfg.model_dump(include=set(DetectionPolicy.model_fields)), confidence_floor=confidence_floor,
    ).model_dump()
    return {"detection_policy": policy, "detection_policy_sha256": hashlib.sha256(canonical(policy)).hexdigest()}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def detect_frame(model, frame, cfg, device, index, timestamp, sequence):
    result = (tiled_frame(model, frame, cfg, device, index, timestamp) if cfg.tile_size
              else frame_result(model, frame, cfg, device, index, timestamp))
    sequence.update(canonical([result["image_width"], result["image_height"], result["detections"]]) + b"\n")
    return result


def evaluation(job, req):
    cfg = Evaluate.model_validate(req["config"])
    classes = req["model_classes"]
    membership = []
    data, summary = prepare_dataset(job, classes, cfg.dataset_format, cfg.split, membership)
    classification = classify_evaluation(req, membership, cfg.split)
    model, device = load_checkpoint(req)
    prediction = Predict(model_id=cfg.model_id, confidence=cfg.confidence_floor,
                         **cfg.model_dump(include=set(DetectionPolicy.model_fields)))
    sequence = hashlib.sha256()
    targets = defaultdict(lambda: defaultdict(list))
    detections = []
    evaluated = 0
    started = time.monotonic()
    for index, image in enumerate(sorted((data.parent / "images" / cfg.split).iterdir())):
        frame = decode_image(image)
        height, width = frame.shape[:2]
        labels = data.parent / "labels" / cfg.split / (image.stem + ".txt")
        for cls, x, y, w, h in read_boxes(labels, len(classes)):
            targets[cls][index].append({"x": (x-w/2)*width, "y": (y-h/2)*height,
                                       "width": w*width, "height": h*height})
        result = detect_frame(model, frame, prediction, device, index, 0, sequence)
        detections.extend((row["confidence"], index, row["class_id"], row["bbox"]) for row in result["detections"])
        if len(detections) > 250000:
            raise JobError(Failure.DATASET_LIMIT, "evaluation detection limit exceeded")
        evaluated += 1
    return {"schema_version": "1", "model_id": cfg.model_id, "model_sha256": req["checkpoint_sha256"],
            "dataset_sha256": sha256(job / "input.zip"), "evaluation_config": cfg.model_dump(),
            "classification": classification,
            "confidence_floor": prediction.confidence, "images": evaluated,
            "annotations": sum(count for cls, count in enumerate(summary[cfg.split]["objects_per_class"])
                               if cfg.classes is None or cls in cfg.classes),
            "metrics": calculate(targets, detections, classes, cfg.confidence, cfg.match_iou,
                                 confidence_thresholds=cfg.confidence_thresholds, class_filter=cfg.classes),
            **policy_metadata(cfg, cfg.confidence_floor), "detection_sequence_sha256": sequence.hexdigest(),
            "device": device, "resource_usage": device_evidence(device), "elapsed_seconds": time.monotonic() - started}


def validation(job, req):
    cfg = DatasetSpec.model_validate(req["config"])
    _, summary = prepare_dataset(job, cfg.classes, cfg.dataset_format)
    return {"schema_version": "1", "dataset_sha256": sha256(job / "input.zip"), "dataset_summary": summary}


def video_timestamp(decoded_ms, fps, index, previous):
    if math.isfinite(decoded_ms) and decoded_ms >= previous and (index == 0 or decoded_ms > 0):
        return decoded_ms, "container_pts"
    if not math.isfinite(fps) or fps <= 0:
        raise JobError(Failure.MEDIA, "video presentation time and frame rate unavailable")
    return max(previous, index * 1000 / fps), "nominal_frame_rate"


def inference(job, req):
    import cv2
    cfg = Predict.model_validate(req["config"])
    loading = time.monotonic()
    model, device = load_checkpoint(req)
    started = time.monotonic()
    count = 0; truncated = False
    timing = set()
    sequence = hashlib.sha256()
    with (job / "predictions.jsonl").open("x", encoding="utf-8") as out:
        def emit(frame, index, timestamp, *, name=None, timestamp_source=None):
            nonlocal count
            result = detect_frame(model, frame, cfg, device, index, timestamp, sequence)
            if name is not None:
                result["image_name"] = name
            if timestamp_source:
                result["timestamp_source"] = timestamp_source
                result["timestamp_method"] = ("opencv_ffmpeg_position_ms" if timestamp_source == "container_pts"
                                              else "nominal_fps")
                timing.add(timestamp_source)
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
                raise JobError(Failure.MEDIA, "only local MP4/MOV or AVI containers are accepted")
            # Byte content is validated by the decoder; no URLs or camera streams accepted.
            cap = cv2.VideoCapture(str(job / "input.media"), cv2.CAP_FFMPEG)
            try:
                if not cap.isOpened():
                    raise JobError(Failure.MEDIA, "invalid or unsupported video")
                fps = cap.get(cv2.CAP_PROP_FPS)
                index = 0
                previous = 0.0
                while True:
                    if index >= 100000:
                        truncated = True; break
                    ok, frame = cap.read()
                    if not ok:
                        break
                    if frame.shape[0] * frame.shape[1] > 50_000_000:
                        raise JobError(Failure.MEDIA, "oversized video frame")
                    pts, origin = video_timestamp(cap.get(cv2.CAP_PROP_POS_MSEC), fps, index, previous)
                    previous = pts
                    if pts / 1000 > cfg.max_video_seconds:
                        truncated = True
                        break
                    if index % cfg.frame_stride == 0:
                        if count >= cfg.max_frames:
                            truncated = True; break
                        emit(frame, index, round(pts, 3), timestamp_source=origin)
                    index += 1
            finally:
                cap.release()
    if count == 0:
        raise JobError(Failure.MEDIA, "no decodable frames")
    elapsed = time.monotonic() - started
    usage = device_evidence(device)
    return {"schema_version": "1", "model_id": cfg.model_id, "media_type": cfg.media_type,
            "frames_processed": count, "truncated": truncated, "predictions_format": "jsonl", "predictions_sha256": sha256(job / "predictions.jsonl"),
            "timestamp_basis": "mixed" if len(timing) > 1 else next(iter(timing), "nominal_frame_rate"),
            "timestamp_unit": "ms",
            "device": device, "elapsed_seconds": elapsed, "resource_usage": usage,
            "checkpoint_load_seconds": started - loading, "frames_per_second": count / max(elapsed, 1e-6),
            **policy_metadata(cfg, cfg.confidence), "detection_sequence_sha256": sequence.hexdigest(),
            "model_sha256": req["checkpoint_sha256"]}

def write_json(path, payload):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    tmp.replace(path)

def main():
    p = argparse.ArgumentParser(); p.add_argument("job", type=Path); a = p.parse_args()
    job = a.job.resolve(); os.chdir(job)
    req = json.loads((job / "request.json").read_text())
    kinds = {"training": (training, Failure.TRAINING), "inference": (inference, Failure.INFERENCE),
             "evaluation": (evaluation, Failure.EVALUATION), "validation": (validation, Failure.INVALID_DATASET)}
    run, code = kinds[req["kind"]]
    try:
        if sys.platform == "linux" and (parent := os.getenv("ENGINE_PARENT_PID")):
            import ctypes
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != int(parent):
                raise JobError(Failure.INTERRUPTED, "worker parent unavailable")
        if memory := int(os.getenv("ENGINE_NATIVE_MEMORY_BYTES", "0")):
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
        if os.getenv("ENGINE_WORKER_SANDBOX") == "landlock":
            from .sandbox import confine
            confine(job, req.get("checkpoint"), req.get("membership"))
        result = run(job, req)
        write_json(job / "result.json", result)
    except Exception as exc:
        if isinstance(exc, JobError):
            code = exc.code
        elif isinstance(exc, (ImportError, ModuleNotFoundError)):
            code = Failure.RUNTIME_UNAVAILABLE
        elif isinstance(exc, MemoryError):
            code = Failure.CPU_MEMORY
        elif isinstance(exc, OSError) and exc.errno in {errno.ENOSPC, errno.EDQUOT, errno.EFBIG}:
            code = Failure.STORAGE
        elif type(exc).__name__ == "OutOfMemoryError" and type(exc).__module__.startswith("torch"):
            code = Failure.CUDA_MEMORY
        write_json(job / "failure.json", {"code": code})
        raise

if __name__ == "__main__":
    main()
