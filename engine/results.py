# SPDX-License-Identifier: AGPL-3.0-only
"""Validate native output and its request and artifact bindings before publication."""
import hashlib
import json

from .contracts import (DatasetValidationResult, Evaluate, EvaluationResult, InferenceResult,
                        Predict, PredictionFrame, Train, TrainingResult)
from .dataset import file_digest
from .failures import Failure, JobError
from .provenance import MANIFEST, verify_manifest
from .runtime import canonical, policy_metadata

RESULTS = {
    "training": TrainingResult, "inference": InferenceResult, "evaluation": EvaluationResult,
    "validation": DatasetValidationResult,
}


def validate_result(job, request):
    kind, config = request["kind"], request["config"]
    result = RESULTS[kind].model_validate_json((job / "result.json").read_bytes())
    if kind != "inference" and result.dataset_sha256 != file_digest(job / "input.zip"):
        raise ValueError("result dataset checksum mismatch")
    if kind == "training":
        if (result.model_id != request["job_id"] or result.classes != config["classes"]
                or result.architecture != config["architecture"] or result.training_config != Train.model_validate(config)
                or not 1 <= (result.epochs_completed or 0) <= config["epochs"]):
            raise ValueError("training output does not match submission")
        for checkpoint, checksum in (("model.pt", result.model_sha256), ("last.pt", result.last_sha256)):
            path = job / checkpoint
            if not path.is_file() or not path.stat().st_size or file_digest(path) != checksum:
                raise JobError(Failure.CHECKPOINT_INTEGRITY, "invalid training checkpoint")
        verify_manifest(job / MANIFEST, result.membership_sha256, result.model_sha256,
                        result.classes, result.dataset_sha256)
    elif kind in {"evaluation", "inference"}:
        if result.model_id != config["model_id"] or result.model_sha256 != request["checkpoint_sha256"]:
            raise JobError(Failure.CHECKPOINT_INTEGRITY, "result references an unexpected checkpoint")
        cfg = result.evaluation_config if kind == "evaluation" else Predict.model_validate(config)
        floor = cfg.confidence_floor if kind == "evaluation" else cfg.confidence
        actual = policy_metadata(cfg, floor)
        payload = result.model_dump()
        if any(payload[field] != value for field, value in actual.items()):
            raise ValueError("result detection policy mismatch")
        if kind == "evaluation":
            classes = request["model_classes"]
            selected = sorted(cfg.classes) if cfg.classes is not None else list(range(len(classes)))
            if (cfg != Evaluate.model_validate(config) or result.confidence_floor != floor
                    or result.classification is None or result.detection_sequence_sha256 is None
                    or [(row.class_id, row.class_name) for row in result.metrics.per_class] !=
                    [(index, classes[index]) for index in selected]
                    or sum(row.annotations for row in result.metrics.per_class) != result.annotations):
                raise ValueError("evaluation output does not match submission")
        else:
            if result.media_type != cfg.media_type or result.frames_processed > cfg.max_frames:
                raise ValueError("inference output does not match submission")
            validate_predictions(job / "predictions.jsonl", result, cfg, request.get("model_classes"))


def validate_predictions(path, result, config, classes):
    previous = -1
    last_time = 0.0
    fingerprint, sequence = hashlib.sha256(), hashlib.sha256()
    count = 0
    with path.open("rb") as stream:
        for line in iter(lambda: stream.readline(1024**2), b""):
            if not line.endswith(b"\n") or count >= result.frames_processed:
                raise ValueError("invalid prediction artifact size")
            frame = PredictionFrame.model_validate_json(line)
            if (frame.frame_index <= previous or frame.timestamp_ms < last_time
                    or len(frame.detections) > config.max_detections):
                raise ValueError("invalid prediction frame order or size")
            for detection in frame.detections:
                box = detection.bbox
                if (box.x + box.width > frame.image_width + 0.001 or box.y + box.height > frame.image_height + 0.001
                        or classes is not None and (detection.class_id >= len(classes)
                                                    or classes[detection.class_id] != detection.label)
                        or config.classes is not None and detection.class_id not in config.classes):
                    raise ValueError("invalid prediction box or class")
            fingerprint.update(line)
            raw = json.loads(line)
            sequence.update(canonical([raw["image_width"], raw["image_height"], raw["detections"]]) + b"\n")
            previous, last_time = frame.frame_index, frame.timestamp_ms
            count += 1
    if (count != result.frames_processed or fingerprint.hexdigest() != result.predictions_sha256
            or sequence.hexdigest() != result.detection_sequence_sha256):
        raise ValueError("prediction records do not match the result")
