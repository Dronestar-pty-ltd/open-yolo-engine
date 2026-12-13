# SPDX-License-Identifier: AGPL-3.0-only
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

HexDigest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
ModelID = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
Rate = Annotated[float, Field(ge=0, le=1)]

class Augmentation(Strict):
    horizontal_flip: float = Field(default=0.5, ge=0, le=1)
    vertical_flip: float = Field(default=0, ge=0, le=1)
    mosaic: float = Field(default=1, ge=0, le=1)
    scale: float = Field(default=0.5, ge=0, le=1)
    translate: float = Field(default=0.1, ge=0, le=1)

class DatasetSpec(Strict):
    classes: list[str] = Field(min_length=1, max_length=1000)
    dataset_format: Literal["yolo", "coco"] = "yolo"

    @field_validator("classes")
    @classmethod
    def check_classes(cls, values):
        if any(not s.strip() or s != s.strip() or len(s) > 120 or any(ord(c) < 32 for c in s) for s in values):
            raise ValueError("class names must be non-empty printable strings, at most 120 characters")
        if len(set(values)) != len(values):
            raise ValueError("class names must be unique")
        return values

class TrainingTiles(Strict):
    width: int = Field(ge=128, le=4096)
    height: int = Field(ge=128, le=4096)
    overlap: int = Field(default=0, ge=0, le=2048)
    minimum_visible: float = Field(default=0.5, gt=0, le=1)
    minimum_box_pixels: float = Field(default=2, gt=0, le=128)
    negative_fraction: float = Field(default=1, ge=0, le=1)
    max_tiles_per_image: int = Field(default=64, ge=1, le=256)
    max_derived_bytes: int = Field(default=1024**3, ge=1024, le=8 * 1024**3)

    @model_validator(mode="after")
    def check_overlap(self):
        if self.overlap >= min(self.width, self.height):
            raise ValueError("overlap must be smaller than both tile dimensions")
        return self

class Train(DatasetSpec):
    architecture: Literal["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"] = "yolov8n"
    epochs: int = Field(default=50, ge=1, le=1000)
    image_size: int = Field(default=640, ge=64, le=2048, multiple_of=32)
    batch: int = Field(default=8, ge=1, le=128)
    seed: int = Field(default=0, ge=0, le=2147483647)
    initialization: Literal["scratch"] = "scratch"
    tiles: TrainingTiles | None = None
    mixed_precision: bool = False
    learning_rate: float | None = Field(default=None, gt=0, le=1)
    optimizer: Literal["SGD", "Adam", "AdamW", "RMSProp", "auto"] | None = None
    patience: int | None = Field(default=None, ge=0, le=1000)
    augmentation: Augmentation | None = None

    @model_validator(mode="after")
    def check_optimizer(self):
        if self.learning_rate is not None and self.optimizer in {None, "auto"}:
            raise ValueError("learning_rate requires an explicit optimizer")
        return self

class DetectionPolicy(Strict):
    iou: float = Field(default=0.7, gt=0, le=1)
    image_size: int = Field(default=640, ge=64, le=2048, multiple_of=32)
    max_detections: int = Field(default=300, ge=1, le=1000)
    classes: list[int] | None = Field(default=None, min_length=1, max_length=1000)
    tile_size: int | None = Field(default=None, ge=128, le=2048, multiple_of=32)
    tile_overlap: int = Field(default=0, ge=0, le=1024)
    tile_limit: int = Field(default=64, ge=1, le=256)
    tile_candidate_limit: int = Field(default=8192, ge=1, le=32768)
    tile_merge: Literal["iou", "edge_containment"] = "iou"

    @model_validator(mode="after")
    def check_tiling(self):
        if self.tile_size is not None and self.tile_overlap >= self.tile_size:
            raise ValueError("overlap must be smaller than the tile")
        if self.tile_size is None and self.tile_overlap:
            raise ValueError("tile_overlap requires tile_size")
        return self

    @field_validator("classes")
    @classmethod
    def check_filter(cls, values):
        if values is not None and (len(set(values)) != len(values) or any(not 0 <= i < 1000 for i in values)):
            raise ValueError("class IDs must be unique and between 0 and 999")
        return values

class Predict(DetectionPolicy):
    model_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    media_type: Literal["image", "images", "video"] = "image"
    confidence: float = Field(default=0.25, ge=0, le=1)
    frame_stride: int = Field(default=1, ge=1, le=10000)
    max_frames: int = Field(default=1000, ge=1, le=10000)
    max_video_seconds: float = Field(default=3600, gt=0, le=14400)


class EffectiveDetectionPolicy(DetectionPolicy):
    confidence_floor: float = Field(ge=0, le=1)


class Evaluate(DetectionPolicy):
    model_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    split: Literal["train", "val", "test"] = "test"
    dataset_format: Literal["yolo", "coco"] = "yolo"
    confidence: float = Field(default=0.25, ge=0.001, le=1)
    confidence_floor: float = Field(default=0.001, ge=0, le=1)
    match_iou: float = Field(default=0.5, gt=0, le=1)
    confidence_thresholds: list[float] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def validate_confidence(self):
        if (self.confidence_floor > self.confidence
                or any(not self.confidence_floor <= value <= 1 for value in self.confidence_thresholds)
                or len(set(self.confidence_thresholds)) != len(self.confidence_thresholds)):
            raise ValueError("operating thresholds must be unique and at least the detection confidence floor")
        return self

JobState = Literal["queued", "running", "succeeded", "failed", "cancelling", "cancelled"]

class JobView(BaseModel):
    id: str
    kind: Literal["training", "inference", "evaluation", "validation"]
    status: JobState
    created: float
    updated: float
    error: str | None

class EpochProgress(BaseModel):
    epochs_completed: int | None = None
    epochs_requested: int | None = None
    metrics: dict[str, float] | None = None
    stage: str | None = None
    timestamp: float | None = None
    elapsed_seconds: float | None = None
    batch: dict | None = None
    resources: dict | None = None
    current_epoch: int | None = None
    images_processed: int | None = None
    epoch_images_per_second: float | None = None
    estimated_remaining_seconds: float | None = None
    final_metrics: dict[str, float] | None = None

class JobProgress(BaseModel):
    id: str
    status: JobState
    progress: EpochProgress | None
    stale: bool | None = None
    stage: str | None = None

class TrainingResult(Strict):
    schema_version: Literal["1"]
    model_id: ModelID
    model_sha256: HexDigest
    last_sha256: HexDigest | None = None
    architecture: str
    task: Literal["object_detection"]
    initialization: Literal["scratch"]
    classes: list[str]
    dataset_sha256: HexDigest
    membership_sha256: HexDigest | None = None
    dataset_summary: dict[str, dict[str, int | list[int]]]
    metrics: dict[str, float] = Field(min_length=1)
    epochs_completed: int | None = None
    last_epoch_metrics: dict[str, float] | None = None
    training_config: Train
    device: str
    resource_usage: dict | None = None
    derivation: dict | None = None
    precision: Literal["float32", "cuda_amp"] | None = None
    weights_export_enabled: Literal[False]

class InferenceResult(Strict):
    schema_version: Literal["1"]
    model_id: ModelID
    model_sha256: HexDigest | None = None
    media_type: Literal["image", "images", "video"]
    frames_processed: int = Field(ge=1, le=10000)
    truncated: bool
    predictions_format: Literal["jsonl"]
    predictions_sha256: HexDigest
    timestamp_basis: Literal["nominal_frame_rate", "container_pts", "mixed"]
    timestamp_unit: Literal["ms"] | None = None
    device: str
    elapsed_seconds: float | None = None
    checkpoint_load_seconds: float | None = None
    frames_per_second: float | None = None
    resource_usage: dict | None = None
    detection_policy: EffectiveDetectionPolicy | None = None
    detection_policy_sha256: HexDigest | None = None
    detection_sequence_sha256: HexDigest | None = None

class BoundingBox(Strict):
    x: float = Field(ge=0)
    y: float = Field(ge=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)

class Detection(Strict):
    class_id: int = Field(ge=0, lt=1000)
    label: str
    confidence: Rate
    bbox: BoundingBox

class PredictionFrame(Strict):
    frame_index: int = Field(ge=0)
    timestamp_ms: float = Field(ge=0)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    detections: list[Detection] = Field(max_length=1000)
    image_name: str | None = None
    tiles_processed: int | None = None
    timestamp_source: Literal["container_pts", "nominal_frame_rate"] | None = None
    timestamp_method: Literal["opencv_ffmpeg_position_ms", "nominal_fps"] | None = None

class APIError(BaseModel):
    detail: str | dict[str, str]

class UploadCreate(Strict):
    size: int = Field(ge=1, le=8 * 1024**3)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

class UploadView(BaseModel):
    id: str
    size: int
    offset: int
    sha256: str
    state: Literal["pending", "ready", "invalid"]
    updated: float

class OperatingMetrics(Strict):
    true_positives: int = Field(ge=0)
    false_positives: int = Field(ge=0)
    false_negatives: int = Field(ge=0)
    precision: Rate
    recall: Rate
    f1: Rate


class ClassMetrics(OperatingMetrics):
    class_id: int = Field(ge=0, lt=1000)
    class_name: str
    annotations: int = Field(ge=0)
    ap50: Rate | None
    ap50_95: Rate | None


class ThresholdMetrics(OperatingMetrics):
    confidence: Rate


class EvaluationMetrics(OperatingMetrics):
    per_class: list[ClassMetrics] = Field(min_length=1)
    map50: Rate | None
    map50_95: Rate | None
    confidence_analysis: list[ThresholdMetrics] | None = None


class EvaluationResult(Strict):
    schema_version: Literal["1"]
    model_id: ModelID
    model_sha256: HexDigest
    dataset_sha256: HexDigest
    classification: Literal["training_set", "validation_set", "verified_held_out", "unverified_independent"] | None = None
    evaluation_config: Evaluate
    confidence_floor: Rate
    images: int = Field(ge=1)
    annotations: int = Field(ge=0)
    metrics: EvaluationMetrics
    device: str
    resource_usage: dict
    elapsed_seconds: float
    detection_policy: EffectiveDetectionPolicy | None = None
    detection_policy_sha256: HexDigest | None = None
    detection_sequence_sha256: HexDigest | None = None

class DatasetValidationResult(Strict):
    schema_version: Literal["1"]
    dataset_sha256: HexDigest
    dataset_summary: dict
