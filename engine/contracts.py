# SPDX-License-Identifier: AGPL-3.0-only
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

class Augmentation(Strict):
    horizontal_flip: float = Field(default=0.5, ge=0, le=1)
    vertical_flip: float = Field(default=0, ge=0, le=1)
    mosaic: float = Field(default=1, ge=0, le=1)
    scale: float = Field(default=0.5, ge=0, le=1)
    translate: float = Field(default=0.1, ge=0, le=1)

class Train(Strict):
    architecture: Literal["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"] = "yolov8n"
    classes: list[str] = Field(min_length=1, max_length=1000)
    epochs: int = Field(default=50, ge=1, le=1000)
    image_size: int = Field(default=640, ge=64, le=2048, multiple_of=32)
    batch: int = Field(default=8, ge=1, le=128)
    seed: int = Field(default=0, ge=0, le=2147483647)
    initialization: Literal["scratch"] = "scratch"
    dataset_format: Literal["yolo", "coco"] = "yolo"
    learning_rate: float | None = Field(default=None, gt=0, le=1)
    optimizer: Literal["SGD", "Adam", "AdamW", "RMSProp", "auto"] | None = None
    patience: int | None = Field(default=None, ge=0, le=1000)
    augmentation: Augmentation | None = None

    @model_validator(mode="after")
    def check_optimizer(self):
        if self.learning_rate is not None and self.optimizer in {None, "auto"}:
            raise ValueError("learning_rate requires an explicit optimizer")
        return self

    @field_validator("classes")
    @classmethod
    def check_classes(cls, values):
        if any(not s.strip() or s != s.strip() or len(s) > 120 or any(ord(c) < 32 for c in s) for s in values):
            raise ValueError("class names must be non-empty printable strings, at most 120 characters")
        if len(set(values)) != len(values):
            raise ValueError("class names must be unique")
        return values

class Predict(Strict):
    model_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    media_type: Literal["image", "images", "video"] = "image"
    confidence: float = Field(default=0.25, ge=0, le=1)
    iou: float = Field(default=0.7, gt=0, le=1)
    image_size: int = Field(default=640, ge=64, le=2048, multiple_of=32)
    frame_stride: int = Field(default=1, ge=1, le=10000)
    max_frames: int = Field(default=1000, ge=1, le=10000)
    max_detections: int = Field(default=300, ge=1, le=1000)
    classes: list[int] | None = Field(default=None, min_length=1, max_length=1000)
    tile_size: int | None = Field(default=None, ge=128, le=2048, multiple_of=32)
    tile_overlap: int = Field(default=0, ge=0, le=1024)

    @model_validator(mode="after")
    def check_tiling(self):
        if self.tile_size is not None and (self.media_type == "video" or self.tile_overlap >= self.tile_size):
            raise ValueError("tiling requires an image and overlap smaller than the tile")
        if self.tile_size is None and self.tile_overlap:
            raise ValueError("tile_overlap requires tile_size")
        return self

    @field_validator("classes")
    @classmethod
    def check_filter(cls, values):
        if values is not None and (len(set(values)) != len(values) or any(not 0 <= i < 1000 for i in values)):
            raise ValueError("class IDs must be unique and between 0 and 999")
        return values

JobState = Literal["queued", "running", "succeeded", "failed", "cancelling", "cancelled"]

class JobView(BaseModel):
    id: str
    kind: Literal["training", "inference"]
    status: JobState
    created: float
    updated: float
    error: str | None

class EpochProgress(BaseModel):
    epochs_completed: int
    epochs_requested: int
    metrics: dict[str, float]

class JobProgress(BaseModel):
    id: str
    status: JobState
    progress: EpochProgress | None

class TrainingResult(BaseModel):
    schema_version: Literal["1"]
    model_id: str
    model_sha256: str
    last_sha256: str | None = None
    architecture: str
    task: Literal["object_detection"]
    initialization: Literal["scratch"]
    classes: list[str]
    dataset_sha256: str
    dataset_summary: dict[str, dict[str, int | list[int]]]
    metrics: dict[str, float]
    epochs_completed: int | None = None
    last_epoch_metrics: dict[str, float] | None = None
    training_config: Train
    device: str
    weights_export_enabled: Literal[False]

class InferenceResult(BaseModel):
    schema_version: Literal["1"]
    model_id: str
    model_sha256: str | None = None
    media_type: Literal["image", "images", "video"]
    frames_processed: int
    truncated: bool
    predictions_format: Literal["jsonl"]
    predictions_sha256: str
    timestamp_basis: Literal["nominal_frame_rate"]
    device: str
    elapsed_seconds: float | None = None

class BoundingBox(BaseModel):
    x: float
    y: float
    width: float
    height: float

class Detection(BaseModel):
    class_id: int
    label: str
    confidence: float
    bbox: BoundingBox

class PredictionFrame(BaseModel):
    frame_index: int
    timestamp_ms: float
    image_width: int
    image_height: int
    detections: list[Detection]
    image_name: str | None = None
    tiles_processed: int | None = None

class APIError(BaseModel):
    detail: str
