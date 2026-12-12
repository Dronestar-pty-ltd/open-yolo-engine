# SPDX-License-Identifier: AGPL-3.0-only
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

class Train(Strict):
    architecture: Literal["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"] = "yolov8n"
    classes: list[str] = Field(min_length=1, max_length=1000)
    epochs: int = Field(default=50, ge=1, le=1000)
    image_size: int = Field(default=640, ge=64, le=2048, multiple_of=32)
    batch: int = Field(default=8, ge=1, le=128)
    seed: int = Field(default=0, ge=0, le=2147483647)
    initialization: Literal["scratch"] = "scratch"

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
    media_type: Literal["image", "video"] = "image"
    confidence: float = Field(default=0.25, ge=0, le=1)
    iou: float = Field(default=0.7, gt=0, le=1)
    image_size: int = Field(default=640, ge=64, le=2048, multiple_of=32)
    frame_stride: int = Field(default=1, ge=1, le=10000)
    max_frames: int = Field(default=1000, ge=1, le=10000)
    max_detections: int = Field(default=300, ge=1, le=1000)
