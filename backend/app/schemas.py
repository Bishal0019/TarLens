"""Pydantic response schemas for the TarLens FastAPI backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    model_path: str
    input_name: str
    input_shape: list[Any]
    output_name: str
    output_shape: list[Any]
    providers: list[str]
    classes: dict[int, str]


class ExifGPS(BaseModel):
    lat: float
    lng: float


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox_xyxy: list[float] = Field(min_length=4, max_length=4)
    area_ratio: float = Field(ge=0.0, le=1.0)


class PredictResponse(BaseModel):
    image_width: int
    image_height: int
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float
    severity_score: float = Field(ge=0.0, le=100.0)
    severity_level: Literal["Low", "Medium", "High", "Critical"]
    exif_gps: ExifGPS | None = None
    detections: list[Detection]
