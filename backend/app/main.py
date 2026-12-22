"""FastAPI application for TarLens road damage inference."""

from __future__ import annotations

import io
import logging
import math
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

from app.detector import RoadDamageDetector
from app.schemas import ExifGPS, HealthResponse, PredictResponse
from app.severity import compute_severity

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("tarlens.api")

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
GPS_IFD_TAG = 0x8825


def _rational_to_float(value: Any) -> float | None:
    try:
        if isinstance(value, tuple) and len(value) == 2:
            num, den = float(value[0]), float(value[1])
            return None if den == 0.0 else num / den
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _dms_to_decimal(dms: Any, ref: Any) -> float | None:
    if not isinstance(dms, (tuple, list)) or len(dms) != 3:
        return None
    deg = _rational_to_float(dms[0])
    minutes = _rational_to_float(dms[1])
    seconds = _rational_to_float(dms[2])
    if deg is None or minutes is None or seconds is None:
        return None
    decimal = deg + minutes / 60.0 + seconds / 3600.0
    if not math.isfinite(decimal):
        return None
    ref_str = ref.decode("utf-8", errors="ignore") if isinstance(ref, bytes) else str(ref or "")
    if ref_str.strip().upper() in {"S", "W"}:
        decimal = -decimal
    return round(decimal, 6)


def _extract_exif_gps(image: Image.Image) -> ExifGPS | None:
    """Extract optional EXIF GPS (lat, lng) decimal coordinates from a PIL image."""
    try:
        exif = image.getexif()
        if not exif:
            return None

        gps_raw: Any = None
        if hasattr(exif, "get_ifd"):
            try:
                gps_raw = exif.get_ifd(GPS_IFD_TAG)
            except Exception:
                gps_raw = None

        if not gps_raw:
            raw_info = exif.get(GPS_IFD_TAG)
            if isinstance(raw_info, dict):
                gps_raw = raw_info

        if not gps_raw and hasattr(image, "_getexif"):
            legacy = image._getexif()  # type: ignore[attr-defined]
            if isinstance(legacy, dict):
                gps_raw = legacy.get(GPS_IFD_TAG)

        if not isinstance(gps_raw, dict) or not gps_raw:
            return None

        gps_tags: dict[str, Any] = {
            ExifTags.GPSTAGS.get(k, str(k)): v for k, v in gps_raw.items()
        }

        lat = _dms_to_decimal(gps_tags.get("GPSLatitude"), gps_tags.get("GPSLatitudeRef"))
        lng = _dms_to_decimal(gps_tags.get("GPSLongitude"), gps_tags.get("GPSLongitudeRef"))
        if lat is None or lng is None:
            return None
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lng <= 180.0):
            return None
        return ExifGPS(lat=lat, lng=lng)
    except Exception:
        return None


def _parse_cors_origins() -> tuple[list[str], bool]:
    raw = os.getenv("ALLOWED_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"], False
    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    if not origins or "*" in origins:
        return ["*"], False
    return origins, True


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    logger.info("Loading TarLens RoadDamageDetector...")
    detector = RoadDamageDetector()
    app.state.detector = detector
    logger.info(
        "Model loaded: path=%s | input=%s %s | output=%s %s | providers=%s",
        detector.model_path,
        detector.input_name,
        detector.input_shape,
        detector.output_name,
        detector.output_shape,
        detector.providers,
    )
    yield
    logger.info("Shutting down TarLens API.")


app = FastAPI(
    title="TarLens Road Damage Inference API",
    version="1.0.0",
    lifespan=lifespan,
)

_allowed_origins, _allow_credentials = _parse_cors_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    detector: RoadDamageDetector = request.app.state.detector
    return HealthResponse(
        status="ok",
        model_path=str(detector.model_path),
        input_name=detector.input_name,
        input_shape=detector.input_shape,
        output_name=detector.output_name,
        output_shape=detector.output_shape,
        providers=detector.providers,
        classes=detector.classes,
    )


@app.post("/predict", response_model=PredictResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    conf: float = Query(0.35, ge=0.05, le=0.95, description="Confidence threshold"),
    iou: float = Query(0.45, ge=0.10, le=0.95, description="NMS IoU threshold"),
) -> PredictResponse:
    content_type = (file.content_type or "").lower().split(";")[0].strip()
    if content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported content type '{content_type}'. Allowed: JPG, PNG, WebP.",
        )

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        with Image.open(io.BytesIO(data)) as raw_pil:
            if raw_pil.format and raw_pil.format.upper() not in ALLOWED_PIL_FORMATS:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported image format '{raw_pil.format}'. Allowed: JPEG, PNG, WEBP.",
                )
            exif_gps = _extract_exif_gps(raw_pil)
            transposed = ImageOps.exif_transpose(raw_pil)
            rgb_image = transposed.convert("RGB")
            rgb_np = np.asarray(rgb_image, dtype=np.uint8)
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to decode uploaded image: {exc}",
        ) from exc

    image_bgr = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2BGR)

    detector: RoadDamageDetector = request.app.state.detector
    result = detector.predict(image_bgr=image_bgr, conf_thresh=conf, iou_thresh=iou)
    severity_score, severity_level = compute_severity(result["detections"])

    return PredictResponse(
        image_width=result["image_width"],
        image_height=result["image_height"],
        preprocess_ms=result["preprocess_ms"],
        inference_ms=result["inference_ms"],
        postprocess_ms=result["postprocess_ms"],
        total_ms=result["total_ms"],
        severity_score=severity_score,
        severity_level=severity_level,
        exif_gps=exif_gps,
        detections=result["detections"],
    )
