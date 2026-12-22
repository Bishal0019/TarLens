"""ONNX Runtime detector for YOLO11s road damage detection."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort

logger = logging.getLogger("tarlens.detector")

CLASS_NAMES: dict[int, str] = {
    0: "Longitudinal Crack",
    1: "Transverse Crack",
    2: "Alligator Crack",
    3: "Pothole",
}

BACKEND_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BACKEND_DIR / "weights" / "tarlens_yolo11s.onnx"
INPUT_SIZE = 640
LETTERBOX_COLOR = (114, 114, 114)


def _is_debug_shapes() -> bool:
    return os.getenv("DEBUG_SHAPES", "").strip().lower() in {"1", "true", "yes", "on"}


def _resolve_model_path(model_path: str | os.PathLike[str] | None = None) -> Path:
    raw = model_path if model_path is not None else os.getenv("MODEL_PATH")
    if not raw:
        return DEFAULT_MODEL_PATH.resolve()

    candidate = Path(raw)
    if candidate.is_absolute():
        return candidate.resolve()

    cwd_candidate = (Path.cwd() / candidate).resolve()
    if cwd_candidate.exists():
        return cwd_candidate

    return (BACKEND_DIR / candidate).resolve()


class RoadDamageDetector:
    """CPU ONNX Runtime wrapper for the static 640x640 YOLO11s road damage model."""

    def __init__(self, model_path: str | os.PathLike[str] | None = None) -> None:
        self.model_path: Path = _resolve_model_path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at: {self.model_path}")

        self.input_size: int = INPUT_SIZE
        self.classes: dict[int, str] = dict(CLASS_NAMES)

        default_threads = min(4, os.cpu_count() or 2)
        env_threads = os.getenv("ORT_THREADS")
        try:
            intra_threads = max(1, int(env_threads)) if env_threads else default_threads
        except ValueError:
            logger.warning("Invalid ORT_THREADS=%r; falling back to %d", env_threads, default_threads)
            intra_threads = default_threads

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = intra_threads

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        input_meta = self.session.get_inputs()[0]
        output_meta = self.session.get_outputs()[0]
        self.input_name: str = input_meta.name
        self.input_shape: list[Any] = list(input_meta.shape)
        self.output_name: str = output_meta.name
        self.output_shape: list[Any] = list(output_meta.shape)
        self.providers: list[str] = list(self.session.get_providers())

        self._warmup()

    def _warmup(self) -> None:
        dummy = np.zeros((1, 3, self.input_size, self.input_size), dtype=np.float32)
        _ = self.session.run([self.output_name], {self.input_name: dummy})

    def preprocess(self, image_bgr: np.ndarray) -> tuple[np.ndarray, float, float, float]:
        """Letterbox resize to 640x640, BGR->RGB, normalize [0,1], HWC->CHW, add batch dim."""
        if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError(f"Expected BGR image with shape (H, W, 3), got {None if image_bgr is None else image_bgr.shape}")

        orig_h, orig_w = image_bgr.shape[:2]
        target = self.input_size
        scale = min(target / orig_w, target / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))

        if new_w != orig_w or new_h != orig_h:
            resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        else:
            resized = image_bgr

        pad_left = (target - new_w) // 2
        pad_right = target - new_w - pad_left
        pad_top = (target - new_h) // 2
        pad_bottom = target - new_h - pad_top

        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=LETTERBOX_COLOR,
        )

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        chw = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        tensor = np.expand_dims(chw, axis=0)
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)

        return tensor, float(scale), float(pad_left), float(pad_top)

    def postprocess(
        self,
        raw_output: np.ndarray,
        orig_shape: tuple[int, int] | tuple[int, int, int],
        scale: float,
        pad_x: float,
        pad_y: float,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
    ) -> tuple[list[dict[str, Any]], int]:
        """Decode [1, 8, 8400] YOLO11 output and apply class-aware NMS.

        Returns (detections, pre_nms_candidate_count).
        """
        orig_h, orig_w = int(orig_shape[0]), int(orig_shape[1])
        image_area = float(max(1, orig_w * orig_h))

        preds = np.squeeze(raw_output)
        if preds.ndim != 2:
            raise ValueError(f"Unexpected squeezed model output shape: {preds.shape}")

        # Expected [8, 8400] -> transpose to [8400, 8]
        if preds.shape[0] == 4 + len(self.classes) and preds.shape[1] != 4 + len(self.classes):
            preds = preds.T
        elif preds.shape[1] != 4 + len(self.classes):
            raise ValueError(f"Unexpected YOLO output shape after squeeze: {preds.shape}")

        boxes_cxcywh = preds[:, :4]
        class_scores = preds[:, 4:]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(class_scores.shape[0]), class_ids]

        mask = confidences >= conf_thresh
        pre_nms_count = int(np.count_nonzero(mask))
        if pre_nms_count == 0:
            return [], 0

        boxes_cxcywh = boxes_cxcywh[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]

        cx = boxes_cxcywh[:, 0]
        cy = boxes_cxcywh[:, 1]
        bw = boxes_cxcywh[:, 2]
        bh = boxes_cxcywh[:, 3]

        # [cx, cy, w, h] -> [x1, y1, x2, y2] in letterboxed space
        x1 = cx - bw / 2.0
        y1 = cy - bh / 2.0
        x2 = cx + bw / 2.0
        y2 = cy + bh / 2.0

        # Remove padding BEFORE dividing by scale
        x1 = (x1 - pad_x) / scale
        y1 = (y1 - pad_y) / scale
        x2 = (x2 - pad_x) / scale
        y2 = (y2 - pad_y) / scale

        # Clip strictly to original image bounds
        x1 = np.clip(x1, 0.0, float(orig_w))
        y1 = np.clip(y1, 0.0, float(orig_h))
        x2 = np.clip(x2, 0.0, float(orig_w))
        y2 = np.clip(y2, 0.0, float(orig_h))

        w = x2 - x1
        h = y2 - y1

        valid = (w > 1.0) & (h > 1.0)
        if not np.any(valid):
            return [], pre_nms_count

        x1, y1, x2, y2 = x1[valid], y1[valid], x2[valid], y2[valid]
        w, h = w[valid], h[valid]
        class_ids = class_ids[valid]
        confidences = confidences[valid]

        # Class-aware NMS using cv2.dnn.NMSBoxes (expects [x, y, w, h])
        detections: list[dict[str, Any]] = []
        for cls_id in np.unique(class_ids):
            cls_mask = class_ids == cls_id
            cls_indices = np.nonzero(cls_mask)[0]

            nms_boxes = [
                [float(x1[i]), float(y1[i]), float(w[i]), float(h[i])]
                for i in cls_indices
            ]
            nms_scores = [float(confidences[i]) for i in cls_indices]

            keep = cv2.dnn.NMSBoxes(
                bboxes=nms_boxes,
                scores=nms_scores,
                score_threshold=float(conf_thresh),
                nms_threshold=float(iou_thresh),
            )

            if keep is None or len(keep) == 0:
                continue

            for k in np.asarray(keep).reshape(-1):
                orig_idx = int(cls_indices[int(k)])
                bx1 = float(x1[orig_idx])
                by1 = float(y1[orig_idx])
                bx2 = float(x2[orig_idx])
                by2 = float(y2[orig_idx])
                box_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
                cid = int(class_ids[orig_idx])
                detections.append(
                    {
                        "class_id": cid,
                        "class_name": self.classes.get(cid, f"Class {cid}"),
                        "confidence": round(float(confidences[orig_idx]), 4),
                        "bbox_xyxy": [
                            round(bx1, 2),
                            round(by1, 2),
                            round(bx2, 2),
                            round(by2, 2),
                        ],
                        "area_ratio": round(box_area / image_area, 6),
                    }
                )

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        return detections, pre_nms_count

    def predict(
        self,
        image_bgr: np.ndarray,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
    ) -> dict[str, Any]:
        """Run end-to-end preprocessing, ONNX inference, and postprocessing."""
        t0 = time.perf_counter()
        tensor, scale, pad_x, pad_y = self.preprocess(image_bgr)
        t1 = time.perf_counter()

        raw_outputs = self.session.run([self.output_name], {self.input_name: tensor})
        raw_output = raw_outputs[0]
        t2 = time.perf_counter()

        detections, pre_nms_count = self.postprocess(
            raw_output=raw_output,
            orig_shape=image_bgr.shape,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            conf_thresh=conf_thresh,
            iou_thresh=iou_thresh,
        )
        t3 = time.perf_counter()

        if _is_debug_shapes():
            logger.info(
                "DEBUG_SHAPES | raw_image=%s | nchw_tensor=%s | raw_onnx_output=%s | "
                "pre_nms_candidates=%d | post_nms_detections=%d",
                tuple(image_bgr.shape),
                tuple(tensor.shape),
                tuple(raw_output.shape),
                pre_nms_count,
                len(detections),
            )

        preprocess_ms = (t1 - t0) * 1000.0
        inference_ms = (t2 - t1) * 1000.0
        postprocess_ms = (t3 - t2) * 1000.0
        total_ms = (t3 - t0) * 1000.0

        return {
            "image_width": int(image_bgr.shape[1]),
            "image_height": int(image_bgr.shape[0]),
            "preprocess_ms": round(preprocess_ms, 2),
            "inference_ms": round(inference_ms, 2),
            "postprocess_ms": round(postprocess_ms, 2),
            "total_ms": round(total_ms, 2),
            "detections": detections,
        }
