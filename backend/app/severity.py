"""Deterministic 0-100 Road Severity Score computation."""

from __future__ import annotations

import math
from typing import Any, Literal

SeverityLevel = Literal["Low", "Medium", "High", "Critical"]

CLASS_DANGER_WEIGHTS: dict[str, float] = {
    "Pothole": 1.0,
    "Alligator Crack": 0.85,
    "Transverse Crack": 0.45,
    "Longitudinal Crack": 0.40,
}

CLASS_ID_DANGER_WEIGHTS: dict[int, float] = {
    0: 0.40,  # Longitudinal Crack
    1: 0.45,  # Transverse Crack
    2: 0.85,  # Alligator Crack
    3: 1.00,  # Pothole
}


def compute_severity(detections: list[dict[str, Any]]) -> tuple[float, SeverityLevel]:
    """Compute a deterministic 0-100 severity score and categorical level.

    Factors:
      - Class danger weight (Pothole > Alligator > Transverse > Longitudinal)
      - Relative bounding-box area ratio (sqrt-scaled so small potholes still matter)
      - Detection confidence
      - Total detection count (combined via saturating exponential curve)
    """
    if not detections:
        return 0.0, "Low"

    weighted_sum = 0.0
    max_single = 0.0
    for det in detections:
        cls_name = det.get("class_name", "")
        cls_id = det.get("class_id")
        weight = CLASS_DANGER_WEIGHTS.get(
            cls_name,
            CLASS_ID_DANGER_WEIGHTS.get(cls_id, 0.40) if isinstance(cls_id, int) else 0.40,
        )
        conf = max(0.0, min(1.0, float(det.get("confidence", 0.0))))
        area_ratio = max(0.0, min(1.0, float(det.get("area_ratio", 0.0))))

        # Area factor ranges smoothly from 0.40 (tiny) to 1.00 (area_ratio >= ~0.16)
        area_factor = 0.40 + 0.60 * min(1.0, math.sqrt(area_ratio) * 2.5)
        contribution = weight * conf * area_factor
        weighted_sum += contribution
        if contribution > max_single:
            max_single = contribution

    # Count bonus gently rewards dense multi-defect road frames
    count = len(detections)
    count_multiplier = 1.0 + 0.05 * min(10, max(0, count - 1))

    # Saturating curve mapped to [0, 100]
    effective_damage = (0.75 * weighted_sum + 0.25 * max_single) * count_multiplier
    raw_score = 100.0 * (1.0 - math.exp(-0.95 * effective_damage))
    score = round(max(0.0, min(100.0, raw_score)), 2)

    if score < 25.0:
        level: SeverityLevel = "Low"
    elif score < 50.0:
        level = "Medium"
    elif score < 75.0:
        level = "High"
    else:
        level = "Critical"

    return score, level
