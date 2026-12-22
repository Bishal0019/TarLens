"""Smoke test for RoadDamageDetector and the TarLens FastAPI endpoints."""

from __future__ import annotations

import json
import mimetypes
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

# Enable shape debug logging before importing app modules
os.environ["DEBUG_SHAPES"] = "1"

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import cv2  # noqa: E402

from app.detector import RoadDamageDetector  # noqa: E402
from app.main import app  # noqa: E402
from app.severity import compute_severity  # noqa: E402

DEFAULT_IMAGE = BACKEND_DIR.parent / "ml-training" / "artifacts" / "failure_cases_v2.png"


def _encode_multipart(field_name: str, filename: str, content_type: str, data: bytes) -> tuple[bytes, str]:
    boundary = "----TarLensSmokeTestBoundary"
    parts = [
        f"--{boundary}\r\n".encode("utf-8"),
        (
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8"),
        data,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _test_with_testclient(image_path: Path, content_type: str) -> tuple[dict[str, Any], dict[str, Any]]:
    from fastapi.testclient import TestClient

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200, f"/health failed: {health_resp.status_code} {health_resp.text}"
        health_json = health_resp.json()

        with image_path.open("rb") as f:
            predict_resp = client.post(
                "/predict",
                params={"conf": 0.35, "iou": 0.45},
                files={"file": (image_path.name, f, content_type)},
            )
        assert predict_resp.status_code == 200, f"/predict failed: {predict_resp.status_code} {predict_resp.text}"
        predict_json = predict_resp.json()

    return health_json, predict_json


def _test_with_uvicorn(image_path: Path, content_type: str) -> tuple[dict[str, Any], dict[str, Any]]:
    import uvicorn

    port = _find_free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.time() + 15.0
    health_json: dict[str, Any] | None = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                if resp.status == 200:
                    health_json = json.loads(resp.read().decode("utf-8"))
                    break
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(0.15)

    try:
        assert health_json is not None, "Timed out waiting for ephemeral uvicorn /health"

        body, header_ct = _encode_multipart("file", image_path.name, content_type, image_path.read_bytes())
        req = urllib.request.Request(
            f"{base_url}/predict?conf=0.35&iou=0.45",
            data=body,
            headers={"Content-Type": header_ct},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            assert resp.status == 200, f"/predict failed: {resp.status}"
            predict_json = json.loads(resp.read().decode("utf-8"))
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)

    return health_json, predict_json


def main() -> None:
    image_path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_IMAGE.resolve()
    if not image_path.exists():
        raise FileNotFoundError(f"Test image not found: {image_path}")

    content_type, _ = mimetypes.guess_type(str(image_path))
    if content_type not in {"image/jpeg", "image/png", "image/webp"}:
        content_type = "image/png"

    print(f"=== TarLens Smoke Test ===")
    print(f"Image: {image_path}")
    print(f"Content-Type: {content_type}\n")

    # 1. Direct RoadDamageDetector test
    print("--- [1] Direct RoadDamageDetector Inference ---")
    detector = RoadDamageDetector()
    image_bgr = cv2.imread(str(image_path))
    assert image_bgr is not None, f"cv2.imread failed for {image_path}"
    direct_result = detector.predict(image_bgr, conf_thresh=0.35, iou_thresh=0.45)
    sev_score, sev_level = compute_severity(direct_result["detections"])
    print(
        f"Image: {direct_result['image_width']}x{direct_result['image_height']} | "
        f"preprocess={direct_result['preprocess_ms']:.2f}ms | "
        f"inference={direct_result['inference_ms']:.2f}ms | "
        f"postprocess={direct_result['postprocess_ms']:.2f}ms | "
        f"total={direct_result['total_ms']:.2f}ms"
    )
    print(f"Severity: {sev_score} ({sev_level}) | Detections: {len(direct_result['detections'])}")
    print(f"Sample detections (top 5): {json.dumps(direct_result['detections'][:5], indent=2)}\n")

    # 2. FastAPI endpoint tests (GET /health and POST /predict)
    print("--- [2] FastAPI Endpoint Test ---")
    try:
        import httpx  # noqa: F401
    except ImportError:
        print("(httpx not installed; using ephemeral uvicorn + urllib)")
        health_json, predict_json = _test_with_uvicorn(image_path, content_type)
    else:
        print("(using FastAPI TestClient + httpx)")
        health_json, predict_json = _test_with_testclient(image_path, content_type)

    print("\nGET /health response:")
    print(json.dumps(health_json, indent=2))

    print("\nPOST /predict summary:")
    summary = {k: v for k, v in predict_json.items() if k != "detections"}
    summary["detection_count"] = len(predict_json["detections"])
    summary["sample_detections"] = predict_json["detections"][:5]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
