# TarLens

**Road surface defect detection, deterministic condition scoring, and model evaluation powered by YOLO11s ONNX Runtime and Next.js.**

TarLens inspects street-level road photographs to detect four standardized pavement distress classes from the RDD2022 taxonomy (`Longitudinal Crack`, `Transverse Crack`, `Alligator Crack`, and `Pothole`), computes a deterministic 0–100 condition severity score, extracts embedded EXIF GPS metadata, and surfaces held-out model evaluation and CPU runtime benchmarks in a clean, lightweight web interface.

> **Current status:** Phase 1 complete — live **Inspector** (`/`) and **Model Evaluation** (`/eval`) backed by a lightweight CPU-only ONNX Runtime FastAPI service (zero `torch` or `ultralytics` runtime dependencies).

---

## Table of Contents

- [Key Features](#key-features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Model Performance & Benchmarks](#model-performance--benchmarks)
- [Severity Scoring Formula](#severity-scoring-formula)
- [API Reference](#api-reference)
- [Local Development](#local-development)
- [Environment Variables](#environment-variables)
- [Docker & Deployment](#docker--deployment)
- [Roadmap & Future Possibilities](#roadmap--future-possibilities)
- [Known Limitations & Error Analysis](#known-limitations--error-analysis)

---

## Key Features

- **Single-pass CPU inference** — Runs a static FP32 YOLO11s ONNX model (`[1, 3, 640, 640]`, opset 12, `36.18 MB`) via ONNX Runtime (`CPUExecutionProvider`) with zero PyTorch/Ultralytics runtime overhead.
- **Instant client-side threshold tuning** — The Inspector runs `POST /predict?conf=0.15&iou=0.45` once per uploaded photo, then filters boxes and recomputes the severity score instantaneously in the browser as you adjust the confidence slider (`0.20–0.90`, default `0.35`).
- **1:1 Backend/Frontend severity parity** — The deterministic 0–100 severity formula in `backend/app/severity.py` is mirrored identically in `frontend/src/lib/severity.ts`.
- **HiDPI interactive canvas** — EXIF-oriented rendering using `devicePixelRatio` scaling, semantic defect color coding, corner/edge-safe label placement, hover/click synchronization between canvas boxes and detection rows, `Annotated` / `Original` toggle, and full native-resolution PNG export.
- **EXIF GPS extraction** — Reads optional GPS latitude/longitude coordinates directly from original upload metadata before image orientation/stripping, ready to feed into Phase 2 mapping.
- **Clipboard & drag-and-drop workflow** — Supports drag-and-drop, file selection, `Ctrl+V` clipboard paste (JPG/PNG/WebP up to 10 MB), and optional one-click sample chips from `frontend/public/samples/`.
- **Self-contained evaluation dashboard** — `/eval` dynamically renders held-out `v1` vs. `v2` metrics, per-country generalization slices, PyTorch vs. ONNX Runtime CPU benchmarks, normalized confusion matrix, and failure-case audit plots with click-to-zoom lightbox viewing.
- **Production-ready containerization** — Slim non-root `backend/Dockerfile` compatible with Render (`${PORT:-8000}`), and self-contained `frontend/` deployable directly on Vercel.

---

## Architecture

```mermaid
flowchart LR
    U["User (Browser)"] -->|"JPG / PNG / WebP\n(Drag, Picker, Ctrl+V)"| FE["Next.js 16 Frontend\n(Inspector / & Eval /eval)"]
    FE -->|"GET /health"| API["FastAPI Backend\n(backend/app/main.py)"]
    FE -->|"POST /predict?conf=0.15&iou=0.45"| API
    API -->|"EXIF GPS + exif_transpose\n(Pillow)"| DET["RoadDamageDetector\n(ONNX Runtime CPU)"]
    DET -->|"Letterbox 640x640\nNMS (OpenCV)"| SEV["compute_severity()\n(0–100 Score)"]
    DET -->|"tarlens_yolo11s.onnx\n(Opset 12, 36.18 MB)"| DET
    SEV -->|"JSON: detections, latency,\nseverity, exif_gps"| FE
    FE -->|"Client-side filter &\n1:1 severity recompute"| CV["HiDPI HTML5 Canvas\n+ Export PNG"]
    ART["public/artifacts/*.json\n& diagnostic PNGs"] --> FE
```

### Design Principles

1. **Lean runtime footprint:** The production API installs only `fastapi`, `uvicorn[standard]`, `python-multipart`, `onnxruntime`, `opencv-python-headless`, `numpy`, `pydantic`, and `pillow`—dropping 2 GB+ of PyTorch and Ultralytics packages.
2. **Dynamic ONNX contract binding:** `RoadDamageDetector` queries input/output tensor names and shapes dynamically from the ONNX session (`images [1, 3, 640, 640]` -> `output0 [1, 8, 8400]`) rather than hardcoding graph node names.
3. **Orientation-safe imaging:** Uploaded phone photographs pass through `PIL.ImageOps.exif_transpose()` before RGB-to-BGR conversion (after extracting EXIF GPS coordinates), ensuring API bounding boxes align accurately with browser-rendered `naturalWidth` / `naturalHeight`.
4. **Decoupled static deployment:** Evaluation JSON artifacts and figures are mirrored into `frontend/public/artifacts/` so `frontend/` builds and deploys cleanly on Vercel without needing access to `ml-training/`.

---

## Project Structure

```text
tarlens/
├── .gitignore                              # Ignores .venv, node_modules, .env*, *.pt, caches
├── README.md
│
├── backend/
│   ├── .dockerignore                       # Excludes .venv, tests, caches, and .env from Docker builds
│   ├── Dockerfile                          # python:3.11-slim, non-root appuser, Render-compatible PORT
│   ├── requirements.txt                    # CPU-only runtime dependencies (no torch/ultralytics)
│   ├── test_inference.py                   # Smoke test (DEBUG_SHAPES=1, detector + /health + /predict)
│   ├── weights/
│   │   └── tarlens_yolo11s.onnx            # Static FP32 YOLO11s ONNX model (opset 12, 36.18 MB)
│   └── app/
│       ├── __init__.py
│       ├── detector.py                     # RoadDamageDetector (ORT session, warmup, letterbox, NMS)
│       ├── main.py                         # FastAPI app, lifespan hook, CORS, EXIF GPS, /health, /predict
│       ├── schemas.py                      # Pydantic response models (Health, Detection, ExifGPS, Predict)
│       └── severity.py                     # Deterministic 0–100 Road Severity Score formula
│
├── frontend/
│   ├── .env.example                        # Sample env config (NEXT_PUBLIC_API_URL)
│   ├── .gitignore
│   ├── eslint.config.mjs                   # ESLint 10 + eslint-config-next (core-web-vitals, TS)
│   ├── next.config.ts                      # unoptimized images, cacheComponents, reactCompiler
│   ├── package.json                        # Next.js 16.5.3, React 19.3.1, Tailwind 4.3.3, lucide-react
│   ├── tsconfig.json
│   ├── public/
│   │   ├── artifacts/                      # Self-contained copy of eval JSONs & PNG plots for /eval
│   │   │   ├── benchmark.json
│   │   │   ├── confusion_matrix_normalized.png
│   │   │   ├── failure_cases_v2.png
│   │   │   ├── metrics_summary.json
│   │   │   └── metrics_v2.json
│   │   └── samples/
│   │       └── README.md                   # Instructions for adding optional raw road sample photos
│   └── src/
│       ├── app/
│       │   ├── globals.css                 # Light-theme design tokens, dot-grid stage, slider styles
│       │   ├── icon.svg                    # Geometric TarLens mark favicon
│       │   ├── layout.tsx                  # Inter + JetBrains Mono fonts, global Navbar
│       │   ├── page.tsx                    # Inspector route (auto-discovers public/samples/*)
│       │   └── eval/
│       │       └── page.tsx                # Model Evaluation route
│       ├── components/
│       │   ├── Navbar.tsx                  # Top bar, active underline links, /health status indicator
│       │   ├── InspectorClient.tsx         # Split-pane inspection workspace & telemetry side panel
│       │   ├── InspectorCanvas.tsx         # HiDPI canvas overlay, hit testing, full-res PNG export
│       │   └── EvalClient.tsx              # KPI strip, grouped bar chart, tables, figure lightbox
│       ├── lib/
│       │   ├── api.ts                      # Typed fetch helpers (checkHealth, predictRoadDamage)
│       │   ├── defectStyles.ts             # Light-theme semantic colors & severity UI styles
│       │   └── severity.ts                 # Exact 1:1 TypeScript port of backend/app/severity.py
│       └── types/
│           └── tarlens.ts                  # Shared interfaces matching backend schemas & eval JSONs
│
└── ml-training/
    ├── roadpulse_v2_best.pt                # Local PyTorch backup checkpoint (gitignored via *.pt)
    └── artifacts/                          # Master training/evaluation outputs
        ├── benchmark.json
        ├── confusion_matrix_normalized.png
        ├── confusion_matrix_normalized.svg
        ├── failure_cases.png
        ├── failure_cases_v2.png
        ├── metrics_summary.json
        └── metrics_v2.json
```

> **Note:** `frontend/.env.local`, `backend/.venv/`, `frontend/node_modules/`, `frontend/.next/`, and `ml-training/roadpulse_v2_best.pt` exist locally during development and are excluded from Git.

---

## Tech Stack

| Layer | Technologies |
| --- | --- |
| **Model & ML** | YOLO11s (trained on RDD2022 street-level splits), ONNX (static FP32, opset 12, simplified), ONNX Runtime (`CPUExecutionProvider`) |
| **Backend API** | Python 3.11+, FastAPI, Uvicorn (`[standard]`), Pydantic v2, OpenCV (`opencv-python-headless`), NumPy, Pillow, `python-multipart` |
| **Frontend** | Next.js `16.5.3` (App Router, Turbopack, React Compiler, Cache Components), React `19.3.1`, TypeScript `^5`, Tailwind CSS `4.3.3`, `lucide-react` |
| **Typography & UI** | Light-theme civic inspection interface using `Inter` (UI) and `JetBrains Mono` (`tabular-nums` telemetry), native HTML5 `<canvas>` overlay |
| **Tooling & Lint** | ESLint `^10` (`eslint-config-next`), TypeScript strict type checking, custom smoke test (`backend/test_inference.py`) |
| **Container & Hosting** | Docker (`python:3.11-slim`, non-root user, Render-compatible `PORT` binding), Vercel-ready `frontend/` root directory |

---

## Model Performance & Benchmarks

All metrics below are loaded verbatim from `ml-training/artifacts/metrics_summary.json` (v1), `ml-training/artifacts/metrics_v2.json` (v2), and `ml-training/artifacts/benchmark.json`.

### v1 Baseline vs. v2 Street-Level Comparison

| Split / Class | Precision (v1 → v2) | Recall (v1 → v2) | F1 (v1 → v2) | mAP@50 (v1 → v2) | mAP@50-95 (v1 → v2) |
| --- | :---: | :---: | :---: | :---: | :---: |
| **Overall** | 51.6% → **57.7%** | 46.5% → **56.1%** | 48.9% → **56.9%** | 44.6% → **56.9%** (+12.3 pts) | 20.9% → **28.9%** (+8.0 pts) |
| Longitudinal Crack | 48.1% → 58.1% | 39.7% → 61.5% | 43.5% → 59.7% | 36.9% → **60.7%** | 16.6% → 34.6% |
| Transverse Crack | 41.8% → 53.6% | 46.5% → 56.5% | 44.0% → 55.0% | 35.4% → **54.0%** | 14.9% → 25.2% |
| Alligator Crack | 63.3% → 58.3% | 54.3% → 60.3% | 58.4% → 59.3% | 57.8% → **63.5%** | 29.6% → 33.4% |
| Pothole | 53.2% → 60.6% | 45.4% → 46.2% | 49.0% → 52.4% | 48.3% → **49.5%** | 22.7% → 22.3% |

- **Test split sizes:** v1 = `800` images · v2 = `1,000` street-level images.
- **Error analysis at `conf=0.25, IoU=0.50`:**
  - **v1:** `TP=817`, `FP=609`, `FN=1,099`, Background FP rate `6.25%` (`5 / 80` background images).
  - **v2:** `TP=1,045`, `FP=597`, `FN=900`, Background FP rate `15.83%` (`19 / 120` background images).

### v2 Per-Country Generalization Slice

| Region | Test Images | Precision | Recall | mAP@50 | mAP@50-95 |
| --- | :---: | :---: | :---: | :---: | :---: |
| China (Motorbike) | 94 | 85.7% | 71.5% | **83.3%** | 53.0% |
| United States | 218 | 67.0% | 46.6% | **54.3%** | 31.9% |
| Japan | 385 | 48.9% | 51.5% | **50.2%** | 23.2% |
| Czech Republic | 74 | 45.3% | 46.7% | **48.5%** | 20.2% |
| India | 229 | 67.1% | 32.7% | **37.3%** | 15.7% |

> **India annotation note:** High precision (`67.1%`) paired with lower recall (`32.7%`) reflects sparse ground-truth labeling of subtle cracks in the RDD2022 India subset rather than missed severe structural defects.

### CPU Runtime Benchmark (PyTorch vs. ONNX Runtime)

Measured across `30` sample images after `5` warmup runs using `CPUExecutionProvider`:

| Runtime | Model Size | Mean | Median | p95 | Min / Max | FPS (from mean) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| PyTorch CPU (end-to-end) | 18.29 MB `.pt` (+ torch stack) | 342.8 ms | 319.6 ms | 421.7 ms | 285.7 / 427.9 ms | 2.92 |
| ONNX Runtime (inference only) | 36.18 MB `.onnx` (opset 12) | 327.5 ms | 335.2 ms | **386.8 ms** | 238.3 / 441.9 ms | 3.05 |
| ONNX Runtime (preproc + infer) | 36.18 MB `.onnx` (opset 12) | 332.5 ms | 340.0 ms | **392.2 ms** | 242.5 / 451.5 ms | 3.01 |

The primary production win is eliminating 2 GB+ of PyTorch/Ultralytics dependencies for fast, lean container deployments while trimming p95 tail latency from `421.7 ms` to `392.2 ms` (`1.03×`–`1.05×` throughput speedup on CPU).

### Diagnostic Artifacts

| Normalized Confusion Matrix (v2) | Failure Cases Audit (v2) |
| :---: | :---: |
| ![Normalized confusion matrix for TarLens YOLO11s v2](ml-training/artifacts/confusion_matrix_normalized.png) | ![Failure cases audit for TarLens YOLO11s v2](ml-training/artifacts/failure_cases_v2.png) |

---

## Severity Scoring Formula

Implemented identically in [`backend/app/severity.py`](backend/app/severity.py) and [`frontend/src/lib/severity.ts`](frontend/src/lib/severity.ts).

Class danger weights:

| Class ID | Class Name | Danger Weight | UI Accent |
| :---: | --- | :---: | --- |
| `3` | Pothole | `1.00` | `#DC2626` (Red) |
| `2` | Alligator Crack | `0.85` | `#EA580C` (Orange) |
| `1` | Transverse Crack | `0.45` | `#CA8A04` (Amber) |
| `0` | Longitudinal Crack | `0.40` | `#0284C7` (Sky) |

For each detection `i` with danger weight `w_i`, confidence `c_i ∈ [0, 1]`, and relative bounding-box area ratio `a_i ∈ [0, 1]`:

```text
area_factor_i     = 0.40 + 0.60 * min(1.0, sqrt(a_i) * 2.5)
contribution_i    = w_i * c_i * area_factor_i

count_multiplier  = 1.0 + 0.05 * min(10, max(0, count - 1))
effective_damage  = (0.75 * sum(contribution_i) + 0.25 * max(contribution_i)) * count_multiplier
severity_score    = round(clamp(100 * (1 - exp(-0.95 * effective_damage)), 0, 100), 2)
```

Empty detection lists return `0.0` (`Low`). Score thresholds:

- **0.00 – 24.99:** `Low`
- **25.00 – 49.99:** `Medium`
- **50.00 – 74.99:** `High`
- **75.00 – 100.00:** `Critical`

---

## API Reference

### `GET /health`

Returns model readiness, runtime provider details, dynamic tensor signatures, and the class map.

```json
{
  "status": "ok",
  "model_path": "/app/weights/tarlens_yolo11s.onnx",
  "input_name": "images",
  "input_shape": [1, 3, 640, 640],
  "output_name": "output0",
  "output_shape": [1, 8, 8400],
  "providers": ["CPUExecutionProvider"],
  "classes": {
    "0": "Longitudinal Crack",
    "1": "Transverse Crack",
    "2": "Alligator Crack",
    "3": "Pothole"
  }
}
```

### `POST /predict`

Accepts a multipart image upload and runs preprocessing, ONNX Runtime inference, class-aware NMS, severity scoring, and EXIF GPS extraction.

- **Form field:** `file` — `image/jpeg`, `image/png`, or `image/webp` (max **10 MB**; returns `400` on invalid/empty/corrupt images, `413` if oversized).
- **Query parameters:**
  - `conf` *(float, default `0.35`, range `0.05–0.95`)* — confidence threshold. (The TarLens Inspector calls `conf=0.15` to enable instant client-side filtering.)
  - `iou` *(float, default `0.45`, range `0.10–0.95`)* — class-aware NMS IoU threshold.

**Example request:**

```bash
curl -X POST "http://127.0.0.1:8000/predict?conf=0.35&iou=0.45" \
  -F "file=@road_sample.jpg"
```

**Example response:**

```json
{
  "image_width": 1280,
  "image_height": 720,
  "preprocess_ms": 14.2,
  "inference_ms": 96.8,
  "postprocess_ms": 0.6,
  "total_ms": 111.6,
  "severity_score": 44.78,
  "severity_level": "Medium",
  "exif_gps": {
    "lat": 20.296059,
    "lng": 85.824539
  },
  "detections": [
    {
      "class_id": 3,
      "class_name": "Pothole",
      "confidence": 0.85,
      "bbox_xyxy": [412.5, 380.2, 690.1, 545.8],
      "area_ratio": 0.05
    }
  ]
}
```

---

## Local Development

### Prerequisites

- **Python 3.11+**
- **Node.js 20+** (tested on Node `v22.16.0` / npm `10.9.2`)

### 1. Start the FastAPI Backend

**Windows (PowerShell):**

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000 --reload
```

**macOS / Linux:**

```bash
cd backend
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Verify the model & API with the included smoke test (runs with `DEBUG_SHAPES=1`, tests both `RoadDamageDetector` and `/health` + `/predict`):

```powershell
# Optional: pass a custom road image path as the first argument
.\.venv\Scripts\python.exe test_inference.py
```

Interactive OpenAPI docs are available at `http://127.0.0.1:8000/docs`.

### 2. Start the Next.js Frontend

In a second terminal:

```bash
cd frontend
cp .env.example .env.local   # PowerShell: Copy-Item .env.example .env.local
npm install
npm run dev
```

Open `http://localhost:3000` for the **Inspector** and `http://localhost:3000/eval` for **Model Evaluation**.

### Optional Sample Road Photos

Drop raw road photographs (`.jpg`, `.jpeg`, `.png`, `.webp`) into `frontend/public/samples/` and they will automatically appear as one-click sample chips in the Inspector empty state. Avoid placing pre-annotated montage images (such as `failure_cases_v2.png`) in that directory.

---

## Environment Variables

### Backend (`backend/`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `MODEL_PATH` | `backend/weights/tarlens_yolo11s.onnx` | Override path to the ONNX model file |
| `ORT_THREADS` | `min(4, os.cpu_count() or 2)` | ONNX Runtime `intra_op_num_threads` |
| `ALLOWED_ORIGINS` | `*` | Comma-separated CORS origins (`allow_credentials` is disabled when `*` is used) |
| `DEBUG_SHAPES` | *(unset)* | Set to `1` / `true` to log tensor shapes and pre/post-NMS candidate counts |
| `LOG_LEVEL` | `INFO` | Standard Python logging level |
| `PORT` | `8000` | Server port used by Docker `CMD` (Render-compatible) |

### Frontend (`frontend/`)

| Variable | Default | Purpose |
| --- | --- | --- |
| `NEXT_PUBLIC_API_URL` | `http://127.0.0.1:8000` | Base URL of the FastAPI inference service |

---

## Docker & Deployment

### Backend Container (Render / Fly.io / Cloud Run)

```bash
cd backend
docker build -t tarlens-api .
docker run --rm -p 8000:8000 -e ALLOWED_ORIGINS="https://your-frontend.vercel.app" tarlens-api
```

The Dockerfile uses `python:3.11-slim`, caches `requirements.txt` layers, copies `app/` and `weights/`, runs as a non-root user (`appuser`), and honors `${PORT:-8000}`.

### Frontend Deployment (Vercel)

1. Import the repository into Vercel and set the **Root Directory** to `frontend`.
2. Add environment variable `NEXT_PUBLIC_API_URL` pointing to your deployed backend URL (e.g., `https://tarlens-api.onrender.com`).
3. Deploy—`public/artifacts/` is bundled directly with the frontend so `/eval` stays completely self-contained.

---

## Roadmap & Future Possibilities

The navigation bar and right-hand Inspector footer already include clean structural hooks for upcoming phases:

### Phase 2 — Connected Live Map (`/map`)
- **Persistent geospatial store:** Back reports with PostgreSQL + PostGIS (or Supabase PostGIS) storing image references, detections, severity score/level, timestamp, verification status, and coordinates.
- **Interactive map layer:** Cluster and color-code road defect reports by severity (`Low` → `Critical`) with MapLibre GL / Leaflet, heatmaps, and bounding-box preview popovers.
- **EXIF GPS + Manual pin fallback:** Auto-place uploads that carry embedded GPS coordinates; otherwise prompt users to drop a pin or use browser geolocation via the existing `Submit to live map` hook.
- **Spatial deduplication:** Merge repeated citizen/dashcam reports within a configurable radius and time window to prevent duplicate pothole pins and boost confidence when corroborated.

### Phase 3 — Municipal Dispatch & Work Orders (`/admin` / Dispatch)
- **Triage & prioritization queue:** Rank road segments by aggregated severity score, defect density, and report corroboration count.
- **Work-order lifecycle:** Status workflow (`Reported` → `Verified` → `Scheduled` → `In Progress` → `Resolved`) with crew assignments, cost estimates, and before/after photo verification.
- **Export & GIS interoperability:** Export filtered corridors as GeoJSON / CSV for existing municipal asset-management systems.

### ML & Edge Extensions
- **Quantization & acceleration:** Benchmark INT8 dynamic/static quantization and OpenVINO/TensorRT execution providers to reduce CPU latency further.
- **Video & dashcam ingestion:** Frame sampling + multi-object tracking (e.g., ByteTrack) to avoid double-counting cracks across sequential dashcam frames.
- **Active learning loop:** Feed human-verified false positives and missed India/wet-road potholes back into fine-tuning datasets to close regional recall gaps.
- **Mobile PWA / offline capture:** Progressive Web App capture mode for field surveyors with queued background uploads and automatic GPS tagging.

---

## Known Limitations & Error Analysis

- **Wet & reflective potholes:** Standing water and glare reduce edge contrast, occasionally causing missed detections or lower confidence scores.
- **Sparse regional labels:** On the RDD2022 India subset, fine hairline cracks are frequently unlabeled in ground truth, pulling measured recall down (`32.7%`) despite strong precision (`67.1%`).
- **Tiny distant potholes:** Micro-defects occupying ~`0.06%` of frame area at `640×640` input resolution can be missed; higher-resolution tiling or closer capture framing improves recall.
- **Class ambiguity & seams:** Early-stage alligator cracking can resemble longitudinal cracks, and sharp tar/pavement seams can occasionally trigger background false positives at low confidence thresholds.
- **Cold-start latency:** On free-tier container hosts (e.g., Render), the first request after idle sleep may take longer while the container wakes; the frontend uses a 60-second timeout and clear status messaging to handle wake-ups gracefully.
