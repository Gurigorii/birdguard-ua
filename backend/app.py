from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .detection import BirdDetector, image_to_data_url


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
PUBLIC_DIR = PROJECT_ROOT / "public"
UPLOADS_DIR = PROJECT_ROOT / "uploads"
MODEL_PATH = PROJECT_ROOT / "backend" / "models" / "birdguard_yolo.pt"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
MONITORING_PATH = ARTIFACTS_DIR / "monitoring_events.json"
DIST_DIR = PROJECT_ROOT / "dist"

UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="ПтахоЗахист API",
    description="API для нейромережевого виявлення птахів на фотозображеннях.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

detector = BirdDetector(MODEL_PATH, METRICS_PATH, UPLOADS_DIR)

for route, directory in [
    ("/artifacts", ARTIFACTS_DIR),
    ("/reports", REPORTS_DIR),
    ("/samples", PUBLIC_DIR / "samples"),
    ("/uploads", UPLOADS_DIR),
]:
    directory.mkdir(parents=True, exist_ok=True)
    app.mount(route, StaticFiles(directory=str(directory)), name=route.strip("/"))


def read_json(path: Path, fallback):
    if not path.exists():
        return fallback
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_ready": MODEL_PATH.exists(),
        "metrics_ready": METRICS_PATH.exists(),
    }


@app.get("/api/metrics")
def metrics() -> JSONResponse:
    fallback = {
        "project": "ПтахоЗахист",
        "generated_at": None,
        "calibrated_threshold": 0.25,
        "metrics": {},
        "dataset_summary": {},
        "samples": [],
        "notes_ua": ["Метрики з'являться після запуску ML-пайплайна."],
    }
    return JSONResponse(read_json(METRICS_PATH, fallback))


@app.get("/api/monitoring")
def monitoring() -> JSONResponse:
    return JSONResponse(read_json(MONITORING_PATH, []))


@app.post("/api/detect")
async def detect(file: UploadFile = File(...)) -> JSONResponse:
    suffix = Path(file.filename or "image.jpg").suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise HTTPException(status_code=400, detail="Підтримуються JPG, PNG або WEBP.")

    input_path = UPLOADS_DIR / f"{uuid.uuid4().hex}{suffix}"
    with input_path.open("wb") as target:
        shutil.copyfileobj(file.file, target)

    try:
        result = detector.detect(input_path)
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error

    return JSONResponse(
        {
            "probability": result.probability,
            "bird_count": result.bird_count,
            "detections": result.detections,
            "threshold": detector.threshold,
            "annotated_url": f"/uploads/{result.annotated_path.name}",
            "annotated_data_url": image_to_data_url(result.annotated_path),
        }
    )


@app.get("/api/report")
def report() -> FileResponse:
    report_path = REPORTS_DIR / "birdguard_metrics_report.docx"
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Word-звіт ще не сформовано.")
    return FileResponse(
        report_path,
        filename="birdguard_metrics_report.docx",
        media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    )


@app.get("/{path_name:path}")
def frontend(path_name: str):
    if DIST_DIR.exists():
        requested = DIST_DIR / path_name
        if requested.exists() and requested.is_file():
            return FileResponse(requested)
        index = DIST_DIR / "index.html"
        if index.exists():
            return FileResponse(index)
    return JSONResponse(
        {
            "message": "ПтахоЗахист API працює. Для інтерфейсу запустіть npm run dev або зберіть npm run build.",
        }
    )
