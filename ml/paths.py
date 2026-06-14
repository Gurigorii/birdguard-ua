from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KAGGLE_DATASET = "khanaamer/bird-detection-dataset"

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
DEFAULT_PROCESSED_DATASET = PROCESSED_DIR / "birdguard-yolo"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
MODELS_DIR = PROJECT_ROOT / "backend" / "models"
PUBLIC_SAMPLES_DIR = PROJECT_ROOT / "public" / "samples"
RUNS_DIR = PROJECT_ROOT / "runs"

MODEL_PATH = MODELS_DIR / "birdguard_yolo.pt"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
MONITORING_PATH = ARTIFACTS_DIR / "monitoring_events.json"


def ensure_dirs() -> None:
    for path in [
        RAW_DIR,
        PROCESSED_DIR,
        ARTIFACTS_DIR,
        REPORTS_DIR,
        MODELS_DIR,
        PUBLIC_SAMPLES_DIR,
        RUNS_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)

