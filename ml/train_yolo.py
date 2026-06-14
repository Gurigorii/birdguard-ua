from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from paths import DEFAULT_PROCESSED_DATASET, MODEL_PATH, RUNS_DIR, ensure_dirs


def main() -> None:
    parser = argparse.ArgumentParser(description="Донавчання YOLO-моделі для ПтахоЗахист.")
    parser.add_argument("--data", default=str(DEFAULT_PROCESSED_DATASET / "data.yaml"))
    parser.add_argument("--model", default="yolov8n.pt", help="Базова модель Ultralytics.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--name", default="birdguard_yolo")
    args = parser.parse_args()

    ensure_dirs()
    model = YOLO(args.model)
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(RUNS_DIR / "detect"),
        name=args.name,
        exist_ok=True,
        seed=42,
        workers=0,
        patience=2,
        cache=False,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    best_path = save_dir / "weights" / "best.pt"
    if not best_path.exists():
        best_path = save_dir / "weights" / "last.pt"
    if not best_path.exists():
        raise FileNotFoundError(f"Не знайдено ваги моделі в {save_dir}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_path, MODEL_PATH)
    print(f"Saved trained model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
