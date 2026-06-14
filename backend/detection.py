from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO


@dataclass
class DetectionResult:
    detections: list[dict[str, Any]]
    probability: float
    bird_count: int
    annotated_path: Path


class BirdDetector:
    def __init__(self, model_path: Path, metrics_path: Path, upload_dir: Path) -> None:
        self.model_path = model_path
        self.metrics_path = metrics_path
        self.upload_dir = upload_dir
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self._model: YOLO | None = None

    @property
    def threshold(self) -> float:
        if not self.metrics_path.exists():
            return 0.25
        try:
            metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            return float(metrics.get("calibrated_threshold", 0.25))
        except (ValueError, OSError):
            return 0.25

    def load_model(self) -> YOLO:
        if self._model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    "Модель ще не знайдена. Запустіть ML-пайплайн або покладіть ваги в backend/models/birdguard_yolo.pt."
                )
            self._model = YOLO(str(self.model_path))
        return self._model

    def detect(self, image_path: Path, imgsz: int = 416) -> DetectionResult:
        model = self.load_model()
        threshold = self.threshold
        result = model.predict(
            source=str(image_path),
            conf=0.001,
            iou=0.45,
            imgsz=imgsz,
            device="cpu",
            save=False,
            verbose=False,
        )[0]

        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError("Не вдалося прочитати зображення.")

        detections: list[dict[str, Any]] = []
        probability = 0.0
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()
            for box, class_id, confidence in zip(boxes, classes, confidences):
                if class_id != 0:
                    continue
                probability = max(probability, float(confidence))
                if confidence < threshold:
                    continue
                x1, y1, x2, y2 = [int(value) for value in box]
                detections.append(
                    {
                        "class": "bird",
                        "confidence": float(confidence),
                        "box": [x1, y1, x2, y2],
                    }
                )
                cv2.rectangle(image, (x1, y1), (x2, y2), (31, 111, 139), 3)
                label = f"bird {confidence:.2f}"
                cv2.putText(
                    image,
                    label,
                    (x1, max(24, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (31, 111, 139),
                    2,
                )

        annotated_path = self.upload_dir / f"{image_path.stem}_annotated.jpg"
        cv2.imwrite(str(annotated_path), image)
        return DetectionResult(
            detections=detections,
            probability=probability,
            bird_count=len(detections),
            annotated_path=annotated_path,
        )


def image_to_data_url(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"
