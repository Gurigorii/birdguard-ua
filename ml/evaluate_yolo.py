from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from ultralytics import YOLO

from paths import (
    ARTIFACTS_DIR,
    DEFAULT_PROCESSED_DATASET,
    METRICS_PATH,
    MODEL_PATH,
    MONITORING_PATH,
    PUBLIC_SAMPLES_DIR,
    ensure_dirs,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def split_dirs(data_yaml: Path, split: str) -> tuple[Path, Path]:
    data = read_yaml(data_yaml)
    root = Path(data["path"])
    split_key = "val" if split == "valid" else split
    image_dir = root / data[split_key]
    label_dir = image_dir.parent / "labels"
    return image_dir, label_dir


def has_bird_label(label_path: Path) -> int:
    if not label_path.exists():
        return 0
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if parts and parts[0] == "0":
            return 1
    return 0


def list_images(image_dir: Path) -> list[Path]:
    return sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_EXTENSIONS)


def score_split(model: YOLO, data_yaml: Path, split: str, imgsz: int, device: str) -> pd.DataFrame:
    image_dir, label_dir = split_dirs(data_yaml, split)
    image_paths = list_images(image_dir)
    rows = []

    predictions = model.predict(
        source=str(image_dir),
        conf=0.001,
        iou=0.45,
        imgsz=imgsz,
        device=device,
        stream=True,
        save=False,
        verbose=False,
    )
    scores: dict[str, float] = {}
    bird_counts: dict[str, int] = {}
    for result in predictions:
        best_score = 0.0
        bird_count = 0
        if result.boxes is not None and len(result.boxes) > 0:
            classes = result.boxes.cls.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()
            for class_id, confidence in zip(classes, confidences):
                if class_id == 0:
                    best_score = max(best_score, float(confidence))
                    bird_count += 1
        name = Path(result.path).name
        scores[name] = best_score
        bird_counts[name] = bird_count

    for image_path in image_paths:
        label_path = label_dir / f"{image_path.stem}.txt"
        rows.append(
            {
                "split": split,
                "image": image_path.name,
                "path": str(image_path),
                "y_true": has_bird_label(label_path),
                "score": scores.get(image_path.name, 0.0),
                "predicted_bird_boxes": bird_counts.get(image_path.name, 0),
            }
        )
    return pd.DataFrame(rows)


def metrics_at_threshold(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float | int | list]:
    y_pred = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def choose_threshold(validation: pd.DataFrame) -> float:
    y_true = validation["y_true"].to_numpy()
    scores = validation["score"].to_numpy()
    candidates = sorted(set(np.round(scores, 4).tolist() + [0.05, 0.1, 0.25, 0.5, 0.75]))
    best_threshold = 0.25
    best_f1 = -1.0
    for threshold in candidates:
        result = metrics_at_threshold(y_true, scores, float(threshold))
        if result["f1"] > best_f1:
            best_f1 = float(result["f1"])
            best_threshold = float(threshold)
    return best_threshold


def safe_auc(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    if len(set(y_true.tolist())) < 2:
        return 0.0, 0.0
    return float(roc_auc_score(y_true, scores)), float(average_precision_score(y_true, scores))


def style_plot() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#d6e1e6",
            "axes.labelcolor": "#17232b",
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "xtick.color": "#64727a",
            "ytick.color": "#64727a",
            "grid.color": "#e7eef2",
            "font.size": 10,
        }
    )


def save_roc_curve(y_true: np.ndarray, scores: np.ndarray, path: Path) -> None:
    style_plot()
    fig, ax = plt.subplots(figsize=(7, 5), dpi=160)
    if len(set(y_true.tolist())) >= 2:
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)
        ax.plot(fpr, tpr, color="#1f6f8b", linewidth=2.5, label=f"ROC AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="#b7c4cb", linestyle="--", label="Випадкова модель")
    ax.set_title("ROC-крива виявлення птахів")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(True, linewidth=0.8)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_pr_curve(y_true: np.ndarray, scores: np.ndarray, path: Path) -> None:
    style_plot()
    fig, ax = plt.subplots(figsize=(7, 5), dpi=160)
    if len(set(y_true.tolist())) >= 2:
        precision, recall, _ = precision_recall_curve(y_true, scores)
        ap = average_precision_score(y_true, scores)
        ax.plot(recall, precision, color="#2f75b5", linewidth=2.5, label=f"AP = {ap:.3f}")
    ax.set_title("Precision-Recall крива")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linewidth=0.8)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_confusion_matrix(metrics: dict, path: Path) -> None:
    style_plot()
    matrix = np.array(
        [
            [metrics["true_negative"], metrics["false_positive"]],
            [metrics["false_negative"], metrics["true_positive"]],
        ]
    )
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=160)
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_title("Матриця помилок")
    ax.set_xticks([0, 1], ["Прогноз: немає", "Прогноз: птах"])
    ax.set_yticks([0, 1], ["Факт: немає", "Факт: птах"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", color="#17232b", fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_score_histogram(test_df: pd.DataFrame, path: Path) -> None:
    style_plot()
    fig, ax = plt.subplots(figsize=(7, 5), dpi=160)
    positives = test_df[test_df["y_true"] == 1]["score"]
    negatives = test_df[test_df["y_true"] == 0]["score"]
    ax.hist(negatives, bins=18, alpha=0.68, label="Без птаха", color="#a7b5bd")
    ax.hist(positives, bins=18, alpha=0.72, label="Птах", color="#1f6f8b")
    ax.set_title("Розподіл впевненості моделі")
    ax.set_xlabel("Максимальна впевненість класу bird")
    ax.set_ylabel("Кількість фото")
    ax.legend()
    ax.grid(True, axis="y", linewidth=0.8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def annotate_samples(model: YOLO, test_df: pd.DataFrame, threshold: float, imgsz: int, device: str) -> list[dict]:
    PUBLIC_SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    for old_file in PUBLIC_SAMPLES_DIR.glob("sample_*.jpg"):
        old_file.unlink()

    ordered = test_df.sort_values("score", ascending=False).head(8)
    sample_records: list[dict] = []
    for index, (_, row) in enumerate(ordered.iterrows(), start=1):
        image_path = Path(row["path"])
        result = model.predict(
            source=str(image_path),
            conf=0.001,
            iou=0.45,
            imgsz=imgsz,
            device=device,
            save=False,
            verbose=False,
        )[0]
        image = cv2.imread(str(image_path))
        if image is None:
            continue
        detections = []
        if result.boxes is not None and len(result.boxes) > 0:
            xyxy = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            confidences = result.boxes.conf.cpu().numpy()
            for box, class_id, confidence in zip(xyxy, classes, confidences):
                if class_id != 0 or confidence < threshold:
                    continue
                x1, y1, x2, y2 = [int(v) for v in box]
                cv2.rectangle(image, (x1, y1), (x2, y2), (31, 111, 139), 3)
                label = f"bird {confidence:.2f}"
                cv2.putText(image, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (31, 111, 139), 2)
                detections.append({"confidence": float(confidence), "box": [x1, y1, x2, y2]})
        output = PUBLIC_SAMPLES_DIR / f"sample_{index:02d}.jpg"
        cv2.imwrite(str(output), image)
        sample_records.append(
            {
                "image": f"/samples/{output.name}",
                "source": image_path.name,
                "score": float(row["score"]),
                "actual_has_bird": bool(row["y_true"]),
                "detections": detections,
            }
        )
    return sample_records


def make_monitoring_events(test_df: pd.DataFrame, threshold: float) -> list[dict]:
    zones = ["Північне поле", "Садова ділянка", "Тепличний контур", "Пшениця-2", "Соняшник-1"]
    cameras = ["Камера A1", "Камера B3", "Камера C2", "Дрон D1"]
    rng = random.Random(42)
    events = []
    rows = test_df.sort_values("score", ascending=False).head(16)
    for i, (_, row) in enumerate(rows.iterrows(), start=1):
        score = float(row["score"])
        risk = "високий" if score >= max(threshold, 0.65) else "середній" if score >= threshold else "низький"
        events.append(
            {
                "id": f"OBS-{i:03d}",
                "time": (datetime.now().replace(microsecond=0)).isoformat(),
                "zone": zones[(i - 1) % len(zones)],
                "camera": cameras[(i - 1) % len(cameras)],
                "score": score,
                "bird_detected": score >= threshold,
                "risk": risk,
                "recommended_action": "перевірити ділянку" if risk == "високий" else "продовжити спостереження",
                "image": row["image"],
                "estimated_count": int(max(1, math.ceil(score * 4))) if score >= threshold else 0,
                "crop": rng.choice(["пшениця", "соняшник", "сад", "кукурудза"]),
            }
        )
    return events


def save_metrics_table(metrics: dict, path: Path) -> None:
    rows = [
        ("Accuracy", metrics["accuracy"], "Частка правильно класифікованих фото."),
        ("Precision", metrics["precision"], "Частка правильних спрацювань серед усіх прогнозів 'птах'."),
        ("Recall", metrics["recall"], "Частка знайдених фото з птахами серед усіх фактичних фото з птахами."),
        ("Specificity", metrics["specificity"], "Частка правильно відхилених фото без птахів."),
        ("F1-score", metrics["f1"], "Гармонічне середнє precision та recall."),
        ("ROC AUC", metrics["roc_auc"], "Площа під ROC-кривою."),
        ("PR AUC", metrics["pr_auc"], "Площа під Precision-Recall кривою."),
    ]
    pd.DataFrame(rows, columns=["metric", "value", "description_ua"]).to_csv(path, index=False, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Оцінювання YOLO-моделі та генерація метрик.")
    parser.add_argument("--data", default=str(DEFAULT_PROCESSED_DATASET / "data.yaml"))
    parser.add_argument("--model", default=str(MODEL_PATH))
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    ensure_dirs()
    data_yaml = Path(args.data).resolve()
    model_path = Path(args.model).resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"Не знайдено модель: {model_path}")

    model = YOLO(str(model_path))
    validation_df = score_split(model, data_yaml, "valid", args.imgsz, args.device)
    test_df = score_split(model, data_yaml, "test", args.imgsz, args.device)
    threshold = choose_threshold(validation_df)

    y_true = test_df["y_true"].to_numpy()
    scores = test_df["score"].to_numpy()
    primary = metrics_at_threshold(y_true, scores, threshold)
    default_metrics = metrics_at_threshold(y_true, scores, 0.25)
    roc_auc, pr_auc = safe_auc(y_true, scores)
    primary["roc_auc"] = roc_auc
    primary["pr_auc"] = pr_auc

    roc_path = ARTIFACTS_DIR / "roc_curve.png"
    pr_path = ARTIFACTS_DIR / "precision_recall_curve.png"
    cm_path = ARTIFACTS_DIR / "confusion_matrix.png"
    hist_path = ARTIFACTS_DIR / "confidence_distribution.png"
    save_roc_curve(y_true, scores, roc_path)
    save_pr_curve(y_true, scores, pr_path)
    save_confusion_matrix(primary, cm_path)
    save_score_histogram(test_df, hist_path)

    predictions_path = ARTIFACTS_DIR / "test_predictions.csv"
    test_df.to_csv(predictions_path, index=False, encoding="utf-8")
    table_path = ARTIFACTS_DIR / "metrics_table.csv"
    save_metrics_table(primary, table_path)
    training_results = Path("runs") / "detect" / "birdguard_yolo" / "results.csv"
    training_results_artifact = ARTIFACTS_DIR / "training_results.csv"
    if training_results.exists():
        shutil.copy2(training_results, training_results_artifact)

    samples = annotate_samples(model, test_df, threshold, args.imgsz, args.device)
    monitoring_events = make_monitoring_events(test_df, threshold)
    MONITORING_PATH.write_text(json.dumps(monitoring_events, ensure_ascii=False, indent=2), encoding="utf-8")

    dataset_summary_path = data_yaml.parent / "dataset_summary.yaml"
    dataset_summary = read_yaml(dataset_summary_path) if dataset_summary_path.exists() else {}
    metrics = {
        "project": "ПтахоЗахист",
        "generated_at": datetime.now().replace(microsecond=0).isoformat(),
        "model_path": str(model_path),
        "data_yaml": str(data_yaml),
        "calibrated_threshold": threshold,
        "metrics": primary,
        "default_threshold_metrics": default_metrics,
        "dataset_summary": dataset_summary,
        "artifacts": {
            "roc_curve": "/artifacts/roc_curve.png",
            "precision_recall_curve": "/artifacts/precision_recall_curve.png",
            "confusion_matrix": "/artifacts/confusion_matrix.png",
            "confidence_distribution": "/artifacts/confidence_distribution.png",
            "metrics_table": "/artifacts/metrics_table.csv",
            "test_predictions": "/artifacts/test_predictions.csv",
            "word_report": "/reports/birdguard_metrics_report.docx",
            "training_results": "/artifacts/training_results.csv",
        },
        "samples": samples,
        "notes_ua": [
            "Метрики розраховано на тестовій підмножині Kaggle Bird Detection Dataset.",
            "Поріг спрацювання підібрано на validation-підмножині за максимумом F1-score.",
            "Оцінка Accuracy/Precision/Recall/ROC виконується на рівні фото: чи присутній хоча б один птах.",
        ],
    }
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics["metrics"], ensure_ascii=False, indent=2))
    print(f"Saved metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
