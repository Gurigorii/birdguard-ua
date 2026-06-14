from __future__ import annotations

import argparse
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from paths import DEFAULT_PROCESSED_DATASET, RAW_DIR, ensure_dirs


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class Sample:
    image: Path
    label: Path
    has_bird: bool


def resolve_source(source: str | None) -> Path:
    if source:
        return Path(source).resolve()

    marker = RAW_DIR / "source_path.txt"
    if marker.exists():
        return Path(marker.read_text(encoding="utf-8").strip()).resolve()

    cache = Path.home() / ".cache" / "kagglehub" / "datasets" / "khanaamer" / "bird-detection-dataset" / "versions" / "1"
    if cache.exists():
        return cache.resolve()

    raise FileNotFoundError(
        "Не знайдено датасет. Запустіть: python ml/download_dataset.py або передайте --source."
    )


def find_yolo_root(source: Path) -> Path:
    candidates = [
        source / "dataset" / "yolo_dataset-2",
        source / "yolo_dataset-2",
        source,
    ]
    for candidate in candidates:
        if (candidate / "train" / "images").exists() and (candidate / "train" / "labels").exists():
            return candidate
    raise FileNotFoundError(f"YOLO-структуру не знайдено в {source}")


def read_has_bird(label_path: Path) -> bool:
    if not label_path.exists():
        return False
    for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if parts and parts[0] == "0":
            return True
    return False


def collect_samples(yolo_root: Path, split: str) -> list[Sample]:
    image_dir = yolo_root / split / "images"
    label_dir = yolo_root / split / "labels"
    samples: list[Sample] = []
    for image_path in sorted(image_dir.iterdir()):
        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label_path = label_dir / f"{image_path.stem}.txt"
        samples.append(Sample(image_path, label_path, read_has_bird(label_path)))
    return samples


def choose_balanced(samples: list[Sample], total: int, rng: random.Random) -> list[Sample]:
    positives = [sample for sample in samples if sample.has_bird]
    negatives = [sample for sample in samples if not sample.has_bird]
    rng.shuffle(positives)
    rng.shuffle(negatives)
    per_group = total // 2
    selected = positives[:per_group] + negatives[: total - per_group]
    if len(selected) < total:
        selected += (positives[per_group:] + negatives[total - per_group :])[: total - len(selected)]
    rng.shuffle(selected)
    return selected


def copy_split(samples: list[Sample], destination: Path, split_name: str) -> dict[str, int]:
    image_dir = destination / split_name / "images"
    label_dir = destination / split_name / "labels"
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)

    for old_file in list(image_dir.glob("*")) + list(label_dir.glob("*")):
        old_file.unlink()

    positive_images = 0
    negative_images = 0
    boxes = 0
    for sample in samples:
        shutil.copy2(sample.image, image_dir / sample.image.name)
        if sample.label.exists():
            shutil.copy2(sample.label, label_dir / sample.label.name)
            text = sample.label.read_text(encoding="utf-8", errors="ignore").strip()
            boxes += len([line for line in text.splitlines() if line.strip()])
        else:
            (label_dir / f"{sample.image.stem}.txt").write_text("", encoding="utf-8")
        if sample.has_bird:
            positive_images += 1
        else:
            negative_images += 1

    return {
        "images": len(samples),
        "positive_images": positive_images,
        "negative_images": negative_images,
        "boxes": boxes,
    }


def write_yaml(destination: Path) -> Path:
    data = {
        "path": destination.as_posix(),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": 2,
        "names": ["bird", "no-bird"],
    }
    yaml_path = destination / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return yaml_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Підготовка збалансованої YOLO-підмножини.")
    parser.add_argument("--source", default=None, help="Шлях до розпакованого Kaggle-датасету.")
    parser.add_argument("--out", default=str(DEFAULT_PROCESSED_DATASET), help="Вихідна папка.")
    parser.add_argument("--train", type=int, default=800, help="Кількість train-зображень.")
    parser.add_argument("--valid", type=int, default=200, help="Кількість validation-зображень.")
    parser.add_argument("--test", type=int, default=200, help="Кількість test-зображень.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ensure_dirs()
    rng = random.Random(args.seed)
    source = resolve_source(args.source)
    yolo_root = find_yolo_root(source)
    destination = Path(args.out).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    split_map = {
        "train": ("train", args.train),
        "valid": ("valid", args.valid),
        "test": ("test", args.test),
    }
    summary: dict[str, dict[str, int]] = {}
    for source_split, (target_split, count) in split_map.items():
        all_samples = collect_samples(yolo_root, source_split)
        selected = choose_balanced(all_samples, count, rng)
        summary[target_split] = copy_split(selected, destination, target_split)

    yaml_path = write_yaml(destination)
    summary_path = destination / "dataset_summary.yaml"
    summary_path.write_text(yaml.safe_dump(summary, allow_unicode=True, sort_keys=False), encoding="utf-8")

    print(f"YOLO root: {yolo_root}")
    print(f"Prepared dataset: {destination}")
    print(f"Data yaml: {yaml_path}")
    print(yaml.safe_dump(summary, allow_unicode=True, sort_keys=False))


if __name__ == "__main__":
    main()

