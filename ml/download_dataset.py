from __future__ import annotations

import argparse
from pathlib import Path

import kagglehub

from paths import KAGGLE_DATASET, RAW_DIR, ensure_dirs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Завантаження Kaggle-датасету Bird Detection Dataset через kagglehub."
    )
    parser.add_argument(
        "--dataset",
        default=KAGGLE_DATASET,
        help="Kaggle slug датасету, наприклад khanaamer/bird-detection-dataset.",
    )
    args = parser.parse_args()

    ensure_dirs()
    dataset_path = Path(kagglehub.dataset_download(args.dataset)).resolve()
    marker = RAW_DIR / "source_path.txt"
    marker.write_text(str(dataset_path), encoding="utf-8")
    print(f"Dataset path: {dataset_path}")
    print(f"Saved source marker: {marker}")


if __name__ == "__main__":
    main()

