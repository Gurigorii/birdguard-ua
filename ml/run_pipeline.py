from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from paths import DEFAULT_PROCESSED_DATASET, PROJECT_ROOT


def run(command: list[str]) -> None:
    print(" ".join(command))
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Повний ML-пайплайн ПтахоЗахист.")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--train", type=int, default=800)
    parser.add_argument("--valid", type=int, default=200)
    parser.add_argument("--test", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    python = sys.executable
    if not args.skip_download:
        run([python, "ml/download_dataset.py"])
    run(
        [
            python,
            "ml/prepare_dataset.py",
            "--train",
            str(args.train),
            "--valid",
            str(args.valid),
            "--test",
            str(args.test),
        ]
    )
    data_yaml = str(DEFAULT_PROCESSED_DATASET / "data.yaml")
    run(
        [
            python,
            "ml/train_yolo.py",
            "--data",
            data_yaml,
            "--epochs",
            str(args.epochs),
            "--imgsz",
            str(args.imgsz),
            "--batch",
            str(args.batch),
        ]
    )
    run([python, "ml/evaluate_yolo.py", "--data", data_yaml, "--imgsz", str(args.imgsz)])
    run([python, "ml/generate_report.py"])


if __name__ == "__main__":
    main()
