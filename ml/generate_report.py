from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches

from paths import ARTIFACTS_DIR, METRICS_PATH, REPORTS_DIR, ensure_dirs


def add_caption(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(text)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.style = "Caption"


def add_metric_table(document: Document, metrics_table: pd.DataFrame) -> None:
    document.add_paragraph("Таблиця 1 - Основні метрики нейромережевого виявлення птахів")
    table = document.add_table(rows=1, cols=3)
    table.style = "Table Grid"
    header = table.rows[0].cells
    header[0].text = "Метрика"
    header[1].text = "Значення"
    header[2].text = "Пояснення"
    for _, row in metrics_table.iterrows():
        cells = table.add_row().cells
        cells[0].text = str(row["metric"])
        cells[1].text = f"{float(row['value']):.4f}"
        cells[2].text = str(row["description_ua"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Генерація Word-звіту за реальними метриками.")
    parser.add_argument("--metrics", default=str(METRICS_PATH))
    parser.add_argument("--out", default=str(REPORTS_DIR / "birdguard_metrics_report.docx"))
    args = parser.parse_args()

    ensure_dirs()
    metrics_path = Path(args.metrics).resolve()
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics_table = pd.read_csv(ARTIFACTS_DIR / "metrics_table.csv")

    document = Document()
    document.add_heading(
        "Звіт про навчання нейромережевої моделі ПтахоЗахист", level=1
    )
    document.add_paragraph(
        "Тема: Метод нейромережевого виявлення птахів на фотозображеннях "
        "для сільськогосподарського моніторингу та захисту врожаю."
    )
    document.add_paragraph(
        "Мета реалізації: підвищити точність виявлення птахів за рахунок "
        "донавчання YOLO-моделі на спеціалізованому наборі Kaggle Bird Detection Dataset "
        "і калібрування порогу спрацювання за validation-підмножиною."
    )
    document.add_paragraph(f"Дата формування звіту: {metrics['generated_at']}")
    document.add_paragraph(f"Модель: {metrics['model_path']}")
    document.add_paragraph(f"Дані: {metrics['data_yaml']}")
    document.add_paragraph(f"Калібрований поріг: {metrics['calibrated_threshold']:.4f}")

    add_metric_table(document, metrics_table)

    plots = [
        ("roc_curve.png", "Рисунок 1 - ROC-крива моделі виявлення птахів"),
        ("precision_recall_curve.png", "Рисунок 2 - Precision-Recall крива"),
        ("confusion_matrix.png", "Рисунок 3 - Матриця помилок на тестовій підмножині"),
        ("confidence_distribution.png", "Рисунок 4 - Розподіл впевненості моделі"),
    ]
    for filename, caption in plots:
        plot_path = ARTIFACTS_DIR / filename
        if plot_path.exists():
            document.add_paragraph()
            document.add_picture(str(plot_path), width=Inches(5.8))
            add_caption(document, caption)

    document.add_heading("Висновок", level=2)
    document.add_paragraph(
        "Отримані метрики збережено у JSON та CSV форматах, а також відображено у вебсистемі. "
        "Поріг спрацювання не задано вручну: він обраний за validation-набором, що допомагає "
        "збалансувати precision і recall для агромоніторингу."
    )

    out = Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    document.save(out)
    print(f"Saved Word report: {out}")


if __name__ == "__main__":
    main()
