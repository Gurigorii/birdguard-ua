# ПтахоЗахист

**Тема:** метод нейромережевого виявлення птахів на фотозображеннях для сільськогосподарського моніторингу та захисту врожаю.

ПтахоЗахист - це повноцінна вебсистема українською мовою: сторінка виявлення птахів на фото, моніторинг польових подій, сторінка навчання моделі та сторінка метрик. Реалізація орієнтована на підвищення точності: використовується YOLO-модель, навчена на Kaggle Bird Detection Dataset, і калібрується поріг спрацювання за validation-підмножиною.

## Основні можливості

- завантаження фото та нейромережеве виявлення птахів з рамками;
- журнал агромоніторингу з рівнем ризику для ділянок;
- сторінка навчання з даними про train/valid/test підмножини;
- реальні метрики Accuracy, Precision, Recall, Specificity, F1, ROC AUC, PR AUC;
- збережені ROC-крива, Precision-Recall крива, матриця помилок і розподіл впевненості;
- Word-звіт `reports/birdguard_metrics_report.docx` з підписаною таблицею та рисунками;
- API на FastAPI для інтеграції моделі з вебінтерфейсом.

## Структура

```text
backend/              FastAPI API та модель детекції
backend/models/       навчені ваги birdguard_yolo.pt
ml/                   скрипти download / prepare / train / evaluate / report
src/                  React/Vite інтерфейс
artifacts/            metrics.json, CSV, ROC/PR-графіки, confusion matrix
reports/              Word-звіт
public/samples/       приклади результатів для сайту
```

## Запуск сайту

```powershell
npm install
npm run dev
```

Окремо запустіть API:

```powershell
python -m uvicorn backend.app:app --reload --host 127.0.0.1 --port 8000
```

Після цього сайт доступний за адресою `http://127.0.0.1:5173`.

## Навчання та формування метрик

Для повного відтворення артефактів:

```powershell
python ml/run_pipeline.py --skip-download --train 800 --valid 200 --test 200 --epochs 3 --imgsz 416 --batch 8
```

Якщо датасет ще не завантажений:

```powershell
python ml/download_dataset.py
python ml/run_pipeline.py --skip-download
```

Скрипт формує:

- `backend/models/birdguard_yolo.pt` - навчені ваги;
- `artifacts/metrics.json` - усі метрики для сайту;
- `artifacts/metrics_table.csv` - таблиця метрик;
- `artifacts/roc_curve.png` - ROC-крива;
- `artifacts/precision_recall_curve.png` - PR-крива;
- `artifacts/confusion_matrix.png` - матриця помилок;
- `reports/birdguard_metrics_report.docx` - Word-звіт.

## Результати поточного прогону

Модель навчено на CPU протягом 3 епох на збалансованій підмножині Kaggle Bird Detection Dataset: 800 train, 200 validation, 200 test. Поріг спрацювання підібрано на validation-підмножині за максимумом F1-score.

| Метрика | Значення |
| --- | ---: |
| Calibrated threshold | 0.2663 |
| Accuracy | 0.8400 |
| Precision | 0.8036 |
| Recall | 0.9000 |
| Specificity | 0.7800 |
| F1-score | 0.8491 |
| ROC AUC | 0.9068 |
| PR AUC | 0.8991 |

Проміжні object detection метрики після 3-ї епохи на validation-наборі: `precision(B)=0.5907`, `recall(B)=0.5357`, `mAP50(B)=0.5525`, `mAP50-95(B)=0.2860`.

## GitHub

Паролі не можна додавати в код, README, `.env` або історію git. Для публікації використовуйте GitHub CLI або персональний токен доступу. Автор коміту буде видно в історії репозиторію за `user.name` та `user.email`, а push буде пов'язаний з авторизованим GitHub-акаунтом.

Приклад безпечної підготовки:

```powershell
git init
git config user.name "Georgiy Sarkisyan"
git config user.email "georgiysarkisyan2005@gmail.com"
git add .
git commit -m "Add PtakhoZakhyst web system"
```
