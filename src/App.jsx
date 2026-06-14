import { useEffect, useState } from "react";
import {
  Activity,
  BarChart3,
  BrainCircuit,
  Camera,
  CheckCircle2,
  CloudUpload,
  Download,
  LineChart,
  MapPinned,
  RefreshCw,
  ShieldCheck,
  Target,
  Upload,
} from "lucide-react";

const fallbackMetrics = {
  project: "ПтахоЗахист",
  generated_at: null,
  calibrated_threshold: 0.25,
  metrics: {
    accuracy: 0,
    precision: 0,
    recall: 0,
    specificity: 0,
    f1: 0,
    roc_auc: 0,
    pr_auc: 0,
    true_positive: 0,
    false_positive: 0,
    true_negative: 0,
    false_negative: 0,
  },
  dataset_summary: {},
  samples: [],
  notes_ua: ["Запустіть ML-пайплайн, щоб оновити метрики."],
  artifacts: {
    roc_curve: "/artifacts/roc_curve.png",
    precision_recall_curve: "/artifacts/precision_recall_curve.png",
    confusion_matrix: "/artifacts/confusion_matrix.png",
    confidence_distribution: "/artifacts/confidence_distribution.png",
    word_report: "/reports/birdguard_metrics_report.docx",
  },
};

const fallbackEvents = [];

const pages = [
  { id: "detect", label: "Виявлення", icon: Camera },
  { id: "monitoring", label: "Моніторинг", icon: MapPinned },
  { id: "training", label: "Навчання", icon: BrainCircuit },
  { id: "metrics", label: "Метрики", icon: BarChart3 },
];

const metricLabels = {
  accuracy: "Accuracy",
  precision: "Precision",
  recall: "Recall",
  specificity: "Specificity",
  f1: "F1-score",
  roc_auc: "ROC AUC",
  pr_auc: "PR AUC",
};

const formatPercent = (value) => `${((Number(value) || 0) * 100).toFixed(1)}%`;
const formatScore = (value) => (Number(value) || 0).toFixed(3);

function useApiData() {
  const [metrics, setMetrics] = useState(fallbackMetrics);
  const [events, setEvents] = useState(fallbackEvents);
  const [apiStatus, setApiStatus] = useState("offline");

  useEffect(() => {
    async function load() {
      try {
        const [healthResponse, metricsResponse, eventsResponse] = await Promise.all([
          fetch("/api/health"),
          fetch("/api/metrics"),
          fetch("/api/monitoring"),
        ]);
        if (healthResponse.ok) {
          const health = await healthResponse.json();
          setApiStatus(health.model_ready ? "ready" : "no-model");
        }
        if (metricsResponse.ok) {
          setMetrics(await metricsResponse.json());
        }
        if (eventsResponse.ok) {
          setEvents(await eventsResponse.json());
        }
      } catch {
        setApiStatus("offline");
      }
    }
    load();
  }, []);

  return { metrics, events, apiStatus };
}

function App() {
  const [activePage, setActivePage] = useState("detect");
  const { metrics, events, apiStatus } = useApiData();

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-mark">
            <ShieldCheck size={24} />
          </div>
          <div>
            <strong>ПтахоЗахист</strong>
            <span>Моніторинг врожаю</span>
          </div>
        </div>
        <nav className="nav-list" aria-label="Основна навігація">
          {pages.map((page) => {
            const Icon = page.icon;
            return (
              <button
                key={page.id}
                type="button"
                className={activePage === page.id ? "nav-item active" : "nav-item"}
                onClick={() => setActivePage(page.id)}
              >
                <Icon size={18} />
                <span>{page.label}</span>
              </button>
            );
          })}
        </nav>
        <StatusBlock apiStatus={apiStatus} metrics={metrics} />
      </aside>

      <main className="main">
        <Header metrics={metrics} apiStatus={apiStatus} />
        {activePage === "detect" && <DetectionPage metrics={metrics} />}
        {activePage === "monitoring" && <MonitoringPage events={events} metrics={metrics} />}
        {activePage === "training" && <TrainingPage metrics={metrics} />}
        {activePage === "metrics" && <MetricsPage metrics={metrics} />}
      </main>
    </div>
  );
}

function Header({ metrics, apiStatus }) {
  const statusText = {
    ready: "Модель активна",
    "no-model": "Модель не підключена",
    offline: "API недоступне",
  }[apiStatus];

  return (
    <header className="topbar">
      <div>
        <h1>Метод нейромережевого виявлення птахів</h1>
        <p>Фотозображення полів, контроль хибних спрацювань, ROC/PR-оцінка та журнал ризиків для захисту врожаю.</p>
      </div>
      <div className="top-actions">
        <span className={`health-dot ${apiStatus}`}>{statusText}</span>
        <a className="icon-button" href={metrics?.artifacts?.word_report || "/reports/birdguard_metrics_report.docx"}>
          <Download size={18} />
          <span>Word-звіт</span>
        </a>
      </div>
    </header>
  );
}

function StatusBlock({ apiStatus, metrics }) {
  return (
    <section className="sidebar-status">
      <div className="status-row">
        <ShieldCheck size={18} />
        <span>Поріг</span>
        <strong>{formatScore(metrics.calibrated_threshold)}</strong>
      </div>
      <div className="status-row">
        <Target size={18} />
        <span>Precision</span>
        <strong>{formatPercent(metrics.metrics?.precision)}</strong>
      </div>
      <div className="status-row">
        <Activity size={18} />
        <span>Recall</span>
        <strong>{formatPercent(metrics.metrics?.recall)}</strong>
      </div>
      <div className={`api-chip ${apiStatus}`}>{apiStatus === "ready" ? "Готово до аналізу" : "Очікує артефакти"}</div>
    </section>
  );
}

function DetectionPage({ metrics }) {
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [result, setResult] = useState(null);
  const [status, setStatus] = useState("idle");
  const [error, setError] = useState("");
  const demoSample = metrics.samples?.[0];
  const displayProbability = result?.probability ?? demoSample?.score ?? 0;
  const displayBirdCount = result?.bird_count ?? demoSample?.detections?.length ?? 0;
  const displayDetections = result?.detections ?? demoSample?.detections ?? [];

  function onFileChange(event) {
    const nextFile = event.target.files?.[0];
    setFile(nextFile || null);
    setResult(null);
    setError("");
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(nextFile ? URL.createObjectURL(nextFile) : "");
  }

  async function submitDetection(event) {
    event.preventDefault();
    if (!file) return;
    setStatus("loading");
    setError("");
    const formData = new FormData();
    formData.append("file", file);
    try {
      const response = await fetch("/api/detect", {
        method: "POST",
        body: formData,
      });
      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.detail || "Не вдалося виконати детекцію.");
      }
      setResult(payload);
      setStatus("done");
    } catch (caught) {
      setError(caught.message);
      setStatus("error");
    }
  }

  return (
    <section className="page-grid detection-layout">
      <div className="workspace-panel">
        <div className="section-heading">
          <div>
            <h2>Виявлення птахів на фото</h2>
            <p>Модель повертає ймовірність, кількість знайдених об’єктів і координати рамок класу bird.</p>
          </div>
          <CloudUpload size={24} />
        </div>
        <form className="upload-zone" onSubmit={submitDetection}>
          <label className="drop-area">
            <Upload size={26} />
            <strong>{file ? file.name : "Завантажити фото"}</strong>
            <span>JPG, PNG або WEBP</span>
            <input type="file" accept="image/*" onChange={onFileChange} />
          </label>
          <button className="primary-button" type="submit" disabled={!file || status === "loading"}>
            {status === "loading" ? <RefreshCw size={18} className="spin" /> : <Camera size={18} />}
            <span>{status === "loading" ? "Аналіз триває" : "Запустити виявлення"}</span>
          </button>
        </form>

        <div className="image-stage">
          {result?.annotated_data_url ? (
            <img src={result.annotated_data_url} alt="Результат виявлення птахів" />
          ) : previewUrl ? (
            <img src={previewUrl} alt="Фото для аналізу" />
          ) : demoSample?.image ? (
            <img src={demoSample.image} alt="Приклад результату моделі" />
          ) : (
            <div className="empty-stage">
              <Camera size={42} />
              <span>Очікується фотозображення поля</span>
            </div>
          )}
        </div>
        {error && <div className="error-box">{error}</div>}
      </div>

      <aside className="result-panel">
        <h2>Поточний результат</h2>
        <MetricRing label="Ймовірність птаха" value={displayProbability} />
        <div className="detection-stats">
          <StatTile label="Птахів знайдено" value={displayBirdCount} />
          <StatTile label="Поріг спрацювання" value={formatScore(result?.threshold ?? metrics.calibrated_threshold)} />
        </div>
        <div className="detections-list">
          <h3>Координати рамок</h3>
          {displayDetections.length > 0 ? (
            displayDetections.map((item, index) => (
              <div className="detection-row" key={`${item.box.join("-")}-${index}`}>
                <span>bird</span>
                <strong>{formatPercent(item.confidence)}</strong>
                <small>[{item.box.join(", ")}]</small>
              </div>
            ))
          ) : (
            <p className="muted">Активних рамок вище порогу немає.</p>
          )}
        </div>
      </aside>
    </section>
  );
}

function MonitoringPage({ events, metrics }) {
  const activeEvents = events.filter((event) => event.bird_detected);
  const highRisk = events.filter((event) => event.risk === "високий").length;

  return (
    <section className="monitoring-page">
      <div className="monitor-strip">
        <StatTile label="Активних спрацювань" value={activeEvents.length} icon={Activity} />
        <StatTile label="Високий ризик" value={highRisk} icon={ShieldCheck} />
        <StatTile label="Recall моделі" value={formatPercent(metrics.metrics?.recall)} icon={LineChart} />
        <StatTile label="ROC AUC" value={formatScore(metrics.metrics?.roc_auc)} icon={Target} />
      </div>

      <div className="field-layout">
        <div className="field-map">
          <div className="field-header">
            <h2>Карта польового контролю</h2>
            <span>Останні спрацювання тестової вибірки</span>
          </div>
          <div className="field-grid" aria-label="Карта зон моніторингу">
            {["Пшениця", "Сад", "Теплиці", "Соняшник", "Кукурудза", "Резерв"].map((field, index) => {
              const event = events[index];
              return (
                <div className={`field-cell ${event?.risk || "низький"}`} key={field}>
                  <span>{field}</span>
                  <strong>{event ? formatPercent(event.score) : "0.0%"}</strong>
                </div>
              );
            })}
          </div>
        </div>

        <div className="journal-panel">
          <div className="section-heading">
            <div>
              <h2>Журнал спостережень</h2>
              <p>Події сформовано за результатами прогону моделі на тестових фото.</p>
            </div>
            <CheckCircle2 size={24} />
          </div>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Ділянка</th>
                  <th>Камера</th>
                  <th>Ймовірність</th>
                  <th>Ризик</th>
                  <th>Дія</th>
                </tr>
              </thead>
              <tbody>
                {events.slice(0, 10).map((event) => (
                  <tr key={event.id}>
                    <td>{event.id}</td>
                    <td>{event.zone}</td>
                    <td>{event.camera}</td>
                    <td>{formatPercent(event.score)}</td>
                    <td>
                      <span className={`risk ${event.risk}`}>{event.risk}</span>
                    </td>
                    <td>{event.recommended_action}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}

function TrainingPage({ metrics }) {
  const summary = metrics.dataset_summary || {};
  const rows = ["train", "valid", "test"].map((split) => ({
    split,
    ...(summary[split] || {}),
  }));

  return (
    <section className="training-page">
      <div className="training-hero">
        <div>
          <h2>Донавчання та калібрування моделі</h2>
          <p>
            Основний сценарій використовує YOLO для рамок на повному фото та калібрований поріг, підібраний за
            validation-підмножиною.
          </p>
        </div>
        <div className="training-badge">
          <BrainCircuit size={28} />
          <span>YOLOv8n</span>
        </div>
      </div>
      <div className="training-grid">
        <div className="process-panel">
          <h3>Етапи пайплайна</h3>
          {[
            "Завантаження Kaggle Bird Detection Dataset",
            "Балансування фото з bird / no-bird",
            "Донавчання YOLO на підмножині",
            "Калібрування порогу за F1-score",
            "Збереження ROC, PR, таблиць і Word-звіту",
          ].map((item) => (
            <div className="process-row" key={item}>
              <CheckCircle2 size={18} />
              <span>{item}</span>
            </div>
          ))}
        </div>
        <div className="dataset-panel">
          <h3>Склад навчальної вибірки</h3>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Split</th>
                  <th>Фото</th>
                  <th>З птахом</th>
                  <th>Без птаха</th>
                  <th>Рамки</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((row) => (
                  <tr key={row.split}>
                    <td>{row.split}</td>
                    <td>{row.images ?? 0}</td>
                    <td>{row.positive_images ?? 0}</td>
                    <td>{row.negative_images ?? 0}</td>
                    <td>{row.boxes ?? 0}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </section>
  );
}

function MetricsPage({ metrics }) {
  const metricItems = Object.entries(metricLabels).map(([key, label]) => ({
    key,
    label,
    value: metrics.metrics?.[key] ?? 0,
  }));

  return (
    <section className="metrics-page">
      <div className="metrics-grid">
        {metricItems.map((metric) => (
          <MetricCard key={metric.key} label={metric.label} value={metric.value} />
        ))}
      </div>
      <div className="charts-grid">
        <ChartPanel title="ROC-крива" src={metrics.artifacts?.roc_curve} />
        <ChartPanel title="Precision-Recall" src={metrics.artifacts?.precision_recall_curve} />
        <ChartPanel title="Матриця помилок" src={metrics.artifacts?.confusion_matrix} />
        <ChartPanel title="Розподіл впевненості" src={metrics.artifacts?.confidence_distribution} />
      </div>
    </section>
  );
}

function StatTile({ label, value, icon: Icon }) {
  return (
    <div className="stat-tile">
      {Icon && <Icon size={18} />}
      <span>{label}</span>
      <strong>{value}</strong>
    </div>
  );
}

function MetricCard({ label, value }) {
  return (
    <div className="metric-card">
      <span>{label}</span>
      <strong>{label.includes("AUC") ? formatScore(value) : formatPercent(value)}</strong>
      <div className="meter">
        <i style={{ width: `${Math.max(3, Math.min(100, (Number(value) || 0) * 100))}%` }} />
      </div>
    </div>
  );
}

function MetricRing({ label, value }) {
  const normalized = Math.max(0, Math.min(1, Number(value) || 0));
  const degrees = `${normalized * 360}deg`;
  return (
    <div className="metric-ring" style={{ "--progress": degrees }}>
      <div>
        <strong>{formatPercent(normalized)}</strong>
        <span>{label}</span>
      </div>
    </div>
  );
}

function ChartPanel({ title, src }) {
  const [failed, setFailed] = useState(false);
  const available = src && !failed;
  return (
    <div className="chart-panel">
      <div className="chart-title">
        <h3>{title}</h3>
        <LineChart size={18} />
      </div>
      {available ? (
        <img src={src} alt={title} onError={() => setFailed(true)} />
      ) : (
        <div className="chart-empty">Графік буде доступний після оцінювання моделі</div>
      )}
    </div>
  );
}

export default App;
