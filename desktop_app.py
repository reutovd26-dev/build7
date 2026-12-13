#!/usr/bin/env python3
"""Автономное настольное приложение (Windows .exe) для дашборда.

В отличие от ``web/app.py`` этот вариант не требует PyTorch: оценка
аномальности выполняется обученной моделью, экспортированной в формат ONNX
(``models/model.onnx`` + ``models/model_onnx.json``). Поэтому приложение
можно упаковать в компактный исполняемый файл PyInstaller.

Запуск из исходников:
    python desktop_app.py
    python desktop_app.py --data reports/detections.csv --port 5000 --no-browser
"""
from __future__ import annotations

import argparse
import io
import json
import logging
import os
import socket
import sys
import threading
import webbrowser
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    send_from_directory,
)

LOG_PATH: Path | None = None
APP_VERSION = "1.0.0"

# --- пути к ресурсам (работают и в исходниках, и внутри PyInstaller) --------


def resource_dir() -> Path:
    """Каталог с ресурсами: временная папка PyInstaller или корень проекта."""
    bundled = getattr(sys, "_MEIPASS", None)
    if bundled:
        return Path(bundled)
    return Path(__file__).resolve().parent


BASE_DIR = resource_dir()
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import Config  # noqa: E402
from src.alerting import (  # noqa: E402
    AlertLog,
    AlertManager,
    Router,
    apply_alert_env,
    build_channels,
)
from src.data import ALL_FEATURES, FEATURES, TIME_FEATURES, add_time_features  # noqa: E402
from src.interpret import explain_point, onnx_predictor  # noqa: E402
from src.services import (  # noqa: E402
    DEFAULT_SERVICE,
    ensure_default_model,
    list_services,
    normalize_service,
    resolve_model,
    service_paths,
)

app = Flask(__name__, template_folder=str(BASE_DIR / "web" / "templates"))
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
STATE: dict = {}
STATE_LOCK = threading.RLock()
MODEL: dict = {}
MODELS_DIR: Path = BASE_DIR / "models"
# Кэш сервис-специфичных ONNX-моделей (F-MSV-03): имя сервиса → модель.
_SERVICE_ONNX: dict[str, dict] = {}
_SERVICE_ONNX_LOCK = threading.RLock()
REPORTS_DIR = BASE_DIR / "reports"

# --- алертинг (F-ALR-01..05) -------------------------------------------------
# В десктоп-приложении алертинг и нативные OS-уведомления (toast) включены
# по умолчанию; переменные окружения TZ_ALERT_* переопределяют настройки
# (TZ_ALERT_ENABLED=0 / TZ_ALERT_TOAST=0 выключают их). Сетевые каналы
# (Telegram/Email/Webhook) подключаются, если заданы их секреты в ENV.
CONFIG = Config()
CONFIG.alerting_enabled = True
CONFIG.alert_toast_enabled = True
apply_alert_env(CONFIG)
ALERT_LOG = AlertLog(REPORTS_DIR / "alerts_log.jsonl")
ALERT_MANAGER = AlertManager(CONFIG, log=ALERT_LOG)

METRIC_LABELS = {
    "cpu_percent": "CPU, %",
    "memory_mb": "Память, МБ",
    "latency_p95_ms": "Latency p95, мс",
    "request_rate_rps": "Запросы, rps",
    "error_rate_pct": "Ошибки, %",
    "queue_size": "Очередь, шт.",
    "disk_io_mbs": "Диск I/O, МБ/с",
    "gc_pause_ms": "GC-паузы, мс",
    "thread_pool_busy_pct": "Занятость пула, %",
    "network_kb_s": "Сеть, КБ/с",
    "hour_sin": "Время суток (sin)",
    "hour_cos": "Время суток (cos)",
    "is_weekend": "Выходной",
}

QUALITY_IMAGES = [
    ("score_timeline", "Оценка аномальности во времени", "score_timeline.png"),
    ("roc_pr", "ROC- и PR-кривые", "roc_pr_curves.png"),
    ("confusion", "Матрица ошибок", "confusion_matrix.png"),
    ("distribution", "Распределение ошибок реконструкции", "score_distribution.png"),
    ("metric_timeline", "Ключевые метрики телеметрии", "metric_timeline.png"),
    ("training", "История обучения модели", "training_history.png"),
]


# --- журналирование (важно для оконного .exe без консоли) ------------------


def setup_logging() -> None:
    """Пишет журнал в файл, чтобы окно приложения не зависело от консоли."""
    global LOG_PATH
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
    log_dir = Path(base) / "AnomalyDetector" if base else Path.home() / ".anomaly_detector"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        LOG_PATH = log_dir / "app.log"
        handler = logging.FileHandler(LOG_PATH, encoding="utf-8")
    except OSError:
        LOG_PATH = None
        handler = logging.StreamHandler(stream=sys.stderr)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[handler],
        force=True,
    )
    # В оконной сборке PyInstaller sys.stdout/stderr могут быть None.
    if sys.stdout is None or sys.stderr is None:
        stream = open(LOG_PATH, "a", encoding="utf-8") if LOG_PATH else open(os.devnull, "w")
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream
    logging.getLogger("werkzeug").setLevel(logging.WARNING)


def log(message: str) -> None:
    print(message, flush=True)
    logging.getLogger("app").info(message)


# --- загрузка ONNX-модели ---------------------------------------------------


def default_model_paths() -> tuple[Path, Path]:
    """ONNX-модель по умолчанию: ``models/default/model.onnx`` (F-MSV-02).

    Старая раскладка ``models/model.onnx`` мигрируется в ``models/default/``
    и обновляет её, если корневые файлы новее (например, после переобучения).
    Если моделей нет вовсе, возвращаются пути старой раскладки — main()
    сообщит, что онлайн-обнаружение недоступно.
    """
    models_dir = MODELS_DIR
    ensure_default_model(models_dir, refresh=True)
    resolved = resolve_model(models_dir, None, kind="onnx")
    if resolved is not None:
        return resolved.path, resolved.meta_path
    return models_dir / "model.onnx", models_dir / "model_onnx.json"


def resolve_model_args(model: str | None, meta: str | None) -> tuple[Path, Path]:
    """Пути модели из CLI-аргументов с дефолтом F-MSV-02.

    Явный ``--model`` уважается; метаданные по умолчанию берутся рядом
    с выбранной моделью (``model_onnx.json``), иначе — дефолтные.
    """
    def_model, def_meta = default_model_paths()
    if model:
        model_path = Path(model)
        adjacent = model_path.with_name("model_onnx.json")
        meta_path = Path(meta) if meta else (adjacent if adjacent.exists() else def_meta)
    else:
        model_path = def_model
        meta_path = Path(meta) if meta else def_meta
    return model_path, meta_path


def load_onnx_model(model_path: Path, meta_path: Path) -> dict:
    import onnxruntime as ort

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    meta["session"] = session
    meta["input_name"] = session.get_inputs()[0].name
    meta["mean"] = np.asarray(meta["mean"], dtype=np.float64)
    meta["scale"] = np.asarray(meta["scale"], dtype=np.float64)
    return meta


def onnx_reconstruct(
    df: pd.DataFrame, batch_size: int = 512, model: dict | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """MSE реконструкции окна и вклад каждого признака в ошибку.

    Возвращает ``(scores, feature_errors)``: оценка аномальности для точки,
    в которой заканчивается окно, и средний квадрат ошибки по признакам.
    ``model`` (F-MSV-03) — модель конкретного сервиса; по умолчанию —
    глобальная default-модель приложения.
    """
    model = MODEL if model is None else model
    window = int(model["window"])
    arch = str(model.get("arch", "mlp"))
    n_features = len(ALL_FEATURES)
    values = df[ALL_FEATURES].to_numpy(dtype=np.float64)
    scores = np.full(len(df), np.nan)
    feature_errors = np.full((len(df), n_features), np.nan)
    n_windows = len(values) - window + 1
    if n_windows <= 0:
        return scores, feature_errors

    mean, scale = model["mean"], model["scale"]
    session, input_name = model["session"], model["input_name"]
    scaled = np.clip((values - mean) / scale, -8.0, 8.0).astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(
        scaled, (window, n_features)
    )[:, 0]
    if arch == "mlp":
        windows = windows.reshape(n_windows, window * n_features)

    out = np.empty(n_windows, dtype=np.float64)
    ferr = np.empty((n_windows, n_features), dtype=np.float64)
    for start in range(0, n_windows, batch_size):
        end = min(start + batch_size, n_windows)
        batch = np.ascontiguousarray(windows[start:end])
        recon = session.run(None, {input_name: batch})[0]
        if arch == "mlp":
            squared = (recon - batch).reshape(end - start, window, n_features) ** 2
        else:
            squared = (recon - batch) ** 2
        out[start:end] = squared.mean(axis=(1, 2))
        ferr[start:end] = squared.mean(axis=1)
    scores[window - 1 :] = out
    feature_errors[window - 1 :] = ferr
    return scores, feature_errors


def onnx_scores(df: pd.DataFrame, batch_size: int = 512) -> np.ndarray:
    """MSE реконструкции для окна, заканчивающегося в каждой точке ряда."""
    return onnx_reconstruct(df, batch_size)[0]


def top_features_labels(
    feature_errors: np.ndarray, names: list[str], top_k: int = 3
) -> list[str]:
    """Строка с признаками, сильнее всего исказившими окно (для объяснения)."""
    result: list[str] = []
    for row in feature_errors:
        finite = np.isfinite(row)
        if not finite.any():
            result.append("")
            continue
        values = np.where(finite, row, -np.inf)
        order = np.argsort(values)[::-1][:top_k]
        result.append(";".join(names[i] for i in order))
    return result


def select_threshold(
    scores: np.ndarray, labels: np.ndarray | None, quantile: float = 0.995
) -> tuple[float, str]:
    """Порог по F1 на размеченных точках либо по квантилю, если разметки нет."""
    mask = np.isfinite(scores)
    s = scores[mask]
    if len(s) == 0:
        return 0.0, "empty"
    if labels is None or labels.sum() == 0:
        return float(np.quantile(s, quantile)), "quantile"
    y = labels[mask]
    candidates = np.unique(np.quantile(s, np.linspace(0.50, 0.9999, 600)))
    best_f1, best_t = -1.0, float(candidates[-1])
    for threshold in candidates:
        pred = s >= threshold
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1 + 1e-12:
            best_f1, best_t = f1, float(threshold)
    return best_t, "auto"


# --- метрики без scikit-learn ----------------------------------------------


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray
) -> dict:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": _safe_div(2 * precision * recall, precision + recall),
        "accuracy": _safe_div(tp + tn, tp + fp + fn + tn),
    }


def event_spans(df: pd.DataFrame) -> list[dict]:
    events: list[dict] = []
    mask = df["is_anomaly"].to_numpy() == 1
    if not mask.any():
        return events
    if "anomaly_id" in df.columns and (df["anomaly_id"] > 0).any():
        for anomaly_id in pd.unique(df.loc[mask, "anomaly_id"]):
            part = df[(df["anomaly_id"] == anomaly_id) & mask]
            events.append(
                {
                    "start": part["timestamp"].min(),
                    "end": part["timestamp"].max(),
                    "type": str(part["anomaly_type"].iloc[0])
                    if "anomaly_type" in part
                    else "",
                }
            )
        return events
    starts = np.flatnonzero(mask & ~np.concatenate(([False], mask[:-1])))
    ends = np.flatnonzero(mask & ~np.concatenate((mask[1:], [False])))
    for s, e in zip(starts, ends):
        events.append(
            {
                "start": df["timestamp"].iloc[s],
                "end": df["timestamp"].iloc[e],
                "type": str(df["anomaly_type"].iloc[s])
                if "anomaly_type" in df
                else "",
            }
        )
    return events


def tolerance_mask(df: pd.DataFrame, window: int) -> np.ndarray:
    keep = np.ones(len(df), dtype=bool)
    for event in event_spans(df):
        tail = (df["timestamp"] > event["end"]) & (
            df["timestamp"] <= event["end"] + pd.Timedelta(minutes=window)
        )
        keep &= ~tail.to_numpy()
    return keep


def predicted_episodes(
    df: pd.DataFrame, gap_minutes: int = 5, min_points: int = 3
) -> list[dict]:
    part = df.dropna(subset=["score"])
    pred = part["is_anomaly_pred"].to_numpy() == 1
    if not pred.any():
        return []
    timestamps = part["timestamp"].to_numpy()
    change = np.flatnonzero(pred[1:] != pred[:-1]) + 1
    bounds = [0, *change.tolist(), len(pred)]
    episodes: list[dict] = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        if not pred[s]:
            continue
        start = pd.Timestamp(timestamps[s])
        end = pd.Timestamp(timestamps[e - 1])
        if episodes and (start - episodes[-1]["end"]) <= pd.Timedelta(minutes=gap_minutes):
            episodes[-1]["end"] = end
            episodes[-1]["points"] += int(e - s)
            episodes[-1]["max_score"] = max(
                episodes[-1]["max_score"], float(part["score"].iloc[s:e].max())
            )
        else:
            episodes.append(
                {
                    "start": start,
                    "end": end,
                    "points": int(e - s),
                    "max_score": float(part["score"].iloc[s:e].max()),
                }
            )
    return [episode for episode in episodes if episode["points"] >= min_points]


def event_metrics(df: pd.DataFrame, window: int) -> dict:
    events = event_spans(df)
    part = df.dropna(subset=["score"])
    detected = 0
    delays: list[float] = []
    for event in events:
        end_limit = event["end"] + pd.Timedelta(minutes=window)
        segment = part[
            (part["timestamp"] >= event["start"]) & (part["timestamp"] <= end_limit)
        ]
        hits = segment.index[segment["is_anomaly_pred"] == 1]
        if len(hits):
            detected += 1
            delays.append(
                (part.loc[hits[0], "timestamp"] - event["start"]).total_seconds() / 60.0
            )
    false_alarms = 0
    for episode in predicted_episodes(df):
        overlap = any(
            episode["start"] <= event["end"] + pd.Timedelta(minutes=window)
            and episode["end"] >= event["start"]
            for event in events
        )
        if not overlap:
            false_alarms += 1
    return {
        "total_events": len(events),
        "detected_events": detected,
        "detection_rate": _safe_div(detected, len(events)),
        "mean_delay_min": float(np.mean(delays)) if delays else None,
        "max_delay_min": float(np.max(delays)) if delays else None,
        "false_alarm_episodes": false_alarms,
    }


def _metrics(df: pd.DataFrame) -> dict:
    window = _summary_window()
    part = df
    if "split" in df.columns and (df["split"] == "test").any():
        part = df[df["split"] == "test"]
    part = part.dropna(subset=["score"])
    if part.empty:
        return {}
    if not STATE.get("labeled", True):
        return {
            "labeled": False,
            "points": int(len(part)),
            "predicted_anomalies": int(part["is_anomaly_pred"].sum()),
            "episodes": len(predicted_episodes(part)),
        }
    keep = tolerance_mask(part, window) if "is_anomaly" in part else np.ones(len(part), bool)
    y = part["is_anomaly"].to_numpy(dtype=np.int64)[keep]
    p = part["is_anomaly_pred"].to_numpy(dtype=np.int64)[keep]
    s = part["score"].to_numpy(dtype=np.float64)[keep]
    adjusted = classification_metrics(y, p, s)
    adjusted["points_evaluated"] = int(keep.sum())
    adjusted["points_excluded"] = int((~keep).sum())
    # FIX-019: строгие метрики по всем test-точкам (без допуска на хвост окна)
    y_all = part["is_anomaly"].to_numpy(dtype=np.int64)
    p_all = part["is_anomaly_pred"].to_numpy(dtype=np.int64)
    s_all = part["score"].to_numpy(dtype=np.float64)
    strict = classification_metrics(y_all, p_all, s_all)
    strict["points"] = int(len(part))
    events = event_metrics(part, window)
    return {
        **adjusted,
        "strict": strict,
        "labeled": True,
        "points": int(len(part)),
        "true_anomalies": int(part["is_anomaly"].sum()),
        "predicted_anomalies": int(part["is_anomaly_pred"].sum()),
        "false_positives": adjusted.get("fp", 0),
        "detected_events": events["detected_events"],
        "total_events": events["total_events"],
        "false_alarm_episodes": events["false_alarm_episodes"],
    }


# --- данные и API -----------------------------------------------------------


def prepare_telemetry(df: pd.DataFrame, summary: dict, labeled: bool) -> pd.DataFrame:
    """Приводит столбцы к стандартному виду и при необходимости считает оценки.

    Если в CSV уже есть столбец ``score`` (результаты обнаружения), он
    используется как есть. Иначе оценки вычисляются ONNX-моделью, порог
    подбирается по F1 на разметке либо по квантилю, если разметки нет.
    """
    df = df.sort_values("timestamp", kind="stable")
    # мультисервисные данные: уникальность по (timestamp, service), как в ingestion
    dedup = ["timestamp", "service"] if "service" in df.columns else ["timestamp"]
    df = df.drop_duplicates(dedup).reset_index(drop=True)
    if "is_anomaly" not in df.columns:
        df["is_anomaly"] = 0
    if "anomaly_type" not in df.columns:
        df["anomaly_type"] = ""
    if "anomaly_id" not in df.columns:
        df["anomaly_id"] = -1
    if "service" not in df.columns:
        df["service"] = "service-1"
    if "top_features" not in df.columns:
        df["top_features"] = ""

    if "score" not in df.columns:
        if not MODEL:
            raise ValueError("В CSV нет оценок аномальности, а ONNX-модель не загружена.")
        df = add_time_features(df)
        scores, feature_errors = onnx_reconstruct(df)
        df["score"] = scores
        df["top_features"] = top_features_labels(
            feature_errors[:, : len(FEATURES)], FEATURES
        )
        labels = df["is_anomaly"].to_numpy(dtype=np.int64) if labeled else None
        threshold, method = select_threshold(scores, labels)
        stored_threshold = summary.get("threshold")
        if stored_threshold is not None:
            try:
                stored_threshold = float(stored_threshold)
            except (TypeError, ValueError):
                stored_threshold = None
        if stored_threshold is not None and np.isfinite(stored_threshold):
            threshold = stored_threshold
            method = str(summary.get("threshold_method", "manual"))
        df["threshold"] = threshold
        df["is_anomaly_pred"] = (
            np.isfinite(df["score"]) & (df["score"] >= threshold)
        ).astype(int)
        summary.setdefault("threshold", threshold)
        summary.setdefault("threshold_method", method)
        summary.setdefault("window", int(MODEL["window"]))
        summary.setdefault("model_arch", MODEL.get("arch", "mlp"))
    else:
        df["score"] = pd.to_numeric(df["score"], errors="coerce")
        if "is_anomaly_pred" not in df.columns:
            try:
                threshold = float(summary.get("threshold"))
            except (TypeError, ValueError):
                threshold = None
            if threshold is None and "threshold" in df.columns:
                values = pd.to_numeric(df["threshold"], errors="coerce").dropna()
                threshold = float(values.iloc[0]) if len(values) else None
            df["is_anomaly_pred"] = (
                np.isfinite(df["score"]) & (df["score"] >= threshold)
            ).astype(int) if threshold is not None else 0

    if "is_anomaly_pred" not in df.columns:
        df["is_anomaly_pred"] = 0
    if "threshold" not in df.columns:
        df["threshold"] = summary.get("threshold", 0.0)
    return df


def _summary_window(summary: dict | None = None) -> int:
    with STATE_LOCK:
        data = STATE.get("summary") if summary is None else summary
    try:
        window = int((data or {}).get("window", MODEL.get("window", 30)))
    except (TypeError, ValueError):
        window = 30
    return max(window, 1)


def _threshold() -> float | None:
    summary = STATE.get("summary") or {}
    value = summary.get("threshold")
    if value is None:
        df = _state_df()
        if df is not None and "threshold" in df.columns:
                values = pd.to_numeric(df["threshold"], errors="coerce").dropna()
                if len(values):
                    value = float(values.iloc[0])
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _state_df() -> pd.DataFrame | None:
    """Снимок текущего DataFrame под блокировкой (защита от гонок STATE)."""
    with STATE_LOCK:
        df = STATE.get("df")
        return None if df is None else df


def load_data(path: str | Path) -> None:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    labeled = "is_anomaly" in df.columns
    summary: dict = {}
    summary_path = Path(path).parent / "summary.json"
    if summary_path.exists():
        try:
            with open(summary_path, encoding="utf-8") as f:
                summary = json.load(f)
        except (OSError, json.JSONDecodeError):
            summary = {}
    df = prepare_telemetry(df, summary, labeled)
    with STATE_LOCK:
        STATE["df"] = df
        STATE["summary"] = summary
        STATE["labeled"] = labeled
        STATE["source"] = Path(path).name
        STATE["metrics"] = [
            {"key": name, "label": METRIC_LABELS.get(name, name)} for name in FEATURES
        ]


def _downsample(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    if len(df) <= limit:
        return df
    step = max(1, len(df) // limit)
    base = df.iloc[::step]
    hot = df[(df["is_anomaly_pred"] == 1) | (df["is_anomaly"] == 1)]
    return (
        pd.concat([base, hot])
        .drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
    )


@app.get("/")
def index():
    return render_template(
        "index.html",
        metrics=STATE.get("metrics", []),
        feature_labels=METRIC_LABELS,
        app_version=APP_VERSION,
    )


@app.get("/api/health")
def api_health():
    return jsonify(
        {
            "status": "ok",
            "app": "anomaly-detector",
            "version": APP_VERSION,
            "data_loaded": STATE.get("df") is not None,
            "model_available": bool(MODEL),
            "labeled": bool(STATE.get("labeled", False)),
            "source": STATE.get("source", ""),
        }
    )


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Файл слишком большой (максимум 64 МБ)"}), 413


def _request_service() -> str | None:
    """F-MSV-04: фильтр по сервису из query-параметра ``service``.

    Пустое значение или ``all`` — без фильтрации (все сервисы).
    """
    value = (request.args.get("service") or "").strip()
    return None if value in ("", "all") else value


def _filter_service(df: pd.DataFrame, service: str | None) -> pd.DataFrame:
    """Строки указанного сервиса; без фильтра/столбца service — весь df."""
    if service is None or "service" not in df.columns:
        return df
    return df[df["service"].astype(str) == service]


@app.get("/api/services")
def api_services():
    """F-MSV-04: сервисы в загруженных данных + реестр моделей для селектора."""
    registry = [item["service"] for item in list_services(MODELS_DIR)]
    df = _state_df()
    if df is None or "service" not in df.columns:
        return jsonify({"loaded": df is not None, "services": [], "registry": registry})
    services = [
        {
            "name": str(name),
            "points": int(len(part)),
            "predicted_anomalies": int(part["is_anomaly_pred"].sum())
            if "is_anomaly_pred" in part.columns
            else 0,
        }
        for name, part in df.groupby(df["service"].astype(str), sort=True)
    ]
    return jsonify({"loaded": True, "services": services, "registry": registry})


@app.get("/api/summary")
def api_summary():
    df = _state_df()
    if df is None:
        return jsonify({"loaded": False, "app": "anomaly-detector", "version": APP_VERSION})
    service = _request_service()
    df = _filter_service(df, service)
    summary = STATE.get("summary", {})
    return jsonify(
        {
            **(_metrics(df) or {"points": int(len(df))}),
            "loaded": True,
            "labeled": bool(STATE.get("labeled", False)),
            "source": STATE.get("source", ""),
            "threshold": _threshold(),
            "threshold_method": summary.get("threshold_method"),
            "model_arch": summary.get("model_arch"),
            "window": _summary_window(),
            "period": None
            if df.empty
            else [
                df["timestamp"].min().isoformat(),
                df["timestamp"].max().isoformat(),
            ],
            "service": service
            if service is not None
            else (str(df["service"].iloc[0]) if "service" in df else ""),
            "service_filter": service,
        }
    )


@app.get("/api/series")
def api_series():
    df = _state_df()
    if df is None:
        return jsonify({"loaded": False, "points": [], "threshold": None})
    service = _request_service()
    df = _filter_service(df, service)
    metric = request.args.get("metric", "cpu_percent")
    if metric not in FEATURES:
        metric = "cpu_percent"
    range_key = request.args.get("range", "all")
    part = df
    start = request.args.get("start")
    end = request.args.get("end")
    if start and end:
        try:
            start_ts = pd.to_datetime(start)
            end_ts = pd.to_datetime(end)
            part = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)]
        except (TypeError, ValueError):
            part = df
    elif range_key in ("24h", "72h"):
        hours = 24 if range_key == "24h" else 72
        cutoff = df["timestamp"].max() - pd.Timedelta(hours=hours)
        part = df[df["timestamp"] >= cutoff]
    limit = min(max(int(request.args.get("limit", 1500)), 100), 5000)
    part = _downsample(part, limit)
    points = [
        {
            "t": row.timestamp.isoformat(),
            "v": None
            if pd.isna(getattr(row, metric))
            else round(float(getattr(row, metric)), 3),
            "s": None if pd.isna(row.score) else float(row.score),
            "p": int(row.is_anomaly_pred),
            "y": int(row.is_anomaly),
        }
        for row in part.itertuples(index=False)
    ]
    return jsonify(
        {
            "loaded": True,
            "metric": metric,
            "label": METRIC_LABELS.get(metric, metric),
            "range": range_key,
            "service": service,
            "points": points,
            "threshold": _threshold(),
        }
    )


@app.get("/api/anomalies")
def api_anomalies():
    df = _state_df()
    if df is None:
        return jsonify({"loaded": False, "events": [], "total": 0})
    service = _request_service()
    df = _filter_service(df, service)
    episodes = predicted_episodes(df, gap_minutes=5, min_points=3)
    events: list[dict] = []
    for episode in episodes:
        window = df[
            (df["timestamp"] >= episode["start"])
            & (df["timestamp"] <= episode["end"])
        ]
        true_types = window.loc[window["is_anomaly"] == 1, "anomaly_type"]
        type_str = str(true_types.mode().iloc[0]) if len(true_types) else ""
        top_features = ""
        if "top_features" in window.columns:
            non_empty = window["top_features"].dropna().astype(str)
            non_empty = non_empty[non_empty.str.strip() != ""]
            if len(non_empty):
                top_features = str(non_empty.mode().iloc[0])
        scores = window["score"]
        max_t = (
            window.loc[scores.idxmax(), "timestamp"]
            if scores.notna().any()
            else episode["end"]
        )
        events.append(
            {
                "start": episode["start"].isoformat(),
                "end": episode["end"].isoformat(),
                "duration_min": round(
                    (episode["end"] - episode["start"]).total_seconds() / 60.0, 1
                ),
                "max_score": round(float(episode["max_score"]), 6),
                "max_score_t": max_t.isoformat(),
                "points": int(episode["points"]),
                "true_type": type_str,
                "top_features": top_features,
                "confirmed": bool(type_str) if STATE.get("labeled") else None,
            }
        )
    events.sort(key=lambda item: item["max_score"], reverse=True)
    return jsonify(
        {"loaded": True, "events": events[:100], "total": len(events), "service": service}
    )


@app.get("/api/explain")
def api_explain():
    """F-INT-03: объяснение точки (ONNX): heatmap, counterfactual, recon."""
    df = _state_df()
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 400
    service = _request_service()
    if service is not None:
        try:
            normalize_service(service)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    df = _filter_service(df, service)
    stamp = request.args.get("t") or request.args.get("timestamp")
    if not stamp:
        return jsonify({"error": "Укажите параметр t — ISO-время точки"}), 400
    try:
        ts = pd.to_datetime(stamp)
    except (TypeError, ValueError):
        return jsonify({"error": f"Некорректное время: {stamp}"}), 400
    mask = (df["timestamp"] == ts).to_numpy()
    if not mask.any():
        return jsonify({"error": f"Точка {stamp} не найдена в данных"}), 404
    # позиционный индекс: после фильтра по сервису метки df не сплошные
    end_index = int(mask.argmax())
    try:
        top_k = int(request.args.get("top_k", 3))
    except (TypeError, ValueError):
        top_k = 3
    top_k = min(max(top_k, 1), len(FEATURES))
    try:
        model, fallback = _get_onnx_service_model(service)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    window = int(model.get("window", 30))
    if end_index < window - 1:
        return jsonify(
            {"error": f"Точка слишком ранняя: окно модели — {window} точек"}
        ), 400
    if any(name not in df.columns for name in ALL_FEATURES):
        df = add_time_features(df)
    explanation = explain_point(
        df,
        onnx_predictor(model),
        end_index=end_index,
        window=window,
        mean=np.asarray(model["mean"], dtype=np.float64),
        scale=np.asarray(model["scale"], dtype=np.float64),
        top_k=top_k,
    )
    return jsonify(
        {
            **explanation,
            "service": service,
            "model_service": DEFAULT_SERVICE if fallback else (service or DEFAULT_SERVICE),
            "fallback": bool(fallback),
        }
    )


def _get_onnx_service_model(service: str | None) -> tuple[dict, bool]:
    """ONNX-модель сервиса с fallback на default (F-MSV-02/03).

    Возвращает ``(модель, fallback)``. ``ValueError`` — небезопасное имя
    сервиса; ``FileNotFoundError`` — модели нет (default не загружена).
    """
    name = normalize_service(service)
    if name != DEFAULT_SERVICE:
        paths = service_paths(MODELS_DIR, name)
        if paths.has_onnx:
            with _SERVICE_ONNX_LOCK:
                model = _SERVICE_ONNX.get(name)
                if model is None:
                    model = load_onnx_model(paths.onnx, paths.onnx_meta)
                    _SERVICE_ONNX[name] = model
            return model, False
        # своей модели нет → fallback на default (F-MSV-02)
    if not MODEL:
        raise FileNotFoundError("ONNX-модель не загружена")
    return MODEL, name != DEFAULT_SERVICE


@app.post("/api/detect")
def api_detect():
    payload = request.get_json(silent=True) or {}
    rows = payload.get("rows") or payload.get("data")
    if not isinstance(rows, list) or not rows:
        return jsonify({"error": "Ожидается JSON вида {\"rows\": [...]}"}), 400
    # F-MSV-03: параметр service → роутинг на ONNX-модель сервиса.
    service = payload.get("service") or request.args.get("service")
    try:
        service_name = normalize_service(service)
        model, fallback = _get_onnx_service_model(service_name)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    window = int(model.get("window", 30))
    try:
        df = pd.DataFrame(rows)
        missing = {"timestamp", *FEATURES} - set(df.columns)
        if missing:
            return jsonify({"error": "Нет столбцов: " + ", ".join(sorted(missing))}), 400
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp", kind="stable")
        dedup = ["timestamp", "service"] if "service" in df.columns else ["timestamp"]
        df = df.drop_duplicates(dedup).reset_index(drop=True)
        if len(df) < window:
            return (
                jsonify(
                    {
                        "error": (
                            f"Нужно не менее {window} последовательных точек, "
                            f"получено {len(df)}"
                        )
                    }
                ),
                400,
            )
        df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
        df[FEATURES] = df[FEATURES].ffill().bfill()
        df = add_time_features(df)
        if model is MODEL:
            # default-модель: вызов без доп. аргументов (совместимость).
            scores, feature_errors = onnx_reconstruct(df)
        else:
            scores, feature_errors = onnx_reconstruct(df, model=model)
        top = top_features_labels(feature_errors[:, : len(FEATURES)], FEATURES)
    except Exception as exc:  # noqa: BLE001 - показываем причину клиенту
        return jsonify({"error": f"Не удалось обработать данные: {exc}"}), 400

    threshold = _threshold()
    points = []
    for i, row in enumerate(df.itertuples(index=False)):
        score = None if not np.isfinite(scores[i]) else float(scores[i])
        points.append(
            {
                "t": row.timestamp.isoformat(),
                "s": score,
                "p": int(
                    score is not None
                    and threshold is not None
                    and score >= threshold
                ),
                "f": top[i],
            }
        )
    alerts = _dispatch_point_alerts(df, points, threshold, service=service_name)
    return jsonify(
        {
            "points": points,
            "threshold": threshold,
            "window": window,
            "features": FEATURES,
            "alerts": alerts,
            "service": service_name,
            "model_service": DEFAULT_SERVICE if fallback else service_name,
            "fallback": fallback,
        }
    )


# ---------------------------------------------------------------------------
# Алертинг: настройки, тестовая отправка и журнал (F-ALR-04/05)
# ---------------------------------------------------------------------------


def _alert_from_row(row, threshold: float | None, message: str = "") -> dict:
    """Собрать событие алерта из строки DataFrame (как в web/app.py)."""
    service = row.get("service") if hasattr(row, "get") else None
    if service is None or (isinstance(service, float) and not np.isfinite(service)):
        service = "default"
    service = str(service).strip() or "default"
    anomaly_type = row.get("anomaly_type") if hasattr(row, "get") else None
    if anomaly_type is None or (
        isinstance(anomaly_type, float) and not np.isfinite(anomaly_type)
    ):
        anomaly_type = "reconstruction"
    anomaly_type = str(anomaly_type).strip() or "reconstruction"
    top = row.get("top_features") if hasattr(row, "get") else ""
    top_features = [name for name in str(top or "").split(";") if name]
    score = row.get("score") if hasattr(row, "get") else None
    return {
        "service": service,
        "anomaly_type": anomaly_type,
        "timestamp": str(row.get("timestamp", "")),
        "score": None if score is None or not np.isfinite(score) else float(score),
        "threshold": threshold,
        "top_features": top_features,
        "message": message,
        "source": "detect",
    }


def _dispatch_point_alerts(
    df: pd.DataFrame,
    points: list[dict],
    threshold: float | None,
    service: str | None = None,
) -> dict:
    """Алерты по последней точке каждого аномального эпизода (F-ALR-05).

    ``service`` (F-MSV-03) — сервис из параметра запроса: подставляется
    в событие, если в строках телеметрии столбца service нет.

    В десктоп-приложении событие уходит в нативный toast-канал ОС и в
    сетевые каналы, если они настроены; cooldown и маршрутизация — общие
    с веб-версией (src/alerting).
    """
    summary = {"dispatched": 0, "sent": 0, "suppressed": 0, "failed": 0, "skipped": 0}
    if not points:
        return summary
    episode_ends = [
        i
        for i, point in enumerate(points)
        if point.get("p") and (i == len(points) - 1 or not points[i + 1].get("p"))
    ]
    for index in episode_ends:
        if index >= len(df):
            summary["skipped"] += 1
            continue
        alert = _alert_from_row(
            df.iloc[index],
            threshold,
            message="Онлайн-детекция: ошибка реконструкции превысила порог",
        )
        if service is not None and "service" not in df.columns:
            alert["service"] = service
        # В онлайн-режиме df не содержит столбцов score/top_features —
        # берём их из рассчитанной точки детекции.
        if alert["score"] is None:
            alert["score"] = points[index].get("s")
        if not alert["top_features"]:
            raw = points[index].get("f") or ""
            if isinstance(raw, (list, tuple)):
                alert["top_features"] = list(raw)
            else:
                alert["top_features"] = [name for name in str(raw).split(";") if name]
        delivery = ALERT_MANAGER.dispatch(alert)
        summary["dispatched"] += 1
        if delivery.suppressed:
            summary["suppressed"] += 1
        elif delivery.ok:
            summary["sent"] += 1
        else:
            summary["failed"] += 1
    return summary


@app.get("/api/alerts")
def api_alerts():
    """Настройки алертинга, cooldown и журнал отправок (карточка «Алерты»)."""
    try:
        limit = int(request.args.get("limit", 100))
    except (TypeError, ValueError):
        limit = 100
    snapshot = ALERT_MANAGER.snapshot()
    return jsonify(
        {
            **snapshot,
            "log": ALERT_LOG.entries(limit=max(1, min(limit, 1000))),
            "stats": ALERT_LOG.stats(),
            "secrets_from_env": "TZ_ALERT_*",
        }
    )


@app.post("/api/alerts/config")
def api_alerts_config():
    """Сохранить настройки алертинга из дашборда."""
    payload = request.get_json(silent=True) or {}
    if "enabled" in payload:
        CONFIG.alerting_enabled = bool(payload["enabled"])
    if "cooldown_minutes" in payload:
        try:
            minutes = int(payload["cooldown_minutes"])
        except (TypeError, ValueError):
            return jsonify({"error": "cooldown_minutes должен быть целым числом"}), 400
        if not 0 <= minutes <= 24 * 60:
            return jsonify({"error": "cooldown_minutes должен быть в диапазоне 0..1440"}), 400
        CONFIG.alert_cooldown_minutes = minutes
        ALERT_MANAGER.cooldown.ttl_seconds = float(minutes) * 60.0
    if "routes" in payload:
        routes = payload["routes"]
        if not isinstance(routes, list):
            return jsonify({"error": "routes должен быть массивом правил"}), 400
        try:
            router = Router.from_list(routes)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        CONFIG.alert_routes = tuple(routes)
        ALERT_MANAGER.router = router
    ALERT_MANAGER.channels = build_channels(CONFIG)
    return jsonify(ALERT_MANAGER.snapshot())


@app.post("/api/alerts/test")
def api_alerts_test():
    """Тестовое уведомление во все каналы, включая нативный toast ОС."""
    alert = {
        "service": "desktop",
        "anomaly_type": "test",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "score": 0.0,
        "threshold": _threshold(),
        "top_features": [],
        "message": "Тестовое уведомление из десктоп-приложения",
        "test": True,
        "source": "test",
    }
    delivery = ALERT_MANAGER.dispatch(alert, force=True)
    return jsonify(delivery.as_dict())


@app.post("/api/alerts/clear")
def api_alerts_clear():
    """Очистить журнал уведомлений."""
    ALERT_LOG.clear()
    return jsonify({"ok": True, "stats": ALERT_LOG.stats()})


@app.post("/api/load")
def api_load():
    """Загружает CSV с телеметрией пользователя и анализирует его моделью.

    Принимает multipart-форму с полем ``file``. Обязательные столбцы:
    ``timestamp`` и признаки телеметрии. Разметка ``is_anomaly`` необязательна:
    без неё порог подбирается по квантилю, метрики качества не рассчитываются.
    """
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"error": "Выберите CSV-файл"}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Ожидается файл .csv"}), 400
    try:
        df = pd.read_csv(file)
    except Exception as exc:  # noqa: BLE001 - причина нужна пользователю
        return jsonify({"error": f"Не удалось прочитать CSV: {exc}"}), 400
    if "timestamp" not in df.columns:
        return jsonify({"error": "В CSV нет столбца timestamp"}), 400
    missing = set(FEATURES) - set(df.columns)
    if missing:
        return jsonify({"error": "Нет столбцов: " + ", ".join(sorted(missing))}), 400
    if "score" not in df.columns and not MODEL:
        return jsonify({"error": "ONNX-модель не загружена"}), 503

    labeled = "is_anomaly" in df.columns
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    present = [name for name in FEATURES if name in df.columns]
    df[present] = df[present].apply(pd.to_numeric, errors="coerce")
    na_before = int(df[present].isna().sum().sum())
    df[present] = df[present].ffill().bfill()
    warnings_list: list[str] = []
    if na_before:
        warnings_list.append(f"Заполнено пропусков: {na_before} (ffill/bfill)")
    diffs = df["timestamp"].sort_values().diff().dropna()
    if len(diffs) and diffs.median() != pd.Timedelta(minutes=1):
        warnings_list.append("Шаг времени отличается от 1 минуты; оценки могут быть неточными")
    if labeled:
        df["is_anomaly"] = (
            pd.to_numeric(df["is_anomaly"], errors="coerce").fillna(0).astype(int)
        )
    window = int(MODEL.get("window", 30)) if MODEL else 30
    if len(df) < window:
        return jsonify(
            {"error": f"Слишком мало строк: нужно не менее {window} последовательных точек"}
        ), 400

    summary: dict = {}
    try:
        df = prepare_telemetry(df, summary, labeled)
    except Exception as exc:  # noqa: BLE001 - причина нужна пользователю
        return jsonify({"error": f"Не удалось проанализировать данные: {exc}"}), 400
    with STATE_LOCK:
        STATE["df"] = df
        STATE["summary"] = summary
        STATE["labeled"] = labeled
        STATE["source"] = file.filename
        STATE["metrics"] = [
            {"key": name, "label": METRIC_LABELS.get(name, name)} for name in FEATURES
        ]
    log(f"Загружены данные: {file.filename} ({len(df)} точек)")
    return jsonify(
        {
            "points": int(len(df)),
            "labeled": labeled,
            "source": file.filename,
            "threshold": summary.get("threshold"),
            "predicted_anomalies": int(df["is_anomaly_pred"].sum()),
            "warnings": warnings_list,
        }
    )


@app.get("/api/quality")
def api_quality():
    """Метрики и графики, сформированные скриптом evaluate.py."""
    metrics_path = REPORTS_DIR / "metrics.json"
    if not metrics_path.exists():
        return jsonify(
            {
                "available": False,
                "reason": "Отчёт ещё не сформирован. Выполните python evaluate.py.",
            }
        )
    try:
        with open(metrics_path, encoding="utf-8") as handle:
            metrics = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return jsonify({"available": False, "reason": f"Не удалось прочитать metrics.json: {exc}"})

    images = [
        {"key": key, "title": title, "url": f"/reports/{filename}"}
        for key, title, filename in QUALITY_IMAGES
        if (REPORTS_DIR / filename).exists()
    ]
    return jsonify(
        {
            "available": True,
            "metrics": metrics,
            "images": images,
            "report_url": "/reports/report.md"
            if (REPORTS_DIR / "report.md").exists()
            else None,
        }
    )


@app.get("/api/sample")
def api_sample():
    """Возвращает последние точки текущего ряда для онлайн-проверки."""
    df = _state_df()
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 400
    try:
        n = int(request.args.get("n", 60))
    except (TypeError, ValueError):
        n = 60
    service = _request_service()
    df = _filter_service(df, service)
    if df.empty:
        return jsonify({"error": f"Нет данных для сервиса «{service}»"}), 400
    window = _summary_window()
    n = min(max(n, window), 500)
    part = df.tail(n)
    rows = []
    for row in part[["timestamp", *FEATURES]].itertuples(index=False):
        item = {"timestamp": row.timestamp.strftime("%Y-%m-%dT%H:%M:%S")}
        for name in FEATURES:
            value = getattr(row, name)
            item[name] = None if pd.isna(value) else float(value)
        rows.append(item)
    return jsonify({"rows": rows, "window": window, "service": service})


@app.post("/api/threshold")
def api_threshold():
    """Изменяет порог аномальности и пересчитывает срабатывания."""
    df = _state_df()
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 500
    payload = request.get_json(silent=True) or {}
    try:
        value = float(payload.get("value"))
    except (TypeError, ValueError):
        return jsonify({"error": "Укажите числовой порог"}), 400
    if not np.isfinite(value) or value < 0:
        return jsonify({"error": "Порог должен быть неотрицательным числом"}), 400
    with STATE_LOCK:
        summary = STATE.setdefault("summary", {})
        summary["threshold"] = value
        summary["threshold_method"] = "manual"
        df = df.copy()
        df["threshold"] = value
        df["is_anomaly_pred"] = (
            np.isfinite(df["score"]) & (df["score"] >= value)
        ).astype(int)
        STATE["df"] = df
    return jsonify(
        {
            "threshold": value,
            "predicted_anomalies": int(df["is_anomaly_pred"].sum()),
        }
    )


def _csv_safe(value):
    """Нейтрализует формульные префиксы CSV-инъекций (=, +, -, @) в строковых ячейках."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


@app.get("/api/export")
def api_export():
    """Отдаёт текущие результаты обнаружения в формате CSV."""
    df = _state_df()
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 500
    df = _filter_service(df, _request_service())
    columns = [
        column
        for column in (
            "timestamp",
            "service",
            *FEATURES,
            *TIME_FEATURES,
            "score",
            "is_anomaly",
            "is_anomaly_pred",
            "threshold",
            "split",
            "anomaly_type",
            "anomaly_id",
            "top_features",
        )
        if column in df.columns
    ]
    out = df[columns].copy()
    for col in ("service", "anomaly_type", "top_features"):
        if col in out.columns:
            out[col] = out[col].map(_csv_safe)
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    stem = Path(str(STATE.get("source", "data.csv"))).stem
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="detections_{stem}.csv"'},
    )


@app.get("/reports/<path:filename>")
def report_file(filename: str):
    """Отдаёт графики и файлы отчёта из каталога reports."""
    allowed = {".png", ".jpg", ".jpeg", ".svg", ".md", ".json", ".csv"}
    if Path(filename).suffix.lower() not in allowed:
        abort(404)
    target = (REPORTS_DIR / filename).resolve()
    if REPORTS_DIR.resolve() not in target.parents and target.parent != REPORTS_DIR.resolve():
        abort(404)
    return send_from_directory(REPORTS_DIR, filename)


# --- запуск -----------------------------------------------------------------


def _free_port(preferred: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def _open_browser_later(url: str, delay: float = 1.2) -> None:
    threading.Timer(delay, lambda: webbrowser.open(url)).start()


def main() -> None:
    parser = argparse.ArgumentParser(description="Настольный дашборд аномалий (ONNX)")
    parser.add_argument(
        "--data",
        default=None,
        help="CSV с результатами обнаружения или сырой телеметрией",
    )
    parser.add_argument(
        "--model", default=None,
        help="ONNX-модель (по умолчанию models/default/model.onnx, F-MSV-02)",
    )
    parser.add_argument(
        "--meta", default=None,
        help="метаданные ONNX (по умолчанию рядом с выбранной моделью)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--no-browser", action="store_true", help="не открывать браузер")
    args = parser.parse_args()

    global MODEL
    setup_logging()
    model_path, meta_path = resolve_model_args(args.model, args.meta)
    if model_path.exists() and meta_path.exists():
        try:
            MODEL = load_onnx_model(model_path, meta_path)
            log(f"ONNX-модель: {model_path.name} (окно {MODEL['window']} мин)")
        except ImportError as exc:
            log(f"ВНИМАНИЕ: {exc}")
            log("Онлайн-обнаружение недоступно. Установите зависимость командой:")
            log("    python -m pip install onnxruntime")
        except Exception as exc:  # noqa: BLE001 - не валим приложение из-за модели
            log(f"ВНИМАНИЕ: не удалось загрузить ONNX-модель: {exc}")
    else:
        log("Внимание: ONNX-модель не найдена, онлайн-обнаружение недоступно.")

    if args.data:
        data_path = Path(args.data)
        if not data_path.exists():
            raise SystemExit(f"Файл данных не найден: {data_path}")
    else:
        data_path = next(
            (
                candidate
                for candidate in (
                    BASE_DIR / "reports" / "detections.csv",
                    BASE_DIR / "data" / "telemetry.csv",
                )
                if candidate.exists()
            ),
            None,
        )
    if data_path is not None:
        try:
            load_data(data_path)
            log(f"Данные: {data_path} ({len(STATE['df'])} точек)")
        except (ValueError, OSError) as exc:
            log(f"Данные не загружены: {exc}")
    else:
        log("Данные не загружены: загрузите CSV в дашборде.")

    channels = ", ".join(c.name for c in ALERT_MANAGER.channels) or "нет"
    log(f"Алертинг: {'включён' if CONFIG.alerting_enabled else 'выключен'}; каналы: {channels}")

    port = _free_port(args.port)
    url = f"http://{args.host}:{port}"
    log(f"Дашборд запущен: {url}")
    log("Для остановки закройте это окно.")
    if not args.no_browser:
        _open_browser_later(url)
    app.run(host=args.host, port=port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
