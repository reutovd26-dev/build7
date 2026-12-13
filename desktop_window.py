#!/usr/bin/env python3
"""Нативное десктопное приложение: отдельное окно с дашбордом аномалий.

Интерфейс открывается в собственном окне системы (pywebview / WebView2),
с меню «Файл / Вид / Справка» — браузер не нужен. Вся функциональность
дашборда (графики, KPI, таблица событий, загрузка CSV, онлайн-обнаружение
через ONNX Runtime) работает внутри окна: Flask-бэкенд из ``desktop_app.py``
запускается в фоновом потоке на локальном порту.

Запуск:
    python desktop_window.py                 # окно приложения
    python desktop_window.py --browser       # запасной режим: в браузере
    python desktop_window.py --data reports/detections.csv --port 5000

Если pywebview не установлен или оконный режим недоступен (например, нет
WebView2 Runtime), приложение автоматически переключается на браузер.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import threading
import time
from pathlib import Path

import desktop_app as backend

BASE_DIR = backend.BASE_DIR
APP_TITLE = "Обнаружение аномалий в телеметрии"


# --- инициализация бэкенда (модель + данные), как в desktop_app.main() ------


def init_backend(args: argparse.Namespace) -> None:
    backend.setup_logging()
    model_path, meta_path = backend.resolve_model_args(args.model, args.meta)
    if model_path.exists() and meta_path.exists():
        try:
            backend.MODEL = backend.load_onnx_model(model_path, meta_path)
            backend.log(f"ONNX-модель: {model_path.name} (окно {backend.MODEL['window']} мин)")
        except ImportError as exc:
            backend.log(f"ВНИМАНИЕ: {exc}")
            backend.log("Онлайн-обнаружение недоступно. Установите onnxruntime.")
        except Exception as exc:  # noqa: BLE001 - не валим приложение из-за модели
            backend.log(f"ВНИМАНИЕ: не удалось загрузить ONNX-модель: {exc}")
    else:
        backend.log("Внимание: ONNX-модель не найдена, онлайн-обнаружение недоступно.")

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
            backend.load_data(data_path)
            backend.log(f"Данные: {data_path} ({len(backend.STATE['df'])} точек)")
        except (ValueError, OSError) as exc:
            backend.log(f"Данные не загружены: {exc}")
    else:
        backend.log("Данные не загружены: откройте CSV через меню «Файл → Открыть CSV…».")


def start_server(host: str, port: int) -> str:
    """Запускает Flask в фоновом потоке и ждёт готовности порта."""
    port = backend._free_port(port)
    url = f"http://{host}:{port}"

    def serve() -> None:
        backend.app.run(
            host=host, port=port, debug=False, use_reloader=False, threaded=True
        )

    thread = threading.Thread(target=serve, daemon=True, name="flask-backend")
    thread.start()

    deadline = time.time() + 20.0
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                break
        except OSError:
            time.sleep(0.1)
    else:
        raise RuntimeError("Не удалось запустить внутренний веб-сервер приложения")
    backend.log(f"Внутренний сервер приложения: {url}")
    return url


# --- запасной режим: браузер -------------------------------------------------


def run_browser_mode(url: str, open_browser: bool) -> None:
    backend.log(f"Дашборд запущен: {url}")
    backend.log("Для остановки закройте это окно или нажмите Ctrl+C.")
    if open_browser:
        backend._open_browser_later(url)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


# --- основной режим: нативное окно -------------------------------------------


def run_window_mode(url: str) -> bool:
    """Открывает нативное окно. True — окно отработало и закрыто пользователем,
    False — оконный режим недоступен, нужен запасной (браузер)."""
    try:
        import webview
        from webview.menu import Menu, MenuAction, MenuSeparator
    except ImportError:
        backend.log("pywebview не установлен — открываю в браузере.")
        backend.log("Оконный режим включается командой: python -m pip install pywebview")
        return False
    try:  # pywebview 4.x: секции меню; в 5.x/6.x Menu сам имеет заголовок
        from webview.menu import MenuSection
    except ImportError:
        MenuSection = None

    window = webview.create_window(
        APP_TITLE,
        url,
        width=1440,
        height=920,
        min_size=(1080, 680),
        background_color="#f1f5f9",
        text_select=True,
    )

    def js_alert(message: str) -> None:
        try:
            window.evaluate_js(f"alert({json.dumps(message, ensure_ascii=False)})")
        except Exception:  # noqa: BLE001
            backend.log(message)

    def open_csv() -> None:
        paths = window.create_file_dialog(
            webview.OPEN_DIALOG, allow_multiple=False, file_types=("CSV (*.csv)",)
        )
        if not paths:
            return
        path = paths[0] if isinstance(paths, (list, tuple)) else paths
        try:
            backend.load_data(path)
            backend.log(f"Данные: {path} ({len(backend.STATE['df'])} точек)")
            window.evaluate_js("location.reload()")
        except Exception as exc:  # noqa: BLE001
            js_alert(f"Не удалось открыть CSV:\n{exc}")

    def save_report() -> None:
        src = BASE_DIR / "reports" / "report.md"
        if not src.exists():
            js_alert("Отчёт ещё не построен. Запустите полный цикл: train_and_start.bat")
            return
        dest = window.create_file_dialog(
            webview.SAVE_DIALOG,
            save_filename="report.md",
            file_types=("Markdown (*.md)",),
        )
        if not dest:
            return
        dest_path = dest if isinstance(dest, str) else dest[0]
        try:
            shutil.copyfile(src, dest_path)
            backend.log(f"Отчёт сохранён: {dest_path}")
        except OSError as exc:
            js_alert(f"Не удалось сохранить отчёт:\n{exc}")

    def reload_page() -> None:
        window.evaluate_js("location.reload()")

    def about() -> None:
        js_alert(
            f"{APP_TITLE}\nВерсия {backend.APP_VERSION}\n\n"
            "Автоэнкодер + ONNX Runtime: графики, KPI, события, онлайн-проверка.\n"
            f"Журнал: {backend.LOG_PATH}"
        )

    def quit_app() -> None:
        window.destroy()

    file_items = [
        MenuAction("Открыть CSV…", open_csv),
        MenuAction("Сохранить отчёт (report.md)…", save_report),
        MenuSeparator(),
        MenuAction("Выход", quit_app),
    ]
    view_items = [MenuAction("Обновить", reload_page)]
    help_items = [MenuAction("О программе", about)]
    if MenuSection is not None:  # pywebview 4.x
        menu = Menu(
            [
                MenuSection("Файл", file_items),
                MenuSection("Вид", view_items),
                MenuSection("Справка", help_items),
            ]
        )
    else:  # pywebview 5.x / 6.x
        menu = [
            Menu("Файл", file_items),
            Menu("Вид", view_items),
            Menu("Справка", help_items),
        ]

    start_kwargs: dict = {"menu": menu, "private_mode": False}
    icon = BASE_DIR / "assets" / "app.ico"
    if icon.exists():
        start_kwargs["icon"] = str(icon)

    try:
        webview.start(**start_kwargs)
    except Exception as exc:  # noqa: BLE001 - нет GUI/WebView2 → запасной режим
        backend.log(f"Оконный режим недоступен: {exc}")
        backend.log(
            "Если не хватает WebView2 Runtime, установите его: "
            "https://developer.microsoft.com/microsoft-edge/webview2/"
        )
        return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Десктопное приложение (отдельное окно) дашборда аномалий"
    )
    parser.add_argument("--data", default=None, help="CSV с телеметрией/результатами")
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
    parser.add_argument(
        "--no-browser", action="store_true", help="в запасном режиме не открывать браузер"
    )
    parser.add_argument(
        "--browser", action="store_true", help="сразу открыть в браузере, без окна"
    )
    args = parser.parse_args()

    init_backend(args)
    url = start_server(args.host, args.port)

    if not args.browser and run_window_mode(url):
        # Окно закрыто пользователем — завершаем процесс вместе с фоновым сервером.
        os._exit(0)
    run_browser_mode(url, open_browser=not args.no_browser)


if __name__ == "__main__":
    main()
