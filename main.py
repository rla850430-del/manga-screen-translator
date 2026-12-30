from __future__ import annotations

import os
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

from app import diagnostics


def main() -> int:
    smoke_output = Path(sys.argv[2]) if len(sys.argv) == 3 and sys.argv[1] == "--smoke-test" else None
    if smoke_output is None:
        return _run(diagnostics.initialize(), None)
    with TemporaryDirectory(prefix="manga-diagnostics-") as root, ExitStack() as cleanup:
        session = diagnostics.initialize(root)
        if session is not None:
            cleanup.callback(session.close)
        try:
            return _run(session, smoke_output)
        except Exception as exc:
            if session is not None:
                session.record_exception("sys", type(exc), exc, exc.__traceback__)
            raise


def _run(session, smoke_output) -> int:
    with ExitStack() as handlers:
        return _run_app(session, smoke_output, handlers)


def _load_window_class():
    from app.main_window import MainWindow

    return MainWindow


def _load_while_visible():
    from concurrent.futures import ThreadPoolExecutor
    from PySide6.QtCore import QEventLoop, QTimer

    # Keep Qt dispatching activation and paint events. Re-raise on the main thread.
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_load_window_class)
        loop = QEventLoop()
        timer = QTimer(loop)
        timer.timeout.connect(lambda: loop.quit() if future.done() else None)
        timer.start(25)
        loop.exec()
        return future.result()


def _run_app(session, smoke_output, handlers) -> int:
    def stage(name, entering, **options):
        if session is not None:
            session.stage(name, entering, **options)

    stage("rocm", True)
    from app.rocm_runtime import prepare_rocm_runtime

    prepare_rocm_runtime()
    stage("rocm", False)
    stage("qt.import", True, modules=True)
    from PySide6.QtCore import qFormatLogMessage, qInstallMessageHandler
    from PySide6.QtGui import QIcon
    from PySide6.QtWidgets import QApplication

    if session is not None:
        def qt_handler(kind, context, message):
            session.qt_message(kind.name, context.category)
            if previous_handler is not None:
                previous_handler(kind, context, message)
            elif sys.stderr is not None:
                try:
                    print(qFormatLogMessage(kind, context, message), file=sys.stderr, flush=True)
                except (OSError, ValueError):
                    pass

        previous_handler = None
        previous_handler = qInstallMessageHandler(qt_handler)
        handlers.callback(qInstallMessageHandler, previous_handler)
    stage("qt.import", False, modules=True)

    from app.capture import enable_dpi_awareness
    from app.config import APP_ICON, CONFIG_PATH

    if smoke_output is not None:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    stage("qt.application", True, modules=True)
    enable_dpi_awareness()
    app = QApplication(sys.argv)
    stage("qt.application", False, modules=True)
    app.setApplicationName("MangaScreenTranslator")
    app.setWindowIcon(QIcon(str(APP_ICON)))

    instance = None
    if smoke_output is None:
        from app.single_instance import SingleInstance

        instance = SingleInstance(CONFIG_PATH.parent)
        if not instance.acquire():
            handlers.close()
            if session is not None:
                session.finish(duplicate=True)
            return 0

    closed = False

    def shutdown(return_code=None):
        nonlocal closed
        if closed:
            return
        closed = True
        try:
            handlers.close()
            stage("event_loop", False, return_code=return_code)
            if session is not None:
                session.finish()
        finally:
            if instance is not None:
                instance.close()

    try:
        if instance is not None and session is not None:
            session.inspect_previous()
        if session is not None:
            from app.updates import APP_VERSION, current_revision, installed_edition

            edition = installed_edition()
            session.app_info(APP_VERSION, current_revision(), edition.edition if edition else "source/unknown")
            session.start_gpu_query()

        stage("window", True)
        config = None
        saved = True
        gate = None
        if instance is not None:
            from app.config import AppConfig, USAGE_NOTICE_VERSION

            version, language = AppConfig.notice_settings()
            if version < USAGE_NOTICE_VERSION:
                from app.ui.usage_notice import UsageNotice

                notice = UsageNotice(language)
                gate = handlers.enter_context(ExitStack())
                instance.activated.connect(notice.restore)
                gate.callback(app.setQuitOnLastWindowClosed, app.quitOnLastWindowClosed())
                gate.callback(notice.deleteLater)
                gate.callback(notice.hide)
                gate.callback(instance.activated.disconnect, notice.restore)
                app.setQuitOnLastWindowClosed(False)
                if not notice.wait_for_start():
                    stage("window", False)
                    shutdown(0)
                    return 0
                config, saved = AppConfig.acknowledge_notice(notice.language)

        MainWindow = _load_while_visible() if gate is not None else _load_window_class()
        win = MainWindow() if config is None else MainWindow(config)
        if not saved:
            from app.ui.usage_notice import SAVE_FAILED

            win.lbl_status.setText("\n".join(filter(None, (
                win._tr(config.load_notice), win._tr(SAVE_FAILED),
            ))))
        stage("window", False)
        if instance is not None and gate is None:
            instance.activated.connect(win._restore_from_tray)
        stage("event_loop", True)
        if smoke_output is not None:
            from deployment.smoke_test import run_smoke_test

            result = run_smoke_test(win, smoke_output)
        else:
            app.aboutToQuit.connect(shutdown)
            win.show()
            from app import retention

            retention.start(CONFIG_PATH.parent)
            if gate is not None:
                instance.activated.connect(win._restore_from_tray)
                gate.close()
            result = app.exec()
            if closed and session is not None:
                diagnostics.event("event_loop.return", return_code=result)
        shutdown(result)
        return result
    finally:
        if instance is not None and not closed:
            closed = True
            instance.close()


if __name__ == "__main__":
    raise SystemExit(main())
