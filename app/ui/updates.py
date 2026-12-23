"""Release checks and incremental-update UI."""
from __future__ import annotations

from pathlib import Path
import json
import os
import shutil
import subprocess
import tempfile

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtNetwork import QNetworkReply, QNetworkRequest
from PySide6.QtWidgets import QDialog, QLabel, QMessageBox, QPushButton, QVBoxLayout

from app.ui.downloads import UpdateDownloadThread
from app.updates import (
    repository_update,
    available_update,
    installed_release,
    incremental_asset,
    update_edition,
)


class WindowUpdateMixin:
    """Coordinate a release check, download and restart handoff.

    Every edition (Standard / NVIDIA / AMD ROCm) asks only its own repository, so the
    dialog never offers another edition's files.
    """

    def _check_for_updates(self, checked=False, *, manual=True) -> None:
        if self._update_reply is not None or self._update_job is not None:
            return
        self._request_update_feed(manual, repository=installed_release() is not None)

    def _request_update_feed(self, manual: bool, *, repository: bool) -> None:
        edition = update_edition()
        request = QNetworkRequest(QUrl(edition.feed_url if repository else edition.latest_release_api))
        request.setRawHeader(b"Accept", b"application/vnd.github+json")
        request.setRawHeader(b"User-Agent", b"MangaScreenTranslator")
        request.setTransferTimeout(10000)
        self.btn_check_update.setEnabled(False)
        self.btn_check_update.setText(self._tr("업데이트 확인 중…"))
        reply = self._update_network.get(request)
        self._update_reply = reply
        reply.finished.connect(lambda: self._show_repository_result(reply, manual) if repository
                               else self._show_update_result(reply, manual))

    def _show_repository_result(self, reply: QNetworkReply, manual: bool) -> None:
        self._update_reply = None
        result = None
        try:
            if reply.error() == QNetworkReply.NetworkError.NoError:
                installed = installed_release()
                if installed:
                    result = repository_update(json.loads(bytes(reply.readAll())), installed[1])
        except (ValueError, AttributeError, KeyError, TypeError):
            pass
        finally:
            reply.deleteLater()
        if result is None:
            self._request_update_feed(manual, repository=False)
            return
        tag, asset = result
        self.btn_check_update.setEnabled(True)
        self.btn_check_update.setText(self._tr("업데이트 확인"))
        self.lbl_update_available.setText(self._tr("업데이트 있음: {version}").format(version=tag))
        self.lbl_update_available.show()
        if manual and QMessageBox.question(
                self, self._tr("업데이트 확인"),
                self._tr("새 버전 {version}을 다운로드할 수 있습니다.").format(version=tag)
                + f"\n{self._tr('변경 파일만 업데이트')} ({asset[2] / 1e6:.1f} MB)\n"
                + self._tr("업데이트 다운로드 후 프로그램을 종료하고 새 버전으로 다시 실행할까요?"),
        ) == QMessageBox.StandardButton.Yes:
            self._download_incremental(installed[0], tag, asset)

    def _show_update_result(self, reply: QNetworkReply, manual: bool=True) -> None:
        self._update_reply = None
        self.btn_check_update.setEnabled(True)
        self.btn_check_update.setText(self._tr("업데이트 확인"))
        try:
            if reply.error() != QNetworkReply.NetworkError.NoError:
                raise ValueError("Release request failed.")
            release = json.loads(bytes(reply.readAll()))
            edition = update_edition()
            update = available_update(release, edition.edition)
        except (ValueError, AttributeError, KeyError, TypeError):
            if manual:
                QMessageBox.warning(self, self._tr("업데이트 확인"), self._tr("업데이트 정보를 가져오지 못했습니다."))
            return
        finally:
            reply.deleteLater()
        if update is None:
            self.lbl_update_available.hide()
            if manual:
                QMessageBox.information(self, self._tr("업데이트 확인"), self._tr("최신 버전을 사용 중입니다."))
            return
        tag, downloads = update
        self.lbl_update_available.setText(self._tr("업데이트 있음: {version}").format(version=tag))
        self.lbl_update_available.show()
        if not manual:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle(self._tr("업데이트 확인"))
        layout = QVBoxLayout(dialog)
        layout.addWidget(QLabel(self._tr("새 버전 {version}을 다운로드할 수 있습니다.").format(version=tag)
                                + f" ({edition.label})"))
        installed = installed_release()
        incremental = incremental_asset(release, tag, installed[1]) if installed else None
        if incremental:
            button = QPushButton(self._tr("변경 파일만 업데이트") + f" ({incremental[2] / 1e6:.1f} MB)")
            button.clicked.connect(dialog.accept)
            layout.addWidget(button)
        data = sorted(key for key in downloads if key.startswith("setup_data_"))
        portable = sorted(key for key in downloads if key.startswith("portable_"))
        buttons = [("setup", self._tr("설치 파일"))]
        buttons += [(key, self._tr("설치 데이터") + f" {int(key.rsplit('_', 1)[1])}") for key in data]
        buttons += [(key, self._tr("포터블 ZIP") + (f" {int(key.rsplit('_', 1)[1])}" if len(portable) > 1 else ""))
                    for key in portable]
        for key, title in buttons:
            if key in downloads:
                button = QPushButton(title)
                button.clicked.connect(lambda _checked=False, url=downloads[key]: QDesktopServices.openUrl(QUrl(url)))
                layout.addWidget(button)
        if "setup" in downloads and data:
            note = QLabel(self._tr("설치 파일과 모든 설치 데이터를 같은 폴더에 받은 후 EXE를 실행하세요."))
            note.setWordWrap(True)
            layout.addWidget(note)
        if len(portable) > 1:
            layout.addWidget(QLabel(self._tr("포터블 ZIP은 모든 파일을 받아 같은 폴더에 압축을 푸세요.")))
        release_page = QPushButton(self._tr("릴리스 페이지 열기"))
        release_page.clicked.connect(
            lambda: QDesktopServices.openUrl(QUrl(edition.release_page(tag)))
        )
        layout.addWidget(release_page)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        dialog.deleteLater()
        if accepted and incremental and installed:
            if QMessageBox.question(self, self._tr("업데이트 확인"),
                    self._tr("업데이트 다운로드 후 프로그램을 종료하고 새 버전으로 다시 실행할까요?")) == QMessageBox.StandardButton.Yes:
                self._download_incremental(installed[0], tag, incremental)

    def _download_incremental(self, root, tag, asset) -> None:
        self._update_error = ""
        job = UpdateDownloadThread(asset, self)
        self._update_job = job
        self.btn_check_update.setEnabled(False)
        job.progress.connect(lambda percent: self.btn_check_update.setText(f"{percent}%"))
        job.failed.connect(lambda message: setattr(self, "_update_error", message))
        job.finished.connect(lambda: self._incremental_finished(root, tag, asset, job))
        job.start()

    def _incremental_finished(self, root, tag, asset, job) -> None:
        self._update_job = None
        self.btn_check_update.setEnabled(True)
        self.btn_check_update.setText(self._tr("업데이트 확인"))
        archive = job.archive
        job.deleteLater()
        if self._exit_requested:
            if archive is not None:
                try:
                    archive.unlink(missing_ok=True)
                except OSError:
                    pass
            self.close()
            return
        if archive is None:
            if self._update_error:
                QMessageBox.warning(self, self._tr("업데이트 확인"), self._update_error)
            return
        try:
            temporary = Path(tempfile.mkdtemp(prefix="mst-updater-"))
            helper = temporary / "MangaScreenTranslatorUpdater.exe"
            shutil.copy2(root / helper.name, helper)
            self._pending_update = (helper, root, archive, asset[1], tag)
        except OSError as exc:
            archive.unlink(missing_ok=True)
            QMessageBox.warning(self, self._tr("업데이트 확인"), str(exc))
            return
        self._exit_requested = True
        self.close()

    def _launch_pending_update(self) -> bool:
        """Hand verified files to the external updater before closing."""
        if self._pending_update is not None:
            helper, root, archive, digest, tag = self._pending_update
            try:
                env = os.environ.copy()
                env["PYINSTALLER_RESET_ENVIRONMENT"] = "1"
                subprocess.Popen([str(helper), "--root", str(root), "--archive", str(archive),
                                  "--sha256", digest, "--target", tag, "--pid", str(os.getpid())],
                                 cwd=helper.parent, env=env,
                                 creationflags=getattr(subprocess, "DETACHED_PROCESS", 0))
            except OSError as exc:
                self._pending_update = None
                self._exit_requested = False
                QMessageBox.warning(self, self._tr("업데이트 확인"), str(exc))
                return False
            self._pending_update = None
        return True
