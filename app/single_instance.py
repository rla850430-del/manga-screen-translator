"""Keep one normal application instance per settings directory."""
from __future__ import annotations

import ctypes
import hashlib
import os
import time
from pathlib import Path

from PySide6.QtCore import QLockFile, QObject, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket


class SingleInstance(QObject):
    activated = Signal()

    def __init__(self, settings_dir: Path):
        super().__init__()
        settings_dir.mkdir(parents=True, exist_ok=True)
        identity = os.path.normcase(str(settings_dir.resolve()))
        self.name = "MangaScreenTranslator-" + hashlib.sha256(identity.encode()).hexdigest()[:32]
        self.lock = QLockFile(str(settings_dir / "instance.lock"))
        self.lock.setStaleLockTime(0)
        self.server = QLocalServer(self)
        self.server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)

    def acquire(self) -> bool:
        if self.lock.tryLock(0):
            QLocalServer.removeServer(self.name)
            if not self.server.listen(self.name):
                self.lock.unlock()
                raise RuntimeError(self.server.errorString())
            self.server.newConnection.connect(self._receive_activation)
            return True
        # The original instance may still be starting up.
        info = self.lock.getLockInfo()
        if os.name == "nt" and info[0]:
            try:
                ctypes.windll.user32.AllowSetForegroundWindow(int(info[1]))
            except (OSError, ValueError):
                pass
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            socket = QLocalSocket(self)
            socket.connectToServer(self.name)
            if socket.waitForConnected(250):
                socket.disconnectFromServer()
                socket.deleteLater()
                return False
            socket.abort()
            socket.deleteLater()
            time.sleep(0.05)
        # Do not start a second window if the original is busy or inaccessible.
        return False

    def _receive_activation(self):
        while self.server.hasPendingConnections():
            socket = self.server.nextPendingConnection()
            socket.disconnectFromServer()
            socket.deleteLater()
            self.activated.emit()

    def close(self):
        if self.server.isListening():
            self.server.close()
            QLocalServer.removeServer(self.name)
            self.lock.unlock()
