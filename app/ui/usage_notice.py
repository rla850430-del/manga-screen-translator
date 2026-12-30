"""First-run and read-only usage notice."""
from PySide6.QtCore import QEventLoop, Qt
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QPushButton, QTextBrowser, QVBoxLayout

from app.localization import localize

SAVE_FAILED = '이용 안내 확인 기록을 저장하지 못했습니다. 다음 실행 때 다시 표시됩니다.'
PARAGRAPHS = (
    '이 앱은 화면의 글자를 읽어 번역해 보여 주는 도구입니다. 번역물의 무단 공유나 배포를 권하지 않습니다.',
    '앱이 번역 결과를 자동으로 파일에 저장하거나 공유하지 않습니다. "캡처 시 즉시 저장"을 켜고 Alt+3 또는 Alt+Num3을 누르거나 "번역 이미지 복사" 버튼을 누를 때만, 직접 고른 폴더에 그림으로 저장합니다.',
    '저장한 그림에는 다른 사람의 저작물이 들어 있을 수 있습니다. 공유하거나 배포하려면 권리자의 허락이 필요할 수 있습니다.',
    'Google 번역이나 Ollama Cloud처럼 외부 서비스를 고르면 인식한 글자가 그 서비스로 전송됩니다. 업데이트 확인과 모델 다운로드에도 인터넷을 사용합니다.',
)


class UsageNotice(QDialog):
    def __init__(self, language, parent=None, *, read_only=False):
        super().__init__(parent)
        self.language = language
        self.read_only = read_only
        self.loading = False
        self.setStyleSheet("""
            QWidget { background: #16181d; color: #e6e9ef; font: 14px 'Malgun Gothic'; }
            QTextBrowser { border: none; padding: 6px; }
            QPushButton, QComboBox { background: #2b3240; border: 1px solid #3f485c;
                                    border-radius: 5px; padding: 7px 12px; }
            QPushButton:hover, QPushButton:focus, QComboBox:focus { border-color: #8ab4f8; }
            QPushButton:disabled, QComboBox:disabled {
                background: #1b1e25; color: #6c7382; border-color: #2b3240;
            }
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 16, 18, 16)
        if not read_only:
            self.languages = QComboBox()
            for name, code in (("한국어", "ko"), ("English", "en"), ("简体中文", "zh")):
                self.languages.addItem(name, code)
            self.languages.setCurrentIndex(self.languages.findData(language))
            self.languages.currentIndexChanged.connect(self._refresh)
            layout.addWidget(self.languages, 0, Qt.AlignmentFlag.AlignRight)
        self.body = QTextBrowser()
        layout.addWidget(self.body)
        if not read_only:
            self.status = QLabel()
            self.status.setWordWrap(True)
            self.status.hide()
            layout.addWidget(self.status)
        actions = QHBoxLayout()
        layout.addLayout(actions)
        actions.addStretch()
        self.exit_button = QPushButton()
        self.exit_button.setAutoDefault(False)
        self.exit_button.clicked.connect(self.reject)
        actions.addWidget(self.exit_button)
        if not read_only:
            self.start_button = QPushButton()
            self.start_button.setAutoDefault(False)
            self.start_button.clicked.connect(self._start)
            actions.addWidget(self.start_button)
        self._refresh()
        screen = self.screen().availableGeometry()
        self.resize(min(600, screen.width() - 48), min(500, screen.height() - 80))

    def wait_for_start(self):
        # QDialog.exec() would hide the dialog on acceptance.
        loop = QEventLoop()
        self.rejected.connect(loop.quit)
        self.start_button.clicked.connect(loop.quit)
        self.setModal(True)
        self.show()
        loop.exec()
        return self.loading

    def _start(self):
        self.loading = True
        for control in (self.languages, self.start_button, self.exit_button):
            control.setEnabled(False)
        self.status.setText(localize(self.language, "앱을 불러오는 중입니다. 잠시 기다려 주세요."))
        self.status.show()

    def reject(self):
        if not self.loading:
            super().reject()

    def closeEvent(self, event):
        if self.loading:
            event.ignore()
        else:
            super().closeEvent(event)

    def _refresh(self):
        if not self.read_only:
            self.language = self.languages.currentData()
            self.start_button.setText(localize(self.language, "확인하고 시작"))
        self.setWindowTitle(localize(self.language, "이용 안내" if self.read_only else "시작하기 전에 확인해 주세요"))
        self.exit_button.setText(localize(self.language, "닫기" if self.read_only else "종료"))
        self.body.setPlainText("\n\n".join(localize(self.language, text) for text in PARAGRAPHS))

    def restore(self):
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            event.accept()
            return
        super().keyPressEvent(event)
