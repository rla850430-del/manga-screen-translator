import ast
from pathlib import Path
import re
import unittest
from unittest.mock import Mock, patch

from PySide6.QtCore import QLocale, Qt, QTimer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionComboBox

from app.config import AppConfig
from app.language_names import _qt_language_names, target_language_names
from app.localization import CHINESE, ENGLISH, localize, localize_error
from app.main_window import MainWindow
from app.ui.messages import QMessageBox


class CatalogTests(unittest.TestCase):
    def test_korean_literals(self):
        # Native search aliases, OCR routing keys, and font probes are not UI labels.
        aliases = {"러시아어", "태국어", "아랍어"}
        exclusions = {
            "language_names.py": {"베트남어", "러시아어", "태국어", "포르투갈어", "우크라이나어"},
            "pipeline.py": {"만화"},
            "renderer.py": {"중국어", "중국어 (간체)|중국어 (번체)", "가나다한글", r"\d+[가-힣]?"},
            "ocr/acceleration.py": aliases, "ocr/common.py": {"아랍어"}, "ocr/rapid.py": aliases,
            "translation/llm.py": aliases | {"중국어", "유럽어", "자동"},
        }
        root = Path(__file__).resolve().parents[1] / "app"
        keys = set()
        for path in root.rglob("*.py"):
            name = path.relative_to(root).as_posix()
            if name.startswith("i18n/"):
                continue
            tree = ast.parse(path.read_text("utf-8-sig"))
            skip = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and name == "ocr/rapid.py" and ast.unparse(node.targets[0]) == "_LOG_TIME":
                    skip.update(ast.walk(node.value))  # Chat timestamp regex.
                if isinstance(node, ast.JoinedStr):
                    skip.update(v for v in node.values if isinstance(v, ast.Constant))
                    template = "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in node.values)
                    if re.search("[가-힣]", template):
                        for catalog in (ENGLISH, CHINESE):
                            self.assertIn(template, {re.sub(r"{\w+}", "{}", k) for k in catalog})
            for node in ast.walk(tree):
                if node in skip or not isinstance(node, ast.Constant) or not isinstance(node.value, str):
                    continue
                if re.search("[가-힣]", node.value) and node.value not in exclusions.get(name, ()):
                    keys.add(node.value)
        for catalog in (ENGLISH, CHINESE):
            self.assertEqual(keys - catalog.keys(), set())

    def test_native_names(self):
        original = QLocale()
        try:
            for locale in ("ko_KR", "en_US"):
                QLocale.setDefault(QLocale(locale))
                _qt_language_names.cache_clear()
                self.assertEqual(target_language_names("Samoan"), ("Gagana Sāmoa", "Samoan"))
                self.assertNotEqual(_qt_language_names().get("samoan"), QLocale().nativeLanguageName())
        finally:
            QLocale.setDefault(original)
            _qt_language_names.cache_clear()

    def test_timeout_errors(self):
        cause = "서버 응답을 확인하세요."
        for lang, catalog in (("en", ENGLISH), ("zh", CHINESE)):
            self.assertEqual(localize_error(lang, cause), catalog[cause])
            for template in ("DLL 다운로드 실패: {error}", "모델 다운로드 실패: {error}"):
                self.assertEqual(localize_error(lang, template.format(error=cause)),
                                 catalog[template].format(error=catalog[cause]))

    def test_update_timeout_warning(self):
        window = Mock(_exit_requested=False, _update_error="서버 응답을 확인하세요.")
        window._tr.side_effect = lambda key: localize(window._ui_language, key)
        for lang, catalog in (("en", ENGLISH), ("zh", CHINESE)):
            window._ui_language = lang
            with patch.object(QMessageBox, "warning") as warning:
                MainWindow._incremental_finished(window, None, "tag", None, Mock(archive=None))
                warning.assert_called_once_with(window, catalog["업데이트 확인"], catalog["서버 응답을 확인하세요."])

    def test_errors(self):
        for lang in ("ko", "en", "zh"):
            outer = "DLL 다운로드 실패: {error}"
            inner = "Ollama 요청 실패 ({model}): {error}"
            cause = "API 키 형식을 확인하세요."
            model = "확인 (한국어) {x}"
            raw = outer.format(error=inner.format(model=model, error=cause))
            translated = localize(lang, inner).format(model=model, error=localize(lang, cause))
            self.assertEqual(localize_error(lang, raw), localize(lang, outer).format(error=translated))
            for key, values in (("{device} 번역 엔진 시작 실패 ({code}).", dict(device="장치", code="-17")),
                                ("LaMa 인페인팅 모델을 찾을 수 없습니다: {path}", dict(path=r"C:\확인\한국어.pt"))):
                self.assertEqual(localize_error(lang, key.format(**values)), localize(lang, key).format(**values))
            for unknown in ("확인", "외부 오류\n" + cause):
                self.assertEqual(localize_error(lang, unknown), unknown)


class LanguageWindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        for method in ("_register_hotkeys", "_setup_tray", "_refresh_windows"):
            self.enterContext(patch.object(MainWindow, method))
        self.enterContext(patch.object(AppConfig, "save", return_value=True))
        self.enterContext(patch.object(MainWindow, "_refresh_google_usage"))
        self.win = MainWindow(AppConfig(ui_language="en", advanced_mode=True, horizontal_layout=True))
        self.win.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.win.show()
        self.addCleanup(self.win.deleteLater)
        self.addCleanup(self.win.hide)

    def languages(self):
        w = self.win
        for lang in ("en", "zh", "ko", "en"):
            w.combo_ui_language.setCurrentIndex(w.combo_ui_language.findData(lang))
            for _ in range(5):
                self.app.processEvents()
            self.assertEqual(w._ui_language, lang)
            yield lang

    def test_labels_and_widths(self):
        w = self.win
        for lang in self.languages():
            tr = w._tr
            for i, key in enumerate(("좌 → 우 / LTR", "우 → 좌 / RTL")):
                self.assertEqual(w.combo_vertical_direction.itemText(i), tr(key))
            mode = w.combo_ollama_mode
            i = mode.findData("j2k")
            self.assertEqual(mode.itemText(i), tr("DLL 번역 (日本語 → 한국어 · CPU)"))
            self.assertEqual(mode.itemData(i, Qt.ItemDataRole.ToolTipRole),
                             tr("DLL 번역은 일본어 → 한국어 전용입니다. 다른 언어는 번역 엔진을 변경한 후 선택하세요."))
            for backend, field in (("google", w.edit_google_key), (False, w.edit_ollama_key)):
                mode.setCurrentIndex(mode.findData(backend))
                w.resize(w.minimumSizeHint().width(), w.height())
                for _ in range(4):
                    self.app.processEvents()
                self.assertTrue(field.isVisible())
                self.assertLessEqual(w.width(), w._available_client_size().width())
                self.assertGreaterEqual(field.width() - 14, field.fontMetrics().horizontalAdvance(field.placeholderText()))
                for combo in (w.combo_detection_mode, w.combo_source_lang):
                    option = QStyleOptionComboBox()
                    combo.initStyleOption(option)
                    rect = combo.style().subControlRect(QStyle.ComplexControl.CC_ComboBox, option,
                                                        QStyle.SubControl.SC_ComboBoxEditField, combo)
                    for j in range(combo.count()):
                        self.assertGreaterEqual(rect.width(), combo.fontMetrics().horizontalAdvance(combo.itemText(j)))

    def test_embedded_model_tooltip_on_language_change(self):
        combo = self.win.combo_embedded_model
        path = r"C:\한국어\확인.gguf"
        combo.addItem("확인.gguf", path)
        combo.setCurrentIndex(combo.findData(""))
        for lang in self.languages():
            self.assertEqual(combo.currentText(), localize(lang, "건너뛰기"))
            self.assertEqual(combo.toolTip(), combo.currentText())
        combo.setCurrentIndex(combo.findData(path))
        for lang in self.languages():
            self.assertEqual(combo.currentText(), "확인.gguf")
            self.assertEqual(combo.toolTip(), combo.currentText())
            self.assertEqual(combo.currentData(), path)

    def test_live_error_and_tooltips(self):
        w = self.win
        raw = r"모델 다운로드 실패: 텍스트 감지기 모델을 찾을 수 없습니다: C:\한국어\확인.pt"
        w._show_backend_exception(raw)
        w.combo_models.setEditText("한국어")
        for lang in self.languages():
            self.assertEqual(w.lbl_ollama_status.text(), localize_error(lang, raw))
            self.assertEqual(w.combo_models.toolTip(), "한국어")
            self.assertEqual(w.edit_model_folder.toolTip(), w.edit_model_folder.text())

    def test_dialogs(self):
        button = QMessageBox.StandardButton
        for lang in self.languages():
            for method, expected, key in ((QMessageBox.question, button.Yes, Qt.Key.Key_Return),
                                          (QMessageBox.question, button.No, Qt.Key.Key_Escape),
                                          (QMessageBox.warning, button.Ok, Qt.Key.Key_Escape),
                                          (QMessageBox.information, button.Ok, Qt.Key.Key_Return)):
                labels = []
                def press():
                    box = self.app.activeModalWidget()
                    labels.extend(b.text() for b in box.buttons())
                    QTest.keyClick(box, key)
                QTimer.singleShot(0, press)
                self.assertEqual(method(self.win, "Test", "Test"), expected)
                self.assertCountEqual(labels, [localize(lang, k) for k in
                                              (("확인",) if expected == button.Ok else ("예", "아니요"))])
