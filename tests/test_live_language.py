import json
import tempfile
import unittest
from pathlib import Path
from app.config import AppConfig
from app.localization import localize, retranslate_ui_text

class LiveLanguageTests(unittest.TestCase):
    def test_default_and_saved_language(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            self.assertEqual(AppConfig.load(path).ui_language, "ko")
            path.write_text(json.dumps({"ui_language":"invalid"}),encoding="utf-8")
            self.assertEqual(AppConfig.load(path).ui_language, "ko")
            AppConfig(ui_language="zh").save(path)
            self.assertEqual(AppConfig.load(path).ui_language, "zh")

    def test_localized_static_button_roundtrip(self):
        key = "업데이트 확인"
        self.assertEqual(retranslate_ui_text(key,"ko","en"),localize("en",key))
        self.assertEqual(retranslate_ui_text(localize("en",key),"en","zh"),localize("zh",key))
        self.assertEqual(retranslate_ui_text(localize("zh",key),"zh","ko"),key)

    def test_dynamic_version(self):
        key = "업데이트 있음: {version}"
        old = localize("ko",key).format(version="v0.8.4")
        self.assertEqual(retranslate_ui_text(old,"ko","en"),localize("en",key).format(version="v0.8.4"))

if __name__ == "__main__":
    unittest.main()
