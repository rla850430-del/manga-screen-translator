import unittest
from unittest.mock import patch

from app.config import AppConfig
from app.translation.llm import GemmaTranslator
from app.translation.parsing import _extract_json_object
from app.translation_backends import (
    create_translation_backend,
    selected_backend,
    update_translation_settings,
)


class FakeEmbedded:
    def __init__(self):
        self.requests = []

    def chat(self, messages, *, json_result, cancelled):
        self.requests.append((messages, json_result))
        if len(self.requests) == 1:
            return '<think>private reasoning</think>```json\n{"0":"first"}\n```'
        return '{"0":"second"}'


class TranslationBackendTests(unittest.TestCase):
    def test_backend_precedence_and_legacy_settings(self):
        self.assertEqual(selected_backend(AppConfig()), "embedded")
        self.assertEqual(selected_backend(AppConfig(embedded_local=False)), "ollama")
        self.assertEqual(selected_backend(AppConfig(google_translation=True)), "google")
        self.assertEqual(selected_backend(AppConfig(google_translation=True, machine_translation=True)), "machine")

    def test_embedded_uses_model_and_does_not_read_external_credentials(self):
        config = AppConfig(embedded_model="gemma", embedded_compute="gpu", embedded_memory_mode="saver")
        with patch("app.translation_backends.EmbeddedEngine") as factory, patch("app.translation_backends.load_ollama_key") as key:
            translator, engine = create_translation_backend(config)
            factory.assert_called_once_with("gemma", "gpu", "saver")
            self.assertIs(translator.embedded, engine)
            key.assert_not_called()

    def test_google_and_machine_are_constructed_independently(self):
        config = AppConfig(google_translation=True, embedded_local=False)
        with patch("app.translation_backends.GoogleTranslator") as google, patch("app.translation_backends.load_google_key", return_value="test-only"):
            translator, engine = create_translation_backend(config)
            google.assert_called_once_with("test-only", config.google_monthly_limit, config.target_language)
            self.assertIs(translator, google.return_value)
            self.assertIsNone(engine)
        config.machine_translation = True
        with patch("app.translation_backends.MachineTranslator") as machine:
            translator, engine = create_translation_backend(config)
            machine.assert_called_once_with(config.source_language, config.target_language, config.machine_compute)
            self.assertIsNone(engine)

    def test_ollama_keeps_url_and_live_settings(self):
        config = AppConfig(embedded_local=False, ollama_url="http://localhost:11434")
        with patch("app.translation_backends.load_ollama_key", return_value="test-only") as key:
            translator, engine = create_translation_backend(config)
            self.assertIsNone(engine)
            self.assertEqual(translator.api_key, "test-only")
            config.target_language = "Japanese"
            update_translation_settings(config, translator, engine)
            self.assertEqual(translator.target_language, "Japanese")
            self.assertEqual(key.call_count, 2)

    def test_batch_keeps_input_order_and_fills_missing_ids_then_reuses_cache(self):
        engine = FakeEmbedded()
        translator = GemmaTranslator(embedded=engine)
        self.assertEqual(translator.translate_batch(["one", "two", ""]), ["first", "second", ""])
        self.assertEqual(len(engine.requests), 2)
        self.assertEqual(translator.translate_batch(["two", "one"]), ["second", "first"])
        self.assertEqual(len(engine.requests), 2)

    def test_response_parsing_handles_fenced_json_and_invalid_output(self):
        self.assertEqual(_extract_json_object('<think>hidden</think>{"0":"ok"}'), {"0": "ok"})
        self.assertIsNone(_extract_json_object("not JSON"))


if __name__ == "__main__":
    unittest.main()
