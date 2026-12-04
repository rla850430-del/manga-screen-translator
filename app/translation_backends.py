"""Translation backend selection and lifecycle-independent configuration.

The pipeline only needs an ordered batch of translated strings and a way to
update language/settings. The embedded server remains separately owned by the
pipeline so it can be warmed up and stopped with the existing worker lifecycle.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

from app.config import AppConfig
from app.embedded_engine import EmbeddedEngine
from app.google_translation import GoogleTranslator
from app.machine_translation import MachineTranslator
from app.ollama_connection import load_google_key, load_ollama_key
from app.translation.j2k import J2KTranslator
from app.translation.llm import GemmaTranslator


class TranslationBackend(Protocol):
    """Return exactly one translation for each input, in original order."""

    def translate_batch(self, texts: list[str]) -> list[str]: ...

    def update_settings(self, **settings) -> None: ...


BackendPair = tuple[TranslationBackend, EmbeddedEngine | None]
BackendFactory = Callable[[AppConfig], BackendPair]


def _create_machine(config: AppConfig) -> BackendPair:
    return MachineTranslator(config.source_language, config.target_language, config.machine_compute), None


def _create_google(config: AppConfig) -> BackendPair:
    return GoogleTranslator(load_google_key(), config.google_monthly_limit, config.target_language), None


def _create_llm(config: AppConfig, embedded: EmbeddedEngine | None) -> BackendPair:
    return (
        GemmaTranslator(
            embedded=embedded,
            ollama_url=config.ollama_url,
            api_key="" if embedded else load_ollama_key(config.ollama_url),
            model_name=config.model_name,
            source_language=config.source_language,
            target_language=config.target_language,
        ),
        embedded,
    )


def _create_embedded(config: AppConfig) -> BackendPair:
    engine = EmbeddedEngine(config.embedded_model, config.embedded_compute, config.embedded_memory_mode)
    return _create_llm(config, engine)


def _create_ollama(config: AppConfig) -> BackendPair:
    return _create_llm(config, None)


# A new backend implements TranslationBackend and supplies a factory here.
# Existing configuration flags are retained for compatibility with saved presets.
BACKEND_FACTORIES: dict[str, BackendFactory] = {
    "j2k": lambda config: (J2KTranslator(config), None),
    "machine": _create_machine,
    "google": _create_google,
    "embedded": _create_embedded,
    "ollama": _create_ollama,
}


def selected_backend(config: AppConfig) -> str:
    """Resolve legacy settings using the same precedence as the application."""
    if config.j2k_translation or config.hdtrans_translation:
        return "j2k"
    if config.machine_translation:
        return "machine"
    if config.google_translation:
        return "google"
    if config.embedded_local:
        return "embedded"
    return "ollama"


def create_translation_backend(config: AppConfig) -> BackendPair:
    """Construct the selected backend without loading model weights yet."""
    return BACKEND_FACTORIES[selected_backend(config)](config)


def update_translation_settings(
    config: AppConfig, translator: TranslationBackend, embedded: EmbeddedEngine | None
) -> None:
    """Forward live settings without rebuilding an existing model/server."""
    translator.update_settings(
        ollama_url=config.ollama_url,
        api_key="" if embedded or config.hdtrans_translation or config.j2k_translation or config.google_translation or config.machine_translation else load_ollama_key(config.ollama_url),
        model_name=config.model_name,
        source_language=config.source_language,
        target_language=config.target_language,
    )
