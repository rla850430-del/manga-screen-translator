"""Compatibility imports for the original translation module.

New code can import HTTP discovery from app.translation.ollama and the LLM
translator from app.translation.llm. Keep these exports for existing integrations.
"""
from app.translation.llm import GemmaTranslator, OllamaTranslator, LLMTranslator, _describe_source_language
from app.translation.ollama import (
    OllamaModelInfo,
    _ollama_client,
    list_ollama_model_infos,
    list_ollama_models,
    verify_ollama_cloud_chat,
)
from app.translation.parsing import TranslationItem, _extract_json_object, _strip_thinking

__all__ = [
    "GemmaTranslator", "OllamaTranslator", "LLMTranslator", "OllamaModelInfo",
    "TranslationItem", "list_ollama_model_infos", "list_ollama_models",
    "verify_ollama_cloud_chat",
]
