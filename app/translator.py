from __future__ import annotations

import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Iterable
from urllib.parse import urlsplit

import httpx

from app.embedded_engine import EmbeddedEngine
from app.ollama_connection import authorization_headers, ollama_base_url


@dataclass
class OllamaModelInfo:
    name: str
    size_bytes: int = 0
    parameter_size: str = ""
    family: str = ""

    @property
    def display_label(self) -> str:
        parts = [self.name]
        meta = []
        if self.parameter_size:
            meta.append(self.parameter_size)
        if "cloud" in self.name.lower():
            meta.append("Cloud")
        elif self.size_bytes >= 1024 * 1024:
            meta.append(f"{self.size_bytes / 1e9:.1f} GB")
        if meta:
            parts.append(f"({', '.join(meta)})")
        return "  ".join(parts)


@dataclass
class TranslationItem:
    index: int
    source_text: str
    translated_text: str = ""


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks if a reasoning model emits them."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def _extract_json_object(raw: str) -> dict | None:
    cleaned = _strip_thinking(raw)
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        return None
    return None


def _ollama_client(url: str, timeout: float) -> httpx.Client:
    endpoint = urlsplit(url)
    if endpoint.scheme == "http" and endpoint.hostname in {"localhost", "127.0.0.1", "::1"}:
        # Plain loopback HTTP needs neither a system proxy nor TLS initialization.
        return httpx.Client(timeout=timeout, trust_env=False, verify=False)
    return httpx.Client(timeout=timeout)


def list_ollama_model_infos(
    ollama_url: str = "http://localhost:11434",
    api_key: str = "",
    *,
    raise_errors: bool = False,
) -> list[OllamaModelInfo]:
    """Return available Ollama models with metadata, prioritizing local Gemma models."""
    base_url = ollama_base_url(ollama_url)
    try:
        headers = authorization_headers(base_url, api_key)
        with _ollama_client(base_url, timeout=3.0) as client:
            resp = client.get(f"{base_url}/api/tags", headers=headers)
            resp.raise_for_status()
            data = resp.json()
    except Exception:
        if raise_errors:
            raise
        return []

    infos: list[OllamaModelInfo] = []
    for m in data.get("models", []):
        name = m.get("name")
        if not name:
            continue
        details = m.get("details") or {}
        infos.append(
            OllamaModelInfo(
                name=name,
                size_bytes=int(m.get("size") or 0),
                parameter_size=str(details.get("parameter_size") or ""),
                family=str(details.get("family") or ""),
            )
        )

    def sort_key(info: OllamaModelInfo) -> tuple[int, int, int, str]:
        lower = info.name.lower()
        is_cloud = 1 if ("cloud" in lower or info.size_bytes == 0) else 0
        is_gemma = 0 if "gemma" in lower else 1
        is_heavy = 1 if any(tag in lower for tag in ("26b", "27b", "32b", "70b")) else 0
        return (is_cloud, is_gemma, is_heavy, lower)

    return sorted(infos, key=sort_key)


def verify_ollama_cloud_chat(ollama_url: str, api_key: str, model: str) -> None:
    """Check cloud authorization with a short, non-screen chat request."""
    base_url = ollama_base_url(ollama_url)
    headers = authorization_headers(base_url, api_key)
    with httpx.Client(timeout=45.0) as client:
        response = client.post(
            f"{base_url}/api/chat",
            headers=headers,
            json={
                "model": model,
                "messages": [{"role": "user", "content": "Reply OK."}],
                "stream": False,
            },
        )
        response.raise_for_status()


def list_ollama_models(ollama_url: str = "http://localhost:11434") -> list[str]:
    """Return available Ollama model names, prioritizing local Gemma models."""
    return [m.name for m in list_ollama_model_infos(ollama_url)]


def _describe_source_language(source_language: str) -> str:
    if source_language.startswith("자동"):
        return "auto-detected source language"
    if "일본어" in source_language:
        return "Japanese"
    if "영어" in source_language:
        return "English"
    if "중국어" in source_language:
        return "Chinese"
    if "한국어" in source_language:
        return "Korean"
    if "유럽어" in source_language:
        return "European/Latin language"
    if "러시아어" in source_language:
        return "Russian/Cyrillic"
    if "태국어" in source_language:
        return "Thai"
    if "아랍어" in source_language:
        return "Arabic"
    return source_language


class GemmaTranslator:
    """Batch on-screen text translator backed by a local Ollama Gemma model."""

    def __init__(
        self,
        ollama_url: str = "http://localhost:11434",
        model_name: str = "huihui_ai/gemma-4-abliterated:e2b",
        source_language: str = "자동 (영·중·일·유럽어)",
        target_language: str = "한국어",
        cache_size: int = 512,
        api_key: str = "",
        embedded: EmbeddedEngine | None = None,
    ) -> None:
        self.ollama_url = ollama_base_url(ollama_url)
        self.api_key = api_key
        self.embedded = embedded
        self.model_name = model_name
        self.source_language = source_language
        self.target_language = target_language
        self._cache: OrderedDict[tuple[str, str, str, str], str] = OrderedDict()
        self._cache_size = cache_size

    def update_settings(
        self,
        ollama_url: str | None = None,
        model_name: str | None = None,
        source_language: str | None = None,
        target_language: str | None = None,
        api_key: str | None = None,
    ) -> None:
        if ollama_url is not None:
            base_url = ollama_base_url(ollama_url)
            if base_url != self.ollama_url:
                self._cache.clear()
                self.ollama_url = base_url
                self.api_key = ""
        if api_key is not None and api_key != self.api_key:
            self._cache.clear()
            self.api_key = api_key
        if model_name:
            self.model_name = model_name
        if source_language:
            self.source_language = source_language
        if target_language:
            self.target_language = target_language

    def _get_cached(self, text: str) -> str | None:
        key = (self.model_name, self.source_language, self.target_language, text)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        return None

    def _put_cached(self, text: str, translated: str) -> None:
        key = (self.model_name, self.source_language, self.target_language, text)
        self._cache[key] = translated
        self._cache.move_to_end(key)
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)

    def translate_batch(self, texts: Iterable[str]) -> list[str]:
        """Translate screen text blocks together while preserving page/screen context."""
        raw_list = [t.strip() for t in texts]
        if not raw_list:
            return []

        results: list[str] = [""] * len(raw_list)
        uncached_indices: list[int] = []
        payload_items: list[dict[str, object]] = []

        for idx, text in enumerate(raw_list):
            if not text:
                continue
            cached = self._get_cached(text)
            if cached is not None:
                results[idx] = cached
            else:
                uncached_indices.append(idx)
                payload_items.append({"id": idx, "text": text})

        if not payload_items:
            return results

        src_desc = _describe_source_language(self.source_language)
        system_prompt = (
            f"You are an expert translator converting on-screen text (from {src_desc}) into natural {self.target_language}. "
            "The text may come from manga/comics speech bubbles, game UI/dialogues, articles, or app interfaces. "
            "Translate accurately while preserving tone and context across the screen, and keep translations concise enough "
            "to fit neatly inside the original text box. "
            "Return ONLY a JSON object mapping each string id (e.g. \"0\", \"1\") to its translated text. "
            "Do not include explanations or extra keys."
        )

        all_context = [{"id": i, "text": t} for i, t in enumerate(raw_list) if t]
        needed_ids = [str(item["id"]) for item in payload_items]
        user_prompt = (
            "Text blocks on screen in reading order (JSON list):\n"
            f"{json.dumps(all_context, ensure_ascii=False)}\n\n"
            f"Translate ONLY these IDs into {self.target_language}: {json.dumps(needed_ids)}\n"
            'Respond strictly as JSON: {"<id>": "<translated text>"}'
        )

        request_body = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": 0.2,
                "num_ctx": 4096,
            },
        }

        if urlsplit(self.ollama_url).hostname == "ollama.com" or self.model_name.endswith((":cloud", "-cloud")):
            request_body.pop("format")
        if "gemma4" in self.model_name.lower().replace("-", ""):
            request_body["think"] = False

        if self.embedded is not None:
            content = self.embedded.chat(request_body["messages"], json_result=True)
        else:
            content = self._request_ollama_batch(request_body)
        parsed = _extract_json_object(content)

        if parsed:
            for idx in uncached_indices:
                val = parsed.get(str(idx))
                if isinstance(val, str) and val.strip():
                    translated = val.strip()
                    results[idx] = translated
                    self._put_cached(raw_list[idx], translated)

        for idx in uncached_indices:
            if not results[idx]:
                results[idx] = self._translate_single_fallback(raw_list[idx])
                if results[idx]:
                    self._put_cached(raw_list[idx], results[idx])

        return results

    def _request_ollama_batch(self, request_body: dict) -> str:
        try:
            with _ollama_client(self.ollama_url, timeout=60.0) as client:
                resp = client.post(
                    f"{self.ollama_url}/api/chat", json=request_body,
                    headers=authorization_headers(self.ollama_url, self.api_key),
                )
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in (401, 403):
                raise RuntimeError(
                    "Ollama 번역 인증 실패 · 서버 주소, API 키와 모델 접근 권한을 확인하세요."
                ) from exc
            raise RuntimeError(f"Ollama 요청 실패 ({self.model_name}): {exc}") from exc
        except Exception as exc:
            raise RuntimeError(f"Ollama 요청 실패 ({self.model_name}): {exc}") from exc

        return data.get("message", {}).get("content", "")

    def _translate_single_fallback(self, text: str) -> str:
        src_desc = _describe_source_language(self.source_language)
        body = {
            "model": self.model_name,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"Translate this {src_desc} text into natural, concise {self.target_language}. "
                        "Output ONLY the translation."
                    ),
                },
                {"role": "user", "content": text},
            ],
            "stream": False,
            "options": {"temperature": 0.2},
        }
        if "gemma4" in self.model_name.lower().replace("-", ""):
            body["think"] = False

        if self.embedded is not None:
            return _strip_thinking(self.embedded.chat(body["messages"], json_result=False)) or text.strip()

        try:
            with _ollama_client(self.ollama_url, timeout=30.0) as client:
                resp = client.post(
                    f"{self.ollama_url}/api/chat", json=body,
                    headers=authorization_headers(self.ollama_url, self.api_key),
                )
                resp.raise_for_status()
                content = resp.json().get("message", {}).get("content", "")
                return _strip_thinking(content) or text
        except Exception:
            return text


OllamaTranslator = GemmaTranslator
