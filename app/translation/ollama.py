"""Ollama HTTP connection and model discovery.

Credential storage and URL/header validation live in app.ollama_connection.
This module has no dependency on the GUI or OCR pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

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


def _ollama_client(url: str, timeout: float) -> httpx.Client:
    endpoint = urlsplit(url)
    if endpoint.scheme == "http" and endpoint.hostname in {"localhost", "127.0.0.1", "::1"}:
        # Plain loopback HTTP needs neither a system proxy nor TLS initialization.
        return httpx.Client(timeout=timeout, trust_env=False, verify=False)
    return httpx.Client(timeout=timeout)


def request_chat(url: str, request_body: dict, api_key: str, *, timeout: float) -> str:
    """Return plain response content; the caller chooses fallback/error policy."""
    with _ollama_client(url, timeout=timeout) as client:
        response = client.post(
            f"{url}/api/chat", json=request_body,
            headers=authorization_headers(url, api_key),
        )
        response.raise_for_status()
        return response.json().get("message", {}).get("content", "")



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
