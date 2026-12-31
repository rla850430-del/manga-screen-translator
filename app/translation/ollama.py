"""Ollama HTTP connection and model discovery.

Credential storage and URL/header validation live in app.ollama_connection.
This module has no dependency on the GUI or OCR pipeline.
"""
from __future__ import annotations

import asyncio
import re
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

import httpx

from app import diagnostics as diag
from app.ollama_connection import authorization_headers, ollama_base_url

from .http_limits import BODY_LIMIT, bounded_request, cancellable, timed_request

OLLAMA_NUM_CTX = 4096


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


def _client_options(url: str) -> dict:
    endpoint = urlsplit(url)
    if endpoint.scheme == "http" and endpoint.hostname in {"localhost", "127.0.0.1", "::1"}:
        # Plain loopback HTTP needs neither a system proxy nor TLS initialization.
        return {"trust_env": False, "verify": False}
    return {}


def _ollama_client(url: str, timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout, **_client_options(url))


def _generation_body(body: dict) -> dict:
    return {
        **body, "think": False,
        "options": {**body.get("options", {}), "num_ctx": OLLAMA_NUM_CTX},
    }


def _without_rejected_think(response: httpx.Response, body: dict) -> dict | None:
    if response.status_code not in (400, 422):
        return None
    try:
        payload = response.json()
    except (ValueError, RecursionError):
        payload = None
    error = ((payload.get("error") or payload.get("detail") or "")
             if isinstance(payload, dict) else response.text)
    # Preserve structured validation errors without stringifying unbounded lists.
    if isinstance(error, dict) and isinstance(error.get("message"), str):
        error = error["message"]
    if not isinstance(error, str):
        error = str(error) if len(response.content) <= 8192 else ""
    error = error[:8192].lower()
    details = payload.get("detail") if isinstance(payload, dict) else None
    rejects_field = isinstance(details, list) and any(
        isinstance(detail, dict) and isinstance(detail.get("loc"), list)
        and detail["loc"][-1:] == ["think"] and detail.get("type") in ("extra_forbidden", "literal_error")
        for detail in details
    )
    # Match rejection of this field, including JSON decoder and validation errors.
    if rejects_field or re.search(
        r"""(?:unknown|unrecognized|unsupported|unexpected) (?:field|parameter|option|key)\s*(?:[:=]\s*)?['"`]?think(?:ing)?\b"""
        r"""|(?:invalid|unsupported|unknown)\s+['"`]?think(?:ing)?['"`]?\s+(?:value|mode|field|option)\b"""
        r"""|\bthink(?:ing)?['"`]?\s*(?:(?:field|value|mode|option)\s*)?(?:(?:is\s+)?(?:unsupported|not supported|unknown|not allowed|invalid)|[:=].{0,512}invalid)"""
        r"""|(?:does not support|cannot disable|(?:invalid|unsupported) value for)\s+['"`]?think(?:ing)?\b""",
        error,
    ):
        return {key: value for key, value in body.items() if key != "think"}
    return None


def request_chat(
    url: str, request_body: dict, api_key: str, *, timeout: float, cancelled: Callable[[], bool] = lambda: False,
) -> str:
    """Return plain response content; the caller chooses fallback/error policy."""
    url = ollama_base_url(url)
    headers = authorization_headers(url, api_key)
    body = _generation_body(request_body)

    def send(payload):
        return asyncio.run(cancellable(lambda: timed_request(
            f"{url}/api/chat", timeout=timeout, options=_client_options(url), json=payload, headers=headers,
        ), cancelled))

    response = send(body)
    if response is None:
        return ""
    if (retry := _without_rejected_think(response, body)) is not None:
        response = send(retry)
        if response is None:
            return ""
    response.raise_for_status()
    return response.json().get("message", {}).get("content", "")


def _model_tag(name: str) -> str:
    name = name.strip().lower()
    if not name:
        return ""
    return name if ":" in name.rsplit("/", 1)[-1] else name + ":latest"


async def _prepare_model(url: str, model: str, api_key: str, on_warmup: Callable[[], None]) -> None:
    headers = authorization_headers(url, api_key)
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(90.0, connect=3.0), **_client_options(url),
    ) as client:
        if model_tag := _model_tag(model):
            try:
                async with asyncio.timeout(3.0):
                    response = await bounded_request(client, "GET", f"{url}/api/ps", headers=headers)
                    response.raise_for_status()
                    models = response.json().get("models", [])
                    if any(
                        model_tag in (_model_tag(entry.get("model") or ""), _model_tag(entry.get("name") or ""))
                        and entry.get("context_length") == OLLAMA_NUM_CTX
                        for entry in models
                    ):
                        diag.event("ollama.ready")
                        return
            except httpx.DecodingError:
                raise
            except (httpx.HTTPError, TimeoutError, ValueError, TypeError, AttributeError, RecursionError):
                pass

        on_warmup()
        body = _generation_body({"model": model, "prompt": "", "stream": False})
        diag.event("ollama.post")
        response = await bounded_request(client, "POST", f"{url}/api/generate", json=body, headers=headers)
        diag.event("ollama.response", status=response.status_code)
        if (retry := _without_rejected_think(response, body)) is not None:
            diag.event("ollama.retry")
            diag.event("ollama.post")
            response = await bounded_request(client, "POST", f"{url}/api/generate", json=retry, headers=headers)
            diag.event("ollama.response", status=response.status_code)
        response.raise_for_status()
        result = response.json()
        if not isinstance(result, dict) or result.get("done") is not True or result.get("error"):
            raise ValueError("Ollama did not confirm model preparation")


def prepare_model(
    url: str, model: str, api_key: str, cancelled: Callable[[], bool], on_warmup: Callable[[], None],
) -> None:
    async def request_with_deadline() -> bool:
        async with asyncio.timeout(90.0):
            await _prepare_model(ollama_base_url(url), model, api_key, on_warmup)
            return True

    try:
        done = asyncio.run(cancellable(request_with_deadline, cancelled))
        diag.event("ollama.done" if done else "ollama.cancelled")
    except (TimeoutError, httpx.TimeoutException):
        diag.event("ollama.timeout")
        raise


def list_ollama_model_infos(
    ollama_url: str = "http://127.0.0.1:11434",
    api_key: str = "",
    *,
    raise_errors: bool = False,
) -> list[OllamaModelInfo]:
    """Return available Ollama models with metadata, prioritizing local Gemma models."""
    base_url = ollama_base_url(ollama_url)
    try:
        headers = authorization_headers(base_url, api_key)
        resp = asyncio.run(timed_request(
            f"{base_url}/api/tags", method="GET", timeout=5.0, idle=3.0,
            options=_client_options(base_url), headers=headers, limit=2 * BODY_LIMIT,
        ))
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
    request_chat(ollama_url, {
        "model": model,
        "messages": [{"role": "user", "content": "Reply OK."}],
        "stream": False,
    }, api_key, timeout=45.0)


def list_ollama_models(ollama_url: str = "http://127.0.0.1:11434") -> list[str]:
    """Return available Ollama model names, prioritizing local Gemma models."""
    return [m.name for m in list_ollama_model_infos(ollama_url)]
