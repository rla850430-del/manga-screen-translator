"""Normalize reasoning output and decode JSON batch responses."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass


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
