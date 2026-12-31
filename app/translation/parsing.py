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


_THINK_OPEN = re.compile(r"<think>", re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</think>", re.IGNORECASE)


def _strip_thinking(text: str) -> str:
    """Remove <think>...</think> blocks if a reasoning model emits them."""
    parts = []
    pos = 0
    while opening := _THINK_OPEN.search(text, pos):
        closing = _THINK_CLOSE.search(text, opening.end())
        if closing is None:
            break
        parts.append(text[pos:opening.start()])
        pos = closing.end()
    parts.append(text[pos:])
    return "".join(parts).strip()


def _unique_strings(pairs) -> dict[str, str]:
    seen = set()
    result = {}
    for key, value in pairs:
        if key in seen:
            result.pop(key, None)
        elif isinstance(value, str) and value.strip():
            result[key] = value.strip()
        seen.add(key)
    return result


def _complete_prefix(text: str):
    """Read consecutive object members without searching past damaged data."""
    decoder = json.JSONDecoder()
    pos = 1

    def skip_space(index):
        while index < len(text) and text[index] in " \t\r\n":
            index += 1
        return index

    while True:
        try:
            key, pos = decoder.raw_decode(text, skip_space(pos))
            pos = skip_space(pos)
            if not isinstance(key, str):
                return
            if text[pos:pos + 1] != ":":
                yield key, None
                return
        except (json.JSONDecodeError, RecursionError):
            return
        try:
            value, pos = decoder.raw_decode(text, skip_space(pos + 1))
        except (json.JSONDecodeError, RecursionError):
            # A repeated key invalidates its earlier value even if this value was cut off.
            yield key, None
            return
        pos = skip_space(pos)
        delimiter = text[pos:pos + 1]
        if delimiter == ",":
            pos = skip_space(pos + 1)
            if text[pos:pos + 1] not in ('"', ""):
                yield key, None
                return
        elif delimiter not in ("}", ""):
            yield key, None
            return
        yield key, value
        if delimiter != ",":
            return


def _extract_json_object(raw: str) -> dict[str, str] | None:
    if not isinstance(raw, str):
        return None
    cleaned = _strip_thinking(raw)
    start = cleaned.find("{")
    if start < 0:
        return None
    decoder = json.JSONDecoder(object_pairs_hook=_unique_strings)
    fence = re.search(r"```(?:json)?\s*(?=\{)", cleaned, re.IGNORECASE)
    if fence and start < fence.start() and not re.match(r'\{\s*"', cleaned[start:]):
        start = fence.end()
    if re.search(r"<think>", cleaned[:start], re.IGNORECASE):
        return None
    try:
        parsed, end = decoder.raw_decode(cleaned, start)
        # Only a fence outside a complete object can supersede an example in prose.
        if fence and end <= fence.start():
            start = fence.end()
            if re.search(r"<think>", cleaned[end:start], re.IGNORECASE):
                return None
            parsed, _ = decoder.raw_decode(cleaned, start)
        return parsed
    except (json.JSONDecodeError, RecursionError):
        return _unique_strings(_complete_prefix(cleaned[start:])) or None
