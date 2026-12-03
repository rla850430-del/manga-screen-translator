"""Hardware capability detection shared by the OCR backends."""
from __future__ import annotations


def directml_device_id() -> int | None:
    from onnxruntime import get_available_providers
    from app.local_hardware import _dedicated_memory
    if "DmlExecutionProvider" not in get_available_providers():
        return None
    try:
        adapters = [(index, memory) for index, (name, memory) in enumerate(_dedicated_memory())
                    if "basic render" not in name.lower()]
        return max(adapters, key=lambda adapter: adapter[1])[0] if adapters else None
    except Exception:
        return None


def supports_advanced_rapid(source_language: str) -> bool:
    if any(lang in source_language for lang in ("한국어", "러시아어", "태국어", "아랍어")):
        return False
    return directml_device_id() is not None
