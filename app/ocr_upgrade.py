"""Compatibility imports for preferred OCR adapters.

The implementations now live in app.ocr; these names continue to work for
older integrations and the packaged application's smoke test.
"""
from app.ocr.acceleration import directml_device_id, supports_advanced_rapid
from app.ocr.hayai import HayaiOCREngine
from app.ocr.preferred_rapid import PreferredRapidOCR

__all__ = [
    "directml_device_id", "supports_advanced_rapid",
    "HayaiOCREngine", "PreferredRapidOCR",
]
