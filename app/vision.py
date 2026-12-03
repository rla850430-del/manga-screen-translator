"""Compatibility imports for the former monolithic vision module.

New code should import the components it needs from app.ocr. Old import
paths remain available to scripts, smoke tests and downstream callers.
"""
from app.ocr.comic_detector import ComicTextDetectorEngine, _unsafe_torch_load_ctx
from app.ocr.common import (
    DetectedBlock, _clamp_box, _has_meaningful_text, _has_translatable_screen_text,
    _sample_ink_color, _sort_reading_order,
)
from app.ocr.manga import MangaOCREngine
from app.ocr.rapid import (
    RapidOCREngine, _extract_stroke_mask_and_colors, _group_rapidocr_lines,
    _group_vertical_columns, _rapidocr_params_for_language,
)
from app.ocr.restoration import LamaInpainter

__all__ = [
    "ComicTextDetectorEngine", "DetectedBlock", "MangaOCREngine",
    "RapidOCREngine", "LamaInpainter",
]
