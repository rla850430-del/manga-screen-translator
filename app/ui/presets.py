"""Built-in preset specifications, independent of Qt widget state."""
from __future__ import annotations

from app.config import MIN_LOGICAL_FONT_SIZE
from app.languages import DETECTION_MODES, SOURCE_LANGUAGES


def builtin_presets() -> dict[str, tuple[str, dict[str, object]]]:
    """Return fresh preset data keyed by stable identifiers and UI label keys.

    The identifiers are saved in user configuration. Label keys are localized
    by the window; the actual engine options remain language-independent.
    """
    base = {
        "ocr_compute": "auto",
        "ocr_profile": "new",
        "embedded_compute": "auto",
        "embedded_memory_mode": "auto",
        "machine_compute": "auto",
        "fast_text_overlay": False,
        "fast_general_ocr": False,
        "auto_font_size": True,
        "ellipsize_long_text": True,
        "preserve_source_color": True,
        "capture_interval_ms": 150,
        "debounce_ms": 100,
        "diff_threshold": 2.2,
        "min_font_size": MIN_LOGICAL_FONT_SIZE,
        "max_font_size": 40,
        "background_translation": False,
        "show_region_outline": True,
        "overlay_font_path": "",
        "custom_text_color": "",
        "horizontal_expand_ratio": 2.5,
        "horizontal_expand_auto": True,
        "horizontal_text_alignment": "center",
    }
    return {
        "jp_vertical": (
            "일본어 만화 (세로 번역)",
            dict(base, source_language=SOURCE_LANGUAGES[1], detection_mode=DETECTION_MODES[0],
                 force_horizontal_translation=False),
        ),
        "jp_horizontal": (
            "일본어 만화 (가로 번역)",
            dict(base, source_language=SOURCE_LANGUAGES[1], detection_mode=DETECTION_MODES[0],
                 force_horizontal_translation=True),
        ),
        "multilingual": (
            "다국어 만화·웹툰",
            dict(base, source_language=SOURCE_LANGUAGES[0], detection_mode=DETECTION_MODES[0],
                 force_horizontal_translation=False),
        ),
        "document": (
            "문서 번역",
            dict(base, source_language=SOURCE_LANGUAGES[0], detection_mode=DETECTION_MODES[2],
                 force_horizontal_translation=True),
        ),
        "low_spec": (
            "저사양 모드",
            dict(base, source_language=SOURCE_LANGUAGES[0], detection_mode=DETECTION_MODES[2],
                 force_horizontal_translation=True, ocr_compute="cpu", ocr_profile="legacy",
                 embedded_compute="cpu", machine_compute="cpu", fast_text_overlay=True,
                 fast_general_ocr=True),
        ),
    }
