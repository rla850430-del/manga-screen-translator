from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

# Re-export persisted identifiers for compatibility with existing app modules.
from app.languages import AUTO_DETECTION_MODE, SOURCE_LANGUAGES, TARGET_LANGUAGES, DETECTION_MODES

MIN_LOGICAL_FONT_SIZE = 10

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
APP_ICON = PROJECT_ROOT / "assets" / "app-icon.ico"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"
config_dir = os.environ.get("MANGA_TRANSLATOR_CONFIG_DIR")
if config_dir:
    CONFIG_PATH = Path(config_dir) / "config.json"
elif getattr(sys, "frozen", False):
    settings_root = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    edition = "MangaScreenTranslator-ROCm-Test" if (PROJECT_ROOT / "llama-engine-rocm").is_dir() else "MangaScreenTranslator"
    CONFIG_PATH = settings_root / edition / "config.json"
else:
    CONFIG_PATH = PROJECT_ROOT / "config.json"

@dataclass
class AppConfig:
    ui_language: str = "ko"
    advanced_mode: bool = False
    selected_preset: str = ""
    user_presets: dict = field(default_factory=dict)
    google_translation: bool = False
    dll_translation_path: str = ""
    dll_translation_paths: list[str] = field(default_factory=list)
    hdtrans_translation: bool = False
    vertical_rtl: bool = False
    j2k_translation: bool = False
    machine_translation: bool = False
    machine_compute: str = "auto"
    horizontal_layout: bool = True
    close_to_tray: bool = True
    google_monthly_limit: int = 500_000
    ollama_url: str = ""
    model_name: str = "huihui_ai/gemma-4-abliterated:e2b"
    source_language: str = "일본어 (만화 세로/가로)"
    target_language: str = "한국어"
    detection_mode: str = "만화/웹툰 (말풍선·세로쓰기)"
    automatic_translation: bool = True
    capture_interval_ms: int = 150
    debounce_ms: int = 100
    diff_threshold: float = 2.2
    inpaint_padding: int = 28
    mask_dilate: int = 7
    font_path: str = r"C:\Windows\Fonts\malgunbd.ttf"
    overlay_font_path: str = ""
    min_font_size: int = MIN_LOGICAL_FONT_SIZE
    max_font_size: int = 40
    click_through: bool = True
    show_overlay: bool = True
    background_translation: bool = False
    use_gpu: bool = True
    ocr_compute: str = "auto"
    ocr_profile: str = "new"
    fast_text_overlay: bool = False
    fast_general_ocr: bool = False
    auto_font_size: bool = True
    ellipsize_long_text: bool = True
    force_horizontal_translation: bool = False
    horizontal_expand_ratio: float = 2.5
    horizontal_expand_auto: bool = True
    horizontal_text_alignment: str = "center"
    preserve_source_color: bool = False
    custom_text_color: str = ""
    embedded_local: bool = True
    embedded_model: str = ""
    embedded_compute: str = "auto"
    embedded_memory_mode: str = "auto"
    show_region_outline: bool = True
    local_ollama_url: str = "http://localhost:11434"

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "AppConfig":
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                _migrate_render_settings(data)
                presets = data.get("user_presets")
                if isinstance(presets, dict):
                    for preset in presets.values():
                        if isinstance(preset, dict):
                            _migrate_render_settings(preset)
                valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
                filtered = {k: v for k, v in data.items() if k in valid_keys}
                if filtered.get("ui_language") not in ("ko", "en", "zh"):
                    filtered["ui_language"] = "ko"
                if "detection_mode" in filtered and filtered["detection_mode"] not in DETECTION_MODES:
                    filtered["detection_mode"] = cls.detection_mode
                address = str(filtered.get("ollama_url") or "")
                hostname = urlsplit(address).hostname or ""
                local_selected = (bool(address) and hostname != "ollama.com" and not hostname.endswith(".ollama.com")
                                  and not filtered.get("google_translation") and not filtered.get("machine_translation")
                                  and not filtered.get("embedded_local", False))
                filtered["ollama_url"] = address if local_selected else ""
                filtered["embedded_local"] = not (filtered.get("hdtrans_translation") or filtered.get("j2k_translation") or local_selected or filtered.get("google_translation") or filtered.get("machine_translation"))
                remembered = str(filtered.get("local_ollama_url") or "")
                remembered_host = urlsplit(remembered).hostname or ""
                if not remembered or remembered_host == "ollama.com" or remembered_host.endswith(".ollama.com"):
                    filtered["local_ollama_url"] = "http://localhost:11434"
                filtered["click_through"] = True
                if filtered.get("embedded_model") == "deepseek":
                    filtered["embedded_model"] = ""
                return cls(**filtered)
            except Exception:
                pass
        return cls()

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


def _migrate_render_settings(settings: dict) -> None:
    for key in ("min_font_size", "max_font_size"):
        value = settings.get(key)
        if isinstance(value, (int, float)) and value < MIN_LOGICAL_FONT_SIZE:
            settings[key] = MIN_LOGICAL_FONT_SIZE
    legacy = settings.pop("allow_font_overflow", None)
    if isinstance(legacy, bool):
        settings.setdefault("ellipsize_long_text", not legacy)
