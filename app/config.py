from __future__ import annotations

import json
import math
from contextlib import suppress
import os
import sys
from uuid import uuid4
from time import time_ns
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from app import diagnostics as diag

_protected_paths: set[Path] = set()

# Re-export persisted identifiers for compatibility with existing app modules.
from app.languages import AUTO_DETECTION_MODE, SOURCE_LANGUAGES, TARGET_LANGUAGES, DETECTION_MODES

USAGE_NOTICE_VERSION = 1
MIN_MANUAL_FONT_SIZE = 6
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
    # Runtime-only notice, excluded from dataclass serialization and presets.
    load_notice = ""

    usage_notice_version: int = 0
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
    capture_save_enabled: bool = False
    capture_save_folder: str = ""
    capture_notice_seen: bool = False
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
    local_ollama_url: str = "http://127.0.0.1:11434"

    @classmethod
    def notice_settings(cls, path: Path = CONFIG_PATH) -> tuple[int, str]:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            return 0, "ko"
        if not isinstance(data, dict):
            return 0, "ko"
        language = data.get("ui_language")
        return _notice_version(data.get("usage_notice_version")), language if language in ("ko", "en", "zh") else "ko"

    @classmethod
    def acknowledge_notice(cls, language: str, path: Path = CONFIG_PATH) -> tuple["AppConfig", bool]:
        original = {}
        config = cls.load(path, original=original)
        config.ui_language = language
        config.usage_notice_version = max(config.usage_notice_version, USAGE_NOTICE_VERSION)
        original.update(ui_language=language, usage_notice_version=config.usage_notice_version)
        saved = config._write(path, original)
        return config, saved

    @classmethod
    def load(cls, path: Path = CONFIG_PATH, *, original: dict | None = None) -> "AppConfig":
        try:
            raw = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            _protected_paths.discard(path.absolute())
            return cls()
        except (OSError, UnicodeError):
            diag.event("config.read_failed")
        else:
            try:
                data = json.loads(raw)
                defaults = vars(cls())
                _validate_settings(data, defaults)
                presets = data.get("user_presets", {})
                for name, preset in list(presets.items()):
                    if isinstance(preset, dict):
                        _validate_settings(preset, defaults)
                        for key in ("capture_save_enabled", "capture_save_folder", "capture_notice_seen", "usage_notice_version"):
                            preset.pop(key, None)
                    else:
                        del presets[name]
                valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
                filtered = {k: v for k, v in data.items() if k in valid_keys}
                if filtered.get("ui_language") not in ("ko", "en", "zh"):
                    filtered["ui_language"] = "ko"
                if "detection_mode" in filtered and filtered["detection_mode"] not in DETECTION_MODES:
                    filtered["detection_mode"] = cls.detection_mode
                # Only migrate persisted defaults, including saved presets.
                legacy = [(settings, key) for settings in (filtered, *presets.values())
                          for key in ("ollama_url", "local_ollama_url")
                          if settings.get(key, "").rstrip("/") == "http://localhost:11434"]
                for settings, key in legacy:
                    settings[key] = cls.local_ollama_url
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
                    filtered["local_ollama_url"] = cls.local_ollama_url
                filtered["click_through"] = True
                if filtered.get("embedded_model") == "deepseek":
                    filtered["embedded_model"] = ""
                config = cls(**filtered)
                folder = Path(config.capture_save_folder)
                if not folder.is_absolute() or any(
                    part.rstrip(" .") != part or any(ord(c) < 32 or c in '<>:"|?*' for c in part)
                    for part in folder.parts[1:]
                ) or "\x00" in config.capture_save_folder:
                    config.capture_save_folder = ""
                if not config.capture_save_folder or not config.capture_notice_seen:
                    config.capture_save_enabled = False
            except Exception:
                diag.event("config.parse_failed")
            else:
                _protected_paths.discard(path.absolute())
                if original is not None:
                    # Validation mutates nested presets, so retain the unmodified JSON.
                    original.update(json.loads(raw))
                return config
        config = cls()
        try:
            if not path.is_file():
                raise OSError
            path.rename(path.with_name(f"{path.name}.broken-{time_ns()}"))
            _protected_paths.discard(path.absolute())
            config.load_notice = "설정을 읽지 못해 원본을 별도 보관하고 기본값으로 시작했습니다."
        except OSError:
            _protected_paths.add(path.absolute())
            diag.event("config.backup_failed")
            config.load_notice = "설정을 읽지 못해 기본값으로 시작했습니다. 원본 보호를 위해 저장을 중지했습니다."
        return config

    def save(self, path: Path = CONFIG_PATH) -> bool:
        return self._write(path, asdict(self))

    def _write(self, path: Path, data: dict) -> bool:
        if path.absolute() in _protected_paths:
            try:
                if not path.is_file():
                    raise OSError
                path.rename(path.with_name(f"{path.name}.broken-{time_ns()}"))
            except OSError:
                diag.event("config.save_blocked")
                return False
            _protected_paths.discard(path.absolute())
            self.load_notice = ""
        temporary = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Windows tempfile may retry access denials as name collisions.
            candidate = path.parent / f"{uuid4().hex}.tmp"
            with candidate.open("x", encoding="utf-8") as stream:
                temporary = candidate
                json.dump(data, stream, ensure_ascii=False, indent=2)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        except OSError:
            diag.event("config.save_failed")
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)
            return False
        return True


def _notice_version(value) -> int:
    return value if type(value) is int and value >= 0 else 0


def _validate_settings(settings: dict, defaults: dict) -> None:
    for key in settings.keys() & defaults.keys():
        value, default = settings[key], defaults[key]
        valid = type(value) is type(default)
        if key == "usage_notice_version":
            settings[key] = _notice_version(value)
            continue
        if type(default) is float:
            try:
                valid = type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                valid = False
        elif valid and type(default) is int:
            # QSpinBox clamps its range only after conversion to a signed C++ int.
            valid = -(2 ** 31) <= value < 2 ** 31
        elif valid and isinstance(default, list):
            valid = all(isinstance(item, str) for item in value)
        if not valid:
            settings[key] = default.copy() if isinstance(default, (list, dict)) else default
    _migrate_render_settings(settings)


def _migrate_render_settings(settings: dict) -> None:
    for key in ("min_font_size", "max_font_size"):
        value = settings.get(key)
        if isinstance(value, (int, float)) and value < MIN_MANUAL_FONT_SIZE:
            settings[key] = MIN_MANUAL_FONT_SIZE
    legacy = settings.pop("allow_font_overflow", None)
    if isinstance(legacy, bool):
        settings.setdefault("ellipsize_long_text", not legacy)
