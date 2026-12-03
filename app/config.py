from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
APP_ICON = PROJECT_ROOT / "assets" / "app-icon.ico"
THIRD_PARTY_DIR = PROJECT_ROOT / "third_party"
config_dir = os.environ.get("MANGA_TRANSLATOR_CONFIG_DIR")
if config_dir:
    CONFIG_PATH = Path(config_dir) / "config.json"
elif getattr(sys, "frozen", False):
    settings_root = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    CONFIG_PATH = settings_root / "MangaScreenTranslator" / "config.json"
else:
    CONFIG_PATH = PROJECT_ROOT / "config.json"

SOURCE_LANGUAGES = [
    "자동 (영·중·일·유럽어)",
    "일본어 (만화 세로/가로)",
    "영어 (English)",
    "중국어 (간체/번체 + 영어)",
    "한국어 (Korean)",
    "유럽어 (프랑스·독일·스페인 등)",
    "러시아어/키릴 문자",
    "태국어 (Thai)",
    "아랍어 (Arabic)",
]

TARGET_LANGUAGES = [
    "한국어",
    "영어",
    "일본어",
    "중국어 (간체)",
    "중국어 (번체)",
    "스페인어",
    "프랑스어",
    "독일어",
    "Afrikaans",
    "Albanian",
    "Amharic",
    "Arabic",
    "Armenian",
    "Azerbaijani",
    "Basque",
    "Bengali",
    "Bosnian",
    "Bulgarian",
    "Burmese",
    "Catalan",
    "Cebuano",
    "Corsican",
    "Croatian",
    "Czech",
    "Danish",
    "Dutch",
    "Esperanto",
    "Estonian",
    "Filipino",
    "Finnish",
    "Galician",
    "Georgian",
    "Greek",
    "Gujarati",
    "Haitian Creole",
    "Hausa",
    "Hawaiian",
    "Hebrew",
    "Hindi",
    "Hungarian",
    "Icelandic",
    "Igbo",
    "Indonesian",
    "Irish",
    "Italian",
    "Javanese",
    "Kannada",
    "Kazakh",
    "Khmer",
    "Kinyarwanda",
    "Kurdish",
    "Kyrgyz",
    "Lao",
    "Latin",
    "Latvian",
    "Lithuanian",
    "Luxembourgish",
    "Macedonian",
    "Malagasy",
    "Malay",
    "Malayalam",
    "Maltese",
    "Maori",
    "Marathi",
    "Mongolian",
    "Nepali",
    "Norwegian",
    "Odia",
    "Pashto",
    "Persian",
    "Polish",
    "Portuguese",
    "Punjabi",
    "Romanian",
    "Russian",
    "Samoan",
    "Scottish Gaelic",
    "Serbian",
    "Shona",
    "Sindhi",
    "Sinhala",
    "Slovak",
    "Slovenian",
    "Somali",
    "Sundanese",
    "Swahili",
    "Swedish",
    "Tajik",
    "Tamil",
    "Tatar",
    "Telugu",
    "Thai",
    "Tibetan",
    "Turkish",
    "Turkmen",
    "Ukrainian",
    "Urdu",
    "Uyghur",
    "Uzbek",
    "Vietnamese",
    "Welsh",
    "Xhosa",
    "Yiddish",
    "Yoruba",
    "Zulu",
]

DETECTION_MODES = [
    "만화/웹툰 (말풍선·세로쓰기)",
    "만화/웹툰 (말풍선·가로쓰기)",
    "일반 화면/게임/문서 (범용)",
]


@dataclass
class AppConfig:
    ui_language: str = "ko"
    advanced_mode: bool = False
    selected_preset: str = ""
    user_presets: dict = field(default_factory=dict)
    google_translation: bool = False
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
    min_font_size: int = 12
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
    allow_font_overflow: bool = False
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
                valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
                filtered = {k: v for k, v in data.items() if k in valid_keys}
                if filtered.get("ui_language") not in ("ko", "en", "zh"):
                    filtered["ui_language"] = "ko"
                address = str(filtered.get("ollama_url") or "")
                hostname = urlsplit(address).hostname or ""
                local_selected = (bool(address) and hostname != "ollama.com" and not hostname.endswith(".ollama.com")
                                  and not filtered.get("google_translation") and not filtered.get("machine_translation")
                                  and not filtered.get("embedded_local", False))
                filtered["ollama_url"] = address if local_selected else ""
                filtered["embedded_local"] = not (local_selected or filtered.get("google_translation") or filtered.get("machine_translation"))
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
