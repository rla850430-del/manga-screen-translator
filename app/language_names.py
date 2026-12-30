"""Native names for the target-language picker."""
from functools import lru_cache

from PySide6.QtCore import QLocale

from app.localization import ENGLISH


EXTRA_NAMES = {
    "Samoan": ("Gagana Sāmoa",),
    "한국어": ("한국어",),
    "영어": ("English", "영어"),
    "일본어": ("日本語", "일본어"),
    "중국어 (간체)": ("简体中文", "중국어 (간체)"),
    "중국어 (번체)": ("繁體中文", "중국어 (번체)"),
    "Russian": ("Русский", "러시아어", "俄语"),
    "Portuguese": ("Português", "포르투갈어", "葡萄牙语"),
    "Ukrainian": ("Українська", "우크라이나어", "乌克兰语"),
    "Thai": ("ไทย", "태국어", "泰语"),
    "Vietnamese": ("Tiếng Việt", "베트남어", "越南语"),
}


@lru_cache(maxsize=1)
def _qt_language_names() -> dict[str, str]:
    names = {}
    for language in QLocale.Language:
        name = QLocale.languageToString(language)
        locale = QLocale(language)
        if locale.language() != language:
            continue
        native = locale.nativeLanguageName()
        if native:
            names[name.casefold()] = native
    return names


def target_language_names(language: str) -> tuple[str, ...]:
    english = ENGLISH.get(language, language)
    native = EXTRA_NAMES.get(language)
    if native is None:
        resolved = _qt_language_names().get(english.casefold())
        native = (resolved,) if resolved else ()
    result = []
    seen = set()
    for label in (*native, english):
        normalized = label.casefold()
        if normalized not in seen:
            seen.add(normalized)
            result.append(label)
    return tuple(result)
