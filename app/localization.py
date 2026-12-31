"""Localization helpers and backwards-compatible dictionary exports.

The English and Simplified Chinese catalogs live in app.i18n. Korean strings
are source keys. Keep these keys stable for existing UI call sites.
"""
from functools import lru_cache
import re
from string import Formatter

from app.i18n.en import MESSAGES as ENGLISH
from app.i18n.zh import MESSAGES as CHINESE


def localize(language: str, text: str) -> str:
    messages = {"en": ENGLISH, "zh": CHINESE}.get(language)
    return messages.get(text, text) if messages is not None else text


_ERROR_KEYS = {
    "서버 응답을 확인하세요.",
    "Ollama 서버 주소를 확인하세요.",
    "서버 주소에는 로그인 정보, 쿼리, 프래그먼트를 넣을 수 없습니다.",
    "외부 서버에 API 키를 사용하려면 HTTPS 주소가 필요합니다.",
    "API 키 형식을 확인하세요.",
    "다운로드한 모델 크기가 예상보다 큽니다.",
    "모델 다운로드 무결성 확인에 실패했습니다.",
    "선택한 창의 크기가 변경되었습니다.",
    "선택한 창을 캡처할 수 없습니다.",
    "선택한 창이 직접 캡처를 지원하지 않습니다.",
    "선택한 창의 캡처 색상 형식을 지원하지 않습니다.",
    "화면 영역을 캡처할 수 없습니다.",
    "화면 영역의 캡처 색상 형식을 지원하지 않습니다.",
    "Ollama 번역 인증 실패 · 서버 주소, API 키와 모델 접근 권한을 확인하세요.",
    "내장 번역 엔진이 중지되었습니다.",
    "내장 번역 모델을 먼저 다운로드하세요.",
    "내장 번역 엔진 파일을 찾을 수 없습니다.",
    "내장 번역 엔진 준비가 끝나지 않았습니다.",
    "렌더링할 TrueType 폰트를 찾을 수 없습니다.",
}

_ERROR_PATTERNS = (
    "모델 다운로드 실패: {error}",
    "DLL 다운로드 실패: {error}",
    "Ollama 요청 실패 ({model}): {error}",
    "{device} 번역 엔진 시작 실패 ({code}).",
    "텍스트 감지기 모델을 찾을 수 없습니다: {path}",
    "LaMa 인페인팅 모델을 찾을 수 없습니다: {path}",
)


def _error_pattern(key: str) -> re.Pattern:
    parts = []
    for literal, name, _, _ in Formatter().parse(key):
        parts.append(re.escape(literal))
        if name:
            parts.append(f"(?P<{name}>.*?)")
    return re.compile("".join(parts), re.DOTALL)


_ERROR_MATCHERS = tuple((key, _error_pattern(key)) for key in _ERROR_PATTERNS)


def localize_error(language: str, text: str) -> str:
    if language == "ko" or text in _ERROR_KEYS:
        return localize(language, text)
    for key, pattern in _ERROR_MATCHERS:
        match = pattern.fullmatch(text)
        if match:
            values = match.groupdict()
            if "error" in values:
                values["error"] = localize_error(language, values["error"])
            return localize(language, key).format(**values)
    return text


@lru_cache(maxsize=9)
def _translation_pairs(old_language: str, new_language: str) -> tuple[tuple[str, str], ...]:
    keys = tuple(dict.fromkeys((*ENGLISH, *CHINESE)))
    return tuple((localize(old_language, key), localize(new_language, key)) for key in keys)


def retranslate_ui_text(text: str, old_language: str, new_language: str, *, fragments: bool = False) -> str:
    """Change existing UI labels without touching user data or rebuilding controls."""
    if old_language == new_language or not text:
        return text

    pairs = _translation_pairs(old_language, new_language)
    for old, new in pairs:
        if old == text:
            return new
    for old, new in pairs:
        if "{" not in old:
            continue
        try:
            parsed = list(Formatter().parse(old))
            names = []
            parts = []
            for literal, name, spec, conversion in parsed:
                parts.append(re.escape(literal))
                if name is not None:
                    names.append(name)
                    parts.append("(.+?)")
            match = re.fullmatch("".join(parts), text, flags=re.DOTALL)
            if not match:
                continue
            values = iter(match.groups())
            named = {}
            positional = []
            for name, value in zip(names, values):
                if name == "":
                    positional.append(value)
                else:
                    named[name] = value
            result = []
            position = 0
            for literal, name, spec, conversion in Formatter().parse(new):
                result.append(literal)
                if name is not None:
                    if name == "":
                        value = positional[position]
                        position += 1
                    else:
                        value = named[name]
                    result.append(retranslate_ui_text(value, old_language, new_language, fragments=True) if fragments else value)
            return "".join(result)
        except (ValueError, KeyError, IndexError):
            continue
    if fragments:
        # Derived labels such as hotkey hints and prepared-model status are
        # assembled from these stable UI fragments, not translated user text.
        usable = [(old, new) for old, new in pairs if old and old != new and "{" not in old and len(old.strip()) >= 3]
        replacements = dict(sorted(usable, key=lambda pair: len(pair[0]), reverse=True))
        if replacements:
            return re.sub("|".join(re.escape(old) for old in replacements), lambda m: replacements[m.group()], text)
    return text
