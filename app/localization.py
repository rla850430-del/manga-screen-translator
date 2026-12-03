"""Localization helpers and backwards-compatible dictionary exports.

The English and Simplified Chinese catalogs live in app.i18n. Korean strings
are source keys. Keep these keys stable for existing UI call sites.
"""
from functools import lru_cache

from app.i18n.en import MESSAGES as ENGLISH
from app.i18n.zh import MESSAGES as CHINESE


def localize(language: str, text: str) -> str:
    messages = {"en": ENGLISH, "zh": CHINESE}.get(language)
    return messages.get(text, text) if messages is not None else text

@lru_cache(maxsize=9)
def _translation_pairs(old_language: str, new_language: str) -> tuple[tuple[str, str], ...]:
    keys = tuple(dict.fromkeys((*ENGLISH, *CHINESE)))
    return tuple((localize(old_language, key), localize(new_language, key)) for key in keys)


def retranslate_ui_text(text: str, old_language: str, new_language: str, *, fragments: bool = False) -> str:
    """Change existing UI labels without touching user data or rebuilding controls."""
    if old_language == new_language or not text:
        return text
    import re
    from string import Formatter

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
