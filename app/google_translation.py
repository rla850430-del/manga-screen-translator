"""Google Cloud Translation Basic with a local, persistent character cap."""
from collections import OrderedDict
from contextlib import closing
from pathlib import Path
import re
import sqlite3

import httpx
from PySide6.QtCore import QDate, QDateTime, QLocale, QTime, QTimeZone

from app.config import CONFIG_PATH
from app.localization import ENGLISH

GOOGLE_URL = "https://translation.googleapis.com/language/translate/v2"
MAX_MONTHLY_CHARACTERS = 500_000


def _language_code(name: str) -> str:
    name = ENGLISH.get(name, name).strip()
    if name == "Chinese (Simplified)":
        return "zh-CN"
    if name == "Chinese (Traditional)":
        return "zh-TW"
    if re.fullmatch(r"[a-z]{2,3}(?:-[A-Za-z0-9]{2,8})*", name):
        return name
    for language in QLocale.Language:
        if QLocale.languageToString(language).casefold() == name.casefold():
            code = QLocale.languageToCode(language)
            if code:
                return code
    raise ValueError("Google Cloud Translation: choose a supported target language or enter its language code.")


def _quota_time(now: QDateTime | None = None) -> QDateTime:
    timezone = QTimeZone(b"America/Los_Angeles")
    if not timezone.isValid():
        raise RuntimeError("Google Cloud Translation: could not determine the local quota month.")
    return (now if now is not None else QDateTime.currentDateTimeUtc()).toTimeZone(timezone)


def _usage_path() -> Path:
    return CONFIG_PATH.with_name("google-translation-usage.sqlite3")


def _used_characters(db: sqlite3.Connection, month: str) -> int:
    row = db.execute("SELECT chars FROM usage WHERE month = ?", (month,)).fetchone()
    return row[0] if row else 0


def monthly_usage(now: QDateTime | None = None) -> tuple[int, QDateTime]:
    current = _quota_time(now)
    today = current.date()
    next_month = QDate(today.year(), today.month(), 1).addMonths(1)
    resets_at = QDateTime(next_month, QTime(0, 0), current.timeZone()).toLocalTime()
    path = _usage_path()
    if not path.exists():
        return 0, resets_at
    with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
        table = db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'usage'").fetchone()
        used = _used_characters(db, current.toString("yyyy-MM")) if table else 0
    return used, resets_at


def _reserve_characters(count: int, limit: int) -> None:
    # Count before sending, including attempts whose billing outcome is unknown.
    month = _quota_time().toString("yyyy-MM")
    path = _usage_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS usage (month TEXT PRIMARY KEY, chars INTEGER NOT NULL)")
            db.execute("BEGIN IMMEDIATE")
            used = _used_characters(db, month)
            if used + count > limit:
                raise RuntimeError(f"Google Cloud Translation: local monthly limit reached ({used:,}/{limit:,} characters).")
            db.execute(
                "INSERT INTO usage VALUES (?, ?) ON CONFLICT(month) DO UPDATE SET chars=excluded.chars",
                (month, used + count),
            )


def _error_hint(response: httpx.Response) -> str:
    try:
        error = response.json().get("error", {})
        reasons = {item.get("reason") for item in error.get("errors", []) + error.get("details", [])}
    except (ValueError, AttributeError, TypeError):
        reasons = set()
    code = response.status_code
    if reasons & {"billingNotEnabled", "BILLING_DISABLED", "BILLING_NOT_ACTIVE"} or code == 402:
        return "Check the Google Cloud project's billing settings."
    if reasons & {"dailyLimitExceeded", "userRateLimitExceeded", "rateLimitExceeded", "quotaExceeded", "RATE_LIMIT_EXCEEDED"} or code == 429:
        return "The Google Cloud quota or request rate limit was reached."
    if reasons & {"keyInvalid", "API_KEY_INVALID", "API_KEY_SERVICE_BLOCKED"} or code in (401, 403):
        return "Check the API key, project permissions, and Cloud Translation API access."
    if code == 400:
        return "Check whether Google Cloud Translation supports the chosen language."
    return "The translation service rejected the request."


class GoogleTranslator:
    def __init__(self, key: str, limit: int, target_language: str) -> None:
        self.key = key
        self.limit = max(0, min(int(limit), MAX_MONTHLY_CHARACTERS))
        self.target_language = target_language
        self._cache: OrderedDict[tuple[str, str], str] = OrderedDict()

    def update_settings(self, *, target_language: str, **_settings) -> None:
        self.target_language = target_language

    def translate_batch(self, texts: list[str]) -> list[str]:
        if not self.key or not self.key.isascii() or any(char.isspace() for char in self.key):
            raise RuntimeError("Google Cloud Translation: enter an API key first.")
        target = _language_code(self.target_language)
        cleaned = [text.strip() for text in texts]
        unique = list(dict.fromkeys(text for text in cleaned if text))
        results = {}
        missing = []
        for text in unique:
            key = (target, text)
            if key in self._cache:
                self._cache.move_to_end(key)
                results[text] = self._cache[key]
            else:
                missing.append(text)
        if missing:
            _reserve_characters(sum(map(len, missing)), self.limit)
        for offset in range(0, len(missing), 32):
            batch = missing[offset:offset + 32]
            try:
                response = httpx.post(
                    GOOGLE_URL, headers={"X-Goog-Api-Key": self.key},
                    json={"q": batch, "target": target, "format": "text"}, timeout=20,
                )
            except httpx.RequestError:
                raise RuntimeError("Google Cloud Translation: could not reach the service.") from None
            if not response.is_success:
                raise RuntimeError(f"Google Cloud Translation (HTTP {response.status_code}): {_error_hint(response)}")
            try:
                translations = [item["translatedText"] for item in response.json()["data"]["translations"]]
                if len(translations) != len(batch) or not all(isinstance(text, str) for text in translations):
                    raise ValueError
            except (ValueError, TypeError, KeyError):
                raise RuntimeError("Google Cloud Translation: invalid response.") from None
            for source, translation in zip(batch, translations):
                results[source] = translation
                self._cache[(target, source)] = translation
            while len(self._cache) > 512:
                self._cache.popitem(last=False)
        return [results.get(text, "") for text in cleaned]
