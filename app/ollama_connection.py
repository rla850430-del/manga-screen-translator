from hashlib import sha256
from urllib.parse import urlsplit

import pywintypes
import win32cred


def ollama_base_url(url: str) -> str:
    return url.strip().rstrip("/").removesuffix("/api")


def authorization_headers(url: str, key: str) -> dict[str, str]:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("Ollama 서버 주소를 확인하세요.")
    if parts.username is not None or parts.password is not None or parts.query or parts.fragment:
        raise ValueError("서버 주소에는 로그인 정보, 쿼리, 프래그먼트를 넣을 수 없습니다.")
    if not key:
        return {}
    if parts.scheme != "https" and parts.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("외부 서버에 API 키를 사용하려면 HTTPS 주소가 필요합니다.")
    if not key.isascii() or any(char.isspace() for char in key):
        raise ValueError("API 키 형식을 확인하세요.")
    return {"Authorization": f"Bearer {key}"}


def _credential_target(url: str) -> str:
    digest = sha256(ollama_base_url(url).encode("utf-8")).hexdigest()
    return f"MangaScreenTranslator/Ollama/{digest}"


def _load_key(target: str) -> str:
    try:
        credential = win32cred.CredRead(target, win32cred.CRED_TYPE_GENERIC, 0)
    except pywintypes.error as exc:
        if exc.winerror == 1168:
            return ""
        raise
    return credential["CredentialBlob"].decode("utf-16-le")


def _save_key(target: str, key: str, service: str) -> None:
    if key:
        win32cred.CredWrite({
            "Type": win32cred.CRED_TYPE_GENERIC,
            "TargetName": target,
            "CredentialBlob": key,
            "Persist": win32cred.CRED_PERSIST_LOCAL_MACHINE,
            "UserName": service,
        }, 0)
        return

    try:
        win32cred.CredDelete(target, win32cred.CRED_TYPE_GENERIC, 0)
    except pywintypes.error as exc:
        if exc.winerror != 1168:
            raise


def load_ollama_key(url: str) -> str:
    key = _load_key(_credential_target(url))
    if not key and ollama_base_url(url) == "http://127.0.0.1:11434":
        return _load_key(_credential_target("http://localhost:11434"))
    return key


def save_ollama_key(url: str, key: str) -> None:
    default = ollama_base_url(url) == "http://127.0.0.1:11434"
    legacy = "http://localhost:11434"
    # Delete the fallback first on removal, but keep it until a replacement is safe.
    target = _credential_target(url)
    if default and not key:
        has_current = bool(_load_key(target))
        _save_key(_credential_target(legacy), "", "Ollama")
        if not has_current:
            return
    _save_key(target, key, "Ollama")
    if default and key:
        _save_key(_credential_target(legacy), "", "Ollama")


def load_google_key() -> str:
    return _load_key("MangaScreenTranslator/GoogleCloudTranslation")


def save_google_key(key: str) -> None:
    _save_key("MangaScreenTranslator/GoogleCloudTranslation", key, "Google Cloud Translation")
