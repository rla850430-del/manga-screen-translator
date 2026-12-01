"""Offline CPU translation using a CTranslate2 M2M100 model."""
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from app.config import CONFIG_PATH
from app.embedded_engine import download_verified_model_file

MODEL_DIR = CONFIG_PATH.parent / "machine-translation-model"
MODEL_NAME = "M2M100 418M · CPU"
MODEL_FILES = (
    "config.json", "model.bin", "sentencepiece.bpe.model", "shared_vocabulary.json",
    "special_tokens_map.json", "tokenizer_config.json", "vocab.json",
)
MODEL_DOWNLOAD = {
    "url": "https://github.com/rla850430-del/manga-screen-translator/releases/download/v0.7.6/MangaScreenTranslator-M2M100-418M-int8.zip",
    "bytes": 462_729_360,
    "sha256": "ec50924c9c5605877f146e303947a57ba38fce0d79498e67c66aaf36bd40a0e5",
}
SOURCE_CODES = {
    "영어 (English)": "en",
    "일본어 (만화 세로/가로)": "ja",
    "중국어 (간체/번체 + 영어)": "zh",
    "한국어 (Korean)": "ko",
}
TARGET_CODES = {"영어": "en", "일본어": "ja", "중국어 (간체)": "zh", "한국어": "ko"}


def model_ready() -> bool:
    return all((MODEL_DIR / name).is_file() for name in MODEL_FILES)


def download_machine_model(progress, cancelled) -> None:
    if model_ready():
        return
    MODEL_DIR.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MODEL_DIR.parent) as temporary:
        folder = MODEL_DIR.parent / temporary
        archive = folder / "model.zip"
        download_verified_model_file(MODEL_DOWNLOAD, archive, progress, cancelled)
        if cancelled():
            return
        staged = folder / "model"
        staged.mkdir()
        with ZipFile(archive) as package:
            for name in (*MODEL_FILES, "LICENSE", "NOTICE.txt"):
                if cancelled():
                    return
                with package.open(name) as source, (staged / name).open("wb") as target:
                    copyfileobj(source, target, 1024 * 1024)
        if not cancelled() and not model_ready():
            staged.replace(MODEL_DIR)


def language_pair(source: str, target: str) -> tuple[str, str]:
    src, dst = SOURCE_CODES.get(source), TARGET_CODES.get(target)
    if src is None or dst is None or (src == "ko") == (dst == "ko"):
        raise ValueError("Choose Korean on one side and English, Japanese, or Chinese on the other.")
    return src, dst


class MachineTranslator:
    def __init__(self, source_language: str, target_language: str) -> None:
        self.update_settings(source_language=source_language, target_language=target_language)
        self._engine = None
        self._tokenizer = None

    def update_settings(self, *, source_language: str, target_language: str, **_settings) -> None:
        self._source_language = source_language
        self._target_language = target_language

    def translate_batch(self, texts: list[str]) -> list[str]:
        src, dst = language_pair(self._source_language, self._target_language)
        if self._engine is None:
            import ctranslate2
            from transformers import M2M100Tokenizer

            tokenizer = M2M100Tokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
            self._engine = ctranslate2.Translator(str(MODEL_DIR), device="cpu", compute_type="int8")
            self._tokenizer = tokenizer
        tokenizer = self._tokenizer
        tokenizer.src_lang = src
        inputs = [tokenizer.convert_ids_to_tokens(tokenizer.encode(text)) for text in texts]
        prefix = tokenizer.lang_code_to_token[dst]
        translations = self._engine.translate_batch(inputs, target_prefix=[[prefix] for _ in inputs], beam_size=1)
        return [
            tokenizer.decode(tokenizer.convert_tokens_to_ids(result.hypotheses[0]), skip_special_tokens=True).strip()
            for result in translations
        ]
