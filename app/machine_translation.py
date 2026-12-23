"""Offline CPU/CUDA translation using a CTranslate2 M2M100 model."""
import logging
import os
import re
import unicodedata
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from app.config import CONFIG_PATH
from app.installation import publish_installation
from app.embedded_engine import download_verified_model_file

MODEL_DIR = CONFIG_PATH.parent / "machine-translation-model"
MODEL_NAME = "M2M100 418M"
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
            publish_installation(staged, MODEL_DIR)


def language_pair(source: str, target: str) -> tuple[str, str]:
    src, dst = SOURCE_CODES.get(source), TARGET_CODES.get(target)
    if src is None or dst is None or (src == "ko") == (dst == "ko"):
        raise ValueError("Choose Korean on one side and English, Japanese, or Chinese on the other.")
    return src, dst


def _cuda_runtime_available() -> bool:
    # CUDA editions already include the CUDA 12 libraries under torch/lib.
    # CTranslate2 loads cuBLAS dynamically, so register that directory too.
    import torch
    library_dir = Path(torch.__file__).resolve().parent / "lib"
    if not torch.version.cuda or not torch.cuda.is_available() or not (library_dir / "cublas64_12.dll").is_file():
        return False
    if os.name == "nt":
        global _cuda_dll_handle
        if _cuda_dll_handle is None:
            _cuda_dll_handle = os.add_dll_directory(str(library_dir))
        path = os.environ.get("PATH", "")
        if str(library_dir) not in path.split(os.pathsep):
            os.environ["PATH"] = str(library_dir) + os.pathsep + path
    return True


_cuda_dll_handle = None


def _output_limit(tokens: list[str]) -> int:
    # Round to buckets so a normal page still translates in a few batches.
    wanted = max(16, (len(tokens) - 2) * 3 + 12)
    return next((size for size in (16, 32, 64, 128, 256, 512) if wanted <= size), 512)


def _has_runaway_repetition(text: str) -> bool:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    compact = "".join(char for char in normalized if char.isalnum())
    # Ignore decorative punctuation and allow ordinary dialogue repetitions.
    return bool(re.search(r"(.)\1{7,}|(.{2,16}?)\2{4,}", compact))


def _bad_translation(source: str, output: str, ended: bool) -> bool:
    if not output.strip() or not ended:
        return True
    source_length = sum(not char.isspace() for char in source)
    output_length = sum(not char.isspace() for char in output)
    if output_length > max(36, source_length * 4 + 12):
        return True
    return _has_runaway_repetition(output) and (
        not _has_runaway_repetition(source) or output_length > max(12, source_length * 2)
    )


class MachineTranslator:
    def __init__(self, source_language: str, target_language: str, compute: str = "auto") -> None:
        self._engine = None
        self._tokenizer = None
        self.active_device = ""
        self.compute = compute if compute in ("auto", "gpu", "cpu") else "auto"
        self.update_settings(source_language=source_language, target_language=target_language)

    def _load_engine(self) -> None:
        import ctranslate2
        from transformers import M2M100Tokenizer

        self._tokenizer = M2M100Tokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
        if self.compute != "cpu":
            try:
                if _cuda_runtime_available() and ctranslate2.get_cuda_device_count() > 0:
                    self._engine = ctranslate2.Translator(str(MODEL_DIR), device="cuda", compute_type="int8_float16")
                    self.active_device = "CUDA"
                    return
            except (RuntimeError, OSError, ValueError):
                logging.getLogger(__name__).warning("M2M100 CUDA initialization failed; falling back to CPU", exc_info=True)
        self._load_cpu_engine()

    def _load_cpu_engine(self) -> None:
        import ctranslate2
        self._engine = None
        self.active_device = ""
        self._engine = ctranslate2.Translator(str(MODEL_DIR), device="cpu", compute_type="int8")
        self.active_device = "CPU"

    def update_settings(self, *, source_language: str, target_language: str, **_settings) -> None:
        self._source_language = source_language
        self._target_language = target_language

    def translate_batch(self, texts: list[str]) -> list[str]:
        src, dst = language_pair(self._source_language, self._target_language)
        if not texts:
            return []
        if self._engine is None:
            self._load_engine()
        tokenizer = self._tokenizer
        tokenizer.src_lang = src
        inputs = [tokenizer.convert_ids_to_tokens(tokenizer.encode(text)) for text in texts]
        prefix = tokenizer.lang_code_to_token[dst]
        outputs = list(texts)
        groups = {}
        for index, tokens in enumerate(inputs):
            groups.setdefault(_output_limit(tokens), []).append(index)
        for limit, indices in sorted(groups.items()):
            self._translate_group(texts, inputs, indices, prefix, limit, outputs)
        return outputs

    def _translate_group(self, texts, inputs, indices, prefix, limit, outputs) -> None:
        def attempt(group, *, retry=False):
            options = dict(
                target_prefix=[[prefix] for _ in group],
                beam_size=3 if retry else 1,
                repetition_penalty=1.25 if retry else 1.12,
                no_repeat_ngram_size=3,
                max_decoding_length=limit,
                return_end_token=True,
            )
            selected = [inputs[i] for i in group]
            try:
                return self._engine.translate_batch(selected, **options)
            except (RuntimeError, OSError):
                if self.active_device != "CUDA":
                    raise
                logging.getLogger(__name__).warning("M2M100 CUDA translation failed; falling back to CPU", exc_info=True)
                self._load_cpu_engine()
                return self._engine.translate_batch(selected, **options)

        def decode(result):
            tokens = result.hypotheses[0]
            tokenizer = self._tokenizer
            ended = bool(tokens and tokens[-1] == tokenizer.eos_token)
            output = tokenizer.decode(tokenizer.convert_tokens_to_ids(tokens), skip_special_tokens=True).strip()
            return output, ended

        retry_indices = []
        for index, result in zip(indices, attempt(indices)):
            output, ended = decode(result)
            if _bad_translation(texts[index], output, ended):
                retry_indices.append(index)
            else:
                outputs[index] = output
        if retry_indices:
            for index, result in zip(retry_indices, attempt(retry_indices, retry=True)):
                output, ended = decode(result)
                outputs[index] = texts[index] if _bad_translation(texts[index], output, ended) else output
