"""Japanese-to-Korean CPU translation through an isolated 32-bit DLL host."""
import base64
import subprocess
from threading import Lock
from pathlib import Path

from app.config import CONFIG_PATH, PROJECT_ROOT

DLL = CONFIG_PATH.parent / "j2k" / "J2KEngine.dll"
HDTRANS_DLL = CONFIG_PATH.parent / "hdtrans" / "J2KEngine.dll"
HOST = PROJECT_ROOT / "assets" / "J2KHost.exe"


def supported(source, target):
    return source == "일본어 (만화 세로/가로)" and target == "한국어"


def selected_dll(config):
    return Path(config.dll_translation_path).resolve() if config.dll_translation_path else HDTRANS_DLL if config.hdtrans_translation else DLL


class J2KTranslator:
    def __init__(self, config):
        self.dll = selected_dll(config)
        self.process = None
        self.lock = Lock()
        self.closed = False
        self.update_settings(source_language=config.source_language, target_language=config.target_language)

    def update_settings(self, *, source_language, target_language, **unused):
        self.valid = supported(source_language, target_language)

    def translate_batch(self, texts):
        with self.lock:
            if self.closed or not self.valid:
                raise RuntimeError("j2k requires Japanese → Korean")
            if self.process is None or self.process.poll() is not None:
                self.process = subprocess.Popen([str(HOST), str(self.dll)], cwd=self.dll.parent,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW)
            results = []
            for text in texts:
                self.process.stdin.write(base64.b64encode(text.encode("utf-8")) + b"\n")
                self.process.stdin.flush()
                line = self.process.stdout.readline()
                if not line:
                    raise RuntimeError("j2k host stopped. Check J2KEngine.dll.")
                results.append(base64.b64decode(line.strip(), validate=True).decode("utf-8"))
            return results

    def close(self):
        self.closed = True
        if self.process is not None:
            self.process.terminate()
            self.process.wait()
