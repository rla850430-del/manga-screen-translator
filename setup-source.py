from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL_FILES = {
    "big-lama.pt": (
        "https://huggingface.co/signature-ai/big-lama/resolve/0c69ed801efa8bda408da0a9203da9800d0ea9e7/big-lama.pt",
        "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9",
    ),
    "comictextdetector.pt": (
        "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.2.1/comictextdetector.pt",
        "1f90fa60aeeb1eb82e2ac1167a66bf139a8a61b8780acd351ead55268540cccb",
    ),
}


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def install_model(destination: Path, url: str, checksum: str) -> None:
    if destination.exists():
        if sha256(destination) != checksum:
            raise RuntimeError(f"기존 모델 파일의 체크섬이 다릅니다: {destination}")
        return

    print(f"모델 다운로드 중: {destination.name}", flush=True)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        with urllib.request.urlopen(url, timeout=45) as response, temporary_path.open("wb") as output:
            shutil.copyfileobj(response, output)
        if sha256(temporary_path) != checksum:
            raise RuntimeError(f"내려받은 모델의 체크섬이 다릅니다: {destination.name}")
        temporary_path.replace(destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def main() -> None:
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Windows용 Python 3.12가 필요합니다.")

    venv = ROOT / ".venv"
    python = venv / "Scripts" / "python.exe"
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    subprocess.run([
        str(python), "-m", "pip", "install",
        "--index-url", "https://download.pytorch.org/whl/cpu",
        "torch==2.11.0", "torchvision==0.26.0",
    ], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True)

    for name, (url, checksum) in MODEL_FILES.items():
        install_model(ROOT / "models" / name, url, checksum)
    print("설치 완료. 이제 run.bat으로 실행하세요.")


if __name__ == "__main__":
    main()
