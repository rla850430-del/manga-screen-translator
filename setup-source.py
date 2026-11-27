from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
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


def install_engine(folder: str, variant: str, checksum: str) -> None:
    destination = ROOT / folder
    if (destination / "llama-server.exe").is_file():
        return

    url = f"https://github.com/ggml-org/llama.cpp/releases/download/b12774/llama-b12774-bin-win-{variant}-x64.zip"
    with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
        archive = Path(temporary) / "llama-engine.zip"
        install_model(archive, url, checksum)
        with zipfile.ZipFile(archive) as bundled:
            destination.mkdir(exist_ok=True)
            for entry in sorted(bundled.infolist(), key=lambda item: Path(item.filename).name == "llama-server.exe"):
                name = Path(entry.filename).name
                if entry.is_dir() or (name != "llama-server.exe" and not name.endswith(".dll") and not name.startswith("LICENSE")):
                    continue
                with bundled.open(entry) as source, (destination / name).open("wb") as target:
                    shutil.copyfileobj(source, target)
    if not (destination / "llama-server.exe").is_file():
        raise RuntimeError("내장 번역 엔진을 준비하지 못했습니다.")



def main() -> None:
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Windows용 Python 3.12가 필요합니다.")

    venv = ROOT / ".venv"
    python = venv / "Scripts" / "python.exe"
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    torch_variant = "cu128" if os.environ.get("MANGA_TRANSLATOR_TORCH_CUDA") == "1" else "cpu"
    subprocess.run([
        str(python), "-m", "pip", "install",
        "--index-url", f"https://download.pytorch.org/whl/{torch_variant}",
        f"torch==2.11.0+{torch_variant}", f"torchvision==0.26.0+{torch_variant}",
    ], check=True)
    if sys.platform == "win32":
        cpu_runtime = subprocess.run(
            [str(python), "-m", "pip", "show", "onnxruntime"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        ).returncode == 0
        if cpu_runtime:
            subprocess.run([str(python), "-m", "pip", "uninstall", "-y", "onnxruntime"], check=True)
            subprocess.run([
                str(python), "-m", "pip", "install", "--force-reinstall", "--no-deps",
                "onnxruntime-directml==1.24.4",
            ], check=True)
    subprocess.run([str(python), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True)

    for name, (url, checksum) in MODEL_FILES.items():
        install_model(ROOT / "models" / name, url, checksum)
    install_engine("llama-engine", "cpu", "44b70b20f3374eec3d16a002beceefef33cc3565678caeb3eea5f6cacba61836")
    install_engine("llama-engine-vulkan", "vulkan", "d29a16265d26ef7598209caaf1a544cbfa6abe2858c24b0ce4ae6bff87a76f22")
    print("설치 완료. 이제 run.bat으로 실행하세요.")


if __name__ == "__main__":
    main()
