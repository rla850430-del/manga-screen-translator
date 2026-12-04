from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

from deployment.rocm_bundle import GPU_TARGETS
from deployment.build_assets import ROCM_ENGINE, LLAMA_ENGINES, MODEL_FILES, engine_url, sha256

ROOT = Path(__file__).resolve().parent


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

    url = engine_url(variant)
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

    rocm = os.environ.get("MANGA_TRANSLATOR_TORCH_ROCM") == "1"
    venv = ROOT / (".venv-rocm" if rocm else ".venv")
    python = venv / "Scripts" / "python.exe"
    if not python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(venv)], check=True)
    torch_variant = "cu128" if os.environ.get("MANGA_TRANSLATOR_TORCH_CUDA") == "1" else "cpu"
    if rocm:
        extras = ",".join("device-" + target for target in GPU_TARGETS)
        subprocess.run([
            str(python), "-m", "pip", "install",
            "--index-url", "https://stable.repo.amd.com/rocm/whl-next/",
            "--extra-index-url", "https://pypi.org/simple",
            f"torch[{extras}]==2.11.0+rocm10.0.0",
            f"torchvision[{extras}]==0.26.0+rocm10.0.0", "numpy<2.3",
        ], check=True)
    else:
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
    for folder, (variant, checksum) in LLAMA_ENGINES.items():
        install_engine(folder, variant, checksum)
    if rocm:
        install_engine("llama-engine-rocm", *ROCM_ENGINE)
        print("ROCm setup complete. Run .venv-rocm/Scripts/python.exe main.py")
    else:
        print("설치 완료. 이제 run.bat으로 실행하세요.")


if __name__ == "__main__":
    main()
