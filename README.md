# 화면 번역기 / Live Screen Translator

[English ↓](#english) · [Full English README](README.en.md)

Windows 창이나 화면 영역에서 글자를 인식하고, 번역문을 원문 위치에 표시하는 데스크톱 앱입니다.

- Windows x64 다운로드 (v0.8.7부터 배포판마다 저장소가 다릅니다)
  - [Standard (기본판)](https://github.com/rla850430-del/manga-screen-translator/releases/latest)
  - [NVIDIA판](https://github.com/rla850430-del/manga-screen-translator-nvidia/releases/latest)
  - [AMD ROCm판](https://github.com/rla850430-del/manga-screen-translator-amd-rocm/releases/latest)
- [한국어 사용 설명서](docs/USER_GUIDE.md)
- [개발자 가이드 및 OCR/번역 엔진 확장 방법](docs/DEVELOPMENT.md)

## v0.8 기본 및 고급 모드

기본 모드에서는 프리셋, 대상, 번역 엔진과 모델을 선택합니다. 고급 모드에서 세부 옵션을 조정하고 사용자 프리셋을 저장합니다. 저사양 프리셋은 CPU와 로컬 기계번역을 선택합니다.

## 설치형 및 포터블

- **설치형 (권장)**: Standard는 setup.exe 하나, NVIDIA판과 AMD ROCm판은 setup.exe와 모든 setup-N.bin 파일을 같은 폴더에 내려받아 EXE를 실행하세요.
- **포터블**: ZIP 방식도 제공됩니다. 여러 part로 나뉜 ZIP은 모두 같은 위치에 풉니다. AMD ROCm판은 `C:\MST`처럼 짧은 경로에 푸세요.
- 앱 실행 시 새 버전을 확인해 버전 옆에 알림을 표시합니다. 호환되는 증분 업데이트가 출시되면 변경 파일만 적용할 수 있고, 없으면 전체 설치판 또는 ZIP을 안내합니다.

## Windows 배포판 선택

| 배포판 | 권장 환경 | OCR 실행 방식 |
| --- | --- | --- |
| **Standard (기본판)** | 어느 PC나. ROCm을 지원하지 않는 AMD·Intel GPU 사용자 권장 | 지원 GPU에서 일본어 만화와 일반 화면의 OCR은 DirectML로 가속할 수 있습니다. CPU는 기존 OCR 경로를 사용합니다. |
| **NVIDIA판** | 일본어 만화 OCR을 NVIDIA GPU로 가속하려는 사용자 | 호환 NVIDIA 드라이버가 필요합니다. 배포판에 CUDA 런타임이 포함됩니다. |
| **AMD ROCm판** | AMD Radeon RX 6000(RDNA 2) 이후 GPU 사용자 | 일본어 만화 OCR, 글자 감지, 배경 복원, GGUF 번역을 ROCm으로 가속합니다. [AMD ROCm판 안내](docs/AMD_ROCM.md) |

각 배포판은 자기 저장소에서 업데이트를 받습니다. 앱의 버전 표시에 마우스를 올리면 어느 저장소에서 확인하는지 보입니다.

## Windows에서 실행

배포 ZIP 전체를 풀고 `MangaScreenTranslator.exe`를 실행하세요. 기본 연결 방식인 **내장 로컬 엔진**은 Ollama 설치나 API 키 없이 CPU 또는 Vulkan GPU에서 번역합니다. 처음에는 모델을 고른 뒤 **모델 다운로드**를 누르거나 가지고 있는 **GGUF 파일**을 직접 선택하세요. Google Cloud Translation과 로컬 Ollama 및 저사양 모드(M2M100)도 지원합니다.

## 소스에서 실행과 빌드

Windows x64에서 Python 3.12와 Python Launcher를 설치한 뒤 `setup.bat`을 실행하면 가상 환경, 화면 인식·복원 모델, 내장 번역 엔진을 준비합니다. 이후 `run.bat`으로 실행하세요. 번역용 GGUF는 앱에서 선택한 경우에 다운로드됩니다.

CUDA 버전을 소스에서 빌드하려면 PowerShell에서 `$env:MANGA_TRANSLATOR_TORCH_CUDA = "1"`을 설정한 뒤 `.\setup.bat`을 실행하세요. CUDA를 사용할 수 있는 NVIDIA GPU에서는 일본어 Manga OCR, 만화 감지 및 배경 복원이 GPU에서 실행됩니다.

EXE를 빌드하려면 Python 3.12.1 이상 3.12 계열과 PyInstaller가 필요합니다. `setup.bat`이 만든 가상 환경에서 아래 명령을 실행하세요.

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
.\build-windows.ps1 -Python .\.venv\Scripts\python.exe -Edition standard
```

Windows 배포본은 기본 OCR·감지·복원 모델과 llama.cpp CPU 및 Vulkan 엔진을 포함합니다. 사용자 설정은 Windows 로컬 앱 데이터에, API 키는 Windows 자격 증명 관리자에 저장됩니다.

## 사용한 오픈소스 프로젝트 및 모델

이 앱은 독립적으로 개발한 화면 감시·번역 오버레이에 아래 프로젝트의 소프트웨어와 모델을 통합합니다. 원저작자와 기여자에게 감사드립니다.

- [Hayai OCR v2.7 Supernova](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova) / [ONNX판](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova-onnx) — 일본어 만화 OCR (CUDA 및 DirectML).
- [Manga OCR](https://github.com/kha-white/manga-ocr) — 기존 일본어 만화 OCR 및 대체 경로.
- [RapidOCR](https://github.com/RapidAI/RapidOCR) / [PaddleOCR (PP-OCRv6)](https://github.com/PaddlePaddle/PaddleOCR) — 일반 화면 및 다국어 글자 인식.
- [comic-text-detector](https://github.com/dmMaze/comic-text-detector) — 만화 글자 영역 검출.
- [LaMa](https://github.com/advimman/lama) — 원문 글자 제거와 배경 복원.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — 내장 GGUF 번역 모델 실행.
- [jakoTrans J2KEngine](https://gitgud.io/grommit/j2k) — **honda34 (@grommit)** 개발. 일본어→한국어 경량 로컬 번역 엔진으로, GPU 없이도 빠른 번역을 제공하며 프로젝트 경량화에 크게 기여했습니다. 귀중한 프로젝트와 사용 허가에 감사드립니다. jakoTrans 코드는 MIT 라이선스이며, DLL에 포함된 모델 가중치는 비상업적 용도로만 사용할 수 있습니다.
- [M2M100](https://huggingface.co/facebook/m2m100_418M) / [CTranslate2](https://github.com/OpenNMT/CTranslate2) — 로컬 기계번역 모델 및 추론 엔진.
- [PySide6/Qt](https://www.qt.io/qt-for-python), [ONNX Runtime](https://github.com/microsoft/onnxruntime), [PyTorch](https://github.com/pytorch/pytorch) — UI 및 모델 가속.

자세한 출처와 라이선스는 [서드파티 고지](THIRD_PARTY_NOTICES.md)를 참고하세요.

## 라이선스

이 프로젝트는 AGPL-3.0으로 공개합니다. [라이선스](LICENSE)와 [서드파티 고지](THIRD_PARTY_NOTICES.md)를 참고하세요.

---

## English

A Windows desktop app that recognizes text in a selected window or screen region and overlays the translation in place.

- Download for Windows x64 (each edition has its own repository from v0.8.7)
  - [Standard](https://github.com/rla850430-del/manga-screen-translator/releases/latest)
  - [NVIDIA](https://github.com/rla850430-del/manga-screen-translator-nvidia/releases/latest)
  - [AMD ROCm](https://github.com/rla850430-del/manga-screen-translator-amd-rocm/releases/latest)
- [English user guide](docs/USER_GUIDE.en.md)
- [Developer guide and OCR/translation extension points](docs/DEVELOPMENT.en.md)

## Basic and advanced modes

Choose a preset, target, translation engine and model in Basic mode. Advanced mode exposes detailed settings and custom presets. The low-spec preset selects CPU and offline machine translation.

## Installer and portable packages

Use the single Standard setup EXE, or download the NVIDIA or AMD ROCm setup EXE and all matching setup-N.bin data files into one folder. Portable ZIPs remain available; extract every part into the same folder, and keep the AMD ROCm folder short (for example `C:\MST`). On launch, the app quietly checks for a newer release; compatible incremental updates can be applied on request.

## Choose a Windows edition

| Edition | Hardware | OCR acceleration |
| --- | --- | --- |
| **Standard** | Any PC. Recommended for AMD and Intel GPUs without ROCm support. | DirectML can accelerate Japanese comic and general-screen OCR on supported GPUs. CPU uses the legacy OCR path. |
| **NVIDIA** | For NVIDIA users who want GPU acceleration for Japanese comic OCR. | Requires a compatible NVIDIA driver. The package includes the CUDA runtime. |
| **AMD ROCm** | AMD Radeon RX 6000 (RDNA 2) and newer GPUs. | Japanese comic OCR, text detection, background restoration and GGUF translation run on ROCm. See the [AMD ROCm guide](docs/AMD_ROCM.md). |

Each edition updates from its own repository. Hover over the version label in the app to see which one it checks.

## Set up translation

The **Built-in local engine** is selected by default for new installations. It translates on the CPU or a Vulkan-capable GPU without Ollama or an API key. Select a model and download it, or choose a compatible GGUF file you already have. The app also supports low-spec M2M100 translation and Google Cloud Translation.

To change the menus to English, select **English** under **Interface language** and restart the app.

## Run and build from source

On Windows x64, install Python 3.12 with the Python Launcher, run `setup.bat`, and then run `run.bat`. Setup prepares the virtual environment, OCR and background-restoration models, and the built-in translation engine. Download a translation GGUF from the app when needed.

To prepare a CUDA build, set `$env:MANGA_TRANSLATOR_TORCH_CUDA = "1"` in PowerShell before running `.\setup.bat`. With a compatible NVIDIA GPU, Japanese Manga OCR, comic text detection, and background restoration can run on the GPU.

Building the EXE requires Python 3.12.1 or a newer 3.12 release. After running setup, use PowerShell to run:

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
.\build-windows.ps1 -Python .\.venv\Scripts\python.exe -Edition standard
```

The Windows package includes the standard OCR, detection, and restoration models plus the llama.cpp CPU and Vulkan engines. Settings are saved in local app data, and API keys are stored in Windows Credential Manager.

## Open-source credits

This independently developed screen monitor and translation overlay integrates the following open-source software and models. Thanks to their original authors and contributors.

- [Hayai OCR v2.7 Supernova](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova) / [ONNX export](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova-onnx) — Japanese comic OCR (CUDA and DirectML).
- [Manga OCR](https://github.com/kha-white/manga-ocr) — legacy and fallback Japanese comic OCR.
- [RapidOCR](https://github.com/RapidAI/RapidOCR) / [PaddleOCR (PP-OCRv6)](https://github.com/PaddlePaddle/PaddleOCR) — general-screen and multilingual OCR.
- [comic-text-detector](https://github.com/dmMaze/comic-text-detector) — comic text region detection.
- [LaMa](https://github.com/advimman/lama) — original text removal and background restoration.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) — built-in GGUF translation inference.
- [jakoTrans J2KEngine](https://gitgud.io/grommit/j2k) — developed by **honda34 (@grommit)**. A lightweight Japanese-to-Korean local translation engine that enables fast CPU translation and makes a major contribution to reducing the app's resource requirements. Special thanks for the project and permission to use it. The jakoTrans code is MIT-licensed; the model weights embedded in the DLL are for non-commercial use only.
- [M2M100](https://huggingface.co/facebook/m2m100_418M) / [CTranslate2](https://github.com/OpenNMT/CTranslate2) — offline machine translation model and inference engine.
- [PySide6/Qt](https://www.qt.io/qt-for-python), [ONNX Runtime](https://github.com/microsoft/onnxruntime), [PyTorch](https://github.com/pytorch/pytorch) — desktop UI and model acceleration.

See the [third-party notices](THIRD_PARTY_NOTICES.md) for detailed attribution and licenses.

## License

AGPL-3.0. See the [license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).

### 업데이트

v0.8.6부터 소규모 리비전 업데이트는 GitHub의 별도 update-feed 브랜치에서 변경 파일만 받을 수 있습니다. 기존 업데이트 확인 버튼을 사용하세요.
