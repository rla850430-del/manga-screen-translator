# 화면 번역기 / Live Screen Translator

[English ↓](#english) · [Full English README](README.en.md)

Windows 창이나 화면 영역에서 글자를 인식하고, 번역문을 원문 위치에 표시하는 데스크톱 앱입니다.

- [Windows x64 v0.7.7 다운로드](https://github.com/rla850430-del/manga-screen-translator/releases/tag/v0.7.7)
- [한국어 사용 설명서](docs/USER_GUIDE.md)

## Windows 배포판 선택

| 배포판 | 권장 환경 | OCR 실행 방식 |
| --- | --- | --- |
| **기본판** | AMD 사용자 권장. NVIDIA·Intel PC에서도 사용 가능 | 지원 GPU에서 일본어 만화와 일반 화면의 OCR은 DirectML로 가속할 수 있습니다. CPU는 기존 OCR 경로를 사용합니다. |
| **NVIDIA CUDA판** | 일본어 만화 OCR을 NVIDIA GPU로 가속하려는 사용자 | 호환 NVIDIA 드라이버가 필요합니다. 배포판에 CUDA 런타임이 포함됩니다. |

기본판은 ZIP 하나를 풉니다. NVIDIA CUDA판은 `part1`과 `part2` ZIP을 모두 받아 같은 위치에 풀고, 합쳐진 폴더에서 실행합니다.

## Windows에서 실행

배포 ZIP 전체를 풀고 `MangaScreenTranslator.exe`를 실행하세요. 기본 연결 방식인 **내장 로컬 엔진**은 Ollama 설치나 API 키 없이 CPU 또는 Vulkan GPU에서 번역합니다. 처음에는 모델을 고른 뒤 **모델 다운로드**를 누르거나 가지고 있는 **GGUF 파일**을 직접 선택하세요. Google Cloud Translation과 로컬 및 클라우드 Ollama 연결도 지원합니다.

## 소스에서 실행과 빌드

Windows x64에서 Python 3.12와 Python Launcher를 설치한 뒤 `setup.bat`을 실행하면 가상 환경, 화면 인식·복원 모델, 내장 번역 엔진을 준비합니다. 이후 `run.bat`으로 실행하세요. 번역용 GGUF는 앱에서 선택한 경우에 다운로드됩니다.

CUDA 버전을 소스에서 빌드하려면 PowerShell에서 `$env:MANGA_TRANSLATOR_TORCH_CUDA = "1"`을 설정한 뒤 `.\setup.bat`을 실행하세요. CUDA를 사용할 수 있는 NVIDIA GPU에서는 일본어 Manga OCR, 만화 감지 및 배경 복원이 GPU에서 실행됩니다.

EXE를 빌드하려면 Python 3.12.1 이상 3.12 계열과 PyInstaller가 필요합니다. `setup.bat`이 만든 가상 환경에서 아래 명령을 실행하세요.

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
.\build-windows.ps1 -Python .\.venv\Scripts\python.exe
```

Windows 배포본은 기본 OCR·감지·복원 모델과 llama.cpp CPU 및 Vulkan 엔진을 포함합니다. 사용자 설정은 Windows 로컬 앱 데이터에, API 키는 Windows 자격 증명 관리자에 저장됩니다.

## 라이선스

이 프로젝트는 GPL-3.0으로 공개합니다. [라이선스](LICENSE)와 [서드파티 고지](THIRD_PARTY_NOTICES.md)를 참고하세요.

---

## English

A Windows desktop app that recognizes text in a selected window or screen region and overlays the translation in place.

- [Download v0.7.7 for Windows x64](https://github.com/rla850430-del/manga-screen-translator/releases/tag/v0.7.7)
- [English user guide](docs/USER_GUIDE.en.md)

## Choose a Windows edition

| Edition | Hardware | OCR acceleration |
| --- | --- | --- |
| **Standard** | Recommended for AMD. Also works on NVIDIA and Intel PCs. | DirectML can accelerate Japanese comic and general-screen OCR on supported GPUs. CPU uses the legacy OCR path. |
| **NVIDIA CUDA** | For NVIDIA users who want GPU acceleration for Japanese comic OCR. | Requires a compatible NVIDIA driver. The package includes the CUDA runtime. |

Extract the Standard ZIP to a folder. For the NVIDIA CUDA edition, extract both ZIPs into the same location. Run `MangaScreenTranslator.exe` from the extracted folder.

## Set up translation

The **Built-in local engine** is selected by default for new installations. It translates on the CPU or a Vulkan-capable GPU without Ollama or an API key. Select a model and download it, or choose a compatible GGUF file you already have. The app also supports local Ollama, Ollama Cloud, and Google Cloud Translation.

To change the menus to English, select **English** under **Interface language** and restart the app.

## Run and build from source

On Windows x64, install Python 3.12 with the Python Launcher, run `setup.bat`, and then run `run.bat`. Setup prepares the virtual environment, OCR and background-restoration models, and the built-in translation engine. Download a translation GGUF from the app when needed.

To prepare a CUDA build, set `$env:MANGA_TRANSLATOR_TORCH_CUDA = "1"` in PowerShell before running `.\setup.bat`. With a compatible NVIDIA GPU, Japanese Manga OCR, comic text detection, and background restoration can run on the GPU.

Building the EXE requires Python 3.12.1 or a newer 3.12 release. After running setup, use PowerShell to run:

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
.\build-windows.ps1 -Python .\.venv\Scripts\python.exe
```

The Windows package includes the standard OCR, detection, and restoration models plus the llama.cpp CPU and Vulkan engines. Settings are saved in local app data, and API keys are stored in Windows Credential Manager.

## License

GPL-3.0. See the [license](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).
