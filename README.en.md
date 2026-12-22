# Live Screen Translator

[한국어 README](README.md)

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

The **Built-in local engine** is selected by default for new installations. It translates on the CPU or a Vulkan-capable GPU without Ollama or an API key. Select a model and download it, or choose a compatible GGUF file you already have. The app also supports local Ollama, low-spec M2M100 translation, and Google Cloud Translation.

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

### Updates

Starting with v0.8.6, small revision updates can download only changed files from the dedicated update-feed branch. Use the existing in-app update check.
