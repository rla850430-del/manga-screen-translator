# Live Screen Translator

[한국어 README](README.md)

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
