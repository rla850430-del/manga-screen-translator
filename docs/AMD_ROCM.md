# AMD ROCm edition

The AMD ROCm edition is published from its own repository, https://github.com/rla850430-del/manga-screen-translator-amd-rocm, and updates from there. It installs next to Standard and NVIDIA builds in its own folder (`%LOCALAPPDATA%\Programs\MST-AMD-ROCm` by default) and keeps its own settings.

**Keep the path short.** Some ROCm runtime files sit 174 characters deep inside the program folder, and Windows refuses paths longer than 260 characters unless long paths are enabled. Keep the default install folder, and extract the portable ZIP parts to a short folder such as `C:\MST`.

- Windows x64, compatible AMD graphics driver and ROCm-supported GPU. The consumer bundle includes RDNA 2 (RX 6000), RDNA 3, RDNA 3.5, and RDNA 4 device wheels; excludes RX 5000 and Instinct MI series. Actual Windows ROCm support varies by GPU and driver.
- Japanese Hayai / Manga OCR, comic text detector and LaMa: PyTorch HIP (ROCm 10.0).
- General OCR: existing ONNX DirectML/CPU path.
- GGUF translation: ROCm llama.cpp b12774 first, Vulkan next; Auto mode can fall back to CPU.
- M2M100 and J2K DLL: CPU (CTranslate2 CUDA is NVIDIA-only).
- If a ROCm OCR/LaMa operation fails, the component can fall back to CPU. A supported GPU and sufficient memory are needed.

## Build from source

In PowerShell with Python 3.12:
```powershell
$env:MANGA_TRANSLATOR_TORCH_ROCM = "1"
python setup-source.py
.venv-rocm/Scripts/python.exe -m pip install pyinstaller
./build-windows.ps1 -Python .venv-rocm/Scripts/python.exe -Edition rocm
```

## Reporting a problem

1. For the portable ZIP, extract every part into the same folder and launch the EXE from there.
2. Enable advanced mode and include the processing log, GPU model, VRAM, AMD driver version, and whether any fallback to CPU occurred. The log reports ROCm for the Japanese recognizer and GGUF translation when active.
3. If possible, compare the same page on the Standard edition.

AMD docs: https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/llamacpp.html
PyTorch HIP docs: https://docs.pytorch.org/docs/stable/notes/hip.html
