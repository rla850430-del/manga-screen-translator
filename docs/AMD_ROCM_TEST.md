# AMD ROCm experimental build

This branch is separate from Standard and NVIDIA CUDA builds. Do not install it over a stable release. Its updater is disabled and its configuration is kept separately.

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

## Test procedure

1. Launch the portable EXE from the complete extracted directory, not just the EXE.
2. Choose an installed GGUF or download a small model, set translation and OCR compute to Auto/GPU.
3. Select Japanese comic OCR and translate a static page. Test full restoration and fast text separately.
4. Enable advanced mode and provide the processing log, GPU model, VRAM, AMD driver version, and whether any fallback occurred. The log reports ROCm for the Japanese recognizer and GGUF translation when active.
5. Compare the same page on Standard, and test CPU-only and restart/stop behavior.

AMD docs: https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/llamacpp.html
PyTorch HIP docs: https://docs.pytorch.org/docs/stable/notes/hip.html
