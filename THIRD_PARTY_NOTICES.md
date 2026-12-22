# Third-party notices

This project is licensed under AGPL-3.0. comic-text-detector retains its original GPL-3.0 license and is distributed with this project under section 13 of GPL-3.0.

- [comic-text-detector](https://github.com/dmMaze/comic-text-detector) is included as source under GPL-3.0. Its license is retained in `third_party/comic_text_detector/LICENSE`. Example images and fonts are omitted. Its checkpoint is the upstream [release asset](https://github.com/zyddnys/manga-image-translator/releases/tag/beta-0.2.1).
- [LaMa](https://github.com/advimman/lama) and the [big-lama TorchScript checkpoint](https://huggingface.co/signature-ai/big-lama) are Apache-2.0.
- The Windows build uses [PySide6/Qt](https://doc.qt.io/qt-6/licensing.html) under LGPL-3.0, with Qt libraries packaged as separate files.
- [RapidOCR](https://github.com/RapidAI/RapidOCR) and [Manga OCR](https://github.com/kha-white/manga-ocr) recognize text locally. The latter may download its model from Hugging Face.
- [Hayai OCR v2.7 Supernova](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova/tree/90fc61482c33858ee9ea227cd797f6fdff33345c) inference source is retained in `app/hayai_vendor` (Apache-2.0; license in `licenses/Hayai-OCR.txt`); data weights are downloaded on demand and hash-verified. The integration supplies the default [SigLIP2 NaFlex vision configuration](https://huggingface.co/google/siglip2-base-patch16-naflex) locally.
- The DirectML path uses the official [Hayai ONNX export](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.7-supernova-onnx/tree/22f62c732573c18a5d8cc4c19fd6caab8e93178b) from the same model author. Its inference code is retained and adapted for DirectML; the app verifies the original graph, applies the compatible Reshape attribute change, and verifies the derived graph before execution.
- [PP-OCRv6 Medium](https://github.com/RapidAI/RapidOCR/blob/main/python/MODEL_LICENSES.md) ONNX weights (Apache-2.0) are downloaded on demand from the RapidOCR model registry and hash-verified.
- Ollama runs separately. No Ollama server, translation LLM, API keys, or captured images are included.

- The Windows release includes the [llama.cpp Windows CPU and Vulkan runtimes](https://github.com/ggml-org/llama.cpp/releases/tag/b12774), licensed under MIT. See `licenses/llama.cpp.txt` and the OpenMP license alongside the engine.
- [Qwen3-1.7B GGUF](https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF) is downloaded on demand and distributed upstream under Apache-2.0.
- [Gemma 4 E2B GGUF](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF) is downloaded on demand from its upstream model repository.

- The CUDA build includes the official [PyTorch CUDA 12.8 runtime](https://pytorch.org/get-started/previous-versions/) and [ONNX Runtime DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html). Their notices are included in the `licenses` directory.

- [M2M100 418M](https://huggingface.co/facebook/m2m100_418M) is the on-demand offline machine translation model; [CTranslate2](https://github.com/OpenNMT/CTranslate2) provides inference. See the upstream model card and engine license.
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) is the upstream PP-OCR model project; the application uses ONNX models through RapidOCR.

- The optional Windows installer is built with [Inno Setup](https://jrsoftware.org/isinfo.php) by Jordan Russell and Martijn Laan. The installed application retains its own license and third-party notices.

- [jakoTrans J2KEngine](https://gitgud.io/grommit/j2k) by honda34 (@grommit). Its code is MIT; the jakoTrans model weights embedded in the DLL are for **non-commercial use only**, according to the upstream README. The optional x86 DLL is distributed as a separate release download with the upstream permission and license notice in `licenses/J2KEngine.txt`. jakoTrans is an independent translation engine that provides a compatible `J2KEngine.dll` interface.
- [hdTrans](https://github.com/sokcuri/hdTrans) by Sokcuri is AGPL-3.0-only from v0.9.0 (2026-11-05; MPL-2.0 before). This application does not include hdTrans. It can load an hdTrans `J2KEngine.dll` that the user installs, in a separate host process (`J2KHost.exe`). The license text is in `licenses/hdTrans.txt`.
