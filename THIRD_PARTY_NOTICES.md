# Third-party notices

- [comic-text-detector](https://github.com/dmMaze/comic-text-detector) is included as source under GPL-3.0. Its license is retained in `third_party/comic_text_detector/LICENSE`. Example images and fonts are omitted. Its checkpoint is the upstream [release asset](https://github.com/zyddnys/manga-image-translator/releases/tag/beta-0.2.1).
- [LaMa](https://github.com/advimman/lama) and the [big-lama TorchScript checkpoint](https://huggingface.co/signature-ai/big-lama) are Apache-2.0.
- The Windows build uses [PySide6/Qt](https://doc.qt.io/qt-6/licensing.html) under LGPL-3.0, with Qt libraries packaged as separate files.
- [RapidOCR](https://github.com/RapidAI/RapidOCR) and [Manga OCR](https://github.com/kha-white/manga-ocr) recognize text locally. The latter may download its model from Hugging Face.
- Ollama runs separately. No Ollama server, translation LLM, API keys, or captured images are included.

- The Windows release includes the [llama.cpp Windows CPU and Vulkan runtimes](https://github.com/ggml-org/llama.cpp/releases/tag/b12774), licensed under MIT. See `licenses/llama.cpp.txt` and the OpenMP license alongside the engine.
- [Qwen3-1.7B GGUF](https://huggingface.co/ggml-org/Qwen3-1.7B-GGUF) is downloaded on demand and distributed upstream under Apache-2.0.
- [Gemma 4 E2B GGUF](https://huggingface.co/ggml-org/gemma-4-E2B-it-GGUF) is downloaded on demand from its upstream model repository.

- The CUDA build includes the official [PyTorch CUDA 12.8 runtime](https://pytorch.org/get-started/previous-versions/) and [ONNX Runtime DirectML](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html). Their notices are included in the `licenses` directory.
