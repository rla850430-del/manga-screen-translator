# Developer guide

[한국어 개발자 가이드](DEVELOPMENT.md) · [User guide](USER_GUIDE.en.md) · [License](../LICENSE)

This document explains the architecture and extension points so other developers can reuse or replace OCR, translation, restoration, UI and deployment components independently.

## 1. Getting started

Use Windows x64, Python 3.12 and the Python Launcher.

- Standard: run `setup.bat` from the repository root.
- NVIDIA CUDA: set `$env:MANGA_TRANSLATOR_TORCH_CUDA = "1"` in PowerShell and run `.\setup.bat`.
- Run `run.bat` to launch from source. Use separate workspaces/virtual environments when developing both variants.

From source, settings default to the repository's `config.json`. Packaged builds use `%LOCALAPPDATA%\MangaScreenTranslator`. Set `MANGA_TRANSLATOR_CONFIG_DIR` to a dedicated test directory to avoid changing existing user settings or downloads. API keys are stored in Windows Credential Manager.

## 2. Architecture

```text
main.py
  └─ MainWindow (app/main_window.py + app/ui/)
       └─ MonitorWorker (app/worker.py)
            ├─ ScreenCapturer (app/capture.py)
            └─ TranslationPipeline (app/pipeline.py)
                 ├─ OCRFactory (detector + recognizer)
                 ├─ FrameOCRFilter (false-positive and duplicate cleanup)
                 ├─ TranslationBackend
                 ├─ BackgroundRestorer
                 └─ renderer (text placement and compositing)
            → Qt overlay (app/overlay.py)
```

| Module | Responsibility |
| --- | --- |
| `app/config.py`, `app/languages.py` | Settings, stable language and recognition identifiers |
| `app/capture.py` | Windows capture, physical coordinates, DPI and change detection (`FrameSignature`: one grayscale thumbnail per capture) |
| `app/worker.py` | Monitoring loop, cancellation, waiting, result signals |
| `app/pipeline.py` | Frame processing, engine reuse, OCR/translation/restoration orchestration. Stages: `_recognize_comic`/`_recognize_screen` → `_translate` → `_compose_text_overlay`/`_compose_restored_patch` |
| `app/ocr/` | Replaceable detection, recognition and restoration adapters |
| `app/translation/`, `app/translation_backends.py` | LLM requests/responses and backend selection |
| `app/embedded_engine.py` | llama.cpp runtime and GGUF models |
| `app/google_translation.py`, `app/machine_translation.py` | Google and M2M100 backends |
| `app/renderer.py`, `app/overlay.py` | Layout, alignment, collision avoidance, font/color and display |
| `app/ui/` | Widget layout, settings, presets, models, monitoring, hotkeys, updates |
| `app/i18n/`, `app/localization.py` | UI language catalogs and live translation |
| `app/updates.py`, `deployment/` | Release discovery, installers, portable and incremental packages |
| `app/hayai_vendor/`, `third_party/` | Upstream code and notices |

Keep heavy OCR and translation outside the Qt GUI thread. The worker cancels obsolete frames when the screen changes so stale results do not overwrite newer screens. Reuse loaded models and follow the existing server cleanup lifecycle.

## 3. OCR modules and extension points

| Under `app/ocr/` | Responsibility |
| --- | --- |
| `common.py` | Detected blocks, shared coordinate/text/color helpers |
| `interfaces.py` | Detector, comic and screen recognizer, restorer protocols |
| `factory.py` | Engine selection and CPU/GPU fallback |
| `filtering.py` | Per-frame oversized-glyph and overlapping-text cleanup |
| `comic_detector.py` | comic-text-detector detection and segmentation |
| `manga.py` | Legacy Japanese Manga OCR |
| `hayai.py` | Hayai Japanese OCR and fallback |
| `rapid.py` | Multilingual RapidOCR and grouping |
| `preferred_rapid.py` | Preferred PP-OCRv6 Medium with fallback |
| `acceleration.py` | DirectML and language support |
| `restoration.py` | LaMa background restoration |

The original `app.vision` and `app.ocr_upgrade` import paths remain available. New code should use the more specific modules. Model downloads and integrity checks are located in `app/ocr_assets.py`.

### Data contracts

- Input: OpenCV BGR `numpy.ndarray`, H×W×3, `uint8`.
- Text mask: H×W single-channel `uint8`; positive pixels identify source text.
- `DetectedBlock.xyxy`: image-local pixel bounds `(left, top, right, bottom)`, not desktop coordinates.
- `lines`: text-line polygons; `vertical`: original orientation; `fg_rgb`/`bg_rgb`: RGB colors.
- Write recognition to `block.text`. Preserve reading order, including when unrecognized blocks are discarded.

The protocols do not require inheritance. Implement the documented signatures and inject adapters using `OCRFactory`/the `OCRBackendFactory` protocol. For example, to replace the legacy Japanese recognizer:

```python
from app.config import AppConfig, DETECTION_MODES, SOURCE_LANGUAGES
from app.ocr.factory import OCRFactory
from app.pipeline import TranslationPipeline

# Assume MyJapaneseRecognizer implements ComicRecognizer and accepts device.
config = AppConfig(
    source_language=SOURCE_LANGUAGES[1],
    detection_mode=DETECTION_MODES[0],
    ocr_profile="legacy",
)
factory = OCRFactory(manga=MyJapaneseRecognizer)
pipeline = TranslationPipeline(config, ocr_factory=factory)
try:
    result = pipeline.process_frame(bgr_image)
finally:
    pipeline.close()
```

This assumes a configured and ready translation model and a BGR image. For OCR-only tests, call `recognize_blocks` or `detect_and_recognize_general` on the relevant adapter. When adopting a new default engine, test the factory routing and failure/fallback cases before exposing new UI settings.

### Frame-local OCR filtering

`OCRFilterPolicy` in `app/ocr/filtering.py` centralizes the oversized-glyph ratio (5.0) and spatial overlap thresholds. The glyph estimator uses the median thickness of oriented text lines rather than the height of a whole paragraph; short recognition results are also checked for excessive per-character advance. A reference size requires at least two comparable blocks in the same frame. Insufficient geometry is not a reason to discard text. `FrameOCRFilter` shares the reference and duplicate history across comic OCR batches. Duplicate source text at overlapping positions is skipped before translation; different readings producing identical overlapping translations are filtered before rendering. Repeated dialogue at separate locations is retained. See `tests/test_ocr_filtering.py` for threshold and integration regression tests.

## 4. Translation backends

The `TranslationBackend` protocol in `app/translation_backends.py` provides `translate_batch(texts)` and `update_settings(**settings)`. Return one output per input in identical order.

- `translation/llm.py`: embedded llama.cpp or Ollama LLM, batched JSON, cache and per-item retries.
- `translation/ollama.py`: HTTP connection, model discovery and chat transport.
- `translation/parsing.py`: JSON parsing and reasoning-tag cleanup.
- `translation_backends.BACKEND_FACTORIES`: factories for `embedded`, `ollama`, `google`, `machine`.
- `app/translator.py` retains existing public import paths and names.

Implement the protocol and supply a factory returning the translator and optional owned embedded engine. A caller can inject a `translation_factory` into the pipeline instead of changing global defaults. If adding a new user-facing selection, update the configuration and relevant UI, preserving existing settings. Use EmbeddedEngine for server lifecycle management rather than starting a server per OCR block.

For example, a test or external translator that does not need the embedded server can be injected as follows. The second return value, `None`, means there is no EmbeddedEngine owned by the pipeline.

```python
def create_my_backend(config):
    return MyTranslator(config.source_language, config.target_language), None

pipeline = TranslationPipeline(config, translation_factory=create_my_backend)
```

See [`tests/test_ocr_modularity.py`](../tests/test_ocr_modularity.py) for a runnable example injecting a detector, OCR adapter and translator together and processing a frame without downloading models.

## 5. UI, presets and localization

| Under `app/ui/` | Responsibility |
| --- | --- |
| `layout.py` | Header, settings panels, basic/advanced layout |
| `settings.py`, `presets.py` | Settings collection, presets, live language, appearance |
| `backend.py`, `downloads.py` | Backend/model management, hardware guidance and downloads |
| `monitoring.py`, `hotkeys.py` | Monitoring controls/results, region, clipboard, shortcuts |
| `updates.py` | Release notification and confirmed update workflow |

MainWindow composes these modules and owns shared Qt state and native lifecycle events. Preserve disabled/enabled control transitions during monitoring and downloads. Add localized UI strings using `self._tr("Korean source key")` and matching catalog entries in `app/i18n/en.py` and `app/i18n/zh.py`. User text, model names and existing logs are not retranslated when switching the UI language. Existing saved language/mode/preset keys require migration if renamed.

## 6. Tests

From the repository root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests
```

Unit tests cover engine routing/fallbacks, translation caching, layout/color, language/presets, VRAM options, update integrity and packaging. With the required models prepared, use `main.py --smoke-test <report-file>` for local recognition/detection/restoration and optional runtime checks. `tests/verify_ui.py` checks the UI in offscreen mode; `tests/verify_pipeline.py` is a model/server-dependent integration script. Isolate test configuration and downloads from end-user settings.

Review behavior when modifying modules:

- Settings and presets still load; all three UI languages and both layouts work.
- CPU, DirectML and CUDA preserve their intended fallback policies.
- Stop/cancel clears outdated work and releases model/server resources.
- Translation/layer placement preserves order, positions, font/color and collision rules.
- User credentials, settings and downloaded weights are excluded from release assets.

## 7. Build and package Windows releases

Use Python 3.12.1+ within the 3.12 series and PyInstaller 6.22.3.

```powershell
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
.\build-windows.ps1 -Python .\.venv\Scripts\python.exe -Edition standard
```

For a CUDA or AMD ROCm environment pass `-Edition cuda` or `-Edition rocm`. The build generates `dist/MangaScreenTranslator/release-info.json` with its version and edition. The shared pinned model checksums are defined under `deployment/`.

Full Windows packaging, including an installer (adjust compiler path):

```powershell
.\.venv\Scripts\python.exe -m deployment.package_release .\dist\MangaScreenTranslator .\artifacts --stage .\release-stage\v0.8.7-standard --iscc "C:\Program Files (x86)\Inno Setup 6\ISCC.exe"
```

- `--stage` must be a new, separate directory (keep it short for AMD ROCm: its internal paths reach 174 characters and Inno Setup cannot read paths over 260); one verified, normalized tree is used by the portable and installer packages.
- Add `--previous-build <path>` to generate an incremental ZIP against an actual previously published tree of the same edition.
- Each edition is published from its own repository (`app/editions.py`): Standard from this repository, NVIDIA from `manga-screen-translator-nvidia`, AMD ROCm from `manga-screen-translator-amd-rocm`. File names start with the edition, e.g. `MangaScreenTranslator-NVIDIA-v0.8.7-windows-x64-setup.exe`.
- GPU editions are split below the GitHub asset-size limit (installer `setup.exe` + `setup-N.bin`, portable `portable-partN.zip`, as many parts as needed). Repeat `--previous-zip <path>` to reuse earlier compressed-size information.
- Retain the actual published **canonical trees** for future incremental updates. Base-file hashes must match; do not force a patch on modified files or a different edition.
- Exclude settings, credentials and separately downloaded model weights. Build scripts include the required detection/restoration weights and runtime dependencies.
- Verify binaries, ZIP integrity, real installation/launch and incremental application. Ensure the release version, asset hashes and documentation are consistent before publication.

## 8. Upstream code and licensing

This project is licensed under AGPL-3.0. comic-text-detector retains its original GPL-3.0 license and is distributed with this project under section 13 of GPL-3.0. Retain original notices and licenses under `third_party/comic_text_detector` and `app/hayai_vendor`. Review the distribution conditions for new code and model weights independently, and update [third-party notices](../THIRD_PARTY_NOTICES.md).

## Repository-based revision updates (v0.8.6+)

The initial revision is r1. For small changes, increase `APP_REVISION` in `app/updates.py`, commit the source, and run the normal PyInstaller build for each edition. No new installer, portable archive or GitHub Release is required. Each edition has its own feed: the `update-feed` branch of its distribution repository. Prepare one edition at a time in a separate checkout of that branch:

```powershell
git clone --branch update-feed --single-branch https://github.com/rla850430-del/manga-screen-translator-nvidia.git feed-nvidia
.\publish-repository-update.ps1 -Edition cuda -Python .\.venv\Scripts\python.exe -FeedCheckout .\feed-nvidia -Previous <old NVIDIA stage> -Build <new NVIDIA dist> -StageRoot .\release-stage\v0.8.7-r2-cuda
```

The script refuses a checkout of another edition's repository. `-LegacyFeed` allows this repository's feed for another edition; use it only for the one patch that moves apps released before the split (v0.8.6 and older, which read this repository's feed) to v0.8.7. Review and verify the staged feed changes, then commit and push the feed branch (or use `-Publish`). The manifest selects exact base revisions and editions. Patches are split into 50 MiB chunks and verified by SHA-256 after joining. Identical patch payloads are content-addressed; differing edition binaries receive separate patches. Retain previous canonical stages to generate and test patches. Historical routes remain available and downgrades or mismatched bases are rejected.
