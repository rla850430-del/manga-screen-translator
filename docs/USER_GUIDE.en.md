# Live Screen Translator user guide (v0.8.6)

[한국어 사용 설명서](USER_GUIDE.md) · [Latest Windows download](https://github.com/rla850430-del/manga-screen-translator/releases/latest) · [English README](../README.en.md)

Live Screen Translator recognizes visible text using OCR (optical character recognition), translates it, and overlays the translation near its original position. It is intended for stable screen content such as manga, webtoons, PDFs, images and web documents. It does not modify the source file. Because recognition waits for the screen to settle, fast-changing video subtitles, continuously moving games and live chat are not ideal targets.

This guide follows the [original developer introduction and community feedback](https://gall.dcinside.com/mgallery/board/view/?id=sff&no=1808507), updated to reflect the actual v0.8.6 interface and features.

## 1. Installation and first launch

**Installer (recommended):** Run the single Standard setup EXE; for CUDA, download the setup EXE and every matching setup-N.bin data file to the same folder, then run the EXE. Choose an installation path and optional desktop shortcut. Use Start menu to launch or Windows Settings to uninstall. Portable ZIPs remain available. Neither method deletes the existing settings and downloaded models.

| Edition | Recommended hardware | Installation |
| --- | --- | --- |
| Standard | AMD, Intel, NVIDIA, or CPU-only PCs | Extract the single ZIP |
| NVIDIA CUDA | Compatible NVIDIA GPU for CUDA OCR and accelerated inference | Download and extract both ZIP parts into the same location |

The CUDA edition includes its required runtime and needs a compatible NVIDIA driver. You do not normally need to install Python or the CUDA Toolkit separately. Standard supports DirectML on compatible GPUs and falls back to CPU paths when needed.

1. Download the appropriate edition from the [latest release](https://github.com/rla850430-del/manga-screen-translator/releases/latest).
2. Extract the complete ZIP, not just the EXE. In the CUDA edition, merge the two extracted `MangaScreenTranslator` folders.
3. Run `MangaScreenTranslator.exe`. Keep the `_internal` folder beside the EXE. If native libraries fail to load from a particular path, try a short path containing only ASCII characters, such as `C:\MangaScreenTranslator`.
4. The app opens in Basic mode on a fresh installation. Translation models are not bundled; choose and download a model if using the built-in engine. Some OCR models also download on first use.

## 2. Quick start

### Translate Japanese manga

1. Choose the **Japanese manga (vertical)** preset, or **Japanese manga (horizontal)** if you prefer horizontal translated text.
2. Select **Built-in local engine** and **Gemma 4 E2B**. Click **Download model** if needed and wait until it is ready. Choose Qwen3 1.7B or a different backend if your PC has limited memory.
3. Confirm the source language is Japanese and select your preferred translation language.
4. Choose **Watch a screen region**, click **Select region**, and drag around the comic page. Exclude browser toolbars and other unnecessary content.
5. Click **Start (F9)**. Initial model preparation can take longer than subsequent translations.
6. In automatic mode, turn the page to trigger a new translation. Press F8 to hide or show the overlay and F9 to stop monitoring.

### Translate documents or use a low-spec PC

- Select **Document translation** for PDFs, tables and web pages. Choose the source OCR language explicitly if automatic recognition is inadequate.
- Select the **Low-spec mode** preset for a PC without a capable GPU. Download M2M100 and explicitly select a supported pair (Korean and English, Japanese or Chinese).
- Google Cloud Translation avoids running a translation model locally, although screen capture and OCR still run on the PC.

## 3. Basic and advanced interfaces

| Basic menu | Purpose |
| --- | --- |
| Preset | Apply recognition, display and device settings together |
| Monitoring target | Select a window or screen region |
| Connection method / model | Choose the translation backend and its model |
| Source / translation language | Set the OCR language and translation output language |
| Translation mode | Choose automatic or manual translation |
| Overlay and controls | Start/stop, force translation, show/hide overlay, copy results |
| Close to tray | Choose whether closing the window keeps the app running |

Click **Advanced mode** at the top to reveal OCR, devices, fonts, monitoring thresholds, color settings, preset management and processing logs. Click **Basic mode** to return. The advanced side-by-side option displays two columns; window sizes are remembered separately by layout.

### Presets

| Preset | Recognition and display |
| --- | --- |
| Japanese manga (vertical) | Japanese comic recognition, preserve source direction |
| Japanese manga (horizontal) | Japanese comic recognition, forced horizontal output |
| Multilingual comics/webtoons | Automatic source OCR, comic detection, preserve direction |
| Document translation | Automatic source OCR, general recognition, horizontal output |
| Low-spec mode | Legacy OCR and CPU, M2M100 CPU translation, fast text and faster general OCR |
| Current settings | Keep the current configuration |

You can change the backend, model and source/target languages independently. Adjust the detailed controls in Advanced mode and click **Save preset** to create a custom preset. Only custom presets can be deleted. Unsupported GPU choices are disabled; when a selected preset requests unavailable acceleration, the affected device switches to CPU.

## 4. Monitoring and translation modes

### Watch a screen region (default)

This monitors a rectangle on the desktop rather than an individual application. Select only the comic or document area to avoid translating tabs, address bars or unrelated text. Other windows covering that rectangle can become part of the captured content.

- Click **Select region** or use Alt+Numpad+ to select or replace the region.
- Click **Clear region** or use Alt+Numpad− to clear it.
- **Show region border** in Advanced mode displays the selected area. Hiding the overlay also hides the outline.
- Region shortcuts are only enabled in region-watch mode.

### Watch a window

Select a window from the list; refresh the list if necessary. Keep that window in the foreground while translating. The overlay hides when you switch away. Selecting a full browser window can include address bars and menus. Stop monitoring before switching the target type or translation backend.

### Automatic vs manual

| Mode | Behavior |
| --- | --- |
| Automatic translation | Start OCR and translation after a screen change has settled |
| Manual translation (F10) | Detect changes and translate on F10 or the immediate-translation button. If background translation is enabled, selecting a new region while monitoring also triggers one translation |

Frequent changes can cause repeated processing. Narrow the captured region or use manual mode. A changed screen clears the previous translation. By default, F8 hides the overlay and pauses translation. Enable **Continue translating while the overlay is hidden** in Advanced mode to keep translating in the background.

## 5. Translation backends

| Backend | How it works | Good starting point for |
| --- | --- | --- |
| Built-in local engine | Runs a GGUF LLM on CPU or Vulkan GPU; offline after downloads | Most PCs, context-sensitive translation |
| Local Ollama | Uses an Ollama server and its installed models | Existing Ollama installations |
| Low-spec mode (M2M100) | Small neural translation model, CPU or compatible CUDA | Laptops and CPU-only PCs |
| Google Cloud Translation | Sends OCR text to the Google translation API | PCs that cannot run a local LLM |

### 5.1 Built-in local engine (default)

No separate Ollama installation or API key is required.

| Model | Download | Recommended RAM | Recommended dedicated VRAM | Notes |
| --- | ---: | ---: | ---: | --- |
| Qwen3 1.7B Q4_K_M | ~1.28 GB | 8 GB | 4 GB | Lightweight; translation can be less natural |
| Gemma 4 E2B Q4_0 | ~2.84 GB | 12 GB | 8 GB | Suggested balance of speed and quality |
| Gemma 4 12B Q4_0 | ~7.22 GB | 24 GB | 16 GB | Try if sufficient memory is available |

These are estimated recommendations. Model file size is not the same as working memory, and OCR, restoration and other apps also require memory.

Select a model and click **Download model**. Existing llama.cpp-compatible text-generation GGUF files can be opened through **Select GGUF file** in Advanced mode. **Open folder** shows where models are stored. Device choices are Auto (GPU preferred), GPU (Vulkan) and CPU; compatible AMD and Intel Vulkan drivers can also be used. Auto attempts CPU fallback if GPU startup fails.

### 5.2 Local Ollama

1. Start your Ollama server and prepare a text-generation model.
2. Select **Local Ollama**. For the same PC, use `http://127.0.0.1:11434`; for a different machine, enter its reachable server address.
3. Enter an API key only if the server requires one. For remote servers requiring keys, use HTTPS.
4. Click **Check connection and models** and select an available model.

The server determines model execution and acceleration. OCR text is transmitted to the configured server, so use a trusted endpoint. Ollama Cloud is not supported.

### 5.3 Low-spec mode (M2M100)

M2M100 418M is a compact neural translation model, not a dictionary-only method. Select **Low-spec mode (M2M100)** and click **Download model** (~463 MB). It works offline after setup.

Choose source and target languages explicitly: Korean ↔ English, Japanese or Chinese (use Simplified Chinese for Chinese output). Automatic source selection is not supported for this backend. The NVIDIA CUDA edition can use a compatible CUDA GPU; Standard uses CPU translation. Advanced mode exposes Auto, GPU (CUDA), and CPU options.

### 5.4 Google Cloud Translation

1. Follow [Google Cloud project and billing setup](https://docs.cloud.google.com/translate/docs/setup) to enable the translation API.
2. Create an API key under [Google Cloud credentials](https://console.cloud.google.com/apis/credentials).
3. Select Google Cloud Translation and enter the key. It is saved in Windows Credential Manager when monitoring starts.
4. Set the monthly character limit. The default is 500,000; zero blocks new requests.
5. Choose the source OCR and target translation languages and start monitoring.

The app counts attempted transmissions and shows remaining allowance and the next reset in local time. Its monthly period starts at midnight Pacific time on day one of each month. This is an app-side limit, not a promise of free usage or zero billing. Check [Google Cloud pricing](https://cloud.google.com/translate/pricing) and the console for actual charges and usage from other applications. API errors are shown with status information. Screen images are processed locally; only OCR text is sent to Google.

## 6. OCR and recognition quality

The recognition mode, OCR version and OCR device in Advanced mode are independent from the translation backend.

| Recognition target | New OCR | Legacy OCR | GPU acceleration |
| --- | --- | --- | --- |
| Japanese comics (Japanese selected) | Hayai OCR | Manga OCR | Hayai: CUDA/DirectML; Manga OCR: CUDA |
| English, Chinese, Japanese general screen | PP-OCRv6 Medium on compatible GPUs | PP-OCRv6 Small | DirectML |
| English, Chinese/multilingual comics | PP-OCRv6 Small | PP-OCRv6 Small | Partial text recognition via DirectML |
| Korean, Cyrillic, Thai, Arabic | PP-OCRv5 Mobile | PP-OCRv5 Mobile | DirectML for supported general-screen paths |

These are typical paths; the app can fall back to earlier models or CPU depending on language, hardware and initialization. New OCR weights download and are verified when needed. Hayai can improve Japanese comic recognition, while Manga OCR may be faster on some devices or pages.

Automatic source language uses multilingual OCR; it does not dynamically switch to Hayai/Manga OCR after recognizing Japanese. Explicitly select Japanese for Japanese comics. **Faster general OCR** limits the long edge to 960 px for detection, reducing computation but potentially missing small text; it does not apply to comic mode.

- Start with **New version (recommended)** and **Auto / GPU preferred**. Compare legacy or CPU if accuracy or performance is unsatisfactory.
- Zoom in on small text using the original viewer, and capture only the relevant region.

### VRAM saver for low-memory GPUs

In Advanced mode, the built-in engine's **GPU memory mode** provides Auto (save VRAM at 6 GB or below), Normal, and VRAM saver. Saver runs OCR and restoration on CPU, reduces translation context to 2048 tokens and splits translation into smaller groups; automatic GPU fitting can offload some layers to system RAM. CPU processing speeds vary. Fast text can skip restoration. Compatibility with specific 3, 4 or 6 GB GPUs depends on hardware and drivers and is not guaranteed.

## 7. Overlay appearance

### Background restoration vs fast text

The default restores the original text area using LaMa and composites translated text; this preserves more artwork but adds processing time. **Fast text (solid background)** skips restoration, fills the detected text area with its sampled background color and draws the translation directly. OCR and translation still run.

### Fonts, sizes and colors

- **Translation font**: choose a Windows font or a TTF/OTF/TTC file that supports the output language. Reset to automatic to restore language-based font selection.
- **Match original text size**: estimate the original glyph size. Long translations may need to shrink.
- **Manual size range (px)**: turn off automatic size and set the minimum/maximum. Setting both to 18 prefers 18 px, but text may shrink if space is insufficient.
- **Ellipsize long text**: fit translations inside their boxes. Alt+4 works whenever text is truncated, even with this setting off. Turning this off lets normal layouts extend beyond the original text area to keep the preferred font size. Forced horizontal text keeps its configured expansion cap.
- **Preserve original text color**: use the sampled source color.
- **Translation text color**: choose a custom color which overrides source-color preservation. A contrasting outline helps readability. Reset to automatic to restore the previous color mode.

### Horizontal output from vertical manga (v0.8.6)

Select the horizontal manga preset or enable forced horizontal translation. OCR retains the Japanese reading direction while the output becomes horizontal.

| Option | Behavior |
| --- | --- |
| Horizontal max expansion | 1.0–2.5× original text width; 1.0× does not expand |
| Auto fit (consider neighbours) | Expand toward free space without exceeding the cap, screen edges, or neighbouring OCR areas |
| Horizontal text alignment | Left, center or right |

Avoiding collisions has priority, so some text becomes smaller when free space is limited. If overlap remains, reduce expansion or return to vertical output. Original OCR boxes that already overlap cannot always be separated.

## 8. Performance and monitoring controls

| Advanced control | Purpose |
| --- | --- |
| Capture interval | How often changes are checked; fresh default 150 ms |
| Scroll debounce | Wait for the screen to settle; fresh default 100 ms |
| Screen-change threshold | Higher values ignore smaller changes; fresh default 2.2 |
| Background translation | Keep translating while the overlay is hidden |
| Faster general OCR | Lower detection resolution to improve speed at potential accuracy cost |

If changes trigger too many translations, increase the threshold gradually or wait longer for the screen to settle. Stop and restart monitoring for settings requiring a restart.

Read the advanced log to identify detection, OCR, AI, LaMa and composition times. Some stages run concurrently, so total elapsed time may be lower than the sum of individual stages. Identical screen text may reuse previous results.

- Slow OCR: smaller capture region, appropriate source language, GPU or alternative OCR version.
- Slow AI: smaller local model, GPU execution or an alternative backend.
- Slow LaMa: fast text rendering.
- Constant retranslation: a higher change threshold, narrower region or manual translation.

Diagnostic logs are stored only on this PC and are deleted the next time you start the app more than seven days after the last entry.

## 9. Shortcuts and clipboard

| Shortcut | Action |
| --- | --- |
| F8 | Show/hide translation overlay; hiding pauses translation by default |
| F9 | Start/stop monitoring |
| F10 | Translate the current screen immediately while monitoring |
| Alt+1 / Alt+Num1 | Copy latest translation |
| Alt+2 / Alt+Num2 | Copy original OCR text |
| Alt+3 / Alt+Num3 | Copy the translated screen image including the reading box while overlay is visible and target is active. Enable “Save immediately on capture” in overlay settings to also save the same image as a PNG in your chosen folder. When monitoring a screen region, the “Copy translated image” button also copies the image and saves one PNG if this setting is on. When monitoring a specific window, use the shortcut because clicking the button brings the app to the foreground and hides the overlay. |
| Alt+4 / Alt+Num4 | Read one truncated translation near its original box → next page → next box → close |
| Alt+Numpad+ | Select/replace a region (region-watch mode only) |
| Alt+Numpad− | Clear the region (region-watch mode only) |

The Basic interface also has clipboard buttons. Paste into a compatible app with Ctrl+V. Shortcuts can be unavailable if another program has reserved them. F8 can fall back to Ctrl+F8 or app-window-only behavior.

## 10. Tray, interface language and updating

- **Close to tray** keeps the app running after clicking X. Double-click the tray icon to reopen it or choose Exit from its context menu. Launching a second instance restores the existing window.
- In Advanced mode select **Interface language** (Korean, English or Simplified Chinese) to change menus immediately. New installations default to Korean. Target languages can be searched by their native names or English names.
- The Windows packaged application keeps settings and downloaded models under `%LOCALAPPDATA%\MangaScreenTranslator` by default. API keys are kept in Windows Credential Manager.
- On launch the app quietly displays an update notice beside its version when a newer stable release is available. It does not install updates automatically.
- Click **Check for updates**. If the release contains a compatible incremental ZIP for the installed edition and version (v0.8.2 onward), choose **Update changed files only** and confirm. The app verifies the download, exits, applies the patch, and restarts. If no patch exists or the base installation was changed, use the full installer or portable ZIP.
- To install a full update, completely exit the existing app and run the matching installer using the same install directory. Existing settings and models remain intact.

## 11. Troubleshooting

| Symptom | What to check |
| --- | --- |
| EXE or missing DLL error | Full ZIP extraction, both CUDA parts merged, compatible driver, enough storage |
| No translation | Ready model, OCR language, F8, manual mode/F10, foreground window |
| Incorrect translation | Copy source with Alt+2. If OCR is wrong, adjust input resolution/language; if OCR is correct, try a different translation model |
| Missing small text | Zoom in, use the appropriate OCR mode, disable faster general OCR |
| Tiny or overlapping text | Auto font size, horizontal expansion/alignment, vertical preset |
| Text invisible on dark backgrounds | Disable original color preservation or pick a lighter custom color |
| Slow translation | Inspect advanced OCR/AI/LaMa timings and adjust the slowest stage |
| Ollama connection failure | Running server, address/port, optional API key/HTTPS, models |
| Google API error | API enabled, credential/billing setup and monthly app limit |
| App remains after closing | Close-to-tray setting; use the tray Exit command |

When reporting a problem, include the version and edition, CPU/GPU/RAM, translation backend and model, recognition mode, source language, and relevant advanced logs/timings. Remove private data and API keys from reports.

## Open-source credits

See [third-party notices](../THIRD_PARTY_NOTICES.md) and the [project README](../README.en.md) for the upstream OCR, detection, restoration and translation projects and their licenses.

### DLL translation (Japanese → Korean)

Select Japanese as source and Korean as target, then choose DLL translation. Download jakoTrans J2K (x86), or select a compatible x86 DLL. The Installed DLLs list lets you switch between downloaded and previously selected engines. For a compatible x86 DLL, keep its required data folders alongside it.

Advanced settings allow left-to-right or right-to-left vertical columns. The region outline is red during monitoring and cyan when stopped.

## Repository-based updates

Starting with v0.8.6, the existing update button can also install revisions of the same version (r1, r2, etc.). Only changed files are applied after exit, preserving settings and downloaded models.
