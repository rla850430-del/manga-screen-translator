# Live Screen Translator user guide

[한국어 사용 설명서](USER_GUIDE.md) · [English README](../README.en.md)

## Install and launch

1. Download the Standard ZIP or both NVIDIA CUDA ZIPs from the [latest Windows release](https://github.com/rla850430-del/manga-screen-translator/releases/latest).
2. Extract the entire package and run `MangaScreenTranslator.exe`. Extract the two CUDA parts into the same location. Keep the `_internal` folder beside the EXE.
3. Select **English** under **Interface language** and restart the app if you want the menus in English. Choose **Built-in local engine** as your translation backend to translate locally without Python, Ollama, a cloud account, or an API key.

## Choose a translation model

| Model | Download size | Recommended RAM | Recommended dedicated VRAM for GPU use |
| --- | ---: | ---: | ---: |
| Qwen3 1.7B Q4_K_M | 1.28 GB | 8 GB | 4 GB |
| Gemma 4 E2B Q4_0 | 2.84 GB | 12 GB | 8 GB |
| DeepSeek R1 Distill Qwen 7B Q4_K_M | 4.68 GB | 16 GB | 8 GB |
| Gemma 4 12B Q4_0 | 7.22 GB | 24 GB | 16 GB |

Select a model and click **Download model**, or open a compatible text-generation `.gguf` file with **Select GGUF file**. A GGUF selected manually stays in its original location. The model folder field and **Open folder** button show where downloaded or selected models are stored. Choose **Skip** to explore the app before selecting a model.

The built-in engine can translate offline once its translation model is installed. Some OCR models download the first time you use their language or recognition mode. Try the model on your usual content to compare speed and quality. DeepSeek 7B is experimental and can mix in source text or switch languages. If that happens, try Gemma 4 E2B.

The built-in engine offers automatic GPU preference, Vulkan GPU, and CPU options. Automatic mode falls back to the CPU if the GPU engine fails to start. The app displays detected memory and approximate RAM and VRAM recommendations for the selected model.

### Use Ollama

- For **Local Ollama**, start your Ollama server, enter `http://localhost:11434`, click the connection and model check button, and select an installed text-generation model. A default local server does not require an API key.
- For **Ollama Cloud**, enter the API key from your account and use the connection and model check button. Provider charges and account limits may apply.
- When you use an external Ollama server, the app sends recognized text to that server. Saved API keys go into Windows Credential Manager.

### Use local machine translation on the CPU

Select **Local machine translation** and click **Download model** to install M2M100 (about 463 MB). Translation runs offline after setup. Choose Auto (prefer GPU), GPU (CUDA), or CPU. CUDA acceleration uses the NVIDIA CUDA edition and a compatible GPU; if unavailable, translation falls back to CPU. The Standard edition and AMD GPUs use CPU translation. The model is stored in `machine-translation-model` under the app settings folder.

Select **Local machine translation** and choose the source language explicitly. The engine supports English, Japanese, and Chinese to Korean and from Korean. Choose Simplified Chinese for Chinese output.

### Use Google Cloud Translation

1. Follow [Google’s project and billing setup guide](https://docs.cloud.google.com/translate/docs/setup) to enable Cloud Translation. Create an API key on the [Google Cloud credentials page](https://console.cloud.google.com/apis/credentials). Both links are also in the app.
2. Select **Google Cloud Translation**, enter the API key, and set a monthly character limit. The app stores the key in Windows Credential Manager when monitoring starts.
3. Choose the source OCR language and the translation language. Google detects the source language from the text it receives. Screenshots are processed locally.

The default monthly limit is 500,000 characters. Set it to zero to block new requests. The app counts attempted transmissions, keeps the total across restarts, and shows the remaining allowance and next reset in your PC’s time zone. A new usage period starts at midnight Pacific time on the first day of each month. Check the Google Cloud console for usage from other apps or PCs. If a request fails, the app displays the HTTP status and what to check.

## Watch a window or region

1. Choose **Watch a window** or **Watch a screen region**. For window monitoring, select the window and keep it in the foreground while translating. The overlay hides when you switch away. For region monitoring, choose **Select region** and drag over the area. **Show region border** outlines your selection, and **Clear region** removes it and its translation.
2. Choose the recognition mode, source OCR language, and translation language. Start with general recognition for games, tables, and documents. Use the comic mode for speech bubbles and vertical text.
3. Click **Start**. Stop monitoring first when switching between window and region monitoring.

| Shortcut | Action |
| --- | --- |
| `F8` | Toggle the overlay and automatic translation |
| `F9` | Start or stop monitoring |
| `F10` | Translate the current screen again |

In **Manual translation (F10)** mode, monitoring continues and translation starts only when F10 is pressed. Screen changes clear the previous translation and return to waiting. In **Manga / Webtoon (bubbles and horizontal text)** mode, speech-bubble detection and source OCR are retained while translations are displayed horizontally.
| `Alt + 1` | Copy the latest translated text to the clipboard |
| `Alt + 2` | Copy the latest OCR source text to the clipboard |
| `Alt + 3` | Copy the watched window or region with its translation overlay as an image |

Press `Ctrl+V` in an app that accepts the copied text or image.

Choose **Side-by-side layout** to display settings in two columns. The layout and window size remain unchanged when changing the monitoring target or engine. Enable **Close to tray** to keep monitoring after closing the window. Double-click the tray icon to reopen it, or choose **Exit** from the tray context menu to quit.
| `Alt + Numpad +` | Open the region selector. Confirming the selection switches to screen-region monitoring |
| `Alt + Numpad −` | Clear the selection in screen-region mode |

Use `Alt + Numpad +` while another app is in the foreground. If window monitoring is already running, it continues on the selected region. Canceling the drag keeps the previous monitoring target. Drag a new selection to replace an existing region directly.

Turning off the overlay stops new captures, OCR, and translation requests. Turning it on resumes from the current screen. Press F9 to start or stop monitoring. If another app has reserved F8, the translator tries Ctrl+F8. If both shortcuts are unavailable globally, F8 works when the translator window has focus.

## Adjust the overlay

Enable **Allow text beyond bubble bounds** to prioritize the preferred font size when translated text needs more space than the original bubble.

Use **Translation font** to choose a Windows font or a `.ttf`, `.otf`, or `.ttc` file that supports your target language. The font applies to both background restoration and fast text. **Reset to automatic** restores language-based font selection.

**Match original text size** estimates the size of the source text. To specify a size, turn it off and enter the same value for the minimum and maximum sizes. For example, enter `18` in both fields for 18 px. Text may shrink to fit the available space. These settings can change while monitoring.

**Fast text (solid background)** fills the source-text area with its detected background color and displays the translation as text. It skips LaMa restoration and image compositing while retaining OCR and translation.

## OCR and performance

- Select the **OCR device** before starting. Automatic mode tries DirectML for RapidOCR on supported GPUs, including AMD, then falls back to the CPU. The **CPU** option puts text detection and OCR on the CPU. The translation model’s device is configured separately.
- The default **OCR version → New version (recommended)** uses Hayai OCR for Japanese comics via CUDA in the NVIDIA edition or DirectML in the Standard edition on supported GPUs, and PP-OCRv6 Medium for supported general-screen GPU OCR. Required OCR models are downloaded on first use and verified. If unavailable, or when using a CPU, the original OCR is used. Select **Legacy version** to use the original MangaOCR and RapidOCR. The Japanese recognition log identifies the active Hayai OCR or Manga OCR engine.
- Enable **Faster general OCR** for common screens. Turn it off if small text is missing or misread. Japanese manga recognition can group up to four bubble regions at a time.
- Comic mode can overlap OCR and translation in groups of up to eight speech bubbles and display the translated page together. RapidOCR in comic mode can use DirectML for text-line recognition and retry low-confidence regions on the CPU. Identical text-region pixels can reuse an earlier OCR result.
- A screen change clears the previous overlay. The app waits for the screen to settle before processing the next frame. If small changes clear the translation too often, increase the **Screen-change threshold** and restart monitoring. In background-restoration mode, translation and restoration can overlap, so total elapsed time may be shorter than the sum of the stage timings.

## Troubleshooting

- **No overlay.** Check F8 and the overlay setting. In window mode, bring the watched window to the foreground and try F10.
- **Small text is missing or incorrect.** Zoom in on the original text in your browser or viewer, then capture just the relevant area.
- **The local model will not load.** Check that the complete ZIP was extracted and select a ready model. If a custom GGUF was moved, select it again.
- **A model download failed.** Check the connection and free storage, then retry. The app verifies the downloaded file’s checksum.
- **Local Ollama is unreachable.** Check that Ollama is running and try the default address `http://localhost:11434`.

## Update the app

Click **Check for updates** at the top of the window. When a new version is available, choose your edition to start the ZIP download in your browser. Close the running app, extract the new ZIP, and run the new EXE. Extract both CUDA ZIPs to the same location.
