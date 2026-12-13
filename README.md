# Audire

A low-latency desktop Bible projection app built with **Tauri v2 (Rust + React/TypeScript)** and local **SQLite FTS5**.

Audire pairs fast keyboard-first scripture lookup with a decoupled dual-monitor stage output and optional offline voice-to-verse detection.

![Audire Operator Cockpit](docs/audire-ui.png)

## Features

- **Offline SQLite FTS5 Bible Lookup:**
  - Deterministic reference parser supporting compact shorthand (`jn316`, `ps119105`), spaced input (`jhn 3 16`), ranges (`1co 13:4-7`), whole-chapter/book browsing (`ps 23`, `Romans`), Roman numerals, and ambiguous prefix candidates.
  - Automatic fallback to `verses_fts` (`FTS5`) full-text keyword search when input is not a canonical reference.
  - Inline Book / Chapter / collapsible Verses quick-jump bar.
- **Dual-Monitor Stage Output:**
  - **Operator Window** (primary monitor) and frameless **Output Window** (secondary monitor/projector) synced over monotonic Tauri IPC events with zero page reloads.
  - Auto-fitting stage typography that scales to viewport dimensions and verse length without clipping.
  - Persists the selected monitor and last displayed slide locally.
- **Voice Detection Engine:**
  - Native Windows 16 kHz mono PCM capture with lightweight VAD and pre-ASR audio cleanup (80 Hz high-pass filter, RMS auto-gain/limiter, optional GTCRN `.onnx` speech enhancement).
  - Supports **Sherpa-ONNX Local** streaming ASR with automatic **WebView `SpeechRecognition`** fallback (`en-PH`, `en-US`, `en-GB`).
  - Rolling transcript window, spoken ordinal/cardinal normalization, 66-book phonetic/fuzzy matching, user-editable `aliases.json` confusion map, context memory TTL (`"verse 18"` follow-ups), `FTS5` spoken-quote fallback, and **Auto-Live** debounce/cooldown gating with multi-verse range chunking.
- **Flat Monochrome Cockpit UI:**
  - Viewport-locked layout with `1px` hairline borders, side-by-side `16:9` Preview and Live monitors, and a Light / Dark theme toggle.

## Keyboard Shortcuts

| Shortcut | Action |
| --- | --- |
| `Ctrl+K` or `/` | Focus scripture command bar |
| `Enter` | Stage selected verse to Preview (or send staged Preview Live) |
| `Shift+Enter` | Send selected verse directly to Live |
| `Up` / `Down` or `PageUp` / `PageDown` | Step through verses / multi-verse range chunks |
| `L` | Output **Live** |
| `C` | Output **Clear Text** |
| `B` | Output **Black Screen** |
| `H` | Output **Hold / Logo** |
| `U` | **Undo** last Live transition |

## Prerequisites

- **Node.js** (v20+ recommended) and `npm`
- **Rust** toolchain (`rustup`, `cargo`)
- **Tauri v2 Windows prerequisites:** Microsoft Edge WebView2 Runtime and C/C++ build tools (MSVC or MinGW-w64)

## Getting Started

```bash
# Install frontend dependencies
npm install

# Run in development mode
npm run tauri dev

# Build production bundle
npm run tauri build
```

> **Windows PowerShell note:** If PowerShell execution policy blocks `npm`, use `npm.cmd` (for example, `npm.cmd run build`).

## Optional: Local Sherpa-ONNX Setup

Large model weights and runtime DLLs are excluded from Git. Without local model files, Audire falls back to WebView `SpeechRecognition` when available.

To enable **Sherpa-ONNX Local** offline transcription on Windows:

1. Download the **Sherpa-ONNX v2.0.4** Windows x64 shared libraries (`onnxruntime.dll`, `onnxruntime_providers_shared.dll`, `sherpa-onnx-c-api.dll`, `sherpa-onnx-cxx-api.dll`) from [k2-fsa/sherpa-onnx releases](https://github.com/k2-fsa/sherpa-onnx/releases).
2. Download a streaming English Zipformer transducer model (tested with `sherpa-onnx-streaming-zipformer-en-20M-2023-02-17`) containing `encoder-*.onnx`, `decoder-*.onnx`, `joiner-*.onnx`, and `tokens.txt`.
3. Place the DLLs and model files inside `src-tauri/resources/sherpa-onnx/` (or configure a custom model directory in Voice Settings).
4. Optional: Edit [`src-tauri/resources/aliases.json`](src-tauri/resources/aliases.json) to patch recurring mic or accent slips (for example `"have a cook": "Habakkuk"`) without recompiling.

## Bible Data & Licensing

Audire bundles the public-domain **King James Version (KJV)** in [`src-tauri/resources/kjv.json`](src-tauri/resources/kjv.json) and seeds it idempotently into a local SQLite database on first launch. Do not commit copyrighted Bible translations to this repository.

## Testing & Verification

```bash
# TypeScript check + Vite production build
npm.cmd run build

# Rust unit tests (offline)
cargo test --offline --manifest-path src-tauri/Cargo.toml
```

## License

MIT — see [LICENSE](LICENSE).
