# Contributing to Audire

Thank you for helping improve Audire!

## Local Development Setup

1. Ensure Node.js, Rust (`cargo`), and Tauri v2 prerequisites are installed.
2. Install JS dependencies:
   ```bash
   npm install
   ```
3. Start the desktop app in dev mode:
   ```bash
   npm run tauri dev
   ```
   *(On Windows PowerShell with restricted `.ps1` execution policies, use `npm.cmd`.)*

## Repository Structure

- `src/` — React + TypeScript frontend:
  - `src/components/OperatorApp.tsx` — Operator cockpit UI, keyboard shortcuts, voice controls, and WebView speech bridge
  - `src/components/OutputApp.tsx` & `src/components/SlideCanvas.tsx` — Decoupled projector output window and auto-fitting slide renderer
  - `src/lib/ipc.ts` & `src/types/presentation.ts` — Tauri v2 IPC bindings and shared state types
  - `src/styles/app.css` — Self-contained light/dark CSS tokens and layout (no Tailwind or external UI CDNs)
- `src-tauri/src/` — Rust backend:
  - `bible/` — SQLite + FTS5 database, KJV seeder, 66-book canon, and shorthand reference parser
  - `voice/` — PCM audio capture, VAD, pre-ASR denoiser (`denoise.rs`), Sherpa-ONNX FFI (`asr.rs`), spoken normalizer (`normalize.rs`), context TTL (`context.rs`), Auto-Live gate (`auto_live.rs`), and pipeline (`pipeline.rs`)
  - `commands.rs`, `state.rs`, `lib.rs` — Tauri commands and monotonic presentation state
- `src-tauri/resources/aliases.json` — User-editable phonetic/ASR confusion map loaded before fuzzy matching

## Adding Voice Aliases

If a book name is consistently misheard by ASR, you can add a mapping in [`src-tauri/resources/aliases.json`](src-tauri/resources/aliases.json):

```json
{
  "have a cook": "Habakkuk"
}
```

> Note: Avoid adding unguarded common single English words unless they require an explicit chapter/verse pattern in `normalize.rs`.

## Required Checks Before Opening a PR

Run both checks and confirm zero errors/warnings:

```bash
npm.cmd run build
cargo test --offline --manifest-path src-tauri/Cargo.toml
```
