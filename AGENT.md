# AGENTS.md

Guidelines and architecture context for AI coding agents working on this desktop Bible projection application.

## Project Overview

A low-latency desktop Bible presentation app built with **Tauri (Rust + React/TypeScript)** that enables:
1. Sub-second keyboard-driven Bible verse lookup and full-text search.
2. Decoupled dual-screen projection (Operator Window on primary monitor, frameless Output Window on second screen/projector).
3. Offline live voice-to-verse detection that transcribes speech, parses spoken references, and displays matched verses immediately.

## Tech Stack

- **Shell & Native Layer:** Tauri v2 (Rust) — display enumeration, frameless fullscreen projector window management, audio capture, VAD, streaming ASR, and IPC events.
- **Frontend UI:** React + TypeScript — Operator console and Projector renderer.
- **Database:** Local SQLite with `FTS5` for offline verse lookup and keyword search.
- **Speech Pipeline:** 16 kHz mono PCM capture -> Silero VAD -> streaming local ASR (Vosk / Sherpa-ONNX / Whisper streaming) -> deterministic spoken-reference parser.

## Architecture & Core Invariants

### 1. Dual-Screen Display Isolation
- Keep the **Operator Window** and **Output Window** decoupled; push state updates over Tauri IPC events rather than reloading routes.
- Never block the projector render loop with database queries, audio processing, or heavy React re-renders.
- Always support all four output states: `Live`, `ClearText` (background preserved), `BlackScreen`, and `HoldLogo`.
- Maintain separate state for `preview` (staged manual lookup) and `live` (currently projected). Manual lookup stages to `preview` first; voice `Auto-Live` mode writes directly to `live`.
- Auto-fit verse typography to the output viewport dimensions and character count so text never clips or overflows.

### 2. Fast Lookup & SQLite Schema
- Canonical verse storage uses:
  - `verses(id, translation, book_id, book_name, chapter, verse, text)` indexed on `(translation, book_id, chapter, verse)` where `book_id` is `1..66`.
  - `verses_fts` virtual table using `fts5(text, content='verses', content_rowid='id')`.
- Shorthand parser must resolve compact inputs (`jn316`, `jhn 3 16`, `1co 13:4-7`, `ps 23`) and partial book prefixes before falling back to `FTS5` full-text search.
- Preserve keyboard-first ergonomics: global focus shortcut (`Ctrl+K` / `/`) for the command bar, `Up`/`Down` (and `PageUp`/`PageDown`) to step verses, and single-key output toggles (`Black`, `Clear`, `Undo/Previous`).
- Only bundle public-domain translations (e.g., KJV, WEB, ASV) in the repository; treat copyrighted translations as user-imported data only.

### 3. Live Voice-to-Verse Pipeline
- Run audio capture, VAD, and streaming ASR off the UI thread in Rust; emit partial transcript updates roughly every 200–400 ms.
- Normalize spoken transcripts deterministically before reference matching:
  - Ordinals: `"first"` -> `1`, `"second"` -> `2`, `"third"` -> `3`.
  - Spoken numbers: `"twenty three"` -> `23`, `"one hundred nineteen"` -> `119`.
  - Range/structure tokens: `"chapter"`, `"verse"`, `"verses"`, `"through"`, `"to"`.
  - Known ASR homophones/mishearings for book names (e.g., `"sam"` / `"psalms"` -> `Psalms`).
- Track active context (`book_id`, `chapter`, `updated_at`) for a configurable window (default 2–3 minutes) so follow-ups like `"look at verse 18"` resolve against the current passage.
- **False-Positive Guardrails (Do Not Bypass):**
  - Validate every parsed `(book_id, chapter, verse_start, verse_end)` against actual chapter/verse bounds in SQLite before emitting a match.
  - Apply a configurable debounce (default 300–500 ms) and duplicate-reference cooldown before switching the live projector output.
  - Support both `Suggest` mode (clickable card in Operator UI) and `Auto-Live` mode (immediate display), plus instant rollback to the previous live slide.

## Coding Conventions

- **Rust:** Keep audio/ASR workers cancellation-safe and non-blocking; return typed errors rather than panicking on missing audio devices, unplugged monitors, or malformed references.
- **TypeScript/React:** Share strict payload types between Operator and Output windows for IPC events (`OutputState`, `VerseRef`, `DisplaySlide`, `VoiceMatchEvent`).
- **Deterministic Parsing First:** Prefer pure, unit-tested normalization and parsing functions over LLM calls in the hot path so detection stays offline and sub-second.

## Testing Expectations

- Add unit tests for every parser rule, spoken-number edge case, book alias/mishearing, context follow-up, and out-of-bounds reference rejection (e.g., `John 3:99`, conversational false positives like `"talked to John for three minutes"`).
- Verify multi-verse ranges paginate cleanly (1–2 verses per slide by default) and that switching translations keeps the active canonical `(book_id, chapter, verse)` on screen.
- Test display disconnect/reconnect behavior so unplugging the second screen degrades gracefully without crashing the Operator Window.

## Build Roadmap Context

1. **Milestone 1:** SQLite schema + public-domain seed, shorthand + FTS5 lookup, dual-window IPC sync, auto-fit typography, and `Black`/`Clear` hotkeys.
2. **Milestone 2:** Mic selection, VAD, streaming local ASR, spoken normalization, context tracking, and `Suggest` mode cards.
3. **Milestone 3:** `Auto-Live` immediate projection toggle, debounce/cooldown controls, verse-range stepping, and `Undo / Previous Slide` hotkey.
4. **Milestone 4:** Custom themes/backgrounds, live translation switching, crash-safe last-slide restore, and recorded-sermon stress testing.