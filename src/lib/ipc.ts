import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { getCurrentWebviewWindow } from "@tauri-apps/api/webviewWindow";

import {
  PRESENTATION_STATE_EVENT,
  VOICE_MATCH_EVENT,
  VOICE_STATUS_EVENT,
  VOICE_TRANSCRIPT_EVENT,
  VOICE_VAD_EVENT,
  VOICE_AUDIO_SEGMENT_EVENT,
  type BookInfo,
  type DisplayLanguage,
  type DispatchSource,
  type DispatchTarget,
  type MicrophoneInfo,
  type MonitorInfo,
  type OutputState,
  type PresentationState,
  type SearchResponse,
  type SeedReport,
  type VerseRecord,
  type VoiceAudioSegmentPayload,
  type VoiceMatchEvent,
  type VoiceSettings,
  type VoiceStatusPayload,
  type VoiceTranscriptPayload,
  type VoiceVadPayload,
} from "../types/presentation";

export function detectWindowRole(): "operator" | "output" {
  const params = new URLSearchParams(window.location.search);
  if (params.get("window") === "output") {
    return "output";
  }
  try {
    const label = getCurrentWebviewWindow().label;
    if (label === "output") {
      return "output";
    }
  } catch {
    // Non-Tauri browser preview fallback.
  }
  return "operator";
}

export function getPresentationState(): Promise<PresentationState> {
  return invoke<PresentationState>("get_presentation_state");
}

export function seedDatabase(customPath?: string): Promise<SeedReport> {
  return invoke<SeedReport>("seed_database", { customPath: customPath ?? null });
}

export function listBooks(): Promise<BookInfo[]> {
  return invoke<BookInfo[]>("list_books");
}

export function searchScripture(
  query: string,
  limit = 60,
): Promise<SearchResponse> {
  return invoke<SearchResponse>("search_scripture", { query, limit });
}

export function dispatchSlide(
  target: DispatchTarget,
  verses: VerseRecord[],
  source: DispatchSource = "manual",
): Promise<PresentationState> {
  return invoke<PresentationState>("dispatch_slide", { target, verses, source });
}

export function stagePreview(verses: VerseRecord[]): Promise<PresentationState> {
  return invoke<PresentationState>("stage_preview", { verses });
}

export function goLive(verses?: VerseRecord[]): Promise<PresentationState> {
  return invoke<PresentationState>("go_live", { verses: verses ?? null });
}

export function stepVerse(
  target: DispatchTarget,
  delta: number,
): Promise<PresentationState> {
  return invoke<PresentationState>("step_verse", { target, delta });
}

export function setOutputMode(mode: OutputState): Promise<PresentationState> {
  return invoke<PresentationState>("set_output_mode", { mode });
}

export function undoLive(): Promise<PresentationState> {
  return invoke<PresentationState>("undo_live");
}

export function setDisplayLanguage(
  lang: DisplayLanguage,
): Promise<PresentationState> {
  return invoke<PresentationState>("set_display_language", { lang });
}

export function saveVerseTranslations(
  lang: DisplayLanguage,
  entries: Array<{ verseId: number; text: string }>,
): Promise<PresentationState> {
  return invoke<PresentationState>("save_verse_translations", {
    lang,
    entries,
  });
}

export function listMonitors(): Promise<MonitorInfo[]> {
  return invoke<MonitorInfo[]>("list_monitors");
}

export function selectMonitor(monitorId: string): Promise<PresentationState> {
  return invoke<PresentationState>("select_monitor", { monitorId });
}

export function setOutputVisible(visible: boolean): Promise<PresentationState> {
  return invoke<PresentationState>("set_output_visible", { visible });
}

export function subscribePresentationState(
  handler: (state: PresentationState) => void,
): Promise<UnlistenFn> {
  return listen<PresentationState>(PRESENTATION_STATE_EVENT, (event) => {
    handler(event.payload);
  });
}

export function listMicrophones(): Promise<MicrophoneInfo[]> {
  return invoke<MicrophoneInfo[]>("list_microphones");
}

export function getVoiceStatus(): Promise<VoiceStatusPayload> {
  return invoke<VoiceStatusPayload>("get_voice_status");
}

export function getGroqApiKey(): Promise<string | null> {
  return invoke<string | null>("get_groq_api_key");
}

export function startVoiceListening(): Promise<VoiceStatusPayload> {
  return invoke<VoiceStatusPayload>("start_voice_listening");
}

export function stopVoiceListening(): Promise<VoiceStatusPayload> {
  return invoke<VoiceStatusPayload>("stop_voice_listening");
}

export function updateVoiceSettings(
  settings: VoiceSettings,
): Promise<VoiceStatusPayload> {
  return invoke<VoiceStatusPayload>("update_voice_settings", { settings });
}

export function ingestVoiceTranscript(
  transcript: string,
  isFinal = false,
  alternatives?: string[],
): Promise<VoiceMatchEvent[]> {
  return invoke<VoiceMatchEvent[]>("ingest_voice_transcript", {
    transcript,
    isFinal,
    alternatives: alternatives ?? null,
  });
}

export function acceptVoiceSuggestion(
  target: DispatchTarget,
  verses: VerseRecord[],
): Promise<PresentationState> {
  return invoke<PresentationState>("accept_voice_suggestion", {
    target,
    verses,
  });
}

export function subscribeVoiceMatches(
  handler: (match: VoiceMatchEvent) => void,
): Promise<UnlistenFn> {
  return listen<VoiceMatchEvent>(VOICE_MATCH_EVENT, (event) => {
    handler(event.payload);
  });
}

export function subscribeVoiceStatus(
  handler: (status: VoiceStatusPayload) => void,
): Promise<UnlistenFn> {
  return listen<VoiceStatusPayload>(VOICE_STATUS_EVENT, (event) => {
    handler(event.payload);
  });
}

export function subscribeVoiceTranscript(
  handler: (transcript: VoiceTranscriptPayload) => void,
): Promise<UnlistenFn> {
  return listen<VoiceTranscriptPayload>(VOICE_TRANSCRIPT_EVENT, (event) => {
    handler(event.payload);
  });
}

export function subscribeVoiceVad(
  handler: (vad: VoiceVadPayload) => void,
): Promise<UnlistenFn> {
  return listen<VoiceVadPayload>(VOICE_VAD_EVENT, (event) => {
    handler(event.payload);
  });
}

export function subscribeVoiceAudioSegments(
  handler: (seg: VoiceAudioSegmentPayload) => void,
): Promise<UnlistenFn> {
  return listen<VoiceAudioSegmentPayload>(VOICE_AUDIO_SEGMENT_EVENT, (event) => {
    handler(event.payload);
  });
}
