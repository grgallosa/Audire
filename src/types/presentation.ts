export type OutputState = "live" | "clearText" | "blackScreen" | "holdLogo";

export type DisplayLanguage = "en" | "tl" | "hil";

export type DispatchSource =
  | "manual"
  | "voice"
  | "voiceSuggest"
  | "voiceAutoLive"
  | "restored";

export type DispatchTarget = "preview" | "live";

export interface VerseRecord {
  id: number;
  translation: string;
  bookId: number;
  bookName: string;
  chapter: number;
  verse: number;
  text: string;
}

export interface VerseRef {
  translation: string;
  bookId: number;
  bookName: string;
  chapter: number;
  verseStart: number;
  verseEnd: number;
}

export interface BookInfo {
  id: number;
  name: string;
  chapterCount: number;
  chapterVerses: number[];
}

export interface ParsedReference {
  bookId: number;
  bookName: string;
  chapter: number;
  verseStart: number;
  verseEnd: number;
  wholeChapter: boolean;
  bookOnly: boolean;
}

export interface DisplaySlide {
  reference: VerseRef;
  label: string;
  verses: VerseRecord[];
  source: DispatchSource;
}

export type VoiceEngineKind =
  | "sherpaWhisperLocal"
  | "sherpaOnnxLocal"
  | "groqCloudWhisper"
  | "webViewSpeech";

export type VoiceAsrMode = "local" | "groq";

export interface MicrophoneInfo {
  id: string;
  name: string;
  isDefault: boolean;
}

export interface VoiceSettings {
  microphoneId: string | null;
  modelPath: string | null;
  contextTtlSecs: number;
  autoLiveEnabled: boolean;
  autoLiveDebounceMs: number;
  autoLiveCooldownMs: number;
  versesPerSlide: number;
  denoiseEnabled: boolean;
  enhanceModelPath: string | null;
  hotwordsScore?: number;
  asrMode: VoiceAsrMode;
  groqApiKey?: string | null;
}

export interface VoiceStatusPayload {
  listening: boolean;
  speechDetected: boolean;
  engine: VoiceEngineKind;
  engineLabel: string;
  selectedMicrophoneId: string | null;
  modelPath: string | null;
  contextTtlSecs: number;
  autoLiveEnabled: boolean;
  autoLiveDebounceMs: number;
  autoLiveCooldownMs: number;
  versesPerSlide: number;
  denoiseEnabled: boolean;
  enhanceModelPath: string | null;
  hotwordsScore: number;
  asrMode: VoiceAsrMode;
  hasGroqApiKey: boolean;
  gtcrnActive: boolean;
  activeContextLabel: string | null;
  error: string | null;
}

export type MatchKind = "exact" | "phonetic" | "fuzzy" | "quote";

export type MatchReason =
  | "exact"
  | "nearest-book"
  | "nearest-number"
  | "quote";

export interface VoiceTranscriptPayload {
  text: string;
  normalizedCandidates: string[];
  matchedLabels: string[];
  matchedBook: string | null;
  matchKind: MatchKind | null;
  matchReason: MatchReason | null;
  confidence: number | null;
  isFinal: boolean;
  timestampMs: number;
}

export interface VoiceVadPayload {
  speechDetected: boolean;
  audioLevel: number;
}

export interface VoiceAudioSegmentPayload {
  wavBase64: string;
  durationMs: number;
}

export interface VoiceMatchEvent {
  id: string;
  transcript: string;
  normalizedQuery: string;
  reference: VerseRef;
  label: string;
  snippet: string;
  verses: VerseRecord[];
  source: DispatchSource;
  matchKind: MatchKind;
  reason: MatchReason;
  confidence: number;
  fromContext: boolean;
  timestampMs: number;
}

export interface MonitorInfo {
  id: string;
  name: string;
  x: number;
  y: number;
  width: number;
  height: number;
  scaleFactor: number;
  isPrimary: boolean;
}

export interface RangeQueueStatus {
  currentIndex: number;
  totalSlides: number;
  fullRangeLabel: string;
}

export interface PresentationState {
  outputState: OutputState;
  preview: DisplaySlide | null;
  live: DisplaySlide | null;
  previousLive: DisplaySlide | null;
  liveRangeStatus: RangeQueueStatus | null;
  translation: string;
  displayLanguage: DisplayLanguage;
  translatedTexts: Record<string, string>;
  selectedMonitorId: string | null;
  outputVisible: boolean;
  totalVerses: number;
  revision: number;
}

export type SearchMode = "reference" | "fullText" | "invalidReference";

export interface SearchResponse {
  query: string;
  mode: SearchMode;
  parsedRef: ParsedReference | null;
  bookCandidates: BookInfo[];
  referenceCount: number;
  verses: VerseRecord[];
  error: string | null;
}

export interface SeedReport {
  translation: string;
  inserted: number;
  totalVerses: number;
  alreadySeeded: boolean;
}

export const PRESENTATION_STATE_EVENT = "presentation:state";
export const VOICE_MATCH_EVENT = "voice:match";
export const VOICE_STATUS_EVENT = "voice:status";
export const VOICE_TRANSCRIPT_EVENT = "voice:transcript";
export const VOICE_VAD_EVENT = "voice:vad";
export const VOICE_AUDIO_SEGMENT_EVENT = "voice:audio-segment";
