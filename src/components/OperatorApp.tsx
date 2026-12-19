import { useCallback, useEffect, useMemo, useRef, useState } from "react";

import {
  acceptVoiceSuggestion,
  getGroqApiKey,
  getPresentationState,
  getVoiceStatus,
  goLive,
  ingestVoiceTranscript,
  listBooks,
  listMicrophones,
  listMonitors,
  saveVerseTranslations,
  searchScripture,
  seedDatabase,
  selectMonitor,
  setDisplayLanguage,
  setOutputMode,
  setOutputVisible,
  stagePreview,
  startVoiceListening,
  stepVerse,
  stopVoiceListening,
  subscribePresentationState,
  subscribeVoiceAudioSegments,
  subscribeVoiceMatches,
  subscribeVoiceStatus,
  subscribeVoiceTranscript,
  subscribeVoiceVad,
  undoLive,
  updateVoiceSettings,
} from "../lib/ipc";
import { GroqAsrError, transcribeWithGroqWhisper } from "../lib/groqAsr";
import { translateVerseText } from "../lib/translate";
import type {
  BookInfo,
  DisplayLanguage,
  MicrophoneInfo,
  MonitorInfo,
  OutputState,
  PresentationState,
  SearchResponse,
  VerseRecord,
  VoiceAsrMode,
  VoiceMatchEvent,
  VoiceStatusPayload,
  VoiceTranscriptPayload,
} from "../types/presentation";
import { AudireMark } from "./AudireMark";
import { SlideCanvas } from "./SlideCanvas";

interface SpeechRecognitionAlternativeLike {
  transcript: string;
  confidence?: number;
}
interface SpeechRecognitionResultLike {
  isFinal: boolean;
  length: number;
  [index: number]: SpeechRecognitionAlternativeLike;
}
interface SpeechRecognitionEventLike {
  resultIndex: number;
  results: ArrayLike<SpeechRecognitionResultLike>;
}
interface SpeechRecognitionLike {
  continuous: boolean;
  interimResults: boolean;
  maxAlternatives: number;
  lang: string;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((ev: { error?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}
type SpeechRecognitionCtor = new () => SpeechRecognitionLike;

const OUTPUT_MODE_LABELS: Record<OutputState, string> = {
  live: "Live",
  clearText: "Clear",
  blackScreen: "Black",
  holdLogo: "Hold",
};

const EMPTY_SEARCH: SearchResponse = {
  query: "",
  mode: "fullText",
  parsedRef: null,
  bookCandidates: [],
  referenceCount: 0,
  verses: [],
  error: null,
};

export function OperatorApp() {
  const [presentation, setPresentation] = useState<PresentationState | null>(
    null,
  );
  const [books, setBooks] = useState<BookInfo[]>([]);
  const [pickerBookId, setPickerBookId] = useState<number>(43);
  const [pickerChapter, setPickerChapter] = useState<number>(3);
  const [pickerVerse, setPickerVerse] = useState<number>(0);
  const [monitors, setMonitors] = useState<MonitorInfo[]>([]);
  const [microphones, setMicrophones] = useState<MicrophoneInfo[]>([]);
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatusPayload | null>(
    null,
  );
  const [lastTranscript, setLastTranscript] =
    useState<VoiceTranscriptPayload | null>(null);
  const [voiceBridgeError, setVoiceBridgeError] = useState<string | null>(null);
  const [enhancePathDraft, setEnhancePathDraft] = useState<string>("");
  const [groqKeyDraft, setGroqKeyDraft] = useState<string>("");
  const [micLevel, setMicLevel] = useState<number>(0);
  const [voiceSettingsOpen, setVoiceSettingsOpen] = useState<boolean>(false);
  const [showVerseJump, setShowVerseJump] = useState<boolean>(false);
  const [theme, setTheme] = useState<"light" | "dark">(() => {
    try {
      return window.localStorage.getItem("audire.theme") === "dark"
        ? "dark"
        : "light";
    } catch {
      return "light";
    }
  });
  const [speechLang, setSpeechLang] = useState<string>(() => {
    try {
      return window.localStorage.getItem("audire.speechLang") || "en-US";
    } catch {
      return "en-US";
    }
  });
  const [suggestions, setSuggestions] = useState<VoiceMatchEvent[]>([]);
  const [query, setQuery] = useState("");
  const [searchResult, setSearchResult] = useState<SearchResponse>(EMPTY_SEARCH);
  const [selectedIndex, setSelectedIndex] = useState(0);
  const [statusMessage, setStatusMessage] = useState<string | null>(null);
  const [isSeeding, setIsSeeding] = useState(false);
  const [isTranslating, setIsTranslating] = useState(false);

  const commandInputRef = useRef<HTMLInputElement | null>(null);
  const voicePopoverRef = useRef<HTMLDivElement | null>(null);
  const lastRevisionRef = useRef<number>(0);
  const searchSeqRef = useRef<number>(0);
  const lastIngestTsRef = useRef<number>(0);
  const groqFallbackInProgressRef = useRef<boolean>(false);
  const speechRecRef = useRef<SpeechRecognitionLike | null>(null);

  const applyState = useCallback((next: PresentationState) => {
    if (next.revision < lastRevisionRef.current) return;
    lastRevisionRef.current = next.revision;
    setPresentation(next);
  }, []);

  const refreshMonitors = useCallback(async () => {
    try {
      const list = await listMonitors();
      setMonitors(list);
    } catch (err) {
      setStatusMessage(`Monitor scan error: ${String(err)}`);
    }
  }, []);

  // Close Voice Settings popover on outside click.
  useEffect(() => {
    if (!voiceSettingsOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (
        voicePopoverRef.current &&
        !voicePopoverRef.current.contains(e.target as Node)
      ) {
        setVoiceSettingsOpen(false);
      }
    };
    window.addEventListener("mousedown", onPointerDown);
    return () => window.removeEventListener("mousedown", onPointerDown);
  }, [voiceSettingsOpen]);

  // Initial load + IPC subscriptions.
  useEffect(() => {
    let active = true;
    const unlisteners: Array<() => void> = [];

    getPresentationState()
      .then((snap) => {
        if (active) applyState(snap);
      })
      .catch((err) => {
        if (active) setStatusMessage(`State sync error: ${String(err)}`);
      });

    void refreshMonitors();

    listBooks()
      .then((list) => {
        if (active) setBooks(list);
      })
      .catch(() => {});

    listMicrophones()
      .then((list) => {
        if (active) setMicrophones(list);
      })
      .catch(() => {});

    getVoiceStatus()
      .then((status) => {
        if (active) {
          setVoiceStatus(status);
          setEnhancePathDraft(status.enhanceModelPath ?? "");
        }
      })
      .catch(() => {});

    subscribePresentationState((snap) => {
      if (active) applyState(snap);
    })
      .then((fn) => {
        if (!active) fn();
        else unlisteners.push(fn);
      })
      .catch(() => {});

    subscribeVoiceStatus((status) => {
      if (active) setVoiceStatus(status);
    })
      .then((fn) => {
        if (!active) fn();
        else unlisteners.push(fn);
      })
      .catch(() => {});

    subscribeVoiceTranscript((payload) => {
      if (active) setLastTranscript(payload);
    })
      .then((fn) => {
        if (!active) fn();
        else unlisteners.push(fn);
      })
      .catch(() => {});

    subscribeVoiceVad((vad) => {
      if (active) {
        setMicLevel(vad.audioLevel ?? 0);
        setVoiceStatus((prev) =>
          prev ? { ...prev, speechDetected: vad.speechDetected } : prev,
        );
      }
    })
      .then((fn) => {
        if (!active) fn();
        else unlisteners.push(fn);
      })
      .catch(() => {});

    subscribeVoiceAudioSegments((seg) => {
      if (!active || groqFallbackInProgressRef.current) return;
      void getGroqApiKey()
        .then(async (key) => {
          if (!active || groqFallbackInProgressRef.current) return;
          if (!key) {
            setVoiceBridgeError(
              "Groq API key not set — open Voice Settings to add your key.",
            );
            return;
          }
          setVoiceBridgeError(null);
          const text = await transcribeWithGroqWhisper(seg.wavBase64, key);
          if (!active || !text) return;
          await ingestVoiceTranscript(text, true);
        })
        .catch(async (err) => {
          if (!active) return;
          const shouldFallback =
            err instanceof GroqAsrError ? err.shouldFallback : false;

          if (shouldFallback && !groqFallbackInProgressRef.current) {
            groqFallbackInProgressRef.current = true;
            try {
              const current = await getVoiceStatus();
              const updated = await updateVoiceSettings({
                microphoneId: current.selectedMicrophoneId,
                modelPath: current.modelPath,
                contextTtlSecs: current.contextTtlSecs,
                autoLiveEnabled: current.autoLiveEnabled,
                autoLiveDebounceMs: current.autoLiveDebounceMs,
                autoLiveCooldownMs: current.autoLiveCooldownMs,
                versesPerSlide: current.versesPerSlide,
                denoiseEnabled: current.denoiseEnabled,
                enhanceModelPath: current.enhanceModelPath,
                hotwordsScore: current.hotwordsScore,
                asrMode: "local",
                groqApiKey: null,
              });
              if (current.listening) {
                await stopVoiceListening();
                const restarted = await startVoiceListening();
                if (active) setVoiceStatus(restarted);
              } else if (active) {
                setVoiceStatus(updated);
              }
              if (active) {
                setVoiceBridgeError(null);
                setStatusMessage(
                  err.status === 429
                    ? "Groq rate limit (429) — auto-switched to Local Whisper"
                    : "Groq unreachable — auto-switched to Local Whisper",
                );
              }
            } catch (fallbackErr) {
              if (active) {
                setVoiceBridgeError(
                  `Fallback to Local Whisper failed: ${String(fallbackErr)}`,
                );
              }
            } finally {
              groqFallbackInProgressRef.current = false;
            }
          } else {
            setVoiceBridgeError(
              err instanceof Error ? err.message : String(err),
            );
          }
        });
    })
      .then((fn) => {
        if (!active) fn();
        else unlisteners.push(fn);
      })
      .catch(() => {});

    subscribeVoiceMatches((match) => {
      if (!active) return;
      setSuggestions((prev) => {
        const filtered = prev.filter((item) => item.label !== match.label);
        return [match, ...filtered].slice(0, 3);
      });
    })
      .then((fn) => {
        if (!active) fn();
        else unlisteners.push(fn);
      })
      .catch(() => {});

    commandInputRef.current?.focus();

    return () => {
      active = false;
      for (const fn of unlisteners) fn();
    };
  }, [applyState, refreshMonitors]);

  // WebView SpeechRecognition fallback bridge when listening without a local Sherpa-ONNX model.
  useEffect(() => {
    const shouldRunBridge =
      voiceStatus?.listening === true &&
      voiceStatus.engine === "webViewSpeech";

    if (!shouldRunBridge) {
      if (speechRecRef.current) {
        try {
          speechRecRef.current.onend = null;
          speechRecRef.current.stop();
        } catch {
          // Ignore stop race.
        }
        speechRecRef.current = null;
      }
      return;
    }

    const win = window as unknown as {
      SpeechRecognition?: SpeechRecognitionCtor;
      webkitSpeechRecognition?: SpeechRecognitionCtor;
    };
    const Ctor = win.SpeechRecognition ?? win.webkitSpeechRecognition;
    if (!Ctor) {
      setVoiceBridgeError(
        "WebView SpeechRecognition unavailable — configure a local Sherpa-ONNX model.",
      );
      return;
    }

    let cancelled = false;
    let fatalError = false;
    setVoiceBridgeError(null);

    const rec = new Ctor();
    rec.continuous = true;
    rec.interimResults = true;
    rec.maxAlternatives = 3;
    rec.lang = speechLang;

    rec.onresult = (event) => {
      if (cancelled) return;
      setVoiceBridgeError(null);
      let isFinal = false;
      const altStreams: Array<{ text: string; confidence: number }> = [];

      const lastRes = event.results[event.results.length - 1];
      const altCount = Math.min(3, lastRes?.length ?? 1);
      for (let a = 0; a < altCount; a++) {
        let combined = "";
        let confSum = 0;
        let confCount = 0;
        for (let i = event.resultIndex; i < event.results.length; i++) {
          const res = event.results[i];
          if (res?.isFinal) isFinal = true;
          const choice = res?.[a] ?? res?.[0];
          if (choice?.transcript) {
            combined += choice.transcript;
            if (typeof choice.confidence === "number") {
              confSum += choice.confidence;
              confCount += 1;
            }
          }
        }
        const trimmedAlt = combined.trim();
        if (trimmedAlt) {
          altStreams.push({
            text: trimmedAlt,
            confidence: confCount > 0 ? confSum / confCount : 1 - a * 0.1,
          });
        }
      }

      if (altStreams.length === 0) return;
      altStreams.sort((x, y) => y.confidence - x.confidence);
      const uniqueAlts = Array.from(new Set(altStreams.map((x) => x.text)));
      const primary = uniqueAlts[0];

      const now = Date.now();
      if (isFinal || now - lastIngestTsRef.current >= 250) {
        lastIngestTsRef.current = now;
        void ingestVoiceTranscript(primary, isFinal, uniqueAlts).catch((err) => {
          if (!cancelled) {
            setVoiceBridgeError(`Transcript ingest failed: ${String(err)}`);
          }
        });
      }
    };

    rec.onerror = (ev) => {
      if (cancelled) return;
      const code = ev?.error ?? "unknown";
      if (code === "no-speech" || code === "aborted") return;
      fatalError = true;
      if (code === "not-allowed" || code === "service-not-allowed") {
        setVoiceBridgeError(
          `Speech permission blocked (${code}) — allow mic access or use local Sherpa-ONNX.`,
        );
      } else if (code === "network") {
        setVoiceBridgeError(
          "WebView SpeechRecognition network service unreachable — use local Sherpa-ONNX.",
        );
      } else if (code === "audio-capture") {
        setVoiceBridgeError(
          "WebView mic capture failed (audio-capture) — check mic settings.",
        );
      } else {
        setVoiceBridgeError(`WebView SpeechRecognition error: ${code}`);
      }
    };

    rec.onend = () => {
      if (!cancelled && !fatalError) {
        try {
          rec.start();
        } catch (err) {
          setVoiceBridgeError(`SpeechRecognition restart failed: ${String(err)}`);
        }
      }
    };

    speechRecRef.current = rec;
    try {
      rec.start();
    } catch (err) {
      fatalError = true;
      setVoiceBridgeError(`Failed to start WebView SpeechRecognition: ${String(err)}`);
    }

    return () => {
      cancelled = true;
      rec.onend = null;
      try {
        rec.stop();
      } catch {
        // Ignore stop race.
      }
      if (speechRecRef.current === rec) {
        speechRecRef.current = null;
      }
    };
  }, [voiceStatus?.listening, voiceStatus?.engine, speechLang]);

  // Live scripture search / reference lookup.
  useEffect(() => {
    const trimmed = query.trim();
    if (!trimmed) {
      setSearchResult(EMPTY_SEARCH);
      setSelectedIndex(0);
      return;
    }

    const seq = ++searchSeqRef.current;
    const handle = window.setTimeout(async () => {
      try {
        const res = await searchScripture(trimmed, 80);
        if (seq !== searchSeqRef.current) return;
        setSearchResult(res);
        setSelectedIndex(0);

        if (res.mode === "reference" && res.parsedRef) {
          setPickerBookId(res.parsedRef.bookId);
          setPickerChapter(res.parsedRef.chapter);
          setPickerVerse(
            res.parsedRef.wholeChapter ? 0 : res.parsedRef.verseStart,
          );
        }

        if (res.mode === "reference" && res.verses.length > 0) {
          const refVerses = res.verses.slice(
            0,
            res.referenceCount > 0 ? res.referenceCount : res.verses.length,
          );
          const initialSlice =
            res.parsedRef && !res.parsedRef.wholeChapter && refVerses.length <= 4
              ? refVerses
              : [refVerses[0]];
          const next = await stagePreview(initialSlice);
          applyState(next);
        }
      } catch (err) {
        if (seq === searchSeqRef.current) {
          setStatusMessage(`Lookup error: ${String(err)}`);
        }
      }
    }, 35);

    return () => window.clearTimeout(handle);
  }, [query, applyState]);

  const handleStageVerses = useCallback(
    async (verses: VerseRecord[]) => {
      if (verses.length === 0) return;
      try {
        const next = await stagePreview(verses);
        applyState(next);
      } catch (err) {
        setStatusMessage(String(err));
      }
    },
    [applyState],
  );

  const handleGoLive = useCallback(
    async (verses?: VerseRecord[]) => {
      try {
        const next = await goLive(verses);
        applyState(next);
        setStatusMessage(null);
      } catch (err) {
        setStatusMessage(String(err));
      }
    },
    [applyState],
  );

  const handleStep = useCallback(
    async (target: "preview" | "live", delta: number) => {
      try {
        const next = await stepVerse(target, delta);
        applyState(next);
      } catch (err) {
        setStatusMessage(String(err));
      }
    },
    [applyState],
  );

  const handleMode = useCallback(
    async (mode: OutputState) => {
      try {
        const next = await setOutputMode(mode);
        applyState(next);
      } catch (err) {
        setStatusMessage(String(err));
      }
    },
    [applyState],
  );

  const handleUndo = useCallback(async () => {
    try {
      const next = await undoLive();
      applyState(next);
    } catch (err) {
      setStatusMessage(String(err));
    }
  }, [applyState]);

  const handleSelectMonitor = useCallback(
    async (monitorId: string) => {
      try {
        const next = await selectMonitor(monitorId);
        applyState(next);
      } catch (err) {
        setStatusMessage(String(err));
      }
    },
    [applyState],
  );

  const handleToggleOutput = useCallback(async () => {
    const targetVisible = !(presentation?.outputVisible ?? false);
    try {
      const next = await setOutputVisible(targetVisible);
      applyState(next);
    } catch (err) {
      setStatusMessage(String(err));
    }
  }, [presentation?.outputVisible, applyState]);

  const handleReseed = useCallback(async () => {
    setIsSeeding(true);
    try {
      const report = await seedDatabase();
      setStatusMessage(
        report.alreadySeeded
          ? `${report.translation} already loaded (${report.totalVerses.toLocaleString()} verses)`
          : `Seeded ${report.inserted.toLocaleString()} ${report.translation} verses`,
      );
    } catch (err) {
      setStatusMessage(`Seed failed: ${String(err)}`);
    } finally {
      setIsSeeding(false);
    }
  }, []);

  const handleSelectDisplayLanguage = useCallback(
    async (lang: DisplayLanguage) => {
      try {
        const next = await setDisplayLanguage(lang);
        applyState(next);
        setStatusMessage(null);
      } catch (err) {
        setStatusMessage(`Translate error: ${String(err)}`);
      }
    },
    [applyState],
  );

  // Translate any uncached active Preview / Live verses on the fly and cache in SQLite.
  useEffect(() => {
    const lang = presentation?.displayLanguage ?? "en";
    if (lang === "en") {
      setIsTranslating(false);
      return;
    }

    const activeVerses: VerseRecord[] = [];
    const seen = new Set<number>();
    for (const slide of [presentation?.preview, presentation?.live]) {
      if (!slide) continue;
      for (const v of slide.verses) {
        if (!seen.has(v.id)) {
          seen.add(v.id);
          activeVerses.push(v);
        }
      }
    }

    const cached = presentation?.translatedTexts ?? {};
    const missing = activeVerses.filter((v) => !cached[String(v.id)]);
    if (missing.length === 0) {
      setIsTranslating(false);
      return;
    }

    let cancelled = false;
    setIsTranslating(true);

    void Promise.all(
      missing.map(async (v) => ({
        verseId: v.id,
        text: await translateVerseText(v.id, v.text, lang),
      })),
    )
      .then(async (entries) => {
        if (cancelled) return;
        const next = await saveVerseTranslations(lang, entries);
        if (!cancelled) {
          applyState(next);
          setStatusMessage(null);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setStatusMessage("Offline — showing English (KJV)");
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsTranslating(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [
    presentation?.displayLanguage,
    presentation?.preview,
    presentation?.live,
    presentation?.translatedTexts,
    applyState,
  ]);

  const handleToggleVoice = useCallback(async () => {
    try {
      setVoiceBridgeError(null);
      const next = voiceStatus?.listening
        ? await stopVoiceListening()
        : await startVoiceListening();
      setVoiceStatus(next);
      if (!next.listening) {
        setLastTranscript(null);
        setMicLevel(0);
      }
    } catch (err) {
      setVoiceBridgeError(`Voice error: ${String(err)}`);
    }
  }, [voiceStatus?.listening]);

  const patchVoiceSettings = useCallback(
    async (
      patch: Partial<{
        microphoneId: string | null;
        modelPath: string | null;
        contextTtlSecs: number;
        autoLiveEnabled: boolean;
        autoLiveDebounceMs: number;
        autoLiveCooldownMs: number;
        versesPerSlide: number;
        denoiseEnabled: boolean;
        enhanceModelPath: string | null;
        asrMode: VoiceAsrMode;
        groqApiKey: string | null;
      }>,
    ) => {
      try {
        const wasListening = voiceStatus?.listening === true;
        const engineChanged =
          (patch.asrMode !== undefined &&
            patch.asrMode !== (voiceStatus?.asrMode ?? "local")) ||
          (patch.microphoneId !== undefined &&
            patch.microphoneId !== (voiceStatus?.selectedMicrophoneId ?? null)) ||
          patch.groqApiKey !== undefined;

        const next = await updateVoiceSettings({
          microphoneId:
            patch.microphoneId !== undefined
              ? patch.microphoneId
              : (voiceStatus?.selectedMicrophoneId ?? null),
          modelPath:
            patch.modelPath !== undefined
              ? patch.modelPath
              : (voiceStatus?.modelPath ?? null),
          contextTtlSecs:
            patch.contextTtlSecs ?? voiceStatus?.contextTtlSecs ?? 150,
          autoLiveEnabled:
            patch.autoLiveEnabled ?? voiceStatus?.autoLiveEnabled ?? false,
          autoLiveDebounceMs:
            patch.autoLiveDebounceMs ?? voiceStatus?.autoLiveDebounceMs ?? 400,
          autoLiveCooldownMs:
            patch.autoLiveCooldownMs ?? voiceStatus?.autoLiveCooldownMs ?? 4000,
          versesPerSlide:
            patch.versesPerSlide ?? voiceStatus?.versesPerSlide ?? 2,
          denoiseEnabled:
            patch.denoiseEnabled ?? voiceStatus?.denoiseEnabled ?? false,
          enhanceModelPath:
            patch.enhanceModelPath !== undefined
              ? patch.enhanceModelPath
              : (voiceStatus?.enhanceModelPath ?? null),
          hotwordsScore: voiceStatus?.hotwordsScore ?? 2.0,
          asrMode: patch.asrMode ?? voiceStatus?.asrMode ?? "local",
          groqApiKey: patch.groqApiKey !== undefined ? patch.groqApiKey : null,
        });
        setVoiceStatus(next);
        setEnhancePathDraft(next.enhanceModelPath ?? "");
        setVoiceBridgeError(null);

        if (wasListening && engineChanged) {
          await stopVoiceListening();
          const restarted = await startVoiceListening();
          setVoiceStatus(restarted);
        }
      } catch (err) {
        setStatusMessage(`Voice settings error: ${String(err)}`);
      }
    },
    [voiceStatus],
  );

  const handleAcceptSuggestion = useCallback(
    async (suggestion: VoiceMatchEvent, target: "preview" | "live") => {
      try {
        const next = await acceptVoiceSuggestion(target, suggestion.verses);
        applyState(next);
        setSuggestions((prev) => prev.filter((item) => item.id !== suggestion.id));
      } catch (err) {
        setStatusMessage(`Dispatch error: ${String(err)}`);
      }
    },
    [applyState],
  );

  const handleDismissSuggestion = useCallback((id: string) => {
    setSuggestions((prev) => prev.filter((item) => item.id !== id));
  }, []);

  // Global keyboard-first shortcuts.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape" && voiceSettingsOpen) {
        event.preventDefault();
        setVoiceSettingsOpen(false);
        return;
      }

      const activeTag = document.activeElement?.tagName;
      const inInput =
        activeTag === "INPUT" ||
        activeTag === "TEXTAREA" ||
        activeTag === "SELECT";

      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") {
        event.preventDefault();
        commandInputRef.current?.focus();
        commandInputRef.current?.select();
        return;
      }

      if (!inInput && event.key === "/") {
        event.preventDefault();
        commandInputRef.current?.focus();
        commandInputRef.current?.select();
        return;
      }

      if (event.key === "PageDown") {
        event.preventDefault();
        const target = presentation?.live ? "live" : "preview";
        void handleStep(target, 1);
        return;
      }
      if (event.key === "PageUp") {
        event.preventDefault();
        const target = presentation?.live ? "live" : "preview";
        void handleStep(target, -1);
        return;
      }

      if (inInput) return;

      switch (event.key) {
        case "ArrowDown": {
          event.preventDefault();
          const target = presentation?.live ? "live" : "preview";
          void handleStep(target, 1);
          break;
        }
        case "ArrowUp": {
          event.preventDefault();
          const target = presentation?.live ? "live" : "preview";
          void handleStep(target, -1);
          break;
        }
        case "Enter": {
          if (presentation?.preview) {
            event.preventDefault();
            void handleGoLive();
          }
          break;
        }
        case "l":
        case "L":
          event.preventDefault();
          void handleMode("live");
          break;
        case "c":
        case "C":
          event.preventDefault();
          void handleMode("clearText");
          break;
        case "b":
        case "B":
          event.preventDefault();
          void handleMode("blackScreen");
          break;
        case "h":
        case "H":
          event.preventDefault();
          void handleMode("holdLogo");
          break;
        case "u":
        case "U":
          event.preventDefault();
          void handleUndo();
          break;
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    presentation,
    voiceSettingsOpen,
    handleStep,
    handleGoLive,
    handleMode,
    handleUndo,
  ]);

  const handleCommandKeyDown = (
    event: React.KeyboardEvent<HTMLInputElement>,
  ) => {
    const verses = searchResult.verses;

    if (event.key === "Escape") {
      event.preventDefault();
      commandInputRef.current?.blur();
      return;
    }

    if (event.key === "ArrowDown" && verses.length > 0) {
      event.preventDefault();
      const nextIdx = Math.min(selectedIndex + 1, verses.length - 1);
      setSelectedIndex(nextIdx);
      void handleStageVerses([verses[nextIdx]]);
      return;
    }

    if (event.key === "ArrowUp" && verses.length > 0) {
      event.preventDefault();
      const prevIdx = Math.max(selectedIndex - 1, 0);
      setSelectedIndex(prevIdx);
      void handleStageVerses([verses[prevIdx]]);
      return;
    }

    if (event.key === "Enter") {
      event.preventDefault();
      if (verses.length === 0) {
        if (presentation?.preview) {
          void handleGoLive();
        }
        return;
      }

      const isExplicitRange =
        searchResult.mode === "reference" &&
        searchResult.parsedRef !== null &&
        !searchResult.parsedRef.wholeChapter &&
        verses.length > 1;

      const selectedVerses =
        isExplicitRange && selectedIndex === 0
          ? verses
          : [verses[selectedIndex] ?? verses[0]];

      if (event.shiftKey) {
        void handleGoLive(selectedVerses);
      } else {
        const prevSlide = presentation?.preview;
        const alreadyStaged =
          prevSlide !== null &&
          prevSlide !== undefined &&
          prevSlide.verses.length === selectedVerses.length &&
          prevSlide.verses[0]?.id === selectedVerses[0]?.id &&
          prevSlide.verses[prevSlide.verses.length - 1]?.id ===
            selectedVerses[selectedVerses.length - 1]?.id;

        if (alreadyStaged) {
          void handleGoLive(selectedVerses);
        } else {
          void handleStageVerses(selectedVerses);
        }
      }
    }
  };

  const selectedBook = useMemo(
    () => books.find((b) => b.id === pickerBookId) ?? books[0] ?? null,
    [books, pickerBookId],
  );

  const selectedBookMaxVerses = useMemo(() => {
    if (!selectedBook) return 1;
    return selectedBook.chapterVerses[pickerChapter - 1] ?? 1;
  }, [selectedBook, pickerChapter]);

  const jumpViaPicker = useCallback(
    (book: BookInfo, chapter: number, verse: number, sendLive = false) => {
      const clampedChapter = Math.max(1, Math.min(chapter, book.chapterCount));
      const maxVerse = book.chapterVerses[clampedChapter - 1] ?? 1;
      const clampedVerse =
        verse <= 0 ? 0 : Math.max(1, Math.min(verse, maxVerse));

      setPickerBookId(book.id);
      setPickerChapter(clampedChapter);
      setPickerVerse(clampedVerse);

      const refText =
        clampedVerse === 0
          ? `${book.name} ${clampedChapter}`
          : `${book.name} ${clampedChapter}:${clampedVerse}`;
      setQuery(refText);

      if (sendLive) {
        void searchScripture(refText, 80).then((res) => {
          if (res.verses.length > 0) {
            void handleGoLive([res.verses[0]]);
          }
        });
      }
    },
    [handleGoLive],
  );

  const handleSelectCandidateBook = useCallback(
    (book: BookInfo) => {
      const parsed = searchResult.parsedRef;
      if (parsed && !parsed.bookOnly) {
        const chap = Math.min(parsed.chapter, book.chapterCount);
        const maxV = book.chapterVerses[chap - 1] ?? 1;
        if (parsed.wholeChapter) {
          jumpViaPicker(book, chap, 0);
        } else {
          jumpViaPicker(book, chap, Math.min(parsed.verseStart, maxV));
        }
      } else {
        jumpViaPicker(book, 1, 0);
      }
    },
    [searchResult.parsedRef, jumpViaPicker],
  );

  const rangeSlideCandidate = useMemo(() => {
    if (
      searchResult.mode === "reference" &&
      searchResult.parsedRef &&
      !searchResult.parsedRef.wholeChapter &&
      searchResult.referenceCount > 1
    ) {
      return searchResult.verses.slice(0, searchResult.referenceCount);
    }
    return null;
  }, [searchResult]);

  const activeBookInfo = useMemo(() => {
    if (!searchResult.parsedRef) return null;
    return books.find((b) => b.id === searchResult.parsedRef?.bookId) ?? null;
  }, [books, searchResult.parsedRef]);

  const toggleTheme = useCallback(() => {
    setTheme((prev) => {
      const next = prev === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      try {
        window.localStorage.setItem("audire.theme", next);
      } catch {
        // Ignore storage failure.
      }
      return next;
    });
  }, []);

  const currentMode = presentation?.outputState ?? "holdLogo";

  const guessBadgeClass = (reason: VoiceMatchEvent["reason"]) => {
    if (reason === "exact") return "badge badge--exact";
    if (reason === "quote") return "badge badge--quote";
    return "badge badge--nearest";
  };

  return (
    <div className="cockpit-shell">
      {/* Top 52px Single-Row Header */}
      <header className="cockpit-header">
        <div className="header-left">
          <div className="brand-lockup">
            <AudireMark size={20} className="brand-mark" />
            <span className="brand-title">Audire</span>
          </div>

          <div className="header-divider" aria-hidden="true" />

          <div className="monitor-select-wrap">
            <svg
              className="monitor-icon"
              width="14"
              height="14"
              viewBox="0 0 16 16"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.4"
              aria-hidden="true"
            >
              <rect x="1.5" y="2.5" width="13" height="9" rx="1.2" />
              <path d="M5.5 14h5M8 11.5V14" strokeLinecap="round" />
            </svg>
            <select
              className="select select--monitor"
              aria-label="Output monitor"
              value={presentation?.selectedMonitorId ?? ""}
              onChange={(e) => void handleSelectMonitor(e.target.value)}
            >
              {monitors.length === 0 && (
                <option value="">Default Display</option>
              )}
              {monitors.map((m, idx) => (
                <option key={m.id} value={m.id}>
                  {m.name || `Display ${idx + 1}`} ({m.width}×{m.height})
                  {m.isPrimary ? " · Primary" : ""}
                </option>
              ))}
            </select>
          </div>

          <button
            type="button"
            className={`btn ${presentation?.outputVisible ? "btn--active" : ""}`}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => void handleToggleOutput()}
          >
            {presentation?.outputVisible ? "Output: On" : "Output: Off"}
          </button>

          {(presentation?.totalVerses ?? 0) === 0 && (
            <button
              type="button"
              className="btn"
              onClick={handleReseed}
              disabled={isSeeding}
            >
              {isSeeding ? "Seeding..." : "Seed KJV"}
            </button>
          )}
        </div>

        <div className="header-right">
          <button
            type="button"
            className="btn btn--icon"
            onMouseDown={(e) => e.preventDefault()}
            onClick={toggleTheme}
            aria-label={
              theme === "dark" ? "Switch to Light theme" : "Switch to Dark theme"
            }
            title={
              theme === "dark" ? "Switch to Light theme" : "Switch to Dark theme"
            }
          >
            {theme === "dark" ? (
              <svg
                width="15"
                height="15"
                viewBox="0 0 16 16"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.4"
                strokeLinecap="round"
                aria-hidden="true"
              >
                <circle cx="8" cy="8" r="3.2" />
                <path d="M8 1.5v1.4M8 13.1v1.4M1.5 8h1.4M13.1 8h1.4M3.4 3.4l1 1M11.6 11.6l1 1M12.6 3.4l-1 1M4.4 11.6l-1 1" />
              </svg>
            ) : (
              <svg
                width="15"
                height="15"
                viewBox="0 0 16 16"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.4"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M13.3 9.8A5.5 5.5 0 0 1 6.2 2.7a5.5 5.5 0 1 0 7.1 7.1Z" />
              </svg>
            )}
          </button>

          <button
            type="button"
            className={`btn ${voiceStatus?.listening ? "btn--listening" : ""}`}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() => void handleToggleVoice()}
          >
            <span
              className={`status-dot ${
                voiceStatus?.speechDetected
                  ? "status-dot--speech"
                  : voiceStatus?.listening
                    ? "status-dot--listening"
                    : ""
              }`}
              aria-hidden="true"
            />
            {voiceStatus?.listening ? "Stop" : "Listen"}
          </button>

          <button
            type="button"
            className={`btn btn--pill ${voiceStatus?.autoLiveEnabled ? "btn--active" : ""}`}
            onMouseDown={(e) => e.preventDefault()}
            onClick={() =>
              void patchVoiceSettings({
                autoLiveEnabled: !(voiceStatus?.autoLiveEnabled ?? false),
              })
            }
            title="Hands-free immediate voice-to-projector switching"
          >
            Auto-Live
          </button>

          <div className="popover-anchor" ref={voicePopoverRef}>
            <button
              type="button"
              className={`btn btn--icon ${voiceSettingsOpen ? "btn--active" : ""}`}
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => setVoiceSettingsOpen((v) => !v)}
              aria-expanded={voiceSettingsOpen}
              aria-label="Voice Settings"
              title="Voice Settings"
            >
              <svg
                width="15"
                height="15"
                viewBox="0 0 16 16"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.4"
                strokeLinecap="round"
                aria-hidden="true"
              >
                <path d="M2.5 4h7M12.5 4h1M2.5 8h2M7.5 8h6M2.5 12h6M11.5 12h2" />
                <circle cx="11" cy="4" r="1.4" />
                <circle cx="6" cy="8" r="1.4" />
                <circle cx="10" cy="12" r="1.4" />
              </svg>
            </button>

            {voiceSettingsOpen && (
              <div
                className="voice-popover"
                role="dialog"
                aria-label="Voice Settings"
              >
                <div className="voice-popover__header">
                  <span className="voice-popover__title">Voice Settings</span>
                  <span className="pill">
                    {voiceStatus?.engineLabel ?? "Whisper Local"}
                  </span>
                </div>

                <div className="voice-popover__row">
                  <span>ASR Engine</span>
                  <div className="segmented">
                    {(
                      [
                        ["local", "Local"],
                        ["groq", "Groq Cloud"],
                      ] as const
                    ).map(([mode, label]) => (
                      <button
                        key={mode}
                        type="button"
                        className={`segmented__btn ${(voiceStatus?.asrMode ?? "local") === mode ? "segmented__btn--active" : ""}`}
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() => void patchVoiceSettings({ asrMode: mode })}
                      >
                        {label}
                      </button>
                    ))}
                  </div>
                </div>

                {(voiceStatus?.asrMode ?? "local") === "groq" && (
                  <div className="voice-popover__enhance">
                    <input
                      type="password"
                      className="voice-popover__input"
                      aria-label="Groq API key"
                      value={groqKeyDraft}
                      onChange={(e) => setGroqKeyDraft(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter" && groqKeyDraft.trim()) {
                          e.preventDefault();
                          void patchVoiceSettings({
                            groqApiKey: groqKeyDraft.trim(),
                          });
                          setGroqKeyDraft("");
                        }
                      }}
                      placeholder={
                        voiceStatus?.hasGroqApiKey
                          ? "Groq API key saved (enter new to replace)"
                          : "Groq API key (gsk_...)"
                      }
                      spellCheck={false}
                    />
                    <button
                      type="button"
                      className="btn btn--xs"
                      onMouseDown={(e) => e.preventDefault()}
                      onClick={() => {
                        if (groqKeyDraft.trim()) {
                          void patchVoiceSettings({
                            groqApiKey: groqKeyDraft.trim(),
                          });
                          setGroqKeyDraft("");
                        }
                      }}
                    >
                      Save
                    </button>
                  </div>
                )}

                <div className="voice-popover__row">
                  <span>Mic Level</span>
                  <div className="mic-meter" aria-label="Microphone input level">
                    <div
                      className={`mic-meter__fill ${micLevel > 0.85 ? "mic-meter__fill--hot" : ""}`}
                      style={{
                        width: `${Math.round((voiceStatus?.listening ? micLevel : 0) * 100)}%`,
                      }}
                    />
                  </div>
                </div>

                <label className="voice-popover__row">
                  <span>Microphone</span>
                  <select
                    className="select select--compact"
                    value={voiceStatus?.selectedMicrophoneId ?? ""}
                    onChange={(e) =>
                      void patchVoiceSettings({
                        microphoneId: e.target.value || null,
                      })
                    }
                  >
                    <option value="">Default Microphone</option>
                    {microphones.map((mic) => (
                      <option key={mic.id} value={mic.id}>
                        {mic.name}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="voice-popover__row">
                  <span>Recognition Lang</span>
                  <select
                    className="select select--compact"
                    value={speechLang}
                    onChange={(e) => {
                      const lang = e.target.value;
                      setSpeechLang(lang);
                      try {
                        window.localStorage.setItem("audire.speechLang", lang);
                      } catch {
                        // Ignore storage failure.
                      }
                    }}
                  >
                    <option value="en-PH">en-PH</option>
                    <option value="en-US">en-US</option>
                    <option value="en-GB">en-GB</option>
                  </select>
                </label>

                <label className="voice-popover__row">
                  <span>Debounce</span>
                  <select
                    className="select select--compact tabular-nums"
                    value={voiceStatus?.autoLiveDebounceMs ?? 400}
                    onChange={(e) =>
                      void patchVoiceSettings({
                        autoLiveDebounceMs: Number(e.target.value),
                      })
                    }
                  >
                    {[200, 300, 400, 500, 750, 1000].map((ms) => (
                      <option key={ms} value={ms}>
                        {ms} ms
                      </option>
                    ))}
                  </select>
                </label>

                <label className="voice-popover__row">
                  <span>Cooldown</span>
                  <select
                    className="select select--compact tabular-nums"
                    value={voiceStatus?.autoLiveCooldownMs ?? 4000}
                    onChange={(e) =>
                      void patchVoiceSettings({
                        autoLiveCooldownMs: Number(e.target.value),
                      })
                    }
                  >
                    {[2000, 4000, 6000, 8000, 10000].map((ms) => (
                      <option key={ms} value={ms}>
                        {ms / 1000} s
                      </option>
                    ))}
                  </select>
                </label>

                <div className="voice-popover__row">
                  <span>Verses / Slide</span>
                  <div className="segmented">
                    {[1, 2, 3].map((count) => (
                      <button
                        key={count}
                        type="button"
                        className={`segmented__btn ${(voiceStatus?.versesPerSlide ?? 2) === count ? "segmented__btn--active" : ""}`}
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() =>
                          void patchVoiceSettings({ versesPerSlide: count })
                        }
                      >
                        {count}
                      </button>
                    ))}
                  </div>
                </div>

                <div className="voice-popover__row">
                  <span>Noise Cleanup</span>
                  <button
                    type="button"
                    className={`btn btn--xs ${(voiceStatus?.denoiseEnabled ?? true) ? "btn--active" : ""}`}
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() =>
                      void patchVoiceSettings({
                        denoiseEnabled: !(voiceStatus?.denoiseEnabled ?? true),
                      })
                    }
                  >
                    {(voiceStatus?.denoiseEnabled ?? true) ? "On" : "Off"}
                    {voiceStatus?.gtcrnActive ? " · GTCRN" : ""}
                  </button>
                </div>

                <div className="voice-popover__enhance">
                  <input
                    type="text"
                    className="voice-popover__input"
                    aria-label="Optional GTCRN ONNX model path"
                    value={enhancePathDraft}
                    onChange={(e) => setEnhancePathDraft(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") {
                        e.preventDefault();
                        void patchVoiceSettings({
                          enhanceModelPath: enhancePathDraft.trim() || null,
                        });
                      }
                    }}
                    placeholder="Optional GTCRN .onnx path"
                    spellCheck={false}
                  />
                  <button
                    type="button"
                    className="btn btn--xs"
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() =>
                      void patchVoiceSettings({
                        enhanceModelPath: enhancePathDraft.trim() || null,
                      })
                    }
                  >
                    Set
                  </button>
                </div>

                <div className="voice-popover__note">
                  Rust audio cleanup applies to Sherpa-ONNX Local.
                </div>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Main Two-Column Cockpit Workspace */}
      <div className="cockpit-grid">
        {/* Left Column: Voice Strip + Quick Jump + Sole Scrollable Verse List */}
        <section className="lookup-pane" aria-label="Scripture lookup">
          {/* Pinned Voice Guess Strip + Partial Transcript Readout */}
          <div className="voice-strip">
            {suggestions.length > 0 && (
              <div
                className="voice-strip__chips"
                aria-label="Spoken scripture suggestions"
              >
                {suggestions.map((item) => (
                  <div
                    key={item.id}
                    className="guess-chip"
                    title={item.snippet}
                  >
                    <span className={guessBadgeClass(item.reason)}>
                      {item.reason}
                    </span>
                    <span className="guess-chip__ref">{item.label}</span>
                    {item.fromContext && <span className="pill">CTX</span>}
                    <div className="guess-chip__actions">
                      <button
                        type="button"
                        className="guess-chip__btn"
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() =>
                          void handleAcceptSuggestion(item, "preview")
                        }
                      >
                        Preview
                      </button>
                      <button
                        type="button"
                        className="guess-chip__btn guess-chip__btn--live"
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() =>
                          void handleAcceptSuggestion(item, "live")
                        }
                      >
                        Live
                      </button>
                      <button
                        type="button"
                        className="guess-chip__btn"
                        onMouseDown={(e) => e.preventDefault()}
                        onClick={() => handleDismissSuggestion(item.id)}
                        title="Dismiss"
                        aria-label={`Dismiss ${item.label}`}
                      >
                        ×
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}

            <div
              className={`voice-readout ${
                voiceBridgeError || voiceStatus?.error
                  ? "voice-readout--error"
                  : ""
              }`}
              title={
                voiceBridgeError ??
                voiceStatus?.error ??
                (lastTranscript
                  ? `${lastTranscript.text} → ${lastTranscript.normalizedCandidates.join(", ") || "no ref"}`
                  : "")
              }
            >
              {voiceStatus?.activeContextLabel && (
                <span className="pill">
                  CTX · {voiceStatus.activeContextLabel}
                </span>
              )}
              {voiceStatus?.listening &&
                !voiceBridgeError &&
                !voiceStatus?.error && (
                  <span
                    className={`status-dot ${
                      voiceStatus.speechDetected
                        ? "status-dot--speech"
                        : "status-dot--listening"
                    }`}
                    aria-hidden="true"
                  />
                )}
              <span className="voice-readout__text">
                {voiceBridgeError ? (
                  voiceBridgeError
                ) : voiceStatus?.error ? (
                  voiceStatus.error
                ) : lastTranscript ? (
                  <>
                    &ldquo;{lastTranscript.text}&rdquo; →{" "}
                    <strong>
                      {lastTranscript.normalizedCandidates.length > 0
                        ? `${lastTranscript.normalizedCandidates.join(", ")}${
                            lastTranscript.matchReason
                              ? ` [${lastTranscript.matchReason}${
                                  lastTranscript.confidence != null
                                    ? ` · ${Math.round(lastTranscript.confidence * 100)}%`
                                    : ""
                                }]`
                              : ""
                          }`
                        : "no reference match"}
                    </strong>
                  </>
                ) : statusMessage ? (
                  statusMessage
                ) : voiceStatus?.listening ? (
                  `${voiceStatus.engineLabel} listening...`
                ) : (
                  `${voiceStatus?.engineLabel ?? "Sherpa-ONNX Local"} · ${presentation?.translation ?? "KJV"} (${(presentation?.totalVerses ?? 0).toLocaleString()} verses)`
                )}
              </span>
            </div>
          </div>

          {searchResult.error && (
            <div className="command-error" role="alert">
              {searchResult.error}
            </div>
          )}

          {/* Quick-Jump & Command Search Bar */}
          <div className="quick-jump-bar">
            {selectedBook && (
              <div
                className="quick-jump-controls"
                aria-label="Book, Chapter, and Verse picker"
              >
                <select
                  className="select quick-jump__control quick-jump__book"
                  aria-label="Book"
                  value={selectedBook.id}
                  onChange={(e) => {
                    const nextBook = books.find(
                      (b) => b.id === Number(e.target.value),
                    );
                    if (nextBook) jumpViaPicker(nextBook, 1, 0);
                  }}
                >
                  {books.map((b) => (
                    <option key={b.id} value={b.id}>
                      {b.name}
                    </option>
                  ))}
                </select>

                <select
                  className="select quick-jump__control quick-jump__chapter"
                  aria-label="Chapter"
                  value={pickerChapter}
                  onChange={(e) =>
                    jumpViaPicker(selectedBook, Number(e.target.value), 0)
                  }
                >
                  {Array.from(
                    { length: selectedBook.chapterCount },
                    (_, i) => i + 1,
                  ).map((ch) => (
                    <option key={ch} value={ch}>
                      Ch {ch}
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  className={`btn verses-toggle-btn tabular-nums ${showVerseJump ? "btn--active" : ""}`}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => setShowVerseJump((v) => !v)}
                  aria-expanded={showVerseJump}
                  title="Toggle verse quick-jump grid"
                >
                  Verses 1–{selectedBookMaxVerses} {showVerseJump ? "▴" : "▾"}
                </button>
              </div>
            )}

            <div className="command-bar">
              <svg
                className="command-bar__icon"
                width="14"
                height="14"
                viewBox="0 0 16 16"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.5"
                aria-hidden="true"
              >
                <circle cx="7" cy="7" r="4.8" />
                <path d="M10.8 10.8 14 14" strokeLinecap="round" />
              </svg>
              <input
                ref={commandInputRef}
                type="text"
                className="command-bar__input"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={handleCommandKeyDown}
                placeholder="Jump to reference (jn316, 1co 13:4-7) or search..."
                spellCheck={false}
                autoComplete="off"
              />
              {query.trim().length > 0 && (
                <span className={`mode-tag mode-tag--${searchResult.mode}`}>
                  {searchResult.mode === "reference"
                    ? "REF"
                    : searchResult.mode === "invalidReference"
                      ? "INVALID"
                      : "FTS5"}
                </span>
              )}
              {query.length > 0 ? (
                <button
                  type="button"
                  className="btn btn--ghost btn--xs"
                  onClick={() => {
                    setQuery("");
                    commandInputRef.current?.focus();
                  }}
                  aria-label="Clear search"
                >
                  ×
                </button>
              ) : (
                <div className="command-bar__hints" aria-hidden="true">
                  <kbd className="keycap">Ctrl+K</kbd>
                  <kbd className="keycap">/</kbd>
                </div>
              )}
            </div>

            <div
              className="translate-toggle"
              role="group"
              aria-label="Translate display language"
              title="Translate displayed verses (lookup stays English KJV)"
            >
              {(
                [
                  ["en", "EN", "English (KJV)"],
                  ["tl", "TL", "Translate to Tagalog"],
                  ["hil", "HL", "Translate to Hiligaynon"],
                ] as const
              ).map(([lang, label, tooltip]) => {
                const activeLang = presentation?.displayLanguage ?? "en";
                return (
                  <button
                    key={lang}
                    type="button"
                    className={`translate-toggle__btn ${activeLang === lang ? "translate-toggle__btn--active" : ""}`}
                    onMouseDown={(e) => e.preventDefault()}
                    onClick={() => void handleSelectDisplayLanguage(lang)}
                    title={tooltip}
                  >
                    {label}
                  </button>
                );
              })}
              {isTranslating && (
                <span className="translate-toggle__status" aria-live="polite">
                  …
                </span>
              )}
            </div>
          </div>

          {/* Ambiguous Book Candidates */}
          {searchResult.bookCandidates.length > 1 && (
            <div className="hscroll-bar">
              <span className="hscroll-label">Books</span>
              {searchResult.bookCandidates.map((cand) => (
                <button
                  key={cand.id}
                  type="button"
                  className={`chip ${cand.id === searchResult.parsedRef?.bookId ? "chip--active" : ""}`}
                  onClick={() => handleSelectCandidateBook(cand)}
                >
                  {cand.name}
                </button>
              ))}
            </div>
          )}

          {/* Book-Only Chapter Strip */}
          {searchResult.mode === "reference" &&
            searchResult.parsedRef?.bookOnly &&
            activeBookInfo &&
            activeBookInfo.chapterCount > 1 && (
              <div className="hscroll-bar">
                <span className="hscroll-label">Chapters</span>
                {Array.from(
                  { length: activeBookInfo.chapterCount },
                  (_, i) => i + 1,
                ).map((ch) => (
                  <button
                    key={ch}
                    type="button"
                    className={`chip ${ch === searchResult.parsedRef?.chapter ? "chip--active" : ""}`}
                    onClick={() => jumpViaPicker(activeBookInfo, ch, 0)}
                  >
                    {ch}
                  </button>
                ))}
              </div>
            )}

          {/* Collapsible Bounded Verse Pill Grid */}
          {showVerseJump && selectedBook && (
            <div
              className="verse-jump-drawer"
              aria-label={`Verses in ${selectedBook.name} ${pickerChapter}`}
            >
              <button
                type="button"
                className={`chip ${pickerVerse === 0 ? "chip--active" : ""}`}
                onClick={() => jumpViaPicker(selectedBook, pickerChapter, 0)}
              >
                All
              </button>
              {Array.from(
                { length: selectedBookMaxVerses },
                (_, i) => i + 1,
              ).map((v) => (
                <button
                  key={v}
                  type="button"
                  className={`chip ${pickerVerse === v ? "chip--active" : ""}`}
                  onClick={() => jumpViaPicker(selectedBook, pickerChapter, v)}
                >
                  {v}
                </button>
              ))}
            </div>
          )}

          {/* Explicit Range Staging Banner */}
          {rangeSlideCandidate && searchResult.parsedRef && (
            <div className="range-banner">
              <div className="range-banner__info">
                <strong>
                  {searchResult.parsedRef.bookName}{" "}
                  {searchResult.parsedRef.chapter}:
                  {searchResult.parsedRef.verseStart}-
                  {searchResult.parsedRef.verseEnd}
                </strong>
                <span>{rangeSlideCandidate.length} verses in range</span>
              </div>
              <div className="range-banner__actions">
                <button
                  type="button"
                  className="btn btn--xs"
                  onClick={() => void handleStageVerses(rangeSlideCandidate)}
                >
                  Stage Range
                </button>
                <button
                  type="button"
                  className="btn btn--xs btn--primary"
                  onClick={() => void handleGoLive(rangeSlideCandidate)}
                >
                  Go Live
                </button>
              </div>
            </div>
          )}

          {/* Sole Scrollable Verse / Search Results List */}
          <div className="verse-scroll">
            {searchResult.verses.length === 0 ? (
              <div className="empty-state">
                {searchResult.error ? (
                  <p>{searchResult.error}</p>
                ) : query.trim() ? (
                  <p>
                    No matching verses found in{" "}
                    {presentation?.translation ?? "KJV"}.
                  </p>
                ) : (
                  <div className="empty-hints">
                    <p>Press Ctrl+K or / to jump directly to any verse.</p>
                    <ul>
                      <li>
                        <code>jn316</code> or <code>jhn 3 16</code> — single
                        verse
                      </li>
                      <li>
                        <code>1co 13:4-7</code> — verse range
                      </li>
                      <li>
                        <code>ps 23</code> or <code>Romans</code> — chapter /
                        book
                      </li>
                      <li>
                        <code>shepherd</code> — instant SQLite FTS5 keyword
                        search
                      </li>
                    </ul>
                  </div>
                )}
              </div>
            ) : (
              searchResult.verses.map((v, idx) => {
                const isSelected = idx === selectedIndex;
                const isLive = presentation?.live?.verses.some(
                  (lv) => lv.id === v.id,
                );
                const isPreview = presentation?.preview?.verses.some(
                  (pv) => pv.id === v.id,
                );
                const showFtsDivider =
                  searchResult.referenceCount > 0 &&
                  idx === searchResult.referenceCount;
                const isFtsRow =
                  searchResult.mode === "fullText" ||
                  (searchResult.referenceCount > 0 &&
                    idx >= searchResult.referenceCount);

                return (
                  <div key={v.id}>
                    {showFtsDivider && (
                      <div className="results-divider">
                        Word Matches (FTS5)
                      </div>
                    )}
                    <button
                      type="button"
                      className={`verse-row ${isSelected ? "verse-row--selected" : ""} ${isPreview ? "verse-row--preview" : ""} ${isLive ? "verse-row--live" : ""}`}
                      onClick={() => {
                        setSelectedIndex(idx);
                        void handleStageVerses([v]);
                      }}
                      onDoubleClick={() => {
                        setSelectedIndex(idx);
                        void handleGoLive([v]);
                      }}
                    >
                      <span className="verse-row__num">{v.verse}</span>
                      <div className="verse-row__body">
                        {(isFtsRow || isPreview || isLive) && (
                          <div className="verse-row__head">
                            <span className="verse-row__ref">
                              {v.bookName} {v.chapter}:{v.verse}
                            </span>
                            <span className="verse-row__badges">
                              {isPreview && (
                                <span className="badge badge--preview">
                                  PREVIEW
                                </span>
                              )}
                              {isLive && (
                                <span className="badge badge--live">LIVE</span>
                              )}
                            </span>
                          </div>
                        )}
                        <div className="verse-row__text">{v.text}</div>
                      </div>
                    </button>
                  </div>
                );
              })
            )}
          </div>
        </section>

        {/* Right Column: Stacked 16:9 Preview & Live Monitors + 5-Button Action Bar */}
        <aside className="monitors-pane" aria-label="Stage monitors and output controls">
          {/* Preview Monitor Card */}
          <div className="monitor-card monitor-card--preview">
            <div className="monitor-card__header">
              <div className="monitor-card__title-group">
                <span className="badge badge--preview">PREVIEW</span>
                <span className="monitor-card__label">
                  {presentation?.preview?.label ?? "None staged"}
                </span>
              </div>
              <div className="monitor-card__actions">
                <button
                  type="button"
                  className="btn btn--xs"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => void handleStep("preview", -1)}
                  disabled={!presentation?.preview}
                  title="Previous preview verse"
                  aria-label="Previous preview verse"
                >
                  ‹
                </button>
                <button
                  type="button"
                  className="btn btn--xs"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => void handleStep("preview", 1)}
                  disabled={!presentation?.preview}
                  title="Next preview verse"
                  aria-label="Next preview verse"
                >
                  ›
                </button>
                <button
                  type="button"
                  className="btn btn--xs btn--primary"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => void handleGoLive()}
                  disabled={!presentation?.preview}
                >
                  Send Live
                </button>
              </div>
            </div>
            <div className="monitor-card__viewport">
              <div className="monitor-frame">
                <SlideCanvas
                  slide={presentation?.preview ?? null}
                  mode={presentation?.preview ? "live" : "holdLogo"}
                  displayLanguage={presentation?.displayLanguage ?? "en"}
                  translatedTexts={presentation?.translatedTexts}
                  isPreview
                />
              </div>
            </div>
          </div>

          {/* Live Monitor Card */}
          <div className="monitor-card monitor-card--live">
            <div className="monitor-card__header">
              <div className="monitor-card__title-group">
                <span className="badge badge--live">
                  {OUTPUT_MODE_LABELS[currentMode].toUpperCase()}
                </span>
                <span className="monitor-card__label">
                  {presentation?.live?.label ?? "Standby"}
                </span>
                {presentation?.live?.source === "voice" && (
                  <span className="badge badge--voice" title="Triggered by Voice">
                    VOICE
                  </span>
                )}
                {presentation?.liveRangeStatus && presentation.live && (
                  <span className="pill">
                    Slide {presentation.liveRangeStatus.currentIndex + 1} of{" "}
                    {presentation.liveRangeStatus.totalSlides}
                  </span>
                )}
              </div>
              <div className="monitor-card__actions">
                <button
                  type="button"
                  className="btn btn--xs"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => void handleStep("live", -1)}
                  disabled={!presentation?.live}
                  title="Previous live verse (PageUp)"
                  aria-label="Previous live verse"
                >
                  ‹
                </button>
                <button
                  type="button"
                  className="btn btn--xs"
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => void handleStep("live", 1)}
                  disabled={!presentation?.live}
                  title="Next live verse (PageDown)"
                  aria-label="Next live verse"
                >
                  ›
                </button>
              </div>
            </div>
            <div className="monitor-card__viewport">
              <div className="monitor-frame">
                <SlideCanvas
                  slide={presentation?.live ?? null}
                  mode={currentMode}
                  displayLanguage={presentation?.displayLanguage ?? "en"}
                  translatedTexts={presentation?.translatedTexts}
                  isPreview
                />
              </div>
            </div>
          </div>

          {/* 5-Button Output State Action Bar */}
          <div
            className="output-actions"
            role="group"
            aria-label="Output controls"
          >
            {(
              [
                ["live", "Live", "Show live verse (L)"],
                ["clearText", "Clear", "Clear verse text (C)"],
                ["blackScreen", "Black", "Black screen (B)"],
                ["holdLogo", "Hold", "Hold / Logo screen (H)"],
              ] as const
            ).map(([mode, label, tooltip]) => (
              <button
                key={mode}
                type="button"
                className={`state-btn ${currentMode === mode ? "state-btn--active" : ""}`}
                onMouseDown={(e) => e.preventDefault()}
                onClick={() => void handleMode(mode)}
                title={tooltip}
              >
                <span>{label}</span>
              </button>
            ))}
            <button
              type="button"
              className="state-btn"
              onMouseDown={(e) => e.preventDefault()}
              onClick={() => void handleUndo()}
              disabled={!presentation?.previousLive}
              title="Restore previous live slide (U)"
            >
              <span>Undo</span>
            </button>
          </div>
        </aside>
      </div>
    </div>
  );
}
