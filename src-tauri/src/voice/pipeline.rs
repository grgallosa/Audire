use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use tauri::{AppHandle, Emitter};

use crate::bible::db::BibleDb;
use crate::bible::parser::ParsedReference;
use crate::state::{
    DispatchSource, DisplaySlide, MatchKind, MatchReason, VerseRef, VoiceAudioSegmentPayload,
    VoiceEngineKind, VoiceMatchEvent, VoiceSettings, VoiceStatusPayload, VoiceTranscriptPayload,
    VoiceVadPayload, SETTING_AUTO_LIVE_COOLDOWN_MS, SETTING_AUTO_LIVE_DEBOUNCE_MS,
    SETTING_AUTO_LIVE_ENABLED, SETTING_VERSES_PER_SLIDE, SETTING_VOICE_ASR_MODE,
    SETTING_VOICE_CONTEXT_TTL, SETTING_VOICE_DENOISE_ENABLED, SETTING_VOICE_ENHANCE_MODEL_PATH,
    SETTING_VOICE_GROQ_API_KEY, SETTING_VOICE_HOTWORDS_SCORE, SETTING_VOICE_MIC_ID,
    SETTING_VOICE_MODEL_PATH, VOICE_AUDIO_SEGMENT_EVENT, VOICE_MATCH_EVENT, VOICE_STATUS_EVENT,
    VOICE_TRANSCRIPT_EVENT, VOICE_VAD_EVENT,
};

use super::asr::{
    detect_active_engine, effective_model_dir, SherpaOnnxTranscriber, SherpaRuntimeConfig,
    Transcriber, DEFAULT_HOTWORDS_SCORE,
};
use super::audio::{start_capture, AudioCaptureHandle, SAMPLE_RATE_HZ};
use super::auto_live::{
    chunk_verses_into_slides, AutoLiveGate, GateDecision, RefKey, DEFAULT_AUTO_LIVE_COOLDOWN_MS,
    DEFAULT_AUTO_LIVE_DEBOUNCE_MS, DEFAULT_VERSES_PER_SLIDE,
};
use super::context::{VerseBoundsCache, VoiceContext, DEFAULT_CONTEXT_TTL_SECS};
use super::denoise::{AudioCleaner, DenoiseConfig, DEFAULT_ENHANCE_WET_MIX};
use super::normalize::{
    extract_quote_tokens, extract_spoken_candidates_with_bounds, SpokenCandidate,
};
use super::whisper::{
    encode_pcm_f32_to_wav_base64, resolve_silero_vad_path, resolve_whisper_files,
    FallbackSpeechSegmenter, SherpaOnnxSileroVad, SherpaOnnxWhisperRecognizer,
};

/// Minimum confidence margin over a competing distinct book candidate required before
/// promoting automatically to `Live` (avoids relying on raw ASR token log-probabilities).
const AUTO_LIVE_MIN_MARGIN: f32 = 0.06;

/// Minimum window (ms) during which repeated partial hypotheses for the exact same
/// canonical reference are deduplicated into a single `VoiceMatchEvent`.
const DEDUP_WINDOW_MS: u64 = 4_000;

/// Partial transcript inspection cadence (ms) for streaming ASR frames (250-350 ms).
pub const PARTIAL_INSPECT_INTERVAL_MS: u64 = 280;

/// Rolling transcript window limits (~5 seconds or ~24 words) so references split across
/// consecutive ASR chunks combine cleanly.
const ROLLING_WINDOW_MS: u64 = 5_000;
const ROLLING_MAX_WORDS: usize = 24;

pub fn now_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Debug, Clone)]
pub struct PipelineOutput {
    pub suggestions: Vec<VoiceMatchEvent>,
    pub auto_live_chunks: Option<Vec<DisplaySlide>>,
    pub matched_book: Option<String>,
    pub match_kind: Option<MatchKind>,
    pub match_reason: Option<MatchReason>,
    pub confidence: Option<f32>,
    pub normalized_candidates: Vec<String>,
}

/// Keeps the last ~5 seconds / ~24 finalized words so references split across two speech chunks
/// (e.g., "turn with me to" + "habakkuk chapter two verse two") still parse as one candidate.
#[derive(Debug, Default)]
struct RollingTranscriptWindow {
    finalized_words: VecDeque<(String, u64)>,
}

impl RollingTranscriptWindow {
    fn prune(&mut self, now_ms: u64) {
        while let Some((_, ts)) = self.finalized_words.front() {
            if now_ms.saturating_sub(*ts) > ROLLING_WINDOW_MS {
                self.finalized_words.pop_front();
            } else {
                break;
            }
        }
        while self.finalized_words.len() > ROLLING_MAX_WORDS {
            self.finalized_words.pop_front();
        }
    }

    fn combined_with(&mut self, active_text: &str, now_ms: u64) -> String {
        self.prune(now_ms);
        let active_trimmed = active_text.trim();
        if self.finalized_words.is_empty() {
            return active_trimmed.to_string();
        }
        let mut combined: Vec<&str> = self
            .finalized_words
            .iter()
            .map(|(w, _)| w.as_str())
            .collect();
        if !active_trimmed.is_empty() {
            for w in active_trimmed.split_whitespace() {
                combined.push(w);
            }
        }
        if combined.len() > ROLLING_MAX_WORDS {
            let drop_count = combined.len() - ROLLING_MAX_WORDS;
            combined.drain(0..drop_count);
        }
        combined.join(" ")
    }

    fn push_finalized(&mut self, text: &str, now_ms: u64) {
        for word in text.split_whitespace() {
            self.finalized_words.push_back((word.to_string(), now_ms));
        }
        self.prune(now_ms);
    }

    fn clear(&mut self) {
        self.finalized_words.clear();
    }
}

/// Core deterministic voice-to-verse detection pipeline.
/// Processes raw ASR partial/final transcripts through a rolling 5s/24-word buffer,
/// normalization (exact/phonetic/fuzzy), context memory, canonical bounds validation,
/// deduplication, Auto-Live stability gating, and SQLite lookup.
pub struct VoicePipeline {
    context: VoiceContext,
    bounds_cache: Option<VerseBoundsCache>,
    auto_live_gate: AutoLiveGate,
    rolling: RollingTranscriptWindow,
    verses_per_slide: u8,
    last_emitted: Option<(RefKey, u64)>,
    next_event_seq: u64,
}

impl VoicePipeline {
    pub fn new(context_ttl_secs: u64) -> Self {
        Self::with_settings(&VoiceSettings {
            context_ttl_secs,
            ..VoiceSettings::default()
        })
    }

    pub fn with_settings(settings: &VoiceSettings) -> Self {
        Self {
            context: VoiceContext::new(settings.context_ttl_secs),
            bounds_cache: None,
            auto_live_gate: AutoLiveGate::new(
                settings.auto_live_enabled,
                settings.auto_live_debounce_ms,
                settings.auto_live_cooldown_ms,
            ),
            rolling: RollingTranscriptWindow::default(),
            verses_per_slide: settings.verses_per_slide.clamp(1, 3),
            last_emitted: None,
            next_event_seq: 1,
        }
    }

    fn ensure_bounds(&mut self, db: &BibleDb, translation: &str) -> VerseBoundsCache {
        if let Some(ref cached) = self.bounds_cache {
            return cached.clone();
        }
        let loaded = VerseBoundsCache::from_db(db, translation);
        self.bounds_cache = Some(loaded.clone());
        loaded
    }

    pub fn update_settings(&mut self, settings: &VoiceSettings) {
        self.context.set_ttl_secs(settings.context_ttl_secs);
        self.auto_live_gate.update_config(
            settings.auto_live_enabled,
            settings.auto_live_debounce_ms,
            settings.auto_live_cooldown_ms,
        );
        self.verses_per_slide = settings.verses_per_slide.clamp(1, 3);
    }

    pub fn active_context_label(&self, now_ms: u64) -> Option<String> {
        self.context.active_label(now_ms)
    }

    pub fn reset_dedup(&mut self) {
        self.last_emitted = None;
        self.auto_live_gate.reset();
        self.rolling.clear();
    }

    /// Backwards-compatible Milestone 2 helper returning deduplicated suggestion events.
    pub fn process_transcript(
        &mut self,
        db: &BibleDb,
        translation: &str,
        transcript: &str,
        now_ms: u64,
    ) -> Vec<VoiceMatchEvent> {
        self.process_transcript_with_gate(db, translation, transcript, false, now_ms)
            .suggestions
    }

    /// Try multiple ranked ASR alternatives (e.g., WebView `maxAlternatives = 3`), stopping at
    /// the first alternative that yields a valid canonical reference match.
    pub fn process_alternatives_with_gate(
        &mut self,
        db: &BibleDb,
        translation: &str,
        alternatives: &[String],
        is_final: bool,
        now_ms: u64,
    ) -> (String, PipelineOutput) {
        let mut primary_text = alternatives
            .first()
            .map(|s| s.trim().to_string())
            .unwrap_or_default();

        let bounds = self.ensure_bounds(db, translation);
        let mut winning_idx: Option<usize> = None;
        for (idx, alt) in alternatives.iter().enumerate() {
            let trimmed = alt.trim();
            if trimmed.is_empty() {
                continue;
            }
            let combined = self.rolling.combined_with(trimmed, now_ms);
            if !extract_spoken_candidates_with_bounds(&combined, &bounds, None).is_empty() {
                winning_idx = Some(idx);
                break;
            }
        }

        if let Some(idx) = winning_idx {
            primary_text = alternatives[idx].trim().to_string();
        }

        let output =
            self.process_transcript_with_gate(db, translation, &primary_text, is_final, now_ms);
        (primary_text, output)
    }

    /// Full Milestone 2 + 3 processing with 5s/24-word rolling window:
    /// - Combines recent finalized words + active partial/final hypothesis.
    /// - Emits deduplicated clickable `VoiceMatchEvent` suggestions.
    /// - Clears consumed rolling words after a match so the same span never re-triggers.
    pub fn process_transcript_with_gate(
        &mut self,
        db: &BibleDb,
        translation: &str,
        transcript: &str,
        is_final: bool,
        now_ms: u64,
    ) -> PipelineOutput {
        let bounds = self.ensure_bounds(db, translation);
        let combined = self.rolling.combined_with(transcript, now_ms);
        let candidates = extract_spoken_candidates_with_bounds(&combined, &bounds, None);

        // Compute top-candidate margin against any competing distinct book candidate so
        // Auto-Live gates on canonical validity + clear margin rather than raw ASR log-probs.
        let top_book_margin = {
            let first_ref = candidates.first().and_then(|c| match c {
                SpokenCandidate::FullReference {
                    parsed, confidence, ..
                } => Some((parsed.book_id, *confidence)),
                _ => None,
            });
            if let Some((top_book_id, top_conf)) = first_ref {
                let runner_up_conf = candidates
                    .iter()
                    .skip(1)
                    .filter_map(|c| match c {
                        SpokenCandidate::FullReference {
                            parsed, confidence, ..
                        } if parsed.book_id != top_book_id => Some(*confidence),
                        _ => None,
                    })
                    .fold(0.0f32, f32::max);
                top_conf - runner_up_conf
            } else {
                1.0
            }
        };

        let mut suggestions = Vec::new();
        let mut auto_live_chunks: Option<Vec<DisplaySlide>> = None;
        let mut matched_book: Option<String> = None;
        let mut match_kind: Option<MatchKind> = None;
        let mut match_reason: Option<MatchReason> = None;
        let mut confidence: Option<f32> = None;
        let mut normalized_candidates: Vec<String> = Vec::new();
        let mut matched_high_confidence_ref = false;
        let mut matched_any_valid = false;

        for (cand_idx, candidate) in candidates.into_iter().enumerate() {
            let (parsed, normalized_query, from_context, kind, reason, conf) = match candidate {
                SpokenCandidate::FullReference {
                    parsed,
                    normalized_query,
                    match_kind,
                    reason,
                    confidence,
                } => {
                    // Only record active passage context for the top high-confidence reference.
                    if cand_idx == 0
                        && (reason == MatchReason::Exact
                            || (match_kind == MatchKind::Phonetic && confidence >= 0.88))
                    {
                        self.context.record(
                            parsed.book_id,
                            parsed.book_name.clone(),
                            parsed.chapter,
                            now_ms,
                        );
                    }
                    (parsed, normalized_query, false, match_kind, reason, confidence)
                }
                SpokenCandidate::ContextFollowUp {
                    verse_start,
                    verse_end,
                    normalized_query,
                } => {
                    let Some(resolved) = self.context.resolve_followup_with_bounds(
                        &bounds,
                        verse_start,
                        verse_end,
                        now_ms,
                    ) else {
                        continue;
                    };
                    (
                        resolved,
                        normalized_query,
                        true,
                        MatchKind::Exact,
                        MatchReason::Exact,
                        0.88,
                    )
                }
            };

            matched_any_valid = true;
            if matched_book.is_none() {
                matched_book = Some(parsed.book_name.clone());
                match_kind = Some(kind);
                match_reason = Some(reason);
                confidence = Some(conf);
            }
            normalized_candidates.push(normalized_query.clone());

            let key = RefKey {
                book_id: parsed.book_id,
                chapter: parsed.chapter,
                verse_start: parsed.verse_start,
                verse_end: parsed.verse_end,
            };

            // Gate Auto-Live on canonical (book, chapter, verse) validity + clear top-candidate
            // margin (and high-confidence exact/phonetic or validated context follow-up).
            let valid_bounds = bounds.is_valid(
                parsed.book_id,
                parsed.chapter,
                parsed.verse_start,
                parsed.verse_end,
            );
            let clear_margin = cand_idx == 0 && top_book_margin >= AUTO_LIVE_MIN_MARGIN;
            let eligible_for_auto_live = valid_bounds
                && (from_context
                    || (clear_margin
                        && (reason == MatchReason::Exact
                            || (kind == MatchKind::Phonetic && conf >= 0.88))));
            if eligible_for_auto_live {
                matched_high_confidence_ref = true;
            }

            let decision = if eligible_for_auto_live && auto_live_chunks.is_none() {
                self.auto_live_gate.evaluate(&key, is_final, now_ms)
            } else {
                GateDecision::SuggestOnly
            };

            let is_duplicate_suggestion = self
                .last_emitted
                .as_ref()
                .is_some_and(|(prev_key, prev_ts)| {
                    prev_key == &key && now_ms.saturating_sub(*prev_ts) <= DEDUP_WINDOW_MS
                });

            if !is_duplicate_suggestion || decision == GateDecision::PromoteLive {
                if let Some(event) = self.hydrate_match_event(
                    db,
                    translation,
                    transcript,
                    &normalized_query,
                    &parsed,
                    from_context,
                    kind,
                    reason,
                    conf,
                    now_ms,
                ) {
                    if decision == GateDecision::PromoteLive {
                        let chunks = chunk_verses_into_slides(
                            &event.verses,
                            self.verses_per_slide,
                            DispatchSource::Voice,
                        );
                        if !chunks.is_empty() {
                            auto_live_chunks = Some(chunks);
                        }
                    }

                    if !is_duplicate_suggestion && suggestions.len() < 3 {
                        if cand_idx == 0 {
                            self.last_emitted = Some((key, now_ms));
                        }
                        suggestions.push(event);
                    }
                }
            }
        }

        // Spoken quote fallback via verses_fts when no high-confidence reference matched
        // and the rolling 5-second transcript has at least 4 non-stopword content tokens.
        if !matched_high_confidence_ref && suggestions.len() < 3 {
            let quote_tokens = extract_quote_tokens(&combined);
            if quote_tokens.len() >= 4 {
                let needed = (3 - suggestions.len()).min(2);
                if let Ok(quote_verses) = db.search_fts_quote(translation, &quote_tokens, needed) {
                    for verse in quote_verses {
                        let key = RefKey {
                            book_id: verse.book_id,
                            chapter: verse.chapter,
                            verse_start: verse.verse,
                            verse_end: verse.verse,
                        };
                        let is_dup = self
                            .last_emitted
                            .as_ref()
                            .is_some_and(|(prev_key, prev_ts)| {
                                prev_key == &key
                                    && now_ms.saturating_sub(*prev_ts) <= DEDUP_WINDOW_MS
                            })
                            || suggestions.iter().any(|s| {
                                s.reference.book_id == verse.book_id
                                    && s.reference.chapter == verse.chapter
                                    && s.reference.verse_start == verse.verse
                            });
                        if is_dup {
                            continue;
                        }

                        let label = format!("{} {}:{}", verse.book_name, verse.chapter, verse.verse);
                        let snippet = build_snippet(&[verse.clone()]);
                        let id = format!("voice-{}-{}", now_ms, self.next_event_seq);
                        self.next_event_seq += 1;

                        if matched_book.is_none() {
                            matched_book = Some(verse.book_name.clone());
                            match_kind = Some(MatchKind::Quote);
                            match_reason = Some(MatchReason::Quote);
                            confidence = Some(0.62);
                        }
                        normalized_candidates.push(label.clone());

                        let reference = VerseRef {
                            translation: verse.translation.clone(),
                            book_id: verse.book_id,
                            book_name: verse.book_name.clone(),
                            chapter: verse.chapter,
                            verse_start: verse.verse,
                            verse_end: verse.verse,
                        };

                        suggestions.push(VoiceMatchEvent {
                            id,
                            transcript: transcript.trim().to_string(),
                            normalized_query: label.clone(),
                            reference,
                            label,
                            snippet,
                            verses: vec![verse],
                            source: DispatchSource::Voice,
                            match_kind: MatchKind::Quote,
                            reason: MatchReason::Quote,
                            confidence: 0.62,
                            from_context: false,
                            timestamp_ms: now_ms,
                        });
                        if suggestions.len() == 1 {
                            self.last_emitted = Some((key, now_ms));
                        }
                        matched_any_valid = true;
                    }
                }
            }
        }

        // Clear consumed rolling span after a reference matches so those words do not re-trigger.
        if matched_any_valid {
            self.rolling.clear();
        } else if is_final && !transcript.trim().is_empty() {
            self.rolling.push_finalized(transcript, now_ms);
        }

        PipelineOutput {
            suggestions,
            auto_live_chunks,
            matched_book,
            match_kind,
            match_reason,
            confidence,
            normalized_candidates,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn hydrate_match_event(
        &mut self,
        db: &BibleDb,
        translation: &str,
        transcript: &str,
        normalized_query: &str,
        parsed: &ParsedReference,
        from_context: bool,
        match_kind: MatchKind,
        reason: MatchReason,
        confidence: f32,
        now_ms: u64,
    ) -> Option<VoiceMatchEvent> {
        let fetch_ref = if parsed.whole_chapter {
            ParsedReference {
                verse_start: 1,
                verse_end: 1,
                ..parsed.clone()
            }
        } else {
            parsed.clone()
        };

        let verses = db.get_verses_by_ref(translation, &fetch_ref).ok()?;
        if verses.is_empty() {
            return None;
        }

        let first = &verses[0];
        let last = verses.last()?;
        let reference = VerseRef {
            translation: first.translation.clone(),
            book_id: first.book_id,
            book_name: first.book_name.clone(),
            chapter: first.chapter,
            verse_start: first.verse,
            verse_end: last.verse,
        };

        let label = if parsed.whole_chapter {
            format!("{} {} (v1)", parsed.book_name, parsed.chapter)
        } else {
            reference.display_label()
        };

        let snippet = build_snippet(&verses);
        let id = format!("voice-{}-{}", now_ms, self.next_event_seq);
        self.next_event_seq += 1;

        Some(VoiceMatchEvent {
            id,
            transcript: transcript.trim().to_string(),
            normalized_query: normalized_query.to_string(),
            reference,
            label,
            snippet,
            verses,
            source: DispatchSource::Voice,
            match_kind,
            reason,
            confidence,
            from_context,
            timestamp_ms: now_ms,
        })
    }

    /// Drive a `Transcriber` with a 16 kHz PCM frame and run any emitted partial transcript
    /// through the voice detection pipeline.
    pub fn process_audio_frame<T: Transcriber + ?Sized>(
        &mut self,
        transcriber: &mut T,
        db: &BibleDb,
        translation: &str,
        samples_16k: &[f32],
        now_ms: u64,
    ) -> Vec<VoiceMatchEvent> {
        match transcriber.accept_pcm_16k(samples_16k) {
            Ok(Some(partial)) if !partial.trim().is_empty() => {
                self.process_transcript(db, translation, &partial, now_ms)
            }
            _ => Vec::new(),
        }
    }
}

fn build_snippet(verses: &[crate::bible::db::VerseRecord]) -> String {
    let joined = verses
        .iter()
        .map(|v| v.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    const MAX_LEN: usize = 160;
    if joined.chars().count() <= MAX_LEN {
        joined
    } else {
        let truncated: String = joined.chars().take(MAX_LEN - 1).collect();
        format!("{}…", truncated.trim_end())
    }
}

/// Persisted settings loader from SQLite `app_settings`.
pub fn load_voice_settings(db: &BibleDb) -> VoiceSettings {
    let microphone_id = db.get_setting(SETTING_VOICE_MIC_ID).ok().flatten();
    let model_path = db.get_setting(SETTING_VOICE_MODEL_PATH).ok().flatten();
    let context_ttl_secs = db
        .get_setting(SETTING_VOICE_CONTEXT_TTL)
        .ok()
        .flatten()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_CONTEXT_TTL_SECS);
    let auto_live_enabled = db
        .get_setting(SETTING_AUTO_LIVE_ENABLED)
        .ok()
        .flatten()
        .map(|v| v == "true" || v == "1")
        .unwrap_or(false);
    let auto_live_debounce_ms = db
        .get_setting(SETTING_AUTO_LIVE_DEBOUNCE_MS)
        .ok()
        .flatten()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_AUTO_LIVE_DEBOUNCE_MS);
    let auto_live_cooldown_ms = db
        .get_setting(SETTING_AUTO_LIVE_COOLDOWN_MS)
        .ok()
        .flatten()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(DEFAULT_AUTO_LIVE_COOLDOWN_MS);
    let verses_per_slide = db
        .get_setting(SETTING_VERSES_PER_SLIDE)
        .ok()
        .flatten()
        .and_then(|v| v.parse::<u8>().ok())
        .unwrap_or(DEFAULT_VERSES_PER_SLIDE)
        .clamp(1, 3);
    let denoise_enabled = db
        .get_setting(SETTING_VOICE_DENOISE_ENABLED)
        .ok()
        .flatten()
        .map(|v| v == "true" || v == "1")
        .unwrap_or(false);
    let enhance_model_path = db
        .get_setting(SETTING_VOICE_ENHANCE_MODEL_PATH)
        .ok()
        .flatten();
    let hotwords_score = db
        .get_setting(SETTING_VOICE_HOTWORDS_SCORE)
        .ok()
        .flatten()
        .and_then(|v| v.parse::<f32>().ok())
        .unwrap_or(DEFAULT_HOTWORDS_SCORE)
        .clamp(0.5, 5.0);
    let asr_mode = db
        .get_setting(SETTING_VOICE_ASR_MODE)
        .ok()
        .flatten()
        .map(|v| if v.trim().eq_ignore_ascii_case("groq") { "groq".to_string() } else { "local".to_string() })
        .unwrap_or_else(|| "local".to_string());
    let groq_api_key = db
        .get_setting(SETTING_VOICE_GROQ_API_KEY)
        .ok()
        .flatten()
        .filter(|s| !s.trim().is_empty());

    VoiceSettings {
        microphone_id: microphone_id.filter(|s| !s.trim().is_empty()),
        model_path: model_path.filter(|s| !s.trim().is_empty()),
        context_ttl_secs: context_ttl_secs.max(10),
        auto_live_enabled,
        auto_live_debounce_ms: auto_live_debounce_ms.min(5_000),
        auto_live_cooldown_ms: auto_live_cooldown_ms.min(60_000),
        verses_per_slide,
        denoise_enabled,
        enhance_model_path: enhance_model_path.filter(|s| !s.trim().is_empty()),
        hotwords_score,
        asr_mode,
        groq_api_key,
    }
}

pub fn save_voice_settings(db: &BibleDb, settings: &VoiceSettings) {
    let _ = db.set_setting(
        SETTING_VOICE_MIC_ID,
        settings.microphone_id.as_deref().unwrap_or(""),
    );
    let _ = db.set_setting(
        SETTING_VOICE_MODEL_PATH,
        settings.model_path.as_deref().unwrap_or(""),
    );
    let _ = db.set_setting(
        SETTING_VOICE_CONTEXT_TTL,
        &settings.context_ttl_secs.max(10).to_string(),
    );
    let _ = db.set_setting(
        SETTING_AUTO_LIVE_ENABLED,
        if settings.auto_live_enabled {
            "true"
        } else {
            "false"
        },
    );
    let _ = db.set_setting(
        SETTING_AUTO_LIVE_DEBOUNCE_MS,
        &settings.auto_live_debounce_ms.min(5_000).to_string(),
    );
    let _ = db.set_setting(
        SETTING_AUTO_LIVE_COOLDOWN_MS,
        &settings.auto_live_cooldown_ms.min(60_000).to_string(),
    );
    let _ = db.set_setting(
        SETTING_VERSES_PER_SLIDE,
        &settings.verses_per_slide.clamp(1, 3).to_string(),
    );
    let _ = db.set_setting(
        SETTING_VOICE_DENOISE_ENABLED,
        if settings.denoise_enabled {
            "true"
        } else {
            "false"
        },
    );
    let _ = db.set_setting(
        SETTING_VOICE_ENHANCE_MODEL_PATH,
        settings.enhance_model_path.as_deref().unwrap_or(""),
    );
    let _ = db.set_setting(
        SETTING_VOICE_HOTWORDS_SCORE,
        &format!("{:.2}", settings.hotwords_score.clamp(0.5, 5.0)),
    );
    let _ = db.set_setting(
        SETTING_VOICE_ASR_MODE,
        if settings.asr_mode.eq_ignore_ascii_case("groq") {
            "groq"
        } else {
            "local"
        },
    );
    let _ = db.set_setting(
        SETTING_VOICE_GROQ_API_KEY,
        settings.groq_api_key.as_deref().unwrap_or(""),
    );
}

/// Manages live audio capture thread, VAD activity state, settings, and the `VoicePipeline`.
pub struct VoiceController {
    settings: VoiceSettings,
    pipeline: VoicePipeline,
    listening: bool,
    gtcrn_active: bool,
    speech_detected: Arc<AtomicBool>,
    capture_handle: Option<AudioCaptureHandle>,
    last_error: Option<String>,
}

impl VoiceController {
    pub fn new(settings: VoiceSettings) -> Self {
        let pipeline = VoicePipeline::with_settings(&settings);
        Self {
            settings,
            pipeline,
            listening: false,
            gtcrn_active: false,
            speech_detected: Arc::new(AtomicBool::new(false)),
            capture_handle: None,
            last_error: None,
        }
    }

    pub fn settings(&self) -> VoiceSettings {
        self.settings.clone()
    }

    pub fn update_settings(&mut self, settings: VoiceSettings) {
        let next_groq_key = match settings.groq_api_key {
            Some(ref k) if k.trim().is_empty() => None,
            Some(k) => Some(k.trim().to_string()),
            None => self.settings.groq_api_key.clone(),
        };
        let sanitized = VoiceSettings {
            microphone_id: settings.microphone_id.filter(|s| !s.trim().is_empty()),
            model_path: settings.model_path.filter(|s| !s.trim().is_empty()),
            context_ttl_secs: settings.context_ttl_secs.max(10),
            auto_live_enabled: settings.auto_live_enabled,
            auto_live_debounce_ms: settings.auto_live_debounce_ms.min(5_000),
            auto_live_cooldown_ms: settings.auto_live_cooldown_ms.min(60_000),
            verses_per_slide: settings.verses_per_slide.clamp(1, 3),
            denoise_enabled: settings.denoise_enabled,
            enhance_model_path: settings.enhance_model_path.filter(|s| !s.trim().is_empty()),
            hotwords_score: settings.hotwords_score.clamp(0.5, 5.0),
            asr_mode: if settings.asr_mode.trim().eq_ignore_ascii_case("groq") {
                "groq".to_string()
            } else {
                "local".to_string()
            },
            groq_api_key: next_groq_key,
        };
        self.pipeline.update_settings(&sanitized);
        self.settings = sanitized;
    }

    fn resolve_engine(&self) -> (VoiceEngineKind, &'static str) {
        if self.settings.asr_mode.eq_ignore_ascii_case("groq") {
            return (VoiceEngineKind::GroqCloudWhisper, "Groq Whisper");
        }
        let configured_dir = self
            .settings
            .model_path
            .as_deref()
            .map(std::path::Path::new);
        if resolve_whisper_files(configured_dir).is_some() {
            return (VoiceEngineKind::SherpaWhisperLocal, "Whisper Local");
        }
        detect_active_engine(self.settings.model_path.as_deref())
    }

    pub fn status(&self) -> VoiceStatusPayload {
        let (engine, engine_label) = self.resolve_engine();
        VoiceStatusPayload {
            listening: self.listening,
            speech_detected: self.speech_detected.load(Ordering::Relaxed),
            engine,
            engine_label: engine_label.to_string(),
            selected_microphone_id: self.settings.microphone_id.clone(),
            model_path: self.settings.model_path.clone(),
            context_ttl_secs: self.settings.context_ttl_secs,
            auto_live_enabled: self.settings.auto_live_enabled,
            auto_live_debounce_ms: self.settings.auto_live_debounce_ms,
            auto_live_cooldown_ms: self.settings.auto_live_cooldown_ms,
            verses_per_slide: self.settings.verses_per_slide,
            denoise_enabled: self.settings.denoise_enabled,
            enhance_model_path: self.settings.enhance_model_path.clone(),
            hotwords_score: self.settings.hotwords_score,
            asr_mode: self.settings.asr_mode.clone(),
            has_groq_api_key: self.settings.groq_api_key.is_some(),
            gtcrn_active: self.gtcrn_active,
            active_context_label: self.pipeline.active_context_label(now_millis()),
            error: self.last_error.clone(),
        }
    }

    pub fn start_listening(&mut self, app: AppHandle) -> VoiceStatusPayload {
        if self.listening {
            return self.status();
        }

        self.last_error = None;
        self.speech_detected.store(false, Ordering::SeqCst);

        let (active_engine, _) = self.resolve_engine();
        let configured_dir = self
            .settings
            .model_path
            .as_deref()
            .map(std::path::Path::new);

        // Load Silero VAD when available (used by both Local Whisper and Groq Cloud).
        let mut silero_vad: Option<SherpaOnnxSileroVad> =
            if matches!(
                active_engine,
                VoiceEngineKind::SherpaWhisperLocal | VoiceEngineKind::GroqCloudWhisper
            ) {
                resolve_silero_vad_path(configured_dir)
                    .and_then(|(dll, model)| SherpaOnnxSileroVad::load(&dll, &model).ok())
            } else {
                None
            };
        let mut fallback_segmenter = FallbackSpeechSegmenter::default();

        // Spawn transcript ingest worker for local engines.
        let spawn_ingest_worker = |app_for_ingest: AppHandle| -> mpsc::Sender<(String, bool)> {
            let (tx, rx) = mpsc::channel::<(String, bool)>();
            std::thread::spawn(move || {
                use tauri::Manager;
                while let Ok((text, is_final)) = rx.recv() {
                    if let Some(state) = app_for_ingest.try_state::<crate::state::AppState>() {
                        let translation = state
                            .presentation
                            .lock()
                            .map(|p| p.translation.clone())
                            .unwrap_or_else(|_| "KJV".to_string());
                        let output = {
                            let Ok(db) = state.db.lock() else { continue; };
                            let Ok(mut voice) = state.voice.lock() else { continue; };
                            voice.ingest_transcript(
                                &app_for_ingest,
                                &db,
                                &translation,
                                &text,
                                is_final,
                            )
                        };
                        if let Some(chunks) = output.auto_live_chunks {
                            if let Ok(mut pres) = state.presentation.lock() {
                                pres.apply_live_chunks(chunks);
                                if let Ok(db) = state.db.lock() {
                                    crate::state::persist_live_ref(&db, pres.live.as_ref());
                                    crate::state::hydrate_cached_translations(&db, &mut pres);
                                }
                                let snap = pres.clone();
                                drop(pres);
                                crate::commands::broadcast_state(&app_for_ingest, &snap);
                            }
                        }
                    }
                }
            });
            tx
        };

        let mut local_streaming_asr: Option<Box<dyn Transcriber>> = None;
        let mut streaming_tx: Option<mpsc::Sender<(String, bool)>> = None;
        let mut whisper_seg_tx: Option<mpsc::Sender<Vec<f32>>> = None;
        let use_groq_cloud = active_engine == VoiceEngineKind::GroqCloudWhisper;

        if use_groq_cloud {
            if self.settings.groq_api_key.is_none() {
                self.last_error = Some(
                    "Groq API key not set — enter your gsk_... key in Voice Settings.".to_string(),
                );
            }
        } else if active_engine == VoiceEngineKind::SherpaWhisperLocal {
            if let Some(files) = resolve_whisper_files(configured_dir) {
                match SherpaOnnxWhisperRecognizer::load(&files) {
                    Ok(recognizer) => {
                        let tx = spawn_ingest_worker(app.clone());
                        let (seg_tx, seg_rx) = mpsc::channel::<Vec<f32>>();
                        std::thread::spawn(move || {
                            while let Ok(segment) = seg_rx.recv() {
                                if let Ok(text) = recognizer.decode_segment(&segment) {
                                    let trimmed = text.trim();
                                    if !trimmed.is_empty() {
                                        let _ = tx.send((trimmed.to_string(), true));
                                    }
                                }
                            }
                        });
                        whisper_seg_tx = Some(seg_tx);
                    }
                    Err(err) => {
                        self.last_error = Some(format!(
                            "Whisper load failed ({err}); falling back to streaming"
                        ));
                    }
                }
            }
        }

        if !use_groq_cloud && whisper_seg_tx.is_none() {
            if let Some(model_dir) = effective_model_dir(self.settings.model_path.as_deref()) {
                let runtime_cfg = SherpaRuntimeConfig {
                    hotwords_score: self.settings.hotwords_score,
                };
                match SherpaOnnxTranscriber::try_load_with_config(&model_dir, runtime_cfg) {
                    Ok(transcriber) => {
                        local_streaming_asr = Some(Box::new(transcriber));
                        streaming_tx = Some(spawn_ingest_worker(app.clone()));
                    }
                    Err(err) => {
                        self.last_error =
                            Some(format!("{err}; falling back to WebView Speech"));
                    }
                }
            }
        }

        let cleaner = AudioCleaner::new(
            &DenoiseConfig {
                enabled: self.settings.denoise_enabled,
                enhance_model_path: self.settings.enhance_model_path.clone(),
                wet_mix: DEFAULT_ENHANCE_WET_MIX,
            },
            self.settings.model_path.as_deref(),
        );
        self.gtcrn_active = cleaner.is_gtcrn_active();
        if let Some(warn) = cleaner.load_warning() {
            if self.last_error.is_none() {
                self.last_error = Some(format!("GTCRN bypassed ({warn}); using HPF + AGC"));
            }
        }

        let speech_flag = Arc::clone(&self.speech_detected);
        let app_for_vad = app.clone();
        let has_groq_key = self.settings.groq_api_key.is_some();

        let mut last_vad = false;
        let mut last_vad_emit_ms = now_millis();
        let mut last_inspect_ms = now_millis();

        match start_capture(self.settings.microphone_id.as_deref(), cleaner, move |frame, energy_speech| {
            // Compute normalized mic input level (0.0..=1.0) for live VU meter.
            let rms = if frame.is_empty() {
                0.0
            } else {
                let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
                (sum_sq / frame.len() as f32).sqrt()
            };
            let audio_level = (rms * 4.5).clamp(0.0, 1.0);

            // Feed Silero VAD when loaded, otherwise use energy VAD + fallback segmenter.
            let mut completed_segments: Vec<Vec<f32>> = Vec::new();
            let is_speech = if let Some(ref mut svad) = silero_vad {
                svad.accept_pcm(frame);
                while let Some(seg) = svad.pop_segment() {
                    completed_segments.push(seg);
                }
                svad.is_speech_detected()
            } else {
                if use_groq_cloud || whisper_seg_tx.is_some() {
                    if let Some(seg) = fallback_segmenter.push_frame(frame, energy_speech) {
                        completed_segments.push(seg);
                    }
                }
                energy_speech
            };

            speech_flag.store(is_speech, Ordering::Relaxed);
            let now = now_millis();
            if is_speech != last_vad || now.saturating_sub(last_vad_emit_ms) >= 90 {
                last_vad = is_speech;
                last_vad_emit_ms = now;
                let _ = app_for_vad.emit(
                    VOICE_VAD_EVENT,
                    VoiceVadPayload {
                        speech_detected: is_speech,
                        audio_level,
                    },
                );
            }

            if !completed_segments.is_empty() {
                if use_groq_cloud && has_groq_key {
                    for seg in completed_segments {
                        let duration_ms = ((seg.len() as u64 * 1000) / SAMPLE_RATE_HZ as u64) as u32;
                        if duration_ms >= 350 {
                            let wav_base64 = encode_pcm_f32_to_wav_base64(&seg, SAMPLE_RATE_HZ);
                            let _ = app_for_vad.emit(
                                VOICE_AUDIO_SEGMENT_EVENT,
                                VoiceAudioSegmentPayload {
                                    wav_base64,
                                    duration_ms,
                                },
                            );
                        }
                    }
                } else if let Some(ref seg_tx) = whisper_seg_tx {
                    for seg in completed_segments {
                        let _ = seg_tx.send(seg);
                    }
                }
            } else if let Some(ref mut asr) = local_streaming_asr {
                if let Ok(Some(ev)) = asr.accept_pcm_16k_event(frame) {
                    if ev.is_final
                        || now.saturating_sub(last_inspect_ms) >= PARTIAL_INSPECT_INTERVAL_MS
                    {
                        last_inspect_ms = now;
                        if let Some(ref tx) = streaming_tx {
                            let _ = tx.send((ev.text, ev.is_final));
                        }
                    }
                }
            }
        }) {
            Ok(handle) => {
                self.capture_handle = Some(handle);
                self.listening = true;
            }
            Err(err) => {
                let (engine, _) = self.resolve_engine();
                if engine == VoiceEngineKind::WebViewSpeech {
                    self.listening = true;
                    self.last_error = Some(format!(
                        "Native VAD mic unavailable ({err}); using WebView Speech bridge"
                    ));
                } else {
                    self.listening = false;
                    self.last_error = Some(err.to_string());
                }
            }
        }

        let snap = self.status();
        let _ = app.emit(VOICE_STATUS_EVENT, &snap);
        snap
    }

    pub fn stop_listening(&mut self, app: &AppHandle) -> VoiceStatusPayload {
        if let Some(mut handle) = self.capture_handle.take() {
            handle.stop();
        }
        self.listening = false;
        self.gtcrn_active = false;
        self.speech_detected.store(false, Ordering::SeqCst);
        self.pipeline.reset_dedup();

        let snap = self.status();
        let _ = app.emit(VOICE_STATUS_EVENT, &snap);
        snap
    }

    pub fn ingest_transcript(
        &mut self,
        app: &AppHandle,
        db: &BibleDb,
        translation: &str,
        transcript: &str,
        is_final: bool,
    ) -> PipelineOutput {
        self.ingest_transcript_alternatives(
            app,
            db,
            translation,
            &[transcript.to_string()],
            is_final,
        )
    }

    pub fn ingest_transcript_alternatives(
        &mut self,
        app: &AppHandle,
        db: &BibleDb,
        translation: &str,
        alternatives: &[String],
        is_final: bool,
    ) -> PipelineOutput {
        let now = now_millis();
        let non_empty: Vec<String> = alternatives
            .iter()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        if non_empty.is_empty() {
            return PipelineOutput {
                suggestions: Vec::new(),
                auto_live_chunks: None,
                matched_book: None,
                match_kind: None,
                match_reason: None,
                confidence: None,
                normalized_candidates: Vec::new(),
            };
        }

        let (winning_text, output) = self.pipeline.process_alternatives_with_gate(
            db,
            translation,
            &non_empty,
            is_final,
            now,
        );

        let mut matched_labels: Vec<String> = output
            .suggestions
            .iter()
            .map(|s| s.label.clone())
            .collect();
        if let Some(ref chunks) = output.auto_live_chunks {
            if let Some(first) = chunks.first() {
                if !matched_labels.contains(&first.label) {
                    matched_labels.push(first.label.clone());
                }
            }
        }

        let _ = app.emit(
            VOICE_TRANSCRIPT_EVENT,
            VoiceTranscriptPayload {
                text: winning_text,
                normalized_candidates: output.normalized_candidates.clone(),
                matched_labels,
                matched_book: output.matched_book.clone(),
                match_kind: output.match_kind,
                match_reason: output.match_reason,
                confidence: output.confidence,
                is_final,
                timestamp_ms: now,
            },
        );

        for ev in &output.suggestions {
            let _ = app.emit(VOICE_MATCH_EVENT, ev);
        }

        if !output.suggestions.is_empty() || output.auto_live_chunks.is_some() {
            let snap = self.status();
            let _ = app.emit(VOICE_STATUS_EVENT, &snap);
        }

        output
    }
}
