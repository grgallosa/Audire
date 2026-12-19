use std::collections::HashMap;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::bible::db::{BibleDb, VerseRecord, DEFAULT_TRANSLATION};

pub const PRESENTATION_STATE_EVENT: &str = "presentation:state";
pub const VOICE_MATCH_EVENT: &str = "voice:match";
pub const VOICE_STATUS_EVENT: &str = "voice:status";
pub const VOICE_TRANSCRIPT_EVENT: &str = "voice:transcript";
pub const VOICE_VAD_EVENT: &str = "voice:vad";
pub const VOICE_AUDIO_SEGMENT_EVENT: &str = "voice:audio-segment";
pub const SETTING_LAST_LIVE_REF: &str = "last_live_ref";
pub const SETTING_SELECTED_MONITOR: &str = "selected_monitor_id";
pub const SETTING_VOICE_MIC_ID: &str = "voice_mic_id";
pub const SETTING_VOICE_MODEL_PATH: &str = "voice_model_path";
pub const SETTING_VOICE_CONTEXT_TTL: &str = "voice_context_ttl_secs";
pub const SETTING_AUTO_LIVE_ENABLED: &str = "voice_auto_live_enabled";
pub const SETTING_AUTO_LIVE_DEBOUNCE_MS: &str = "voice_auto_live_debounce_ms";
pub const SETTING_AUTO_LIVE_COOLDOWN_MS: &str = "voice_auto_live_cooldown_ms";
pub const SETTING_VERSES_PER_SLIDE: &str = "voice_verses_per_slide";
pub const SETTING_VOICE_DENOISE_ENABLED: &str = "voice_denoise_enabled";
pub const SETTING_VOICE_ENHANCE_MODEL_PATH: &str = "voice_enhance_model_path";
pub const SETTING_VOICE_HOTWORDS_SCORE: &str = "voice_hotwords_score";
pub const SETTING_VOICE_ASR_MODE: &str = "voice_asr_mode";
pub const SETTING_VOICE_GROQ_API_KEY: &str = "voice_groq_api_key";
pub const SETTING_DISPLAY_LANGUAGE: &str = "display_language";

pub fn normalize_display_language(lang: &str) -> &'static str {
    match lang.trim().to_ascii_lowercase().as_str() {
        "tl" | "fil" | "tagalog" => "tl",
        "hil" | "hiligaynon" | "ilonggo" => "hil",
        _ => "en",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum OutputState {
    Live,
    ClearText,
    BlackScreen,
    HoldLogo,
}

impl Default for OutputState {
    fn default() -> Self {
        Self::HoldLogo
    }
}

/// Indicates where a slide dispatch originated.
/// Keeps the Milestone 1 manual dispatch path compatible with Milestone 2 voice triggers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DispatchSource {
    Manual,
    Voice,
    VoiceSuggest,
    VoiceAutoLive,
    Restored,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum DispatchTarget {
    Preview,
    Live,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerseRef {
    pub translation: String,
    pub book_id: u8,
    pub book_name: String,
    pub chapter: u16,
    pub verse_start: u16,
    pub verse_end: u16,
}

impl VerseRef {
    pub fn display_label(&self) -> String {
        if self.verse_start == self.verse_end {
            format!("{} {}:{}", self.book_name, self.chapter, self.verse_start)
        } else {
            format!(
                "{} {}:{}-{}",
                self.book_name, self.chapter, self.verse_start, self.verse_end
            )
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DisplaySlide {
    pub reference: VerseRef,
    pub label: String,
    pub verses: Vec<VerseRecord>,
    pub source: DispatchSource,
}

impl DisplaySlide {
    pub fn from_verses(mut verses: Vec<VerseRecord>, source: DispatchSource) -> Option<Self> {
        if verses.is_empty() {
            return None;
        }
        verses.sort_by_key(|v| (v.book_id, v.chapter, v.verse));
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
        let label = reference.display_label();
        Some(Self {
            reference,
            label,
            verses,
            source,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum MatchKind {
    Exact,
    Phonetic,
    Fuzzy,
    Quote,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MatchReason {
    Exact,
    NearestBook,
    NearestNumber,
    Quote,
}

/// Voice suggestion event emitted when a spoken Bible reference is detected
/// and validated against canonical chapter/verse bounds and SQLite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceMatchEvent {
    pub id: String,
    pub transcript: String,
    pub normalized_query: String,
    pub reference: VerseRef,
    pub label: String,
    pub snippet: String,
    pub verses: Vec<VerseRecord>,
    pub source: DispatchSource,
    pub match_kind: MatchKind,
    pub reason: MatchReason,
    pub confidence: f32,
    pub from_context: bool,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum VoiceEngineKind {
    SherpaWhisperLocal,
    SherpaOnnxLocal,
    GroqCloudWhisper,
    WebViewSpeech,
}

fn default_asr_mode() -> String {
    "local".to_string()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceSettings {
    pub microphone_id: Option<String>,
    pub model_path: Option<String>,
    pub context_ttl_secs: u64,
    pub auto_live_enabled: bool,
    pub auto_live_debounce_ms: u64,
    pub auto_live_cooldown_ms: u64,
    pub verses_per_slide: u8,
    pub denoise_enabled: bool,
    pub enhance_model_path: Option<String>,
    #[serde(default = "default_hotwords_score")]
    pub hotwords_score: f32,
    #[serde(default = "default_asr_mode")]
    pub asr_mode: String,
    #[serde(default)]
    pub groq_api_key: Option<String>,
}

fn default_hotwords_score() -> f32 {
    2.0
}

impl Default for VoiceSettings {
    fn default() -> Self {
        Self {
            microphone_id: None,
            model_path: None,
            context_ttl_secs: 150,
            auto_live_enabled: false,
            auto_live_debounce_ms: 400,
            auto_live_cooldown_ms: 4_000,
            verses_per_slide: 2,
            denoise_enabled: false,
            enhance_model_path: None,
            hotwords_score: default_hotwords_score(),
            asr_mode: default_asr_mode(),
            groq_api_key: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceStatusPayload {
    pub listening: bool,
    pub speech_detected: bool,
    pub engine: VoiceEngineKind,
    pub engine_label: String,
    pub selected_microphone_id: Option<String>,
    pub model_path: Option<String>,
    pub context_ttl_secs: u64,
    pub auto_live_enabled: bool,
    pub auto_live_debounce_ms: u64,
    pub auto_live_cooldown_ms: u64,
    pub verses_per_slide: u8,
    pub denoise_enabled: bool,
    pub enhance_model_path: Option<String>,
    pub hotwords_score: f32,
    pub asr_mode: String,
    pub has_groq_api_key: bool,
    pub gtcrn_active: bool,
    pub active_context_label: Option<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceTranscriptPayload {
    pub text: String,
    pub normalized_candidates: Vec<String>,
    pub matched_labels: Vec<String>,
    pub matched_book: Option<String>,
    pub match_kind: Option<MatchKind>,
    pub match_reason: Option<MatchReason>,
    pub confidence: Option<f32>,
    pub is_final: bool,
    pub timestamp_ms: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceVadPayload {
    pub speech_detected: bool,
    pub audio_level: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VoiceAudioSegmentPayload {
    pub wav_base64: String,
    pub duration_ms: u32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MonitorInfo {
    pub id: String,
    pub name: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
    pub scale_factor: f64,
    pub is_primary: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RangeQueueStatus {
    pub current_index: usize,
    pub total_slides: usize,
    pub full_range_label: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PresentationState {
    pub output_state: OutputState,
    pub preview: Option<DisplaySlide>,
    pub live: Option<DisplaySlide>,
    pub previous_live: Option<DisplaySlide>,
    #[serde(skip)]
    pub live_history: Vec<DisplaySlide>,
    #[serde(skip)]
    pub live_range_queue: Vec<DisplaySlide>,
    #[serde(skip)]
    pub live_range_index: usize,
    pub live_range_status: Option<RangeQueueStatus>,
    pub translation: String,
    pub display_language: String,
    pub translated_texts: HashMap<i64, String>,
    pub selected_monitor_id: Option<String>,
    pub output_visible: bool,
    pub total_verses: usize,
    pub revision: u64,
}

impl Default for PresentationState {
    fn default() -> Self {
        Self {
            output_state: OutputState::HoldLogo,
            preview: None,
            live: None,
            previous_live: None,
            live_history: Vec::new(),
            live_range_queue: Vec::new(),
            live_range_index: 0,
            live_range_status: None,
            translation: DEFAULT_TRANSLATION.to_string(),
            display_language: "en".to_string(),
            translated_texts: HashMap::new(),
            selected_monitor_id: None,
            output_visible: false,
            total_verses: 0,
            revision: 0,
        }
    }
}

/// Populate `pres.translated_texts` from the local SQLite translation cache for
/// all active Preview and Live verses whenever `display_language` is not English.
pub fn hydrate_cached_translations(db: &BibleDb, pres: &mut PresentationState) {
    if pres.display_language == "en" {
        pres.translated_texts.clear();
        return;
    }
    let mut ids: Vec<i64> = Vec::new();
    if let Some(slide) = pres.preview.as_ref() {
        for v in &slide.verses {
            ids.push(v.id);
        }
    }
    if let Some(slide) = pres.live.as_ref() {
        for v in &slide.verses {
            if !ids.contains(&v.id) {
                ids.push(v.id);
            }
        }
    }
    match db.get_cached_translations(&ids, &pres.display_language) {
        Ok(map) => {
            pres.translated_texts = map;
        }
        Err(_) => {
            pres.translated_texts.clear();
        }
    }
}

impl PresentationState {
    fn push_live_history(&mut self, prior: DisplaySlide) {
        self.live_history.push(prior.clone());
        if self.live_history.len() > 24 {
            self.live_history.remove(0);
        }
        self.previous_live = Some(prior);
    }

    pub fn clear_range_queue(&mut self) {
        self.live_range_queue.clear();
        self.live_range_index = 0;
        self.live_range_status = None;
    }

    /// Core pure state transition used by both manual operator controls and voice triggers.
    pub fn apply_dispatch(&mut self, target: DispatchTarget, slide: DisplaySlide) {
        match target {
            DispatchTarget::Preview => {
                self.preview = Some(slide);
            }
            DispatchTarget::Live => {
                self.clear_range_queue();
                if self.live.as_ref() != Some(&slide) {
                    if let Some(prior) = self.live.take() {
                        self.push_live_history(prior);
                    }
                }
                self.live = Some(slide);
                self.output_state = OutputState::Live;
            }
        }
        self.revision += 1;
    }

    /// Promote one or more chunked slides directly to `Live`, queuing remaining chunks
    /// so `Down` / `PageDown` steps through the range before continuing past it.
    pub fn apply_live_chunks(&mut self, chunks: Vec<DisplaySlide>) {
        let Some(first) = chunks.first().cloned() else {
            return;
        };

        if self.live.as_ref() != Some(&first) {
            if let Some(prior) = self.live.take() {
                self.push_live_history(prior);
            }
        }

        if chunks.len() > 1 {
            let full_range_label = match (chunks.first(), chunks.last()) {
                (Some(f), Some(l)) => format!(
                    "{} {}:{}-{}",
                    f.reference.book_name,
                    f.reference.chapter,
                    f.reference.verse_start,
                    l.reference.verse_end
                ),
                _ => first.label.clone(),
            };
            let total_slides = chunks.len();
            self.live_range_queue = chunks;
            self.live_range_index = 0;
            self.live_range_status = Some(RangeQueueStatus {
                current_index: 0,
                total_slides,
                full_range_label,
            });
        } else {
            self.clear_range_queue();
        }

        self.preview = Some(first.clone());
        self.live = Some(first);
        self.output_state = OutputState::Live;
        self.revision += 1;
    }

    /// Step within the active multi-verse range queue if one is present and in bounds.
    /// Returns `true` if handled within the range queue, or `false` to fall through to SQLite stepping.
    pub fn step_range_queue(&mut self, delta: i32) -> bool {
        if self.live_range_queue.len() <= 1 || delta == 0 {
            return false;
        }

        let target_idx = self.live_range_index as isize + delta as isize;
        if target_idx < 0 || (target_idx as usize) >= self.live_range_queue.len() {
            // Stepping past the range bounds clears the queue and lets caller step normally.
            self.clear_range_queue();
            return false;
        }

        let next_idx = target_idx as usize;
        let next_slide = self.live_range_queue[next_idx].clone();
        if self.live.as_ref() != Some(&next_slide) {
            if let Some(prior) = self.live.take() {
                self.push_live_history(prior);
            }
        }
        self.live_range_index = next_idx;
        if let Some(ref mut status) = self.live_range_status {
            status.current_index = next_idx;
        }
        self.preview = Some(next_slide.clone());
        self.live = Some(next_slide);
        self.output_state = OutputState::Live;
        self.revision += 1;
        true
    }

    pub fn set_output_state(&mut self, mode: OutputState) {
        self.output_state = mode;
        self.revision += 1;
    }

    pub fn undo_live(&mut self) -> bool {
        if let Some(prev) = self.live_history.pop() {
            self.clear_range_queue();
            self.live = Some(prev);
            self.previous_live = self.live_history.last().cloned();
            self.output_state = OutputState::Live;
            self.revision += 1;
            true
        } else if let Some(prev) = self.previous_live.take() {
            self.clear_range_queue();
            self.live = Some(prev);
            self.output_state = OutputState::Live;
            self.revision += 1;
            true
        } else {
            false
        }
    }
}

pub struct AppState {
    pub db: Mutex<BibleDb>,
    pub presentation: Mutex<PresentationState>,
    pub voice: Mutex<crate::voice::pipeline::VoiceController>,
}

impl AppState {
    pub fn new(
        db: BibleDb,
        presentation: PresentationState,
        voice: crate::voice::pipeline::VoiceController,
    ) -> Self {
        Self {
            db: Mutex::new(db),
            presentation: Mutex::new(presentation),
            voice: Mutex::new(voice),
        }
    }
}

/// Persist the currently live slide's canonical VerseRef into SQLite.
pub fn persist_live_ref(db: &BibleDb, slide: Option<&DisplaySlide>) {
    if let Some(slide) = slide {
        if let Ok(json) = serde_json::to_string(&slide.reference) {
            let _ = db.set_setting(SETTING_LAST_LIVE_REF, &json);
        }
    }
}

/// Restore the last displayed verse from SQLite on launch.
pub fn load_persisted_live_slide(db: &BibleDb) -> Option<DisplaySlide> {
    let raw = db.get_setting(SETTING_LAST_LIVE_REF).ok()??;
    let verse_ref: VerseRef = serde_json::from_str(&raw).ok()?;
    let parsed = crate::bible::parser::ParsedReference {
        book_id: verse_ref.book_id,
        book_name: verse_ref.book_name.clone(),
        chapter: verse_ref.chapter,
        verse_start: verse_ref.verse_start,
        verse_end: verse_ref.verse_end,
        whole_chapter: false,
        book_only: false,
    };
    let verses = db.get_verses_by_ref(&verse_ref.translation, &parsed).ok()?;
    DisplaySlide::from_verses(verses, DispatchSource::Restored)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_verse(verse: u16, text: &str) -> VerseRecord {
        VerseRecord {
            id: verse as i64,
            translation: "KJV".to_string(),
            book_id: 43,
            book_name: "John".to_string(),
            chapter: 3,
            verse,
            text: text.to_string(),
        }
    }

    #[test]
    fn preview_live_modes_and_undo_transitions_stay_consistent() {
        let mut state = PresentationState::default();
        assert_eq!(state.output_state, OutputState::HoldLogo);

        let v16 = DisplaySlide::from_verses(
            vec![sample_verse(16, "For God so loved the world...")],
            DispatchSource::Manual,
        )
        .unwrap();
        let v17 = DisplaySlide::from_verses(
            vec![sample_verse(17, "For God sent not his Son...")],
            DispatchSource::VoiceAutoLive,
        )
        .unwrap();

        state.apply_dispatch(DispatchTarget::Preview, v16.clone());
        assert_eq!(state.preview.as_ref().unwrap().label, "John 3:16");
        assert!(state.live.is_none());
        assert_eq!(state.output_state, OutputState::HoldLogo);

        state.apply_dispatch(DispatchTarget::Live, v16.clone());
        assert_eq!(state.live.as_ref().unwrap().label, "John 3:16");
        assert_eq!(state.output_state, OutputState::Live);

        // Verify all 4 output states transition cleanly
        state.set_output_state(OutputState::ClearText);
        assert_eq!(state.output_state, OutputState::ClearText);
        state.set_output_state(OutputState::BlackScreen);
        assert_eq!(state.output_state, OutputState::BlackScreen);
        state.set_output_state(OutputState::HoldLogo);
        assert_eq!(state.output_state, OutputState::HoldLogo);
        state.set_output_state(OutputState::Live);
        assert_eq!(state.output_state, OutputState::Live);

        // Dispatch a second live slide and verify Undo restores John 3:16
        state.apply_dispatch(DispatchTarget::Live, v17);
        assert_eq!(state.live.as_ref().unwrap().label, "John 3:17");
        assert!(state.undo_live());
        assert_eq!(state.live.as_ref().unwrap().label, "John 3:16");
    }

    #[test]
    fn persists_and_restores_last_displayed_verse_and_monitor() {
        let db = BibleDb::open_in_memory().unwrap();
        db.insert_verse("KJV", 43, "John", 3, 16, "For God so loved the world.")
            .unwrap();

        let slide = DisplaySlide::from_verses(
            vec![sample_verse(16, "For God so loved the world.")],
            DispatchSource::Manual,
        )
        .unwrap();

        persist_live_ref(&db, Some(&slide));
        db.set_setting(SETTING_SELECTED_MONITOR, "DISPLAY2|1920,0|1920x1080")
            .unwrap();

        let restored = load_persisted_live_slide(&db).expect("should restore last live slide");
        assert_eq!(restored.label, "John 3:16");
        assert_eq!(restored.source, DispatchSource::Restored);
        assert_eq!(
            db.get_setting(SETTING_SELECTED_MONITOR).unwrap().as_deref(),
            Some("DISPLAY2|1920,0|1920x1080")
        );
    }
}
