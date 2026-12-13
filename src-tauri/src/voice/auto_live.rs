use crate::bible::db::VerseRecord;
use crate::state::{DispatchSource, DisplaySlide};

pub const DEFAULT_AUTO_LIVE_DEBOUNCE_MS: u64 = 400;
pub const DEFAULT_AUTO_LIVE_COOLDOWN_MS: u64 = 4_000;
pub const DEFAULT_VERSES_PER_SLIDE: u8 = 2;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefKey {
    pub book_id: u8,
    pub chapter: u16,
    pub verse_start: u16,
    pub verse_end: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateDecision {
    /// Auto-Live is disabled; emit clickable suggestion card only.
    SuggestOnly,
    /// Waiting for partial transcript to remain stable across `auto_live_debounce_ms`.
    Debouncing,
    /// Same reference was already promoted within `auto_live_cooldown_ms`.
    CooldownSuppressed,
    /// Reference is stable (or final) and outside cooldown — promote immediately to Live.
    PromoteLive,
}

/// Stability guard for hands-free voice-to-projector switching.
/// Enforces opt-in activation, partial-transcript debounce, and duplicate-reference cooldown.
#[derive(Debug, Clone)]
pub struct AutoLiveGate {
    enabled: bool,
    debounce_ms: u64,
    cooldown_ms: u64,
    pending: Option<(RefKey, u64)>,
    last_promoted: Option<(RefKey, u64)>,
}

impl AutoLiveGate {
    pub fn new(enabled: bool, debounce_ms: u64, cooldown_ms: u64) -> Self {
        Self {
            enabled,
            debounce_ms,
            cooldown_ms,
            pending: None,
            last_promoted: None,
        }
    }

    pub fn update_config(&mut self, enabled: bool, debounce_ms: u64, cooldown_ms: u64) {
        self.enabled = enabled;
        self.debounce_ms = debounce_ms;
        self.cooldown_ms = cooldown_ms;
        if !enabled {
            self.pending = None;
        }
    }

    pub fn reset(&mut self) {
        self.pending = None;
        self.last_promoted = None;
    }

    pub fn evaluate(&mut self, key: &RefKey, is_final: bool, now_ms: u64) -> GateDecision {
        if !self.enabled {
            return GateDecision::SuggestOnly;
        }

        // Suppress repeated promotion of the exact same reference within cooldown window.
        if let Some((ref prev_key, prev_ts)) = self.last_promoted {
            if prev_key == key && now_ms.saturating_sub(prev_ts) < self.cooldown_ms {
                return GateDecision::CooldownSuppressed;
            }
        }

        // Finalized transcripts (or zero-debounce config) promote immediately.
        if is_final || self.debounce_ms == 0 {
            self.pending = None;
            self.last_promoted = Some((key.clone(), now_ms));
            return GateDecision::PromoteLive;
        }

        // Partial transcript: require identical reference to persist across `debounce_ms`.
        match &self.pending {
            Some((pending_key, first_seen_ms)) if pending_key == key => {
                if now_ms.saturating_sub(*first_seen_ms) >= self.debounce_ms {
                    self.pending = None;
                    self.last_promoted = Some((key.clone(), now_ms));
                    GateDecision::PromoteLive
                } else {
                    GateDecision::Debouncing
                }
            }
            _ => {
                self.pending = Some((key.clone(), now_ms));
                GateDecision::Debouncing
            }
        }
    }
}

/// Split a verse slice into slides containing at most `verses_per_slide` (clamped 1..=3) verses each.
pub fn chunk_verses_into_slides(
    verses: &[VerseRecord],
    verses_per_slide: u8,
    source: DispatchSource,
) -> Vec<DisplaySlide> {
    if verses.is_empty() {
        return Vec::new();
    }
    let chunk_size = (verses_per_slide.clamp(1, 3)) as usize;
    let mut sorted = verses.to_vec();
    sorted.sort_by_key(|v| (v.book_id, v.chapter, v.verse));

    sorted
        .chunks(chunk_size)
        .filter_map(|chunk| DisplaySlide::from_verses(chunk.to_vec(), source))
        .collect()
}
