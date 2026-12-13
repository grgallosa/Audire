use std::collections::HashMap;

use crate::bible::canon::{book_by_id, BOOKS};
use crate::bible::db::BibleDb;
use crate::bible::parser::ParsedReference;

pub const DEFAULT_CONTEXT_TTL_SECS: u64 = 150;

/// Cached per-book chapter counts and per-chapter verse counts loaded from the KJV SQLite
/// database (with canonical fallback when the DB is empty).
#[derive(Debug, Clone)]
pub struct VerseBoundsCache {
    /// book_id -> Vec of max verse counts indexed by (chapter - 1).
    bounds: HashMap<u8, Vec<u16>>,
}

impl VerseBoundsCache {
    /// Build bounds directly from the canonical 66-book KJV table.
    pub fn from_canon() -> Self {
        let mut bounds = HashMap::with_capacity(BOOKS.len());
        for book in BOOKS {
            bounds.insert(book.id, book.chapter_verses.to_vec());
        }
        Self { bounds }
    }

    /// Query and cache each book's valid chapter count and per-chapter verse counts from SQLite.
    /// Falls back cleanly to canonical KJV bounds for any book not yet populated in the DB.
    pub fn from_db(db: &BibleDb, translation: &str) -> Self {
        let mut cache = Self::from_canon();
        if let Ok(db_bounds) = db.load_verse_bounds(translation) {
            for (book_id, chapters) in db_bounds {
                if !chapters.is_empty() {
                    cache.bounds.insert(book_id, chapters);
                }
            }
        }
        cache
    }

    pub fn chapter_count(&self, book_id: u8) -> u16 {
        self.bounds
            .get(&book_id)
            .map(|v| v.len() as u16)
            .unwrap_or(0)
    }

    pub fn verse_count(&self, book_id: u8, chapter: u16) -> Option<u16> {
        if chapter == 0 {
            return None;
        }
        self.bounds
            .get(&book_id)
            .and_then(|v| v.get((chapter - 1) as usize))
            .copied()
    }

    pub fn is_valid(&self, book_id: u8, chapter: u16, verse_start: u16, verse_end: u16) -> bool {
        if chapter == 0 || verse_start == 0 || verse_end < verse_start {
            return false;
        }
        let Some(max_verse) = self.verse_count(book_id, chapter) else {
            return false;
        };
        verse_start <= max_verse && verse_end <= max_verse
    }

    /// Re-split an ambiguous spoken digit sequence (e.g., `"4031"` in Isaiah -> `(40, 31)`)
    /// against valid `(chapter, verse)` pairs in this book.
    pub fn resplit_digits(&self, book_id: u8, digits: &str) -> Vec<(u16, u16)> {
        if digits.len() < 2 || !digits.chars().all(|c| c.is_ascii_digit()) {
            return Vec::new();
        }

        let mut valid = Vec::new();
        for split_idx in 1..digits.len() {
            let c_str = &digits[..split_idx];
            let v_str = &digits[split_idx..];
            if c_str.starts_with('0') || v_str.starts_with('0') {
                continue;
            }
            let (Ok(chap), Ok(verse)) = (c_str.parse::<u16>(), v_str.parse::<u16>()) else {
                continue;
            };
            if self.is_valid(book_id, chap, verse, verse) {
                valid.push((chap, verse));
            }
        }
        valid
    }

    /// Resolve a sequence of spoken numbers (e.g., `[40, 31]` for "Isaiah forty thirty-one",
    /// or `[4031]` for compact ASR digits) into valid `(chapter, verse_start, verse_end)` triples.
    pub fn resolve_ambiguous_numbers(
        &self,
        book_id: u8,
        nums: &[u16],
    ) -> Vec<(u16, u16, u16)> {
        let mut out = Vec::new();
        match nums {
            [single] => {
                // First try as a whole chapter if in bounds.
                if let Some(max_v) = self.verse_count(book_id, *single) {
                    out.push((*single, 1, max_v));
                }
                // Also try compact digit re-split when single > chapter_count (e.g. "4031" -> 40:31).
                if *single > self.chapter_count(book_id) {
                    for (c, v) in self.resplit_digits(book_id, &single.to_string()) {
                        out.push((c, v, v));
                    }
                }
            }
            [a, b] => {
                if self.is_valid(book_id, *a, *b, *b) {
                    out.push((*a, *b, *b));
                } else {
                    // Try concatenating and re-splitting against valid (chapter, verse) bounds.
                    let joined = format!("{a}{b}");
                    for (c, v) in self.resplit_digits(book_id, &joined) {
                        out.push((c, v, v));
                    }
                }
            }
            [a, b, c] => {
                if self.is_valid(book_id, *a, *b, *c) {
                    out.push((*a, *b, *c));
                }
            }
            _ => {}
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActivePassageContext {
    pub book_id: u8,
    pub book_name: String,
    pub chapter: u16,
    pub updated_at_ms: u64,
}

#[derive(Debug, Clone)]
pub struct VoiceContext {
    active: Option<ActivePassageContext>,
    ttl_secs: u64,
}

impl VoiceContext {
    pub fn new(ttl_secs: u64) -> Self {
        Self {
            active: None,
            ttl_secs: ttl_secs.max(10),
        }
    }

    pub fn ttl_secs(&self) -> u64 {
        self.ttl_secs
    }

    pub fn set_ttl_secs(&mut self, ttl_secs: u64) {
        self.ttl_secs = ttl_secs.max(10);
    }

    pub fn record(&mut self, book_id: u8, book_name: String, chapter: u16, now_ms: u64) {
        self.active = Some(ActivePassageContext {
            book_id,
            book_name,
            chapter,
            updated_at_ms: now_ms,
        });
    }

    pub fn clear(&mut self) {
        self.active = None;
    }

    pub fn active_label(&self, now_ms: u64) -> Option<String> {
        let ctx = self.active_within_ttl(now_ms)?;
        Some(format!("{} {}", ctx.book_name, ctx.chapter))
    }

    fn active_within_ttl(&self, now_ms: u64) -> Option<&ActivePassageContext> {
        let ctx = self.active.as_ref()?;
        let ttl_ms = self.ttl_secs.saturating_mul(1000);
        if now_ms.saturating_sub(ctx.updated_at_ms) <= ttl_ms {
            Some(ctx)
        } else {
            None
        }
    }

    /// Resolve a spoken follow-up (e.g., "verse 18" or "verses 18 through 20") against
    /// the most recently confirmed `(book_id, chapter)` within the configured TTL,
    /// validating strictly against cached SQLite/canonical chapter/verse bounds.
    pub fn resolve_followup(
        &self,
        verse_start: u16,
        verse_end: u16,
        now_ms: u64,
    ) -> Option<ParsedReference> {
        self.resolve_followup_with_bounds(&VerseBoundsCache::from_canon(), verse_start, verse_end, now_ms)
    }

    pub fn resolve_followup_with_bounds(
        &self,
        bounds: &VerseBoundsCache,
        verse_start: u16,
        verse_end: u16,
        now_ms: u64,
    ) -> Option<ParsedReference> {
        let ctx = self.active_within_ttl(now_ms)?;
        if !bounds.is_valid(ctx.book_id, ctx.chapter, verse_start, verse_end) {
            return None;
        }
        let book_name = book_by_id(ctx.book_id)
            .map(|b| b.name.to_string())
            .unwrap_or_else(|| ctx.book_name.clone());

        Some(ParsedReference {
            book_id: ctx.book_id,
            book_name,
            chapter: ctx.chapter,
            verse_start,
            verse_end,
            whole_chapter: false,
            book_only: false,
        })
    }
}
