use std::collections::HashMap;
use std::path::Path;
use std::sync::{OnceLock, RwLock};

use crate::bible::canon::{BookMeta, BOOKS};
use crate::bible::parser::{parse_query, ParsedReference, QueryParseOutcome};
use crate::state::{MatchKind, MatchReason};

use super::context::VerseBoundsCache;

/// Bounded fuzzy similarity threshold (~0.85) so ordinary English words do not false-trigger.
pub const FUZZY_SIMILARITY_THRESHOLD: f32 = 0.85;

/// User-editable spoken alias/confusion map (`spoken phrase -> canonical book_id`).
#[derive(Debug, Clone, Default)]
pub struct AliasMap {
    entries: HashMap<String, u8>,
}

impl AliasMap {
    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let map: HashMap<String, String> =
            serde_json::from_str(raw).map_err(|e| format!("Invalid aliases JSON: {e}"))?;
        let mut entries = HashMap::new();
        for (phrase, book_name) in map {
            let norm_phrase = phrase.trim().to_ascii_lowercase();
            let norm_book = canonical_compact(&book_name);
            if let Some(book) = BOOKS.iter().find(|b| canonical_compact(b.name) == norm_book) {
                if !norm_phrase.is_empty() {
                    entries.insert(norm_phrase, book.id);
                }
            }
        }
        Ok(Self { entries })
    }

    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("Failed to read aliases file {}: {e}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn lookup(&self, phrase: &str) -> Option<u8> {
        self.entries.get(phrase).copied()
    }

    pub fn insert(&mut self, phrase: impl Into<String>, book_id: u8) {
        let norm = phrase.into().trim().to_ascii_lowercase();
        if !norm.is_empty() {
            self.entries.insert(norm, book_id);
        }
    }
}

fn runtime_aliases_lock() -> &'static RwLock<AliasMap> {
    static ALIASES: OnceLock<RwLock<AliasMap>> = OnceLock::new();
    ALIASES.get_or_init(|| {
        let dev_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("resources")
            .join("aliases.json");
        let loaded = AliasMap::load_from_path(&dev_path).unwrap_or_default();
        RwLock::new(loaded)
    })
}

/// Reload or override the active runtime `aliases.json` map without recompiling.
pub fn set_runtime_aliases(map: AliasMap) {
    if let Ok(mut guard) = runtime_aliases_lock().write() {
        *guard = map;
    }
}

pub fn load_aliases_from_path(path: &Path) -> Result<(), String> {
    let map = AliasMap::load_from_path(path)?;
    set_runtime_aliases(map);
    Ok(())
}

/// A spoken reference candidate extracted from a raw ASR transcript.
#[derive(Debug, Clone, PartialEq)]
pub enum SpokenCandidate {
    /// Full validated canonical reference (book + chapter, optional verse or range).
    FullReference {
        parsed: ParsedReference,
        normalized_query: String,
        match_kind: MatchKind,
        reason: MatchReason,
        confidence: f32,
    },
    /// Context-dependent verse follow-up (e.g., "look at verse 18", "verses 18 through 20").
    ContextFollowUp {
        verse_start: u16,
        verse_end: u16,
        normalized_query: String,
    },
}

/// Non-scripture unit words that indicate a number following a name is conversational
/// (e.g., "talked to John for three minutes") rather than a chapter/verse reference.
const CONVERSATIONAL_UNIT_WORDS: &[&str] = &[
    "minute", "minutes", "hour", "hours", "day", "days", "week", "weeks", "month", "months",
    "year", "years", "second", "seconds", "time", "times", "dollar", "dollars", "cent", "cents",
    "percent", "mile", "miles", "foot", "feet", "inch", "inches", "pound", "pounds", "people",
    "person", "persons", "thing", "things", "way", "ways", "oclock", "am", "pm", "ago",
    "number", "numbers",
];

/// Single-word English collision books that must be paired with either an explicit
/// `chapter`/`verse` keyword OR both a chapter and a verse number (never a bare single number).
const COLLISION_BOOK_IDS: &[u8] = &[
    4,  // Numbers
    7,  // Judges
    8,  // Ruth
    11, // 1 Kings
    12, // 2 Kings
    18, // Job
    22, // Song of Solomon ("song" / "songs")
    41, // Mark
    44, // Acts
];

/// Direct ASR mishearing phrases (1–3 words, lowercase space-joined) mapped to canonical book IDs.
fn map_known_asr_mishearing(phrase: &str) -> Option<u8> {
    match phrase {
        // Psalms
        "sam" | "sams" | "salm" | "salms" | "psalm" | "psalms" | "salam" | "sums" | "sum"
        | "songs" | "palm" | "palms" => Some(19),
        // Philemon
        "file lemon" | "filemon" | "fillimon" | "philemon" | "philimon" | "file men" => Some(57),
        // Habakkuk
        "have a cook" | "habakuk" | "habacuc" | "habakkuk" | "havoc cook" | "have a cock"
        | "haba cook" => Some(35),
        // Colossians
        "collisions" | "collossians" | "colosians" | "colossian" | "colossians" | "collision" => {
            Some(51)
        }
        // Zephaniah / Zechariah
        "zephania" | "zephaniah" | "sefania" | "zefaniah" => Some(36),
        "zecharia" | "zechariah" | "zachariah" | "zacharia" | "zakariah" => Some(38),
        // Malachi
        "malakai" | "malachi" | "malaki" | "malachy" => Some(39),
        // Deuteronomy
        "deuteronomy" | "doody" | "deuteron" | "duderonomy" | "do the ronomy" => Some(5),
        // Ecclesiastes
        "ecclesiastes" | "ecclesiasts" | "ecclesiastic" => Some(21),
        // Epistles singular/plural & common ASR variants
        "proverb" | "proverbs" => Some(20),
        "revelations" | "revelation" => Some(66),
        "galatian" | "galatians" | "galations" => Some(48),
        "ephesian" | "ephesians" | "effusions" | "ephesian's" => Some(49),
        "philippian" | "philippians" | "phillipians" | "filipians" => Some(50),
        "roman" | "romans" => Some(45),
        "hebrew" | "hebrews" => Some(58),
        // Numbered epistles singular/plural variants
        "1 corinthian" | "1 corinthians" => Some(46),
        "2 corinthian" | "2 corinthians" => Some(47),
        "1 thessalonian" | "1 thessalonians" | "1 thess" => Some(52),
        "2 thessalonian" | "2 thessalonians" | "2 thess" => Some(53),
        "1 chronicle" | "1 chronicles" => Some(13),
        "2 chronicle" | "2 chronicles" => Some(14),
        "1 king" | "1 kings" => Some(11),
        "2 king" | "2 kings" => Some(12),
        "1 tim" | "1 timothy" => Some(54),
        "2 tim" | "2 timothy" => Some(55),
        _ => None,
    }
}

/// Deterministic Metaphone-inspired phonetic skeleton encoder (pure Rust, zero crates).
pub fn phonetic_key(input: &str) -> String {
    let letters: Vec<char> = input
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .collect();
    if letters.is_empty() {
        return String::new();
    }

    let mut out = String::with_capacity(letters.len());
    let mut i = 0usize;

    // Handle common silent/normalized leading digrams.
    if letters.len() >= 2 {
        match (letters[0], letters[1]) {
            ('p', 's') => {
                out.push('s');
                i = 2;
            }
            ('k', 'n') | ('g', 'n') | ('p', 'n') => {
                out.push('n');
                i = 2;
            }
            ('w', 'r') => {
                out.push('r');
                i = 2;
            }
            ('p', 'h') => {
                out.push('f');
                i = 2;
            }
            _ => {}
        }
    }

    while i < letters.len() {
        let ch = letters[i];
        let next = letters.get(i + 1).copied();

        let mapped: Option<char> = match (ch, next) {
            ('p', Some('h')) => {
                i += 1;
                Some('f')
            }
            ('c', Some('k')) => {
                i += 1;
                Some('k')
            }
            ('c', Some('h')) => {
                i += 1;
                Some('k')
            }
            ('s', Some('h')) => {
                i += 1;
                Some('s')
            }
            ('t', Some('h')) => {
                i += 1;
                Some('t')
            }
            ('g', Some('h')) => {
                i += 1;
                None
            }
            ('q', Some('u')) => {
                i += 1;
                Some('k')
            }
            ('c', Some('e' | 'i' | 'y')) => Some('s'),
            ('c', _) => Some('k'),
            ('q', _) => Some('k'),
            ('z', _) => Some('s'),
            ('v', _) => Some('f'),
            ('w', _) => None,
            ('h', _) if i > 0 => None,
            ('a' | 'e' | 'i' | 'o' | 'u' | 'y', _) if i > 0 => None,
            (other, _) => Some(other),
        };

        if let Some(m) = mapped {
            if out.chars().last() != Some(m) {
                out.push(m);
            }
        }
        i += 1;
    }

    out
}

/// Normalized Levenshtein similarity in `[0.0, 1.0]`.
pub fn levenshtein_similarity(a: &str, b: &str) -> f32 {
    if a == b {
        return 1.0;
    }
    let a_bytes = a.as_bytes();
    let b_bytes = b.as_bytes();
    let max_len = a_bytes.len().max(b_bytes.len());
    if max_len == 0 {
        return 1.0;
    }

    let mut prev: Vec<usize> = (0..=b_bytes.len()).collect();
    let mut curr = vec![0usize; b_bytes.len() + 1];

    for (i, &ca) in a_bytes.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b_bytes.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let dist = prev[b_bytes.len()];
    1.0 - (dist as f32 / max_len as f32)
}

#[derive(Debug, Clone, Copy)]
struct MatchedBook {
    book: &'static BookMeta,
    match_kind: MatchKind,
    confidence: f32,
}

fn canonical_compact(name: &str) -> String {
    name.to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

/// Return ASR teen/tens numeric confusion neighbors (13<->30 .. 19<->90).
pub fn numeric_confusion_neighbors(n: u16) -> &'static [u16] {
    match n {
        13 => &[30],
        30 => &[13],
        14 => &[40],
        40 => &[14],
        15 => &[50],
        50 => &[15],
        16 => &[60],
        60 => &[16],
        17 => &[70],
        70 => &[17],
        18 => &[80],
        80 => &[18],
        19 => &[90],
        90 => &[19],
        _ => &[],
    }
}

/// Resolve a 1–3 token spoken phrase against all 66 canonical books in three strict stages:
/// 1. Exact normalized match against canonical books, aliases, and user-editable `aliases.json`
/// 2. Phonetic match (`phonetic_key`, e.g. "philippines" -> Philippians, "collisions" -> Colossians)
/// 3. Bounded fuzzy match (`>= 0.85` similarity threshold)
fn match_spoken_books_ranked(words: &[String], custom_aliases: Option<&AliasMap>) -> Vec<MatchedBook> {
    if words.is_empty() {
        return Vec::new();
    }

    let mut normalized_words: Vec<String> = Vec::with_capacity(words.len());
    if words.len() >= 3
        && matches!(words[0].as_str(), "1" | "2" | "3")
        && words[1].as_str() == "of"
    {
        normalized_words.push(words[0].clone());
        normalized_words.extend_from_slice(&words[2..]);
    } else {
        normalized_words.extend_from_slice(words);
    }

    let phrase = normalized_words.join(" ");
    let compact = canonical_compact(&phrase);
    if compact.len() < 2 {
        return Vec::new();
    }

    if normalized_words.len() == 1 && compact.len() < 3 && !matches!(compact.as_str(), "ps" | "jn") {
        return Vec::new();
    }

    let mut matches: Vec<MatchedBook> = Vec::new();
    fn push_unique(matches: &mut Vec<MatchedBook>, m: MatchedBook) {
        if !matches.iter().any(|existing| existing.book.id == m.book.id) {
            matches.push(m);
        }
    }

    // Stage 1a: Exact canonical name or explicit alias match.
    for book in BOOKS {
        let b_compact = canonical_compact(book.name);
        if compact == b_compact || book.aliases.contains(&compact.as_str()) {
            push_unique(
                &mut matches,
                MatchedBook {
                    book,
                    match_kind: MatchKind::Exact,
                    confidence: 0.96,
                },
            );
        }
    }

    // Stage 1b: User-editable aliases.json override (checked before phonetic/fuzzy matching).
    let alias_hit = custom_aliases
        .and_then(|m| m.lookup(&phrase))
        .or_else(|| runtime_aliases_lock().read().ok().and_then(|m| m.lookup(&phrase)));
    if let Some(book_id) = alias_hit {
        if let Some(book) = BOOKS.get((book_id - 1) as usize) {
            push_unique(
                &mut matches,
                MatchedBook {
                    book,
                    match_kind: MatchKind::Phonetic,
                    confidence: 0.91,
                },
            );
        }
    }

    // Stage 2a: Built-in ASR mishearing map fallback.
    if let Some(book_id) = map_known_asr_mishearing(&phrase) {
        if let Some(book) = BOOKS.get((book_id - 1) as usize) {
            push_unique(
                &mut matches,
                MatchedBook {
                    book,
                    match_kind: MatchKind::Phonetic,
                    confidence: 0.90,
                },
            );
        }
    }

    let leading_num: Option<u8> = match normalized_words[0].as_str() {
        "1" => Some(1),
        "2" => Some(2),
        "3" => Some(3),
        _ => None,
    };
    let tail_phrase = if leading_num.is_some() {
        if normalized_words.len() < 2 {
            return matches;
        }
        normalized_words[1..].join("")
    } else {
        compact.clone()
    };

    if tail_phrase.len() >= 4 {
        let input_phonetic = phonetic_key(&tail_phrase);
        let mut extras: Vec<MatchedBook> = Vec::new();

        for book in BOOKS {
            if matches.iter().any(|e| e.book.id == book.id) {
                continue;
            }
            let b_compact = canonical_compact(book.name);
            let (book_num, book_tail) = match b_compact.as_bytes().first() {
                Some(b'1') => (Some(1), &b_compact[1..]),
                Some(b'2') => (Some(2), &b_compact[1..]),
                Some(b'3') => (Some(3), &b_compact[1..]),
                _ => (None, b_compact.as_str()),
            };

            if leading_num != book_num {
                continue;
            }

            let sim = levenshtein_similarity(&tail_phrase, book_tail);
            let b_phonetic = phonetic_key(book_tail);

            // Stage 2b: Deterministic phonetic match (e.g. "philippines" -> "flpns" == "philippians").
            if !input_phonetic.is_empty() && input_phonetic == b_phonetic && sim >= 0.45 {
                let score = (0.85 + sim * 0.07).min(0.92);
                extras.push(MatchedBook {
                    book,
                    match_kind: MatchKind::Phonetic,
                    confidence: score,
                });
                continue;
            }

            // Stage 3: Bounded fuzzy match (~0.85 threshold) so ordinary English words do not false-trigger.
            if sim >= FUZZY_SIMILARITY_THRESHOLD {
                extras.push(MatchedBook {
                    book,
                    match_kind: MatchKind::Fuzzy,
                    confidence: (0.72 + sim * 0.14).min(0.86),
                });
            }
        }

        extras.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for m in extras.into_iter().take(3) {
            push_unique(&mut matches, m);
        }
    }

    matches.truncate(3);
    matches
}

fn tokenize_transcript(raw: &str) -> Vec<String> {
    let lower = raw.to_ascii_lowercase().replace(['\u{2013}', '\u{2014}'], "-");
    let chars: Vec<char> = lower.chars().collect();
    let mut normalized = String::with_capacity(lower.len() + 16);

    for (i, &ch) in chars.iter().enumerate() {
        if ch == '-' {
            let prev_alpha = i > 0 && chars[i - 1].is_ascii_alphabetic();
            let next_alpha = i + 1 < chars.len() && chars[i + 1].is_ascii_alphabetic();
            if prev_alpha && next_alpha {
                // Hyphenated compound word like "thirty-one" or "twenty-three" -> space
                normalized.push(' ');
            } else {
                normalized.push_str(" - ");
            }
        } else if ch == ':' {
            normalized.push_str(" : ");
        } else {
            normalized.push(ch);
        }
    }

    normalized
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != ':')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

fn book_ordinal_token(word: &str) -> Option<&'static str> {
    match word {
        "first" | "1st" | "i" => Some("1"),
        "second" | "2nd" | "ii" => Some("2"),
        "third" | "3rd" | "iii" => Some("3"),
        _ => None,
    }
}

fn unit_val(word: &str) -> Option<u16> {
    match word {
        "one" | "won" => Some(1),
        "two" | "too" => Some(2),
        "three" | "free" | "tree" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" | "ate" => Some(8),
        "nine" => Some(9),
        _ => None,
    }
}

/// Homophone units ("to" -> 2, "for" -> 4) allowed only inside an explicit numeric slot
/// (never as a range connector or conversational preposition).
fn unit_val_with_homophones(word: &str, allow_to_for: bool) -> Option<u16> {
    if let Some(u) = unit_val(word) {
        return Some(u);
    }
    if allow_to_for {
        match word {
            "to" => Some(2),
            "for" => Some(4),
            _ => None,
        }
    } else {
        None
    }
}

fn teen_val(word: &str) -> Option<u16> {
    match word {
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "seventeen" => Some(17),
        "eighteen" => Some(18),
        "nineteen" => Some(19),
        _ => None,
    }
}

fn tens_val(word: &str) -> Option<u16> {
    match word {
        "twenty" => Some(20),
        "thirty" => Some(30),
        "forty" => Some(40),
        "fifty" => Some(50),
        "sixty" => Some(60),
        "seventy" => Some(70),
        "eighty" => Some(80),
        "ninety" => Some(90),
        _ => None,
    }
}

fn is_zero_word(word: &str) -> bool {
    matches!(word, "oh" | "o" | "zero" | "0")
}

fn is_verse_keyword(tok: &str) -> bool {
    matches!(tok, "verse" | "verses" | "v" | "vs")
}

fn is_chapter_keyword(tok: &str) -> bool {
    matches!(tok, "chapter" | "chapters" | "ch" | "chap")
}

fn is_range_keyword(tok: &str) -> bool {
    matches!(tok, "through" | "thru" | "to" | "dash" | "-" | "until")
}

/// Consume optional sermon filler phrases between book and chapter (e.g., "chapter",
/// "beginning at", "starting in", "read from", "reads"). Returns `(new_idx, saw_explicit_kw)`.
fn skip_chapter_connectors(tokens: &[String], mut idx: usize) -> (usize, bool) {
    let mut saw_kw = false;
    loop {
        let cur = tokens.get(idx).map(|s| s.as_str());
        let next = tokens.get(idx + 1).map(|s| s.as_str());
        match (cur, next) {
            (Some(w), _) if is_chapter_keyword(w) => {
                saw_kw = true;
                idx += 1;
            }
            (Some("beginning"), Some("at" | "in"))
            | (Some("starting"), Some("at" | "in"))
            | (Some("read"), Some("from")) => {
                saw_kw = true;
                idx += 2;
            }
            (Some("reads"), _) => {
                saw_kw = true;
                idx += 1;
            }
            _ => break,
        }
    }
    (idx, saw_kw)
}

/// Consume optional sermon filler phrases between chapter and verse (e.g., ":", "verse",
/// "and verse", "beginning at verse", "starting in"). Returns `(new_idx, saw_explicit_kw)`.
fn skip_verse_connectors(tokens: &[String], mut idx: usize) -> (usize, bool) {
    let mut saw_kw = false;
    loop {
        let cur = tokens.get(idx).map(|s| s.as_str());
        let next = tokens.get(idx + 1).map(|s| s.as_str());
        match (cur, next) {
            (Some(":"), _) => {
                saw_kw = true;
                idx += 1;
            }
            (Some(w), _) if is_verse_keyword(w) => {
                saw_kw = true;
                idx += 1;
            }
            (Some("and"), Some(w)) if is_verse_keyword(w) => {
                saw_kw = true;
                idx += 2;
            }
            (Some("beginning"), Some("at" | "in"))
            | (Some("starting"), Some("at" | "in"))
            | (Some("read"), Some("from")) => {
                saw_kw = true;
                idx += 2;
            }
            (Some("reads"), _) => {
                saw_kw = true;
                idx += 1;
            }
            _ => break,
        }
    }
    (idx, saw_kw)
}

/// Parse a spelled-out or numeric cardinal starting at `tokens[idx]`.
/// Supports 1..=176 including:
/// - "twenty three" -> 23
/// - "one hundred nineteen" / "a hundred nineteen" / "hundred nineteen" -> 119
/// - "one hundred and five" / "one oh five" -> 105
/// - "one seventy six" / "one nineteen" (when framed by chapter/verse or `allow_compact_hundred`)
fn parse_spoken_number(
    tokens: &[String],
    idx: usize,
    allow_compact_hundred: bool,
) -> Option<(u16, usize)> {
    let tok = tokens.get(idx)?.as_str();

    // Direct ASCII digits (e.g., "16", "119")
    if tok.chars().all(|c| c.is_ascii_digit()) {
        let val = tok.parse::<u16>().ok()?;
        if val > 0 {
            return Some((val, idx + 1));
        }
        return None;
    }

    // "hundred ..." (implied leading 1, e.g., "hundred nineteen" -> 119, "hundred and five" -> 105)
    if tok == "hundred" {
        return parse_after_hundred(tokens, idx + 1);
    }

    // "one hundred ..." or "a hundred ..."
    if matches!(tok, "one" | "a") && tokens.get(idx + 1).map(|s| s.as_str()) == Some("hundred") {
        return parse_after_hundred(tokens, idx + 2);
    }

    // "one oh five" -> 105 (1 + 0 + 1..9)
    if tok == "one" {
        if let Some(mid) = tokens.get(idx + 1).map(|s| s.as_str()) {
            if is_zero_word(mid) {
                if let Some(u) = tokens.get(idx + 2).and_then(|s| unit_val(s.as_str())) {
                    return Some((100 + u, idx + 3));
                }
            }
        }
    }

    // "oh five" -> 5
    if is_zero_word(tok) {
        if let Some(u) = tokens.get(idx + 1).and_then(|s| unit_val(s.as_str())) {
            return Some((u, idx + 2));
        }
        return None;
    }

    // Spoken shorthand for 110..=176: "one nineteen" -> 119, "one seventy six" -> 176
    if tok == "one" {
        if let Some(next) = tokens.get(idx + 1).map(|s| s.as_str()) {
            let followed_by_verse = |end_idx: usize| {
                tokens
                    .get(end_idx)
                    .map(|s| is_verse_keyword(s.as_str()))
                    .unwrap_or(false)
            };

            if let Some(t) = tens_val(next) {
                if let Some(u) = tokens.get(idx + 2).and_then(|s| unit_val(s.as_str())) {
                    if allow_compact_hundred || followed_by_verse(idx + 3) {
                        return Some((100 + t + u, idx + 3));
                    }
                } else if allow_compact_hundred || followed_by_verse(idx + 2) {
                    return Some((100 + t, idx + 2));
                }
            }
            if let Some(teen) = teen_val(next) {
                if allow_compact_hundred || followed_by_verse(idx + 2) {
                    return Some((100 + teen, idx + 2));
                }
            }
        }
    }

    // Tens + optional unit ("twenty three" -> 23)
    if let Some(t) = tens_val(tok) {
        if let Some(u) = tokens.get(idx + 1).and_then(|s| unit_val(s.as_str())) {
            return Some((t + u, idx + 2));
        }
        return Some((t, idx + 1));
    }

    // Teens (10..=19)
    if let Some(teen) = teen_val(tok) {
        return Some((teen, idx + 1));
    }

    // Units (1..=9, plus "to"->"2" / "for"->"4" when explicitly framed by chapter/verse)
    if let Some(u) = unit_val_with_homophones(tok, allow_compact_hundred) {
        return Some((u, idx + 1));
    }

    None
}

fn parse_after_hundred(tokens: &[String], mut cursor: usize) -> Option<(u16, usize)> {
    if tokens.get(cursor).map(|s| s.as_str()) == Some("and") {
        cursor += 1;
    }
    if let Some(next) = tokens.get(cursor).map(|s| s.as_str()) {
        if let Some(t) = tens_val(next) {
            cursor += 1;
            if let Some(u) = tokens.get(cursor).and_then(|s| unit_val(s.as_str())) {
                return Some((100 + t + u, cursor + 1));
            }
            return Some((100 + t, cursor));
        }
        if let Some(teen) = teen_val(next) {
            return Some((100 + teen, cursor + 1));
        }
        if let Some(u) = unit_val(next) {
            return Some((100 + u, cursor + 1));
        }
    }
    Some((100, cursor))
}

/// Extract up to 3 ranked valid spoken reference candidates using canonical bounds.
pub fn extract_spoken_candidates(transcript: &str) -> Vec<SpokenCandidate> {
    extract_spoken_candidates_with_bounds(transcript, &VerseBoundsCache::from_canon(), None)
}

/// Extract up to 3 ranked valid spoken reference candidates validated against `VerseBoundsCache`
/// (from SQLite KJV) and optional per-call `AliasMap` overrides.
pub fn extract_spoken_candidates_with_bounds(
    transcript: &str,
    bounds: &VerseBoundsCache,
    custom_aliases: Option<&AliasMap>,
) -> Vec<SpokenCandidate> {
    let raw_tokens = tokenize_transcript(transcript);
    if raw_tokens.is_empty() {
        return Vec::new();
    }

    let tokens: Vec<String> = raw_tokens
        .into_iter()
        .map(|tok| {
            if let Some(ord) = book_ordinal_token(tok.as_str()) {
                ord.to_string()
            } else {
                tok
            }
        })
        .collect();

    let mut results: Vec<SpokenCandidate> = Vec::new();
    let mut i = 0usize;

    while i < tokens.len() {
        if let Some((cands, next_idx)) =
            try_match_full_reference_ranked(&tokens, i, bounds, custom_aliases)
        {
            results.extend(cands);
            i = next_idx;
            continue;
        }

        if is_verse_keyword(tokens[i].as_str()) {
            if let Some((cand, next_idx)) = try_match_context_followup(&tokens, i) {
                results.push(cand);
                i = next_idx;
                continue;
            }
        }

        i += 1;
    }

    let mut deduped: Vec<SpokenCandidate> = Vec::new();
    for cand in results {
        match &cand {
            SpokenCandidate::FullReference { parsed, .. } => {
                let already = deduped.iter().any(|existing| match existing {
                    SpokenCandidate::FullReference { parsed: ep, .. } => {
                        ep.book_id == parsed.book_id
                            && ep.chapter == parsed.chapter
                            && ep.verse_start == parsed.verse_start
                            && ep.verse_end == parsed.verse_end
                    }
                    _ => false,
                });
                if !already {
                    deduped.push(cand);
                }
            }
            SpokenCandidate::ContextFollowUp { .. } => deduped.push(cand),
        }
    }

    deduped.sort_by(|a, b| {
        let rank = |c: &SpokenCandidate| -> (u8, i32) {
            match c {
                SpokenCandidate::FullReference {
                    match_kind,
                    reason,
                    confidence,
                    ..
                } => {
                    let kind_rank = match (match_kind, reason) {
                        (MatchKind::Exact, MatchReason::Exact) => 4,
                        (MatchKind::Phonetic, _) => 3,
                        (MatchKind::Fuzzy, _) => 2,
                        (_, MatchReason::NearestNumber) => 2,
                        _ => 1,
                    };
                    (kind_rank, (*confidence * 1000.0) as i32)
                }
                SpokenCandidate::ContextFollowUp { .. } => (4, 880),
            }
        };
        rank(b).cmp(&rank(a))
    });

    deduped.truncate(3);
    deduped
}

fn try_match_full_reference_ranked(
    tokens: &[String],
    start: usize,
    bounds: &VerseBoundsCache,
    custom_aliases: Option<&AliasMap>,
) -> Option<(Vec<SpokenCandidate>, usize)> {
    for span in (1..=3).rev() {
        let end = start + span;
        if end >= tokens.len() {
            continue;
        }

        if span > 1 {
            let swallows_spec = tokens[start + 1..end].iter().any(|t| {
                let s = t.as_str();
                s.chars().all(|c| c.is_ascii_digit())
                    || matches!(s, ":" | "-" | "hundred")
                    || unit_val(s).is_some()
                    || teen_val(s).is_some()
                    || tens_val(s).is_some()
                    || is_chapter_keyword(s)
                    || is_verse_keyword(s)
                    || is_range_keyword(s)
            });
            if swallows_spec {
                continue;
            }
        }

        let first_tok = tokens[start].as_str();
        if matches!(
            first_tok,
            "the" | "to" | "in" | "at" | "on" | "for" | "of" | "and" | "or" | "turn" | "open"
                | "read" | "look" | "go" | "book" | "chapter" | "verse" | "verses" | ":" | "-"
                | "with" | "me" | "from" | "about" | "got" | "a"
        ) {
            continue;
        }

        let mut book_words: Vec<String> = tokens[start..end].to_vec();
        if span >= 2 {
            match book_words[0].as_str() {
                "one" | "won" => book_words[0] = "1".to_string(),
                "two" | "too" => book_words[0] = "2".to_string(),
                "three" | "free" | "tree" => book_words[0] = "3".to_string(),
                _ => {}
            }
        }

        let matched_books = match_spoken_books_ranked(&book_words, custom_aliases);
        if matched_books.is_empty() {
            continue;
        }

        let primary_book = matched_books[0].book;
        let mut out_candidates: Vec<SpokenCandidate> = Vec::new();
        let mut consumed_end: Option<usize> = None;

        // Special case for single-chapter books: "file lemon verse six" / "jude verse 24-25"
        if primary_book.chapter_count() == 1 {
            let (after_v_kw, saw_v_kw) = skip_verse_connectors(tokens, end);
            if saw_v_kw {
                if let Some((vs, after_vs)) = parse_spoken_number(tokens, after_v_kw, true) {
                    let followed_by_unit = tokens
                        .get(after_vs)
                        .map(|s| CONVERSATIONAL_UNIT_WORDS.contains(&s.as_str()))
                        .unwrap_or(false);
                    if !followed_by_unit {
                        let mut ve_opt: Option<u16> = None;
                        let mut end_cursor = after_vs;
                        if after_vs < tokens.len() && is_range_keyword(tokens[after_vs].as_str()) {
                            if let Some((ve, after_ve)) =
                                parse_spoken_number(tokens, after_vs + 1, true)
                            {
                                ve_opt = Some(ve);
                                end_cursor = after_ve;
                            }
                        }
                        let normalized_query = match ve_opt {
                            Some(ve) => format!("{} 1:{vs}-{ve}", primary_book.name),
                            None => format!("{} 1:{vs}", primary_book.name),
                        };
                        if let Ok(QueryParseOutcome::Reference { parsed, .. }) =
                            parse_query(&normalized_query)
                        {
                            let reason = if matched_books[0].match_kind == MatchKind::Exact {
                                MatchReason::Exact
                            } else {
                                MatchReason::NearestBook
                            };
                            out_candidates.push(SpokenCandidate::FullReference {
                                parsed,
                                normalized_query,
                                match_kind: matched_books[0].match_kind,
                                reason,
                                confidence: matched_books[0].confidence,
                            });
                            return Some((out_candidates, end_cursor));
                        }
                    }
                }
            }
        }

        // Standard path: optional chapter connectors + chapter number.
        let (cursor, saw_chapter_kw) = skip_chapter_connectors(tokens, end);
        let allow_compact_chap = saw_chapter_kw || primary_book.chapter_count() >= 100;
        let Some((chapter, after_chapter)) =
            parse_spoken_number(tokens, cursor, allow_compact_chap)
        else {
            continue;
        };

        if let Some(next_word) = tokens.get(after_chapter).map(|s| s.as_str()) {
            if CONVERSATIONAL_UNIT_WORDS.contains(&next_word) {
                continue;
            }
        }

        let mut end_cursor = after_chapter;
        let mut verse_start: Option<u16> = None;
        let mut verse_end: Option<u16> = None;

        let (v_cursor, explicit_verse_kw) = skip_verse_connectors(tokens, after_chapter);
        let allow_compact_verse =
            explicit_verse_kw || primary_book.verse_count(chapter).unwrap_or(0) >= 100;

        if let Some((vs, after_vs)) = parse_spoken_number(tokens, v_cursor, allow_compact_verse) {
            let followed_by_unit = tokens
                .get(after_vs)
                .map(|s| CONVERSATIONAL_UNIT_WORDS.contains(&s.as_str()))
                .unwrap_or(false);

            if !followed_by_unit {
                verse_start = Some(vs);
                end_cursor = after_vs;

                if after_vs < tokens.len() && is_range_keyword(tokens[after_vs].as_str()) {
                    if let Some((ve, after_ve)) = parse_spoken_number(tokens, after_vs + 1, true) {
                        let range_followed_by_unit = tokens
                            .get(after_ve)
                            .map(|s| CONVERSATIONAL_UNIT_WORDS.contains(&s.as_str()))
                            .unwrap_or(false);
                        if !range_followed_by_unit {
                            verse_end = Some(ve);
                            end_cursor = after_ve;
                        }
                    }
                }
            }
        }

        // Validate primary + nearest-book matches + teen/tens confusion neighbors against canon.rs.
        for (book_idx, mb) in matched_books.iter().enumerate() {
            let book = mb.book;
            let is_collision_book = COLLISION_BOOK_IDS.contains(&book.id);
            if is_collision_book && !saw_chapter_kw && !explicit_verse_kw && verse_start.is_none() {
                continue;
            }

            let primary_query = match (verse_start, verse_end) {
                (Some(vs), Some(ve)) => format!("{} {chapter}:{vs}-{ve}", book.name),
                (Some(vs), None) => format!("{} {chapter}:{vs}", book.name),
                (None, _) => format!("{} {chapter}", book.name),
            };

            if let Ok(QueryParseOutcome::Reference { parsed, .. }) = parse_query(&primary_query) {
                if bounds.is_valid(
                    parsed.book_id,
                    parsed.chapter,
                    parsed.verse_start,
                    parsed.verse_end,
                ) {
                    let reason = if book_idx == 0 && mb.match_kind == MatchKind::Exact {
                        MatchReason::Exact
                    } else {
                        MatchReason::NearestBook
                    };
                    out_candidates.push(SpokenCandidate::FullReference {
                        parsed,
                        normalized_query: primary_query,
                        match_kind: mb.match_kind,
                        reason,
                        confidence: if book_idx == 0 {
                            mb.confidence
                        } else {
                            (mb.confidence * 0.90).min(0.80)
                        },
                    });
                    consumed_end = Some(end_cursor);
                }
            } else if verse_start.is_none() && chapter > bounds.chapter_count(book.id) {
                // Re-split compact/ambiguous spoken digits against valid (chapter, verse) bounds
                // (e.g., "Isaiah 4031" -> Isaiah 40:31, while rejecting "Philippians 40:13").
                for (resplit_ch, resplit_v) in bounds.resplit_digits(book.id, &chapter.to_string()) {
                    let alt_query = format!("{} {resplit_ch}:{resplit_v}", book.name);
                    if let Ok(QueryParseOutcome::Reference { parsed, .. }) =
                        parse_query(&alt_query)
                    {
                        out_candidates.push(SpokenCandidate::FullReference {
                            parsed,
                            normalized_query: alt_query,
                            match_kind: mb.match_kind,
                            reason: if book_idx == 0 && mb.match_kind == MatchKind::Exact {
                                MatchReason::Exact
                            } else {
                                MatchReason::NearestNumber
                            },
                            confidence: (mb.confidence * 0.92).min(0.90),
                        });
                        consumed_end = Some(end_cursor);
                    }
                }
            }

            // Generate teen/tens numeric confusion neighbors (13<->30 .. 19<->90) for the primary book.
            if book_idx == 0 {
                if let Some(vs) = verse_start {
                    for &alt_vs in numeric_confusion_neighbors(vs) {
                        let alt_query = match verse_end {
                            Some(ve) if ve >= alt_vs => {
                                format!("{} {chapter}:{alt_vs}-{ve}", book.name)
                            }
                            _ => format!("{} {chapter}:{alt_vs}", book.name),
                        };
                        if let Ok(QueryParseOutcome::Reference { parsed, .. }) =
                            parse_query(&alt_query)
                        {
                            out_candidates.push(SpokenCandidate::FullReference {
                                parsed,
                                normalized_query: alt_query,
                                match_kind: MatchKind::Fuzzy,
                                reason: MatchReason::NearestNumber,
                                confidence: 0.68,
                            });
                            consumed_end = Some(end_cursor);
                        }
                    }
                }

                for &alt_ch in numeric_confusion_neighbors(chapter) {
                    let alt_query = match (verse_start, verse_end) {
                        (Some(vs), Some(ve)) => format!("{} {alt_ch}:{vs}-{ve}", book.name),
                        (Some(vs), None) => format!("{} {alt_ch}:{vs}", book.name),
                        (None, _) => format!("{} {alt_ch}", book.name),
                    };
                    if let Ok(QueryParseOutcome::Reference { parsed, .. }) =
                        parse_query(&alt_query)
                    {
                        out_candidates.push(SpokenCandidate::FullReference {
                            parsed,
                            normalized_query: alt_query,
                            match_kind: MatchKind::Fuzzy,
                            reason: MatchReason::NearestNumber,
                            confidence: 0.65,
                        });
                        consumed_end = Some(end_cursor);
                    }
                }
            }
        }

        if let Some(end_pos) = consumed_end {
            if !out_candidates.is_empty() {
                return Some((out_candidates, end_pos));
            }
        }

        // Invalid bounds for this book with no valid confusion neighbor (e.g., "John 3:99") -> reject.
        return None;
    }

    None
}

/// Extract sanitized non-stopword content tokens for spoken quote FTS5 fallback.
pub fn extract_quote_tokens(transcript: &str) -> Vec<String> {
    const STOPWORDS: &[&str] = &[
        "the", "a", "an", "is", "are", "was", "were", "to", "of", "in", "on", "at", "for",
        "with", "and", "or", "but", "that", "this", "it", "i", "me", "my", "you", "your", "we",
        "us", "our", "they", "them", "turn", "open", "read", "please", "let", "just", "now",
        "here", "there", "um", "uh", "so", "be", "from", "by", "as",
    ];

    tokenize_transcript(transcript)
        .into_iter()
        .filter(|tok| {
            tok.len() >= 2
                && tok.chars().all(|c| c.is_ascii_alphabetic())
                && !STOPWORDS.contains(&tok.as_str())
        })
        .collect()
}

fn try_match_context_followup(
    tokens: &[String],
    verse_kw_idx: usize,
) -> Option<(SpokenCandidate, usize)> {
    let (verse_start, after_start) = parse_spoken_number(tokens, verse_kw_idx + 1, true)?;

    if let Some(next_word) = tokens.get(after_start).map(|s| s.as_str()) {
        if CONVERSATIONAL_UNIT_WORDS.contains(&next_word) {
            return None;
        }
    }

    let mut verse_end = verse_start;
    let mut end_cursor = after_start;

    if after_start < tokens.len() && is_range_keyword(tokens[after_start].as_str()) {
        if let Some((ve, after_ve)) = parse_spoken_number(tokens, after_start + 1, true) {
            let followed_by_unit = tokens
                .get(after_ve)
                .map(|s| CONVERSATIONAL_UNIT_WORDS.contains(&s.as_str()))
                .unwrap_or(false);
            if !followed_by_unit && ve >= verse_start {
                verse_end = ve;
                end_cursor = after_ve;
            }
        }
    }

    let normalized_query = if verse_start == verse_end {
        format!("verse {verse_start}")
    } else {
        format!("verses {verse_start}-{verse_end}")
    };

    Some((
        SpokenCandidate::ContextFollowUp {
            verse_start,
            verse_end,
            normalized_query,
        },
        end_cursor,
    ))
}
