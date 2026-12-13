use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::canon::{find_book_candidates, BookInfo, BookMeta};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ParsedReference {
    pub book_id: u8,
    pub book_name: String,
    pub chapter: u16,
    pub verse_start: u16,
    pub verse_end: u16,
    pub whole_chapter: bool,
    pub book_only: bool,
}

impl ParsedReference {
    pub fn display_label(&self) -> String {
        if self.book_only {
            format!("{} {}", self.book_name, self.chapter)
        } else if self.whole_chapter {
            format!("{} {}", self.book_name, self.chapter)
        } else if self.verse_start == self.verse_end {
            format!("{} {}:{}", self.book_name, self.chapter, self.verse_start)
        } else {
            format!(
                "{} {}:{}-{}",
                self.book_name, self.chapter, self.verse_start, self.verse_end
            )
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryParseOutcome {
    Reference {
        parsed: ParsedReference,
        candidates: Vec<BookInfo>,
    },
    FullText(String),
}

#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ParseError {
    #[error("Chapter {chapter} is out of range for {book} (1-{max_chapter})")]
    ChapterOutOfRange {
        book: String,
        chapter: u16,
        max_chapter: u16,
    },
    #[error("Verse {verse} is out of range for {book} {chapter} (1-{max_verse})")]
    VerseOutOfRange {
        book: String,
        chapter: u16,
        verse: u16,
        max_verse: u16,
    },
    #[error("Invalid verse range {start}-{end} for {book} {chapter}")]
    InvalidRange {
        book: String,
        chapter: u16,
        start: u16,
        end: u16,
    },
    #[error("Invalid scripture reference: {0}")]
    InvalidReference(String),
}

/// Parse user search input into either a validated canonical scripture reference
/// (including book-only and ambiguous prefix candidates) or a full-text search fallback.
pub fn parse_query(raw: &str) -> Result<QueryParseOutcome, ParseError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(QueryParseOutcome::FullText(String::new()));
    }

    // Case 1: Input contains chapter/verse digits after a book prefix.
    if let Some((book_part, spec_part, had_space_before_spec)) = split_book_and_spec(trimmed) {
        // Only treat as a reference if the remaining specifier consists solely of reference syntax
        // (digits, whitespace, :, ., ,, -, en-dash, em-dash). Otherwise fall back to FTS5
        // (e.g., "mark 3 things" or "job 2 days").
        if !is_reference_spec_syntax(spec_part) {
            return Ok(QueryParseOutcome::FullText(trimmed.to_string()));
        }

        let candidates = find_book_candidates(book_part);
        if candidates.is_empty() {
            return Ok(QueryParseOutcome::FullText(trimmed.to_string()));
        }

        // Try each deterministic candidate in priority order so an ambiguous prefix like "ju 24"
        // resolves to Jude 1:24 when Judges 24 is out of bounds, while preserving the first error
        // if no candidate satisfies canonical bounds (e.g., "John 3:99").
        let mut first_err: Option<ParseError> = None;
        for (idx, &book) in candidates.iter().enumerate() {
            match parse_spec_for_book(book, spec_part, had_space_before_spec) {
                Ok(parsed) => {
                    let mut ordered_candidates: Vec<BookInfo> = Vec::with_capacity(candidates.len());
                    ordered_candidates.push(book.to_info());
                    for (j, &other) in candidates.iter().enumerate() {
                        if j != idx {
                            ordered_candidates.push(other.to_info());
                        }
                    }
                    return Ok(QueryParseOutcome::Reference {
                        parsed,
                        candidates: ordered_candidates,
                    });
                }
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
        }

        return Err(first_err.unwrap_or_else(|| ParseError::InvalidReference(trimmed.to_string())));
    }

    // Case 2: No chapter/verse digits — check if input is a book name or unambiguous/ambiguous
    // book prefix (e.g., "Romans", "Jude", "1 Corinthians", "ju", "ph", "jn").
    let candidates = find_book_candidates(trimmed);
    if !candidates.is_empty() {
        let primary = candidates[0];
        let max_v = primary.verse_count(1).unwrap_or(1);
        let parsed = ParsedReference {
            book_id: primary.id,
            book_name: primary.name.to_string(),
            chapter: 1,
            verse_start: 1,
            verse_end: max_v,
            whole_chapter: true,
            book_only: true,
        };
        return Ok(QueryParseOutcome::Reference {
            parsed,
            candidates: candidates.into_iter().map(BookMeta::to_info).collect(),
        });
    }

    Ok(QueryParseOutcome::FullText(trimmed.to_string()))
}

/// Split an input string into (book_part, numeric_spec_part, had_space_before_spec).
/// Returns None if there are no chapter/verse digits after a book prefix.
fn split_book_and_spec(input: &str) -> Option<(&str, &str, bool)> {
    let bytes = input.as_bytes();
    let mut scan_start = 0usize;

    // Skip a leading book number ('1', '2', '3') with optional '.', ordinal suffix ('st','nd','rd'),
    // and whitespace when followed by book letters (e.g. "1co", "1 cor", "1. cor", "1st cor", "2 tim").
    if !bytes.is_empty() && matches!(bytes[0], b'1' | b'2' | b'3') {
        let mut idx = 1;
        if idx < bytes.len() && bytes[idx] == b'.' {
            idx += 1;
        }
        while idx < bytes.len() && bytes[idx].is_ascii_whitespace() {
            idx += 1;
        }
        if idx < bytes.len() && bytes[idx].is_ascii_alphabetic() {
            scan_start = idx;
        }
    }

    let first_digit_rel = input[scan_start..].find(|c: char| c.is_ascii_digit())?;
    let spec_start = scan_start + first_digit_rel;

    let raw_book = &input[..spec_start];
    let book_trimmed = raw_book.trim();
    if book_trimmed.is_empty() {
        return None;
    }

    let had_space = raw_book
        .chars()
        .last()
        .map(|c| c.is_ascii_whitespace() || c == '.')
        .unwrap_or(false);

    let spec = input[spec_start..].trim();
    if spec.is_empty() {
        return None;
    }

    Some((book_trimmed, spec, had_space))
}

fn is_reference_spec_syntax(spec: &str) -> bool {
    let mut has_digit = false;
    for ch in spec.chars() {
        if ch.is_ascii_digit() {
            has_digit = true;
        } else if matches!(ch, ':' | '.' | ',' | '-' | '\u{2013}' | '\u{2014}')
            || ch.is_ascii_whitespace()
        {
            continue;
        } else {
            return false;
        }
    }
    has_digit
}

fn parse_spec_for_book(
    book: &'static BookMeta,
    spec: &str,
    had_space_before_spec: bool,
) -> Result<ParsedReference, ParseError> {
    let normalized = spec.replace(['\u{2013}', '\u{2014}'], "-");

    // Handle verse range (e.g. "13:4-7", "13 4-7", "134-7", "24-25" for Jude)
    if let Some((left_raw, right_raw)) = normalized.split_once('-') {
        let left = left_raw.trim();
        let right = right_raw.trim();
        if left.is_empty() || right.is_empty() || right.contains('-') {
            return Err(ParseError::InvalidReference(format!(
                "{} {}",
                book.name, spec
            )));
        }

        let verse_end = parse_positive_u16(right, book, spec)?;
        let (chapter, verse_start) =
            parse_chapter_and_verse(book, left, had_space_before_spec, spec)?;

        validate_bounds(book, chapter, verse_start, verse_end)?;

        return Ok(ParsedReference {
            book_id: book.id,
            book_name: book.name.to_string(),
            chapter,
            verse_start,
            verse_end,
            whole_chapter: false,
            book_only: false,
        });
    }

    // No range: check for explicit chapter + verse separators (":", ".", ",", or whitespace).
    let tokens = split_numeric_tokens(&normalized);
    match tokens.as_slice() {
        [single] => parse_single_token_spec(book, single, had_space_before_spec, spec),
        [chap_tok, verse_tok] => {
            let chapter = parse_positive_u16(chap_tok, book, spec)?;
            let verse = parse_positive_u16(verse_tok, book, spec)?;
            validate_bounds(book, chapter, verse, verse)?;
            Ok(ParsedReference {
                book_id: book.id,
                book_name: book.name.to_string(),
                chapter,
                verse_start: verse,
                verse_end: verse,
                whole_chapter: false,
                book_only: false,
            })
        }
        _ => Err(ParseError::InvalidReference(format!(
            "{} {}",
            book.name, spec
        ))),
    }
}

fn parse_chapter_and_verse(
    book: &'static BookMeta,
    left: &str,
    had_space_before_spec: bool,
    full_spec: &str,
) -> Result<(u16, u16), ParseError> {
    let tokens = split_numeric_tokens(left);
    match tokens.as_slice() {
        [chap_tok, verse_tok] => {
            let chapter = parse_positive_u16(chap_tok, book, full_spec)?;
            let verse = parse_positive_u16(verse_tok, book, full_spec)?;
            Ok((chapter, verse))
        }
        [single] => {
            if book.chapter_count() == 1 {
                let verse = parse_positive_u16(single, book, full_spec)?;
                return Ok((1, verse));
            }
            if !had_space_before_spec || single.len() >= 3 {
                return split_compact_chapter_verse(book, single, full_spec);
            }
            Err(ParseError::InvalidReference(format!(
                "{} {}",
                book.name, full_spec
            )))
        }
        _ => Err(ParseError::InvalidReference(format!(
            "{} {}",
            book.name, full_spec
        ))),
    }
}

fn parse_single_token_spec(
    book: &'static BookMeta,
    token: &str,
    had_space_before_spec: bool,
    full_spec: &str,
) -> Result<ParsedReference, ParseError> {
    if token.starts_with('0') {
        return Err(ParseError::InvalidReference(format!(
            "{} {}",
            book.name, full_spec
        )));
    }

    // Single-chapter books (Obadiah, Philemon, 2 John, 3 John, Jude):
    // "jude 1" -> whole chapter 1; "jude 24" -> chapter 1, verse 24.
    if book.chapter_count() == 1 {
        let num = parse_positive_u16(token, book, full_spec)?;
        let max_v = book.verse_count(1).unwrap_or(1);
        if num == 1 {
            return Ok(ParsedReference {
                book_id: book.id,
                book_name: book.name.to_string(),
                chapter: 1,
                verse_start: 1,
                verse_end: max_v,
                whole_chapter: true,
                book_only: false,
            });
        }
        validate_bounds(book, 1, num, num)?;
        return Ok(ParsedReference {
            book_id: book.id,
            book_name: book.name.to_string(),
            chapter: 1,
            verse_start: num,
            verse_end: num,
            whole_chapter: false,
            book_only: false,
        });
    }

    // Check if the token itself is a valid chapter number (e.g., "ps 23", "rom 8", "ps 119").
    if let Ok(as_chapter) = token.parse::<u16>() {
        if as_chapter >= 1 && as_chapter <= book.chapter_count() {
            let max_v = book.verse_count(as_chapter).unwrap_or(1);
            return Ok(ParsedReference {
                book_id: book.id,
                book_name: book.name.to_string(),
                chapter: as_chapter,
                verse_start: 1,
                verse_end: max_v,
                whole_chapter: true,
                book_only: false,
            });
        }

        // Spaced 1-2 digit number exceeding chapter count (e.g. "John 99") -> ChapterOutOfRange.
        if had_space_before_spec && token.len() <= 2 {
            return Err(ParseError::ChapterOutOfRange {
                book: book.name.to_string(),
                chapter: as_chapter,
                max_chapter: book.chapter_count(),
            });
        }
    }

    // Compact digits (e.g., "jn316", "rom828", "ps119105", "1co134", "jn399"):
    let (chapter, verse) = split_compact_chapter_verse(book, token, full_spec)?;
    validate_bounds(book, chapter, verse, verse)?;
    Ok(ParsedReference {
        book_id: book.id,
        book_name: book.name.to_string(),
        chapter,
        verse_start: verse,
        verse_end: verse,
        whole_chapter: false,
        book_only: false,
    })
}

/// Deterministically split a compact digit sequence like "316" or "119105" into (chapter, verse).
/// Prefers splits that satisfy canonical chapter & verse bounds. If no split fits, returns the
/// most informative canonical bounds error (e.g., "jn399" -> John 3 verse 99 out of range).
fn split_compact_chapter_verse(
    book: &'static BookMeta,
    digits: &str,
    full_spec: &str,
) -> Result<(u16, u16), ParseError> {
    if digits.len() < 2 {
        let num = parse_positive_u16(digits, book, full_spec)?;
        return Err(ParseError::ChapterOutOfRange {
            book: book.name.to_string(),
            chapter: num,
            max_chapter: book.chapter_count(),
        });
    }

    let mut valid_splits: Vec<(u16, u16)> = Vec::new();
    let mut chapter_valid_splits: Vec<(u16, u16, u16)> = Vec::new();

    for split_idx in 1..digits.len() {
        let c_str = &digits[..split_idx];
        let v_str = &digits[split_idx..];
        if c_str.starts_with('0') || v_str.starts_with('0') {
            continue;
        }
        let (Ok(chap), Ok(verse)) = (c_str.parse::<u16>(), v_str.parse::<u16>()) else {
            continue;
        };
        if let Some(max_v) = book.verse_count(chap) {
            if verse >= 1 && verse <= max_v {
                valid_splits.push((chap, verse));
            } else {
                chapter_valid_splits.push((chap, verse, max_v));
            }
        }
    }

    if let Some(&(chap, verse)) = valid_splits.first() {
        return Ok((chap, verse));
    }

    if let Some(&(chap, verse, max_v)) = chapter_valid_splits.first() {
        return Err(ParseError::VerseOutOfRange {
            book: book.name.to_string(),
            chapter: chap,
            verse,
            max_verse: max_v,
        });
    }

    if let Ok(as_chap) = digits.parse::<u16>() {
        return Err(ParseError::ChapterOutOfRange {
            book: book.name.to_string(),
            chapter: as_chap,
            max_chapter: book.chapter_count(),
        });
    }

    Err(ParseError::InvalidReference(format!(
        "{} {}",
        book.name, full_spec
    )))
}

fn split_numeric_tokens(input: &str) -> Vec<&str> {
    input
        .split(|c: char| matches!(c, ':' | '.' | ',') || c.is_ascii_whitespace())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_positive_u16(
    token: &str,
    book: &'static BookMeta,
    full_spec: &str,
) -> Result<u16, ParseError> {
    if token.starts_with('0') {
        return Err(ParseError::InvalidReference(format!(
            "{} {}",
            book.name, full_spec
        )));
    }
    let val = token
        .parse::<u16>()
        .map_err(|_| ParseError::InvalidReference(format!("{} {}", book.name, full_spec)))?;
    if val == 0 {
        return Err(ParseError::InvalidReference(format!(
            "{} {}",
            book.name, full_spec
        )));
    }
    Ok(val)
}

fn validate_bounds(
    book: &'static BookMeta,
    chapter: u16,
    verse_start: u16,
    verse_end: u16,
) -> Result<(), ParseError> {
    let max_chapter = book.chapter_count();
    if chapter == 0 || chapter > max_chapter {
        return Err(ParseError::ChapterOutOfRange {
            book: book.name.to_string(),
            chapter,
            max_chapter,
        });
    }

    let max_verse = book.verse_count(chapter).unwrap_or(0);
    if verse_start == 0 || verse_start > max_verse {
        return Err(ParseError::VerseOutOfRange {
            book: book.name.to_string(),
            chapter,
            verse: verse_start,
            max_verse,
        });
    }

    if verse_end < verse_start {
        return Err(ParseError::InvalidRange {
            book: book.name.to_string(),
            chapter,
            start: verse_start,
            end: verse_end,
        });
    }

    if verse_end > max_verse {
        return Err(ParseError::VerseOutOfRange {
            book: book.name.to_string(),
            chapter,
            verse: verse_end,
            max_verse,
        });
    }

    Ok(())
}
