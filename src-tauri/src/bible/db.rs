use std::fs;
use std::path::Path;

use rusqlite::{params, Connection, OptionalExtension};
use serde::{Deserialize, Serialize};
use thiserror::Error;

use super::canon::{BookInfo, BOOKS};
use super::parser::{parse_query, ParsedReference, QueryParseOutcome};

pub const DEFAULT_TRANSLATION: &str = "KJV";

#[derive(Debug, Error)]
pub enum DbError {
    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Database seed error: {0}")]
    Seed(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct VerseRecord {
    pub id: i64,
    pub translation: String,
    pub book_id: u8,
    pub book_name: String,
    pub chapter: u16,
    pub verse: u16,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum SearchMode {
    Reference,
    FullText,
    InvalidReference,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SearchResponse {
    pub query: String,
    pub mode: SearchMode,
    pub parsed_ref: Option<ParsedReference>,
    pub book_candidates: Vec<BookInfo>,
    pub reference_count: usize,
    pub verses: Vec<VerseRecord>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeedReport {
    pub translation: String,
    pub inserted: usize,
    pub total_verses: usize,
    pub already_seeded: bool,
}

#[derive(Debug, Deserialize)]
struct KjvBookJson {
    #[allow(dead_code)]
    abbrev: Option<String>,
    name: String,
    chapters: Vec<Vec<String>>,
}

pub struct BibleDb {
    conn: Connection,
}

impl BibleDb {
    pub fn open(path: &Path) -> Result<Self, DbError> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path)?;
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    pub fn open_in_memory() -> Result<Self, DbError> {
        let conn = Connection::open_in_memory()?;
        let db = Self { conn };
        db.init_schema()?;
        Ok(db)
    }

    pub fn init_schema(&self) -> Result<(), DbError> {
        self.conn.execute_batch(
            r#"
            CREATE TABLE IF NOT EXISTS verses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                translation TEXT NOT NULL,
                book_id INTEGER NOT NULL,
                book_name TEXT NOT NULL,
                chapter INTEGER NOT NULL,
                verse INTEGER NOT NULL,
                text TEXT NOT NULL,
                UNIQUE(translation, book_id, chapter, verse)
            );

            CREATE INDEX IF NOT EXISTS idx_verse_ref
                ON verses(translation, book_id, chapter, verse);

            CREATE VIRTUAL TABLE IF NOT EXISTS verses_fts USING fts5(
                text,
                content='verses',
                content_rowid='id',
                tokenize='porter unicode61'
            );

            CREATE TRIGGER IF NOT EXISTS verses_ai AFTER INSERT ON verses BEGIN
                INSERT INTO verses_fts(rowid, text) VALUES (new.id, new.text);
            END;

            CREATE TRIGGER IF NOT EXISTS verses_ad AFTER DELETE ON verses BEGIN
                INSERT INTO verses_fts(verses_fts, rowid, text) VALUES('delete', old.id, old.text);
            END;

            CREATE TRIGGER IF NOT EXISTS verses_au AFTER UPDATE ON verses BEGIN
                INSERT INTO verses_fts(verses_fts, rowid, text) VALUES('delete', old.id, old.text);
                INSERT INTO verses_fts(rowid, text) VALUES (new.id, new.text);
            END;

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS verse_translations (
                verse_id INTEGER NOT NULL,
                lang TEXT NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY (verse_id, lang)
            );
            "#,
        )?;
        Ok(())
    }

    pub fn verse_count(&self, translation: &str) -> Result<usize, DbError> {
        let count: i64 = self.conn.query_row(
            "SELECT COUNT(*) FROM verses WHERE translation = ?1",
            params![translation],
            |row| row.get(0),
        )?;
        Ok(count as usize)
    }

    /// Query each book's valid chapter count and max verse per chapter from SQLite.
    pub fn load_verse_bounds(
        &self,
        translation: &str,
    ) -> Result<std::collections::HashMap<u8, Vec<u16>>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT book_id, chapter, MAX(verse)
             FROM verses
             WHERE translation = ?1
             GROUP BY book_id, chapter
             ORDER BY book_id ASC, chapter ASC",
        )?;

        let rows = stmt.query_map(params![translation], |row| {
            Ok((
                row.get::<_, u8>(0)?,
                row.get::<_, u16>(1)?,
                row.get::<_, u16>(2)?,
            ))
        })?;

        let mut map: std::collections::HashMap<u8, Vec<u16>> = std::collections::HashMap::new();
        for row in rows {
            let (book_id, chapter, max_verse) = row?;
            if chapter == 0 {
                continue;
            }
            let entry = map.entry(book_id).or_default();
            let idx = (chapter - 1) as usize;
            if entry.len() <= idx {
                entry.resize(idx + 1, 0);
            }
            entry[idx] = max_verse;
        }
        Ok(map)
    }

    /// Idempotently seed a translation from a KJV-format JSON file.
    pub fn seed_from_kjv_file(
        &mut self,
        translation: &str,
        path: &Path,
    ) -> Result<SeedReport, DbError> {
        let raw = fs::read_to_string(path)?;
        self.seed_from_kjv_json_str(translation, &raw)
    }

    /// Idempotently seed a translation from a KJV-format JSON string.
    pub fn seed_from_kjv_json_str(
        &mut self,
        translation: &str,
        raw_json: &str,
    ) -> Result<SeedReport, DbError> {
        let cleaned = raw_json.trim_start_matches('\u{FEFF}');
        let books: Vec<KjvBookJson> = serde_json::from_str(cleaned)?;
        if books.is_empty() {
            return Err(DbError::Seed("Seed JSON contains no books".to_string()));
        }

        let expected_total: usize = books
            .iter()
            .map(|b| b.chapters.iter().map(|c| c.len()).sum::<usize>())
            .sum();

        let existing = self.verse_count(translation)?;
        if existing >= expected_total && existing > 0 {
            return Ok(SeedReport {
                translation: translation.to_string(),
                inserted: 0,
                total_verses: existing,
                already_seeded: true,
            });
        }

        let tx = self.conn.transaction()?;
        let mut inserted = 0usize;
        {
            let mut stmt = tx.prepare(
                "INSERT OR IGNORE INTO verses (translation, book_id, book_name, chapter, verse, text)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;

            for (book_idx, book) in books.iter().enumerate() {
                let book_id = (book_idx + 1) as u8;
                let canonical_name = BOOKS
                    .get(book_idx)
                    .map(|meta| meta.name)
                    .unwrap_or(book.name.as_str());

                for (chap_idx, chapter_verses) in book.chapters.iter().enumerate() {
                    let chapter_num = (chap_idx + 1) as u16;
                    for (verse_idx, text) in chapter_verses.iter().enumerate() {
                        let verse_num = (verse_idx + 1) as u16;
                        let rows = stmt.execute(params![
                            translation,
                            book_id,
                            canonical_name,
                            chapter_num,
                            verse_num,
                            text.trim(),
                        ])?;
                        inserted += rows;
                    }
                }
            }
        }
        tx.commit()?;

        let total_verses = self.verse_count(translation)?;
        Ok(SeedReport {
            translation: translation.to_string(),
            inserted,
            total_verses,
            already_seeded: inserted == 0,
        })
    }

    /// Insert a single verse (useful for tests or custom imports).
    pub fn insert_verse(
        &self,
        translation: &str,
        book_id: u8,
        book_name: &str,
        chapter: u16,
        verse: u16,
        text: &str,
    ) -> Result<(), DbError> {
        self.conn.execute(
            "INSERT OR IGNORE INTO verses (translation, book_id, book_name, chapter, verse, text)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![translation, book_id, book_name, chapter, verse, text],
        )?;
        Ok(())
    }

    pub fn search(
        &self,
        translation: &str,
        query: &str,
        limit: usize,
    ) -> Result<SearchResponse, DbError> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(SearchResponse {
                query: String::new(),
                mode: SearchMode::FullText,
                parsed_ref: None,
                book_candidates: Vec::new(),
                reference_count: 0,
                verses: Vec::new(),
                error: None,
            });
        }

        match parse_query(trimmed) {
            Ok(QueryParseOutcome::Reference { parsed, candidates }) => {
                let mut verses = self.get_verses_by_ref(translation, &parsed)?;
                let reference_count = verses.len();

                // For book-only queries (e.g., "Mark", "Job", "Romans"), keep canonical
                // reference verses pinned at the top and append any deduplicated FTS5 word hits.
                if parsed.book_only {
                    if let Ok(fts_hits) = self.search_fts(translation, trimmed, 15) {
                        for hit in fts_hits {
                            if !verses.iter().any(|existing| existing.id == hit.id) {
                                verses.push(hit);
                            }
                        }
                    }
                }

                Ok(SearchResponse {
                    query: trimmed.to_string(),
                    mode: SearchMode::Reference,
                    parsed_ref: Some(parsed),
                    book_candidates: candidates,
                    reference_count,
                    verses,
                    error: None,
                })
            }
            Ok(QueryParseOutcome::FullText(fts_query)) => {
                let verses = self.search_fts(translation, &fts_query, limit)?;
                Ok(SearchResponse {
                    query: trimmed.to_string(),
                    mode: SearchMode::FullText,
                    parsed_ref: None,
                    book_candidates: Vec::new(),
                    reference_count: 0,
                    verses,
                    error: None,
                })
            }
            Err(err) => Ok(SearchResponse {
                query: trimmed.to_string(),
                mode: SearchMode::InvalidReference,
                parsed_ref: None,
                book_candidates: Vec::new(),
                reference_count: 0,
                verses: Vec::new(),
                error: Some(err.to_string()),
            }),
        }
    }

    pub fn get_verses_by_ref(
        &self,
        translation: &str,
        parsed: &ParsedReference,
    ) -> Result<Vec<VerseRecord>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT id, translation, book_id, book_name, chapter, verse, text
             FROM verses
             WHERE translation = ?1
               AND book_id = ?2
               AND chapter = ?3
               AND verse BETWEEN ?4 AND ?5
             ORDER BY verse ASC",
        )?;

        let rows = stmt.query_map(
            params![
                translation,
                parsed.book_id,
                parsed.chapter,
                parsed.verse_start,
                parsed.verse_end
            ],
            map_verse_row,
        )?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn get_single_verse(
        &self,
        translation: &str,
        book_id: u8,
        chapter: u16,
        verse: u16,
    ) -> Result<Option<VerseRecord>, DbError> {
        self.conn
            .query_row(
                "SELECT id, translation, book_id, book_name, chapter, verse, text
                 FROM verses
                 WHERE translation = ?1
                   AND book_id = ?2
                   AND chapter = ?3
                   AND verse = ?4",
                params![translation, book_id, chapter, verse],
                map_verse_row,
            )
            .optional()
            .map_err(DbError::from)
    }

    /// Step forward (delta > 0) or backward (delta < 0) in canonical Bible order.
    pub fn step_verse(
        &self,
        translation: &str,
        book_id: u8,
        chapter: u16,
        verse: u16,
        delta: i32,
    ) -> Result<Option<VerseRecord>, DbError> {
        if delta == 0 {
            return self.get_single_verse(translation, book_id, chapter, verse);
        }

        let offset = (delta.unsigned_abs() - 1) as i64;
        if delta > 0 {
            self.conn
                .query_row(
                    "SELECT id, translation, book_id, book_name, chapter, verse, text
                     FROM verses
                     WHERE translation = ?1
                       AND (
                            book_id > ?2
                            OR (book_id = ?2 AND chapter > ?3)
                            OR (book_id = ?2 AND chapter = ?3 AND verse > ?4)
                       )
                     ORDER BY book_id ASC, chapter ASC, verse ASC
                     LIMIT 1 OFFSET ?5",
                    params![translation, book_id, chapter, verse, offset],
                    map_verse_row,
                )
                .optional()
                .map_err(DbError::from)
        } else {
            self.conn
                .query_row(
                    "SELECT id, translation, book_id, book_name, chapter, verse, text
                     FROM verses
                     WHERE translation = ?1
                       AND (
                            book_id < ?2
                            OR (book_id = ?2 AND chapter < ?3)
                            OR (book_id = ?2 AND chapter = ?3 AND verse < ?4)
                       )
                     ORDER BY book_id DESC, chapter DESC, verse DESC
                     LIMIT 1 OFFSET ?5",
                    params![translation, book_id, chapter, verse, offset],
                    map_verse_row,
                )
                .optional()
                .map_err(DbError::from)
        }
    }

    pub fn search_fts(
        &self,
        translation: &str,
        query: &str,
        limit: usize,
    ) -> Result<Vec<VerseRecord>, DbError> {
        let Some(fts_expr) = build_fts_query(query) else {
            return Ok(Vec::new());
        };

        let mut stmt = self.conn.prepare(
            "SELECT v.id, v.translation, v.book_id, v.book_name, v.chapter, v.verse, v.text
             FROM verses_fts f
             JOIN verses v ON v.id = f.rowid
             WHERE verses_fts MATCH ?1
               AND v.translation = ?2
             ORDER BY bm25(verses_fts) ASC, v.book_id ASC, v.chapter ASC, v.verse ASC
             LIMIT ?3",
        )?;

        let rows = stmt.query_map(
            params![fts_expr, translation, limit.clamp(1, 200) as i64],
            map_verse_row,
        )?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    /// Search `verses_fts` for a spoken quote using sanitized tokens (stripping FTS5 operators).
    /// Tries strict AND matching first, then falls back to BM25-ranked OR matching if needed.
    pub fn search_fts_quote(
        &self,
        translation: &str,
        tokens: &[String],
        limit: usize,
    ) -> Result<Vec<VerseRecord>, DbError> {
        let clean: Vec<String> = tokens
            .iter()
            .map(|t| {
                t.chars()
                    .filter(|c| c.is_ascii_alphanumeric())
                    .collect::<String>()
            })
            .filter(|t| t.len() >= 2)
            .collect();

        if clean.is_empty() {
            return Ok(Vec::new());
        }

        let and_expr = clean
            .iter()
            .map(|t| format!("\"{t}\""))
            .collect::<Vec<_>>()
            .join(" AND ");

        let strict_hits = self.run_fts_expr(translation, &and_expr, limit)?;
        if !strict_hits.is_empty() {
            return Ok(strict_hits);
        }

        // Fallback: require top BM25 hit across OR terms only when at least 3 distinct tokens appear.
        if clean.len() >= 4 {
            let or_expr = clean
                .iter()
                .map(|t| format!("\"{t}\""))
                .collect::<Vec<_>>()
                .join(" OR ");
            let candidates = self.run_fts_expr(translation, &or_expr, limit * 3)?;
            let filtered: Vec<VerseRecord> = candidates
                .into_iter()
                .filter(|v| {
                    let lower = v.text.to_ascii_lowercase();
                    let hits = clean.iter().filter(|tok| lower.contains(tok.as_str())).count();
                    hits >= 3
                })
                .take(limit)
                .collect();
            return Ok(filtered);
        }

        Ok(Vec::new())
    }

    fn run_fts_expr(
        &self,
        translation: &str,
        fts_expr: &str,
        limit: usize,
    ) -> Result<Vec<VerseRecord>, DbError> {
        let mut stmt = self.conn.prepare(
            "SELECT v.id, v.translation, v.book_id, v.book_name, v.chapter, v.verse, v.text
             FROM verses_fts f
             JOIN verses v ON v.id = f.rowid
             WHERE verses_fts MATCH ?1
               AND v.translation = ?2
             ORDER BY bm25(verses_fts) ASC, v.book_id ASC, v.chapter ASC, v.verse ASC
             LIMIT ?3",
        )?;

        let rows = stmt.query_map(
            params![fts_expr, translation, limit.clamp(1, 50) as i64],
            map_verse_row,
        )?;

        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn get_setting(&self, key: &str) -> Result<Option<String>, DbError> {
        self.conn
            .query_row(
                "SELECT value FROM app_settings WHERE key = ?1",
                params![key],
                |row| row.get(0),
            )
            .optional()
            .map_err(DbError::from)
    }

    pub fn set_setting(&self, key: &str, value: &str) -> Result<(), DbError> {
        self.conn.execute(
            "INSERT INTO app_settings (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn get_cached_translations(
        &self,
        verse_ids: &[i64],
        lang: &str,
    ) -> Result<std::collections::HashMap<i64, String>, DbError> {
        let mut map = std::collections::HashMap::new();
        if verse_ids.is_empty() || lang.is_empty() || lang == "en" {
            return Ok(map);
        }
        let mut stmt = self.conn.prepare(
            "SELECT text FROM verse_translations WHERE verse_id = ?1 AND lang = ?2",
        )?;
        for &id in verse_ids {
            if let Some(text) = stmt
                .query_row(params![id, lang], |row| row.get::<_, String>(0))
                .optional()?
            {
                map.insert(id, text);
            }
        }
        Ok(map)
    }

    pub fn save_cached_translations(
        &mut self,
        lang: &str,
        entries: &[(i64, String)],
    ) -> Result<(), DbError> {
        if entries.is_empty() || lang.is_empty() || lang == "en" {
            return Ok(());
        }
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO verse_translations (verse_id, lang, text)
                 VALUES (?1, ?2, ?3)
                 ON CONFLICT(verse_id, lang) DO UPDATE SET text = excluded.text",
            )?;
            for (verse_id, text) in entries {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    stmt.execute(params![verse_id, lang, trimmed])?;
                }
            }
        }
        tx.commit()?;
        Ok(())
    }
}

fn map_verse_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<VerseRecord> {
    Ok(VerseRecord {
        id: row.get(0)?,
        translation: row.get(1)?,
        book_id: row.get(2)?,
        book_name: row.get(3)?,
        chapter: row.get(4)?,
        verse: row.get(5)?,
        text: row.get(6)?,
    })
}

/// Sanitize arbitrary user text into a safe FTS5 MATCH expression with prefix matching on the
/// final token so live typing yields responsive results without syntax errors.
fn build_fts_query(raw: &str) -> Option<String> {
    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric() && c != '\'')
        .map(|tok| tok.trim_matches('\''))
        .filter(|tok| !tok.is_empty())
        .map(|tok| tok.replace('"', ""))
        .collect();

    if tokens.is_empty() {
        return None;
    }

    let last_idx = tokens.len() - 1;
    let terms: Vec<String> = tokens
        .into_iter()
        .enumerate()
        .map(|(i, tok)| {
            if i == last_idx && tok.len() >= 2 && !tok.contains('\'') {
                format!("\"{}\"*", tok)
            } else {
                format!("\"{}\"", tok)
            }
        })
        .collect();

    Some(terms.join(" AND "))
}
