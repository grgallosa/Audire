use serde::{Deserialize, Serialize};

/// Canonical 66-book Bible metadata and KJV chapter verse counts.
/// Used for deterministic reference parsing, quick-picker bounds, and strict validation.

#[derive(Debug, Clone, Copy)]
pub struct BookMeta {
    pub id: u8,
    pub name: &'static str,
    /// Lowercase compact aliases (spaces stripped) for deterministic shorthand matching.
    pub aliases: &'static [&'static str],
    /// Exact verse count for each chapter (1-indexed via chapter - 1).
    pub chapter_verses: &'static [u16],
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BookInfo {
    pub id: u8,
    pub name: String,
    pub chapter_count: u16,
    pub chapter_verses: Vec<u16>,
}

impl BookMeta {
    pub fn chapter_count(&self) -> u16 {
        self.chapter_verses.len() as u16
    }

    pub fn verse_count(&self, chapter: u16) -> Option<u16> {
        if chapter == 0 {
            return None;
        }
        self.chapter_verses.get((chapter - 1) as usize).copied()
    }

    pub fn to_info(&self) -> BookInfo {
        BookInfo {
            id: self.id,
            name: self.name.to_string(),
            chapter_count: self.chapter_count(),
            chapter_verses: self.chapter_verses.to_vec(),
        }
    }
}

pub const BOOKS: &[BookMeta] = &[
    BookMeta {
        id: 1,
        name: "Genesis",
        aliases: &["gen", "ge", "gn"],
        chapter_verses: &[31, 25, 24, 26, 32, 22, 24, 22, 29, 32, 32, 20, 18, 24, 21, 16, 27, 33, 38, 18, 34, 24, 20, 67, 34, 35, 46, 22, 35, 43, 55, 32, 20, 31, 29, 43, 36, 30, 23, 23, 57, 38, 34, 34, 28, 34, 31, 22, 33, 26],
    },
    BookMeta {
        id: 2,
        name: "Exodus",
        aliases: &["exo", "ex", "exod"],
        chapter_verses: &[22, 25, 22, 31, 23, 30, 25, 32, 35, 29, 10, 51, 22, 31, 27, 36, 16, 27, 25, 26, 36, 31, 33, 18, 40, 37, 21, 43, 46, 38, 18, 35, 23, 35, 35, 38, 29, 31, 43, 38],
    },
    BookMeta {
        id: 3,
        name: "Leviticus",
        aliases: &["lev", "le", "lv"],
        chapter_verses: &[17, 16, 17, 35, 19, 30, 38, 36, 24, 20, 47, 8, 59, 57, 33, 34, 16, 30, 37, 27, 24, 33, 44, 23, 55, 46, 34],
    },
    BookMeta {
        id: 4,
        name: "Numbers",
        aliases: &["num", "nu", "nm", "nb"],
        chapter_verses: &[54, 34, 51, 49, 31, 27, 89, 26, 23, 36, 35, 16, 33, 45, 41, 50, 13, 32, 22, 29, 35, 41, 30, 25, 18, 65, 23, 31, 40, 16, 54, 42, 56, 29, 34, 13],
    },
    BookMeta {
        id: 5,
        name: "Deuteronomy",
        aliases: &["deut", "deu", "dt", "de"],
        chapter_verses: &[46, 37, 29, 49, 33, 25, 26, 20, 29, 22, 32, 32, 18, 29, 23, 22, 20, 22, 21, 20, 23, 30, 25, 22, 19, 19, 26, 68, 29, 20, 30, 52, 29, 12],
    },
    BookMeta {
        id: 6,
        name: "Joshua",
        aliases: &["josh", "jos", "jsh"],
        chapter_verses: &[18, 24, 17, 24, 15, 27, 26, 35, 27, 43, 23, 24, 33, 15, 63, 10, 18, 28, 51, 9, 45, 34, 16, 33],
    },
    BookMeta {
        id: 7,
        name: "Judges",
        aliases: &["judg", "jdg", "jg", "jdgs"],
        chapter_verses: &[36, 23, 31, 24, 31, 40, 25, 35, 57, 18, 40, 15, 25, 20, 20, 31, 13, 31, 30, 48, 25],
    },
    BookMeta {
        id: 8,
        name: "Ruth",
        aliases: &["ruth", "rth", "ru"],
        chapter_verses: &[22, 23, 18, 22],
    },
    BookMeta {
        id: 9,
        name: "1 Samuel",
        aliases: &["1sam", "1sa", "1sm", "1s"],
        chapter_verses: &[28, 36, 21, 22, 12, 21, 17, 22, 27, 27, 15, 25, 23, 52, 35, 23, 58, 30, 24, 42, 15, 23, 29, 22, 44, 25, 12, 25, 11, 31, 13],
    },
    BookMeta {
        id: 10,
        name: "2 Samuel",
        aliases: &["2sam", "2sa", "2sm", "2s"],
        chapter_verses: &[27, 32, 39, 12, 25, 23, 29, 18, 13, 19, 27, 31, 39, 33, 37, 23, 29, 33, 43, 26, 22, 51, 39, 25],
    },
    BookMeta {
        id: 11,
        name: "1 Kings",
        aliases: &["1kgs", "1ki", "1kg", "1k", "1kin"],
        chapter_verses: &[53, 46, 28, 34, 18, 38, 51, 66, 28, 29, 43, 33, 34, 31, 34, 34, 24, 46, 21, 43, 29, 53],
    },
    BookMeta {
        id: 12,
        name: "2 Kings",
        aliases: &["2kgs", "2ki", "2kg", "2k", "2kin"],
        chapter_verses: &[18, 25, 27, 44, 27, 33, 20, 29, 37, 36, 21, 21, 25, 29, 38, 20, 41, 37, 37, 21, 26, 20, 37, 20, 30],
    },
    BookMeta {
        id: 13,
        name: "1 Chronicles",
        aliases: &["1chr", "1ch", "1chron"],
        chapter_verses: &[54, 55, 24, 43, 26, 81, 40, 40, 44, 14, 47, 40, 14, 17, 29, 43, 27, 17, 19, 8, 30, 19, 32, 31, 31, 32, 34, 21, 30],
    },
    BookMeta {
        id: 14,
        name: "2 Chronicles",
        aliases: &["2chr", "2ch", "2chron"],
        chapter_verses: &[17, 18, 17, 22, 14, 42, 22, 18, 31, 19, 23, 16, 22, 15, 19, 14, 19, 34, 11, 37, 20, 12, 21, 27, 28, 23, 9, 27, 36, 27, 21, 33, 25, 33, 27, 23],
    },
    BookMeta {
        id: 15,
        name: "Ezra",
        aliases: &["ezr", "ez"],
        chapter_verses: &[11, 70, 13, 24, 17, 22, 28, 36, 15, 44],
    },
    BookMeta {
        id: 16,
        name: "Nehemiah",
        aliases: &["neh", "ne"],
        chapter_verses: &[11, 20, 32, 23, 19, 19, 73, 18, 38, 39, 36, 47, 31],
    },
    BookMeta {
        id: 17,
        name: "Esther",
        aliases: &["est", "esth", "es"],
        chapter_verses: &[22, 23, 15, 17, 14, 14, 10, 17, 32, 3],
    },
    BookMeta {
        id: 18,
        name: "Job",
        aliases: &["job", "jb"],
        chapter_verses: &[22, 13, 26, 21, 27, 30, 21, 22, 35, 22, 20, 25, 28, 22, 35, 22, 16, 21, 29, 29, 34, 30, 17, 25, 6, 14, 23, 28, 25, 31, 40, 22, 33, 37, 16, 33, 24, 41, 30, 24, 34, 17],
    },
    BookMeta {
        id: 19,
        name: "Psalms",
        aliases: &["ps", "psa", "pslm", "psm", "pss", "psalm", "psalms"],
        chapter_verses: &[6, 12, 8, 8, 12, 10, 17, 9, 20, 18, 7, 8, 6, 7, 5, 11, 15, 50, 14, 9, 13, 31, 6, 10, 22, 12, 14, 9, 11, 12, 24, 11, 22, 22, 28, 12, 40, 22, 13, 17, 13, 11, 5, 26, 17, 11, 9, 14, 20, 23, 19, 9, 6, 7, 23, 13, 11, 11, 17, 12, 8, 12, 11, 10, 13, 20, 7, 35, 36, 5, 24, 20, 28, 23, 10, 12, 20, 72, 13, 19, 16, 8, 18, 12, 13, 17, 7, 18, 52, 17, 16, 15, 5, 23, 11, 13, 12, 9, 9, 5, 8, 28, 22, 35, 45, 48, 43, 13, 31, 7, 10, 10, 9, 8, 18, 19, 2, 29, 176, 7, 8, 9, 4, 8, 5, 6, 5, 6, 8, 8, 3, 18, 3, 3, 21, 26, 9, 8, 24, 13, 10, 7, 12, 15, 21, 10, 20, 14, 9, 6],
    },
    BookMeta {
        id: 20,
        name: "Proverbs",
        aliases: &["prov", "pro", "prv", "pr"],
        chapter_verses: &[33, 22, 35, 27, 23, 35, 27, 36, 18, 32, 31, 28, 25, 35, 33, 33, 28, 24, 29, 30, 31, 29, 35, 34, 28, 28, 27, 28, 27, 33, 31],
    },
    BookMeta {
        id: 21,
        name: "Ecclesiastes",
        aliases: &["eccl", "ecc", "eccles", "ec", "qoh"],
        chapter_verses: &[18, 26, 22, 16, 20, 12, 29, 17, 18, 20, 10, 14],
    },
    BookMeta {
        id: 22,
        name: "Song of Solomon",
        aliases: &["sng", "song", "sos", "sol", "cant", "canticles", "songofsongs", "songofsolomon"],
        chapter_verses: &[17, 17, 11, 16, 16, 13, 13, 14],
    },
    BookMeta {
        id: 23,
        name: "Isaiah",
        aliases: &["isa", "is"],
        chapter_verses: &[31, 22, 26, 6, 30, 13, 25, 22, 21, 34, 16, 6, 22, 32, 9, 14, 14, 7, 25, 6, 17, 25, 18, 23, 12, 21, 13, 29, 24, 33, 9, 20, 24, 17, 10, 22, 38, 22, 8, 31, 29, 25, 28, 28, 25, 13, 15, 22, 26, 11, 23, 15, 12, 17, 13, 12, 21, 14, 21, 22, 11, 12, 19, 12, 25, 24],
    },
    BookMeta {
        id: 24,
        name: "Jeremiah",
        aliases: &["jer", "je", "jr"],
        chapter_verses: &[19, 37, 25, 31, 31, 30, 34, 22, 26, 25, 23, 17, 27, 22, 21, 21, 27, 23, 15, 18, 14, 30, 40, 10, 38, 24, 22, 17, 32, 24, 40, 44, 26, 22, 19, 32, 21, 28, 18, 16, 18, 22, 13, 30, 5, 28, 7, 47, 39, 46, 64, 34],
    },
    BookMeta {
        id: 25,
        name: "Lamentations",
        aliases: &["lam", "la"],
        chapter_verses: &[22, 22, 66, 22, 22],
    },
    BookMeta {
        id: 26,
        name: "Ezekiel",
        aliases: &["ezek", "eze", "ezk"],
        chapter_verses: &[28, 10, 27, 17, 17, 14, 27, 18, 11, 22, 25, 28, 23, 23, 8, 63, 24, 32, 14, 49, 32, 31, 49, 27, 17, 21, 36, 26, 21, 26, 18, 32, 33, 31, 15, 38, 28, 23, 29, 49, 26, 20, 27, 31, 25, 24, 23, 35],
    },
    BookMeta {
        id: 27,
        name: "Daniel",
        aliases: &["dan", "da", "dn"],
        chapter_verses: &[21, 49, 30, 37, 31, 28, 28, 27, 27, 21, 45, 13],
    },
    BookMeta {
        id: 28,
        name: "Hosea",
        aliases: &["hos", "ho"],
        chapter_verses: &[11, 23, 5, 19, 15, 11, 16, 14, 17, 15, 12, 14, 16, 9],
    },
    BookMeta {
        id: 29,
        name: "Joel",
        aliases: &["joel", "joe", "jl"],
        chapter_verses: &[20, 32, 21],
    },
    BookMeta {
        id: 30,
        name: "Amos",
        aliases: &["amos", "amo", "am"],
        chapter_verses: &[15, 16, 15, 13, 27, 14, 17, 14, 15],
    },
    BookMeta {
        id: 31,
        name: "Obadiah",
        aliases: &["obad", "oba", "ob"],
        chapter_verses: &[21],
    },
    BookMeta {
        id: 32,
        name: "Jonah",
        aliases: &["jon", "jnh"],
        chapter_verses: &[17, 10, 10, 11],
    },
    BookMeta {
        id: 33,
        name: "Micah",
        aliases: &["mic", "mc"],
        chapter_verses: &[16, 13, 12, 13, 15, 16, 20],
    },
    BookMeta {
        id: 34,
        name: "Nahum",
        aliases: &["nah", "nam", "na"],
        chapter_verses: &[15, 13, 19],
    },
    BookMeta {
        id: 35,
        name: "Habakkuk",
        aliases: &["hab", "hb"],
        chapter_verses: &[17, 20, 19],
    },
    BookMeta {
        id: 36,
        name: "Zephaniah",
        aliases: &["zeph", "zep", "zp"],
        chapter_verses: &[18, 15, 20],
    },
    BookMeta {
        id: 37,
        name: "Haggai",
        aliases: &["hag", "hg"],
        chapter_verses: &[15, 23],
    },
    BookMeta {
        id: 38,
        name: "Zechariah",
        aliases: &["zech", "zec", "zc"],
        chapter_verses: &[21, 13, 10, 14, 11, 15, 14, 23, 17, 12, 17, 14, 9, 21],
    },
    BookMeta {
        id: 39,
        name: "Malachi",
        aliases: &["mal", "ml"],
        chapter_verses: &[14, 17, 18, 6],
    },
    BookMeta {
        id: 40,
        name: "Matthew",
        aliases: &["matt", "mat", "mt"],
        chapter_verses: &[25, 23, 17, 25, 48, 34, 29, 34, 38, 42, 30, 50, 58, 36, 39, 28, 27, 35, 30, 34, 46, 46, 39, 51, 46, 75, 66, 20],
    },
    BookMeta {
        id: 41,
        name: "Mark",
        aliases: &["mark", "mrk", "mar", "mk", "mr"],
        chapter_verses: &[45, 28, 35, 41, 43, 56, 37, 38, 50, 52, 33, 44, 37, 72, 47, 20],
    },
    BookMeta {
        id: 42,
        name: "Luke",
        aliases: &["luke", "luk", "lk"],
        chapter_verses: &[80, 52, 38, 44, 39, 49, 50, 56, 62, 42, 54, 59, 35, 35, 32, 31, 37, 43, 48, 47, 38, 71, 56, 53],
    },
    BookMeta {
        id: 43,
        name: "John",
        aliases: &["jn", "jhn", "joh", "john"],
        chapter_verses: &[51, 25, 36, 54, 47, 71, 53, 59, 41, 42, 57, 50, 38, 31, 27, 33, 26, 40, 42, 31, 25],
    },
    BookMeta {
        id: 44,
        name: "Acts",
        aliases: &["acts", "act", "ac"],
        chapter_verses: &[26, 47, 26, 37, 42, 15, 60, 40, 43, 48, 30, 25, 52, 28, 41, 40, 34, 28, 41, 38, 40, 30, 35, 27, 27, 32, 44, 31],
    },
    BookMeta {
        id: 45,
        name: "Romans",
        aliases: &["rom", "ro", "rm"],
        chapter_verses: &[32, 29, 31, 25, 21, 23, 25, 39, 33, 21, 36, 21, 14, 23, 33, 27],
    },
    BookMeta {
        id: 46,
        name: "1 Corinthians",
        aliases: &["1co", "1cor", "1corinthians"],
        chapter_verses: &[31, 16, 23, 21, 13, 20, 40, 13, 27, 33, 34, 31, 13, 40, 58, 24],
    },
    BookMeta {
        id: 47,
        name: "2 Corinthians",
        aliases: &["2co", "2cor", "2corinthians"],
        chapter_verses: &[24, 17, 18, 18, 21, 18, 16, 24, 15, 18, 33, 21, 14],
    },
    BookMeta {
        id: 48,
        name: "Galatians",
        aliases: &["gal", "ga"],
        chapter_verses: &[24, 21, 29, 31, 26, 18],
    },
    BookMeta {
        id: 49,
        name: "Ephesians",
        aliases: &["eph", "ephes"],
        chapter_verses: &[23, 22, 21, 32, 33, 24],
    },
    BookMeta {
        id: 50,
        name: "Philippians",
        aliases: &["phil", "php", "pp"],
        chapter_verses: &[30, 30, 21, 23],
    },
    BookMeta {
        id: 51,
        name: "Colossians",
        aliases: &["col", "co"],
        chapter_verses: &[29, 23, 25, 18],
    },
    BookMeta {
        id: 52,
        name: "1 Thessalonians",
        aliases: &["1th", "1thess", "1thes", "1thessalonians"],
        chapter_verses: &[10, 20, 13, 18, 28],
    },
    BookMeta {
        id: 53,
        name: "2 Thessalonians",
        aliases: &["2th", "2thess", "2thes", "2thessalonians"],
        chapter_verses: &[12, 17, 18],
    },
    BookMeta {
        id: 54,
        name: "1 Timothy",
        aliases: &["1ti", "1tim", "1tm", "1timothy"],
        chapter_verses: &[20, 15, 16, 16, 25, 21],
    },
    BookMeta {
        id: 55,
        name: "2 Timothy",
        aliases: &["2ti", "2tim", "2tm", "2timothy"],
        chapter_verses: &[18, 26, 17, 22],
    },
    BookMeta {
        id: 56,
        name: "Titus",
        aliases: &["tit", "ti", "titus"],
        chapter_verses: &[16, 15, 15],
    },
    BookMeta {
        id: 57,
        name: "Philemon",
        aliases: &["phm", "phlm", "phile", "philemon"],
        chapter_verses: &[25],
    },
    BookMeta {
        id: 58,
        name: "Hebrews",
        aliases: &["heb", "he"],
        chapter_verses: &[14, 18, 19, 16, 14, 20, 28, 13, 28, 39, 40, 29, 25],
    },
    BookMeta {
        id: 59,
        name: "James",
        aliases: &["jas", "jam", "jm", "james"],
        chapter_verses: &[27, 26, 18, 17, 20],
    },
    BookMeta {
        id: 60,
        name: "1 Peter",
        aliases: &["1pe", "1pet", "1pt", "1p", "1peter"],
        chapter_verses: &[25, 25, 22, 19, 14],
    },
    BookMeta {
        id: 61,
        name: "2 Peter",
        aliases: &["2pe", "2pet", "2pt", "2p", "2peter"],
        chapter_verses: &[21, 22, 18],
    },
    BookMeta {
        id: 62,
        name: "1 John",
        aliases: &["1jn", "1jhn", "1jo", "1john"],
        chapter_verses: &[10, 29, 24, 21, 21],
    },
    BookMeta {
        id: 63,
        name: "2 John",
        aliases: &["2jn", "2jhn", "2jo", "2john"],
        chapter_verses: &[13],
    },
    BookMeta {
        id: 64,
        name: "3 John",
        aliases: &["3jn", "3jhn", "3jo", "3john"],
        chapter_verses: &[14],
    },
    BookMeta {
        id: 65,
        name: "Jude",
        aliases: &["jude", "jud", "jd"],
        chapter_verses: &[25],
    },
    BookMeta {
        id: 66,
        name: "Revelation",
        aliases: &["rev", "re", "rv", "revelations", "apoc"],
        chapter_verses: &[20, 29, 22, 11, 14, 17, 17, 13, 21, 11, 19, 17, 18, 20, 8, 21, 18, 24, 21, 15, 27, 21],
    },
];

pub fn book_by_id(id: u8) -> Option<&'static BookMeta> {
    if id == 0 || (id as usize) > BOOKS.len() {
        return None;
    }
    Some(&BOOKS[(id - 1) as usize])
}

pub fn all_books_info() -> Vec<BookInfo> {
    BOOKS.iter().map(BookMeta::to_info).collect()
}

/// Normalize a book prefix into a compact lowercase alphanumeric key.
/// Handles extra spaces, dots, dashes, and leading 1/2/3 or I/II/III or First/Second/Third.
pub fn normalize_book_key(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .to_ascii_lowercase()
        .chars()
        .map(|c| if matches!(c, '.' | '_' | '-' | '\u{2013}' | '\u{2014}') { ' ' } else { c })
        .collect();

    let mut parts: Vec<&str> = cleaned.split_whitespace().collect();
    if parts.is_empty() {
        return String::new();
    }

    // Normalize leading ordinal words / Roman numerals to canonical digits 1/2/3.
    if parts.len() >= 2 {
        match parts[0] {
            "first" | "1st" | "i" => parts[0] = "1",
            "second" | "2nd" | "ii" => parts[0] = "2",
            "third" | "3rd" | "iii" => parts[0] = "3",
            _ => {}
        }
    }

    parts
        .concat()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

fn canonical_compact(book: &BookMeta) -> String {
    book.name
        .to_ascii_lowercase()
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect()
}

/// Return all matching canonical book candidates in deterministic priority order:
/// 1. Exact canonical name or explicit alias match
/// 2. Canonical name prefix match (handles ambiguous prefixes like "ju", "ph", "1c")
/// 3. Alias prefix match (handles shorthand prefixes like "jn" -> John, Jonah, 1-3 John)
pub fn find_book_candidates(raw: &str) -> Vec<&'static BookMeta> {
    let key = normalize_book_key(raw);
    if key.len() < 2 {
        return Vec::new();
    }

    let mut out: Vec<&'static BookMeta> = Vec::new();
    fn push_unique(out: &mut Vec<&'static BookMeta>, book: &'static BookMeta) {
        if !out.iter().any(|existing| existing.id == book.id) {
            out.push(book);
        }
    }

    // Pass 1: exact match against canonical compact name or explicit alias.
    for book in BOOKS {
        if key == canonical_compact(book) || book.aliases.contains(&key.as_str()) {
            push_unique(&mut out, book);
        }
    }

    // Pass 2: prefix match against canonical compact name (e.g. "ju" -> Judges, Jude; "ph" -> Philippians, Philemon).
    for book in BOOKS {
        if canonical_compact(book).starts_with(&key) {
            push_unique(&mut out, book);
        }
    }

    // Pass 3: prefix match against aliases (e.g. "jn" -> Jonah via "jnh", "phl" -> Philemon via "phlm").
    for book in BOOKS {
        if book.aliases.iter().any(|alias| alias.starts_with(&key)) {
            push_unique(&mut out, book);
        }
    }

    // Pass 4: for unnumbered shorthand like "jn" or "cor", include matching numbered epistles
    // as secondary candidates (e.g. "jn" -> [John, Jonah, 1 John, 2 John, 3 John]).
    let starts_with_num = key.as_bytes()[0].is_ascii_digit();
    if !starts_with_num && !out.is_empty() {
        for book in BOOKS {
            let compact = canonical_compact(book);
            if compact.as_bytes().first().is_some_and(|b| b.is_ascii_digit()) {
                let tail = &compact[1..];
                if tail.starts_with(&key)
                    || book
                        .aliases
                        .iter()
                        .any(|alias| alias.len() > 1 && alias[1..].starts_with(&key))
                {
                    push_unique(&mut out, book);
                }
            }
        }
    }

    out
}

/// Resolve a book name, shorthand alias, or prefix to its primary deterministic BookMeta.
pub fn resolve_book_prefix(raw: &str) -> Option<&'static BookMeta> {
    find_book_candidates(raw).into_iter().next()
}
