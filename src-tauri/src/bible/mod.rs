pub mod canon;
pub mod db;
pub mod parser;

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::db::{BibleDb, SearchMode, DEFAULT_TRANSLATION};
    use super::parser::{parse_query, ParseError, QueryParseOutcome};

    #[test]
    fn parses_compact_and_spaced_shorthand() {
        let jn316 = parse_query("jn316").expect("should parse jn316");
        match jn316 {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 43);
                assert_eq!(r.book_name, "John");
                assert_eq!(r.chapter, 3);
                assert_eq!(r.verse_start, 16);
                assert_eq!(r.verse_end, 16);
                assert!(!r.whole_chapter);
                assert!(!r.book_only);
            }
            other => panic!("expected reference, got {other:?}"),
        }

        let jhn_spaced = parse_query("jhn 3 16").expect("should parse jhn 3 16");
        match jhn_spaced {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 43);
                assert_eq!(r.chapter, 3);
                assert_eq!(r.verse_start, 16);
                assert_eq!(r.verse_end, 16);
            }
            other => panic!("expected reference, got {other:?}"),
        }

        let ps23 = parse_query("ps 23").expect("should parse ps 23");
        match ps23 {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 19);
                assert_eq!(r.book_name, "Psalms");
                assert_eq!(r.chapter, 23);
                assert_eq!(r.verse_start, 1);
                assert_eq!(r.verse_end, 6);
                assert!(r.whole_chapter);
            }
            other => panic!("expected reference, got {other:?}"),
        }

        let ps119105 = parse_query("ps119105").expect("should parse ps119105");
        match ps119105 {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 19);
                assert_eq!(r.chapter, 119);
                assert_eq!(r.verse_start, 105);
                assert_eq!(r.verse_end, 105);
            }
            other => panic!("expected reference, got {other:?}"),
        }
    }

    #[test]
    fn parses_dots_dashes_roman_numerals_and_extra_spaces() {
        let dotted = parse_query("  Jn.  3.16  ").expect("should parse Jn. 3.16");
        match dotted {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 43);
                assert_eq!(r.chapter, 3);
                assert_eq!(r.verse_start, 16);
                assert_eq!(r.verse_end, 16);
            }
            other => panic!("expected reference, got {other:?}"),
        }

        let en_dash = parse_query("1co 13:4\u{2013}7").expect("should parse en-dash range");
        match en_dash {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 46);
                assert_eq!(r.chapter, 13);
                assert_eq!(r.verse_start, 4);
                assert_eq!(r.verse_end, 7);
            }
            other => panic!("expected reference, got {other:?}"),
        }

        let roman1 = parse_query("I Cor 13:4-7").expect("should parse I Cor 13:4-7");
        match roman1 {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 46);
                assert_eq!(r.book_name, "1 Corinthians");
                assert_eq!(r.chapter, 13);
                assert_eq!(r.verse_start, 4);
                assert_eq!(r.verse_end, 7);
            }
            other => panic!("expected reference, got {other:?}"),
        }

        let roman2 = parse_query("II Tim. 3:16").expect("should parse II Tim. 3:16");
        match roman2 {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 55);
                assert_eq!(r.book_name, "2 Timothy");
                assert_eq!(r.chapter, 3);
                assert_eq!(r.verse_start, 16);
            }
            other => panic!("expected reference, got {other:?}"),
        }

        let roman3 = parse_query("III John 4").expect("should parse III John 4");
        match roman3 {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 64);
                assert_eq!(r.book_name, "3 John");
                assert_eq!(r.chapter, 1);
                assert_eq!(r.verse_start, 4);
            }
            other => panic!("expected reference, got {other:?}"),
        }

        let dotted_num = parse_query("1. Cor 13:4-7").expect("should parse 1. Cor 13:4-7");
        match dotted_num {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 46);
                assert_eq!(r.chapter, 13);
                assert_eq!(r.verse_start, 4);
                assert_eq!(r.verse_end, 7);
            }
            other => panic!("expected reference, got {other:?}"),
        }
    }

    #[test]
    fn parses_book_only_and_ambiguous_prefixes_deterministically() {
        let romans = parse_query("Romans").expect("should parse book-only Romans");
        match romans {
            QueryParseOutcome::Reference { parsed: r, candidates } => {
                assert_eq!(r.book_id, 45);
                assert_eq!(r.book_name, "Romans");
                assert_eq!(r.chapter, 1);
                assert_eq!(r.verse_start, 1);
                assert_eq!(r.verse_end, 32);
                assert!(r.whole_chapter);
                assert!(r.book_only);
                assert_eq!(candidates[0].name, "Romans");
            }
            other => panic!("expected reference, got {other:?}"),
        }

        let jude = parse_query("Jude").expect("should parse book-only Jude");
        match jude {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 65);
                assert_eq!(r.chapter, 1);
                assert_eq!(r.verse_end, 25);
                assert!(r.book_only);
            }
            other => panic!("expected reference, got {other:?}"),
        }

        // Ambiguous prefix "ju" -> Judges & Jude deterministically
        let ju = parse_query("ju").expect("should parse ambiguous prefix ju");
        match ju {
            QueryParseOutcome::Reference { parsed: r, candidates } => {
                let names: Vec<&str> = candidates.iter().map(|c| c.name.as_str()).collect();
                assert_eq!(names, vec!["Judges", "Jude"]);
                assert_eq!(r.book_name, "Judges");
            }
            other => panic!("expected reference, got {other:?}"),
        }

        // "ju 24" -> Judges only has 21 chapters, so deterministically resolves to Jude 1:24!
        let ju24 = parse_query("ju 24").expect("should resolve ju 24 to Jude 1:24");
        match ju24 {
            QueryParseOutcome::Reference { parsed: r, candidates } => {
                assert_eq!(r.book_id, 65);
                assert_eq!(r.book_name, "Jude");
                assert_eq!(r.chapter, 1);
                assert_eq!(r.verse_start, 24);
                assert_eq!(candidates[0].name, "Jude");
            }
            other => panic!("expected reference, got {other:?}"),
        }

        // Ambiguous prefix "ph" -> Philippians & Philemon deterministically
        let ph = parse_query("ph").expect("should parse ambiguous prefix ph");
        match ph {
            QueryParseOutcome::Reference { candidates, .. } => {
                let names: Vec<&str> = candidates.iter().map(|c| c.name.as_str()).collect();
                assert_eq!(names, vec!["Philippians", "Philemon"]);
            }
            other => panic!("expected reference, got {other:?}"),
        }

        // Ambiguous prefix "jn" -> John primary, plus Jonah and 1-3 John
        let jn = parse_query("jn").expect("should parse prefix jn");
        match jn {
            QueryParseOutcome::Reference { parsed: r, candidates } => {
                assert_eq!(r.book_name, "John");
                let names: Vec<&str> = candidates.iter().map(|c| c.name.as_str()).collect();
                assert_eq!(names[0], "John");
                assert!(names.contains(&"1 John"));
                assert!(names.contains(&"2 John"));
                assert!(names.contains(&"3 John"));
            }
            other => panic!("expected reference, got {other:?}"),
        }
    }

    #[test]
    fn parses_ranges_and_partial_book_prefixes() {
        let range = parse_query("1co 13:4-7").expect("should parse 1co 13:4-7");
        match range {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 46);
                assert_eq!(r.book_name, "1 Corinthians");
                assert_eq!(r.chapter, 13);
                assert_eq!(r.verse_start, 4);
                assert_eq!(r.verse_end, 7);
                assert_eq!(r.display_label(), "1 Corinthians 13:4-7");
            }
            other => panic!("expected reference, got {other:?}"),
        }

        let partial = parse_query("philip 4:13").expect("should parse partial prefix philip");
        match partial {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 50);
                assert_eq!(r.book_name, "Philippians");
                assert_eq!(r.chapter, 4);
                assert_eq!(r.verse_start, 13);
                assert_eq!(r.verse_end, 13);
            }
            other => panic!("expected reference, got {other:?}"),
        }

        let partial_numbered =
            parse_query("1 thess 5 16-18").expect("should parse 1 thess 5 16-18");
        match partial_numbered {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 52);
                assert_eq!(r.book_name, "1 Thessalonians");
                assert_eq!(r.chapter, 5);
                assert_eq!(r.verse_start, 16);
                assert_eq!(r.verse_end, 18);
            }
            other => panic!("expected reference, got {other:?}"),
        }

        let single_chap = parse_query("jude 24-25").expect("should parse single-chapter book Jude");
        match single_chap {
            QueryParseOutcome::Reference { parsed: r, .. } => {
                assert_eq!(r.book_id, 65);
                assert_eq!(r.chapter, 1);
                assert_eq!(r.verse_start, 24);
                assert_eq!(r.verse_end, 25);
            }
            other => panic!("expected reference, got {other:?}"),
        }
    }

    #[test]
    fn rejects_out_of_bounds_references() {
        let err = parse_query("John 3:99").expect_err("John 3:99 must be rejected");
        assert_eq!(
            err,
            ParseError::VerseOutOfRange {
                book: "John".to_string(),
                chapter: 3,
                verse: 99,
                max_verse: 36,
            }
        );

        let compact_err = parse_query("jn399").expect_err("jn399 must be rejected");
        assert_eq!(
            compact_err,
            ParseError::VerseOutOfRange {
                book: "John".to_string(),
                chapter: 3,
                verse: 99,
                max_verse: 36,
            }
        );

        let chap_err = parse_query("John 99").expect_err("John 99 must be rejected");
        assert_eq!(
            chap_err,
            ParseError::ChapterOutOfRange {
                book: "John".to_string(),
                chapter: 99,
                max_chapter: 21,
            }
        );

        let range_err = parse_query("1co 13:7-4").expect_err("reversed range must be rejected");
        assert_eq!(
            range_err,
            ParseError::InvalidRange {
                book: "1 Corinthians".to_string(),
                chapter: 13,
                start: 7,
                end: 4,
            }
        );

        let range_end_err = parse_query("1co 13:4-99").expect_err("1co 13:4-99 must be rejected");
        assert_eq!(
            range_end_err,
            ParseError::VerseOutOfRange {
                book: "1 Corinthians".to_string(),
                chapter: 13,
                verse: 99,
                max_verse: 13,
            }
        );
    }

    #[test]
    fn falls_back_to_fts_for_non_references_and_conversational_text() {
        for query in [
            "shepherd",
            "for god so loved the world",
            "talked to John for three minutes",
            "mark my words",
            "job well done",
            "in the beginning",
        ] {
            let outcome = parse_query(query).expect("non-reference should fall back cleanly");
            assert_eq!(
                outcome,
                QueryParseOutcome::FullText(query.to_string()),
                "failed for query: {query}"
            );
        }
    }

    #[test]
    fn sqlite_fts_fallback_and_reference_lookup_work_end_to_end() {
        let db = BibleDb::open_in_memory().expect("open in-memory db");
        db.insert_verse(
            DEFAULT_TRANSLATION,
            43,
            "John",
            3,
            16,
            "For God so loved the world, that he gave his only begotten Son, that whosoever believeth in him should not perish, but have everlasting life.",
        )
        .unwrap();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            43,
            "John",
            3,
            17,
            "For God sent not his Son into the world to condemn the world; but that the world through him might be saved.",
        )
        .unwrap();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            19,
            "Psalms",
            23,
            1,
            "The LORD is my shepherd; I shall not want.",
        )
        .unwrap();

        // Reference lookup via shorthand
        let res = db.search(DEFAULT_TRANSLATION, "jn316", 20).unwrap();
        assert_eq!(res.mode, SearchMode::Reference);
        assert_eq!(res.reference_count, 1);
        assert_eq!(res.verses.len(), 1);
        assert_eq!(res.verses[0].book_name, "John");
        assert_eq!(res.verses[0].verse, 16);

        // Invalid reference rejection
        let bad = db.search(DEFAULT_TRANSLATION, "John 3:99", 20).unwrap();
        assert_eq!(bad.mode, SearchMode::InvalidReference);
        assert!(bad.verses.is_empty());
        assert!(bad.error.as_deref().unwrap_or("").contains("out of range"));

        // FTS5 fallback search
        let fts = db
            .search(DEFAULT_TRANSLATION, "shepherd", 20)
            .expect("fts search should succeed");
        assert_eq!(fts.mode, SearchMode::FullText);
        assert_eq!(fts.reference_count, 0);
        assert_eq!(fts.verses.len(), 1);
        assert_eq!(fts.verses[0].book_name, "Psalms");
        assert_eq!(fts.verses[0].chapter, 23);

        // Verse stepping
        let next = db
            .step_verse(DEFAULT_TRANSLATION, 43, 3, 16, 1)
            .unwrap()
            .expect("next verse should exist");
        assert_eq!(next.verse, 17);
        let prev = db
            .step_verse(DEFAULT_TRANSLATION, 43, 3, 17, -1)
            .unwrap()
            .expect("prev verse should exist");
        assert_eq!(prev.verse, 16);
    }

    #[test]
    fn bundled_kjv_seed_is_idempotent_and_searchable() {
        let kjv_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("resources/kjv.json");
        assert!(kjv_path.exists(), "bundled KJV json should exist");

        let mut db = BibleDb::open_in_memory().expect("open in-memory db");
        let first = db
            .seed_from_kjv_file(DEFAULT_TRANSLATION, &kjv_path)
            .expect("first seed should succeed");
        assert_eq!(first.inserted, 31_102);
        assert_eq!(first.total_verses, 31_102);
        assert!(!first.already_seeded);

        // Running seed again must be a no-op (idempotent)
        let second = db
            .seed_from_kjv_file(DEFAULT_TRANSLATION, &kjv_path)
            .expect("second seed should succeed");
        assert_eq!(second.inserted, 0);
        assert_eq!(second.total_verses, 31_102);
        assert!(second.already_seeded);

        // Full chapter lookup ("rom 8") returns all 39 verses in order
        let rom8 = db.search(DEFAULT_TRANSLATION, "rom 8", 80).unwrap();
        assert_eq!(rom8.mode, SearchMode::Reference);
        assert_eq!(rom8.reference_count, 39);
        assert_eq!(rom8.verses.len(), 39);
        assert_eq!(rom8.verses[0].verse, 1);
        assert_eq!(rom8.verses[38].verse, 39);

        // Book-only lookup ("Romans") pins Romans 1 ahead of any FTS5 word hits for "Romans"
        let romans = db.search(DEFAULT_TRANSLATION, "Romans", 80).unwrap();
        assert_eq!(romans.mode, SearchMode::Reference);
        assert_eq!(romans.reference_count, 32);
        assert_eq!(romans.verses[0].book_name, "Romans");
        assert_eq!(romans.verses[0].chapter, 1);
        assert_eq!(romans.verses[0].verse, 1);
        // Any appended FTS5 word hits (e.g. Acts mentioning "Romans") appear strictly after canonical verses
        if romans.verses.len() > romans.reference_count {
            assert_ne!(romans.verses[romans.reference_count].book_name, "Romans");
        }

        // Range lookup with full name and FTS5 over the full 31,102-verse KJV corpus
        let cor = db
            .search(DEFAULT_TRANSLATION, "1 Corinthians 13:4-7", 20)
            .unwrap();
        assert_eq!(cor.mode, SearchMode::Reference);
        assert_eq!(cor.verses.len(), 4);
        assert!(cor.verses[0].text.contains("Charity suffereth long"));

        let fts = db
            .search(DEFAULT_TRANSLATION, "everlasting life", 20)
            .unwrap();
        assert_eq!(fts.mode, SearchMode::FullText);
        assert!(fts
            .verses
            .iter()
            .any(|v| v.book_id == 43 && v.chapter == 3 && v.verse == 16));
    }
}
