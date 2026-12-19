pub mod asr;
pub mod audio;
pub mod auto_live;
pub mod context;
pub mod denoise;
pub mod eval;
pub mod normalize;
pub mod pipeline;
pub mod whisper;

#[cfg(test)]
mod tests {
    use crate::bible::db::{BibleDb, DEFAULT_TRANSLATION};
    use crate::state::DispatchSource;

    use super::asr::MockTranscriber;
    use super::audio::LightweightVad;
    use super::normalize::{extract_spoken_candidates, SpokenCandidate};
    use super::pipeline::VoicePipeline;

    fn seed_test_db() -> BibleDb {
        let db = BibleDb::open_in_memory().expect("open in-memory db");
        db.insert_verse(
            DEFAULT_TRANSLATION,
            46,
            "1 Corinthians",
            13,
            4,
            "Charity suffereth long, and is kind; charity envieth not;",
        )
        .unwrap();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            46,
            "1 Corinthians",
            13,
            5,
            "Doth not behave itself unseemly, seeketh not her own,",
        )
        .unwrap();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            46,
            "1 Corinthians",
            13,
            6,
            "Rejoiceth not in iniquity, but rejoiceth in the truth;",
        )
        .unwrap();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            46,
            "1 Corinthians",
            13,
            7,
            "Beareth all things, believeth all things, hopeth all things, endureth all things.",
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
        db.insert_verse(
            DEFAULT_TRANSLATION,
            19,
            "Psalms",
            119,
            105,
            "Thy word is a lamp unto my feet, and a light unto my path.",
        )
        .unwrap();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            43,
            "John",
            3,
            16,
            "For God so loved the world, that he gave his only begotten Son,",
        )
        .unwrap();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            43,
            "John",
            3,
            18,
            "He that believeth on him is not condemned:",
        )
        .unwrap();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            43,
            "John",
            3,
            19,
            "And this is the condemnation, that light is come into the world,",
        )
        .unwrap();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            43,
            "John",
            3,
            20,
            "For every one that doeth evil hateth the light,",
        )
        .unwrap();
        db
    }

    #[test]
    fn normalizes_spoken_ordinals_and_cardinals() {
        let cor = extract_spoken_candidates("turn to first corinthians thirteen four through seven");
        assert_eq!(cor.len(), 1);
        match &cor[0] {
            SpokenCandidate::FullReference { parsed, .. } => {
                assert_eq!(parsed.book_id, 46);
                assert_eq!(parsed.book_name, "1 Corinthians");
                assert_eq!(parsed.chapter, 13);
                assert_eq!(parsed.verse_start, 4);
                assert_eq!(parsed.verse_end, 7);
            }
            other => panic!("expected FullReference, got {other:?}"),
        }

        let ps23 = extract_spoken_candidates("open to psalm twenty three");
        assert_eq!(ps23.len(), 1);
        match &ps23[0] {
            SpokenCandidate::FullReference { parsed, .. } => {
                assert_eq!(parsed.book_id, 19);
                assert_eq!(parsed.chapter, 23);
                assert!(parsed.whole_chapter);
            }
            other => panic!("expected FullReference, got {other:?}"),
        }

        let ps119 = extract_spoken_candidates("psalm one nineteen verse one hundred five");
        assert_eq!(ps119.len(), 1);
        match &ps119[0] {
            SpokenCandidate::FullReference { parsed, .. } => {
                assert_eq!(parsed.book_id, 19);
                assert_eq!(parsed.chapter, 119);
                assert_eq!(parsed.verse_start, 105);
                assert_eq!(parsed.verse_end, 105);
            }
            other => panic!("expected FullReference, got {other:?}"),
        }

        let ps176 = extract_spoken_candidates("psalm one hundred nineteen verse one seventy six");
        assert_eq!(ps176.len(), 1);
        match &ps176[0] {
            SpokenCandidate::FullReference { parsed, .. } => {
                assert_eq!(parsed.book_id, 19);
                assert_eq!(parsed.chapter, 119);
                assert_eq!(parsed.verse_start, 176);
            }
            other => panic!("expected FullReference, got {other:?}"),
        }
    }

    #[test]
    fn normalizes_homophones_when_paired_with_valid_reference() {
        let homophone = extract_spoken_candidates("sam twenty three verse one");
        assert_eq!(homophone.len(), 1);
        match &homophone[0] {
            SpokenCandidate::FullReference { parsed, .. } => {
                assert_eq!(parsed.book_id, 19);
                assert_eq!(parsed.book_name, "Psalms");
                assert_eq!(parsed.chapter, 23);
                assert_eq!(parsed.verse_start, 1);
            }
            other => panic!("expected FullReference, got {other:?}"),
        }

        // Homophone alone without chapter/verse must NOT match.
        assert!(extract_spoken_candidates("sam walked into the room").is_empty());
    }

    #[test]
    fn rejects_conversational_false_positives_and_out_of_bounds_spoken_refs() {
        assert!(extract_spoken_candidates("talked to John for three minutes").is_empty());
        assert!(extract_spoken_candidates("mark my words").is_empty());
        assert!(extract_spoken_candidates("john three ninety nine").is_empty());
        assert!(extract_spoken_candidates("we saw job two days ago").is_empty());
    }

    #[test]
    fn resolves_context_followups_within_ttl_and_expires_outside_ttl() {
        let db = seed_test_db();
        let mut pipeline = VoicePipeline::new(150); // 150s TTL

        // Confirm John 3:16 at t = 1_000 ms
        let initial = pipeline.process_transcript(&db, DEFAULT_TRANSLATION, "John 3:16", 1_000);
        assert_eq!(initial.len(), 1);
        assert_eq!(initial[0].label, "John 3:16");
        assert_eq!(initial[0].source, DispatchSource::Voice);
        assert!(!initial[0].from_context);

        // Follow-up inside TTL (t = 60_000 ms, 59s later)
        let followup =
            pipeline.process_transcript(&db, DEFAULT_TRANSLATION, "look at verse 18", 60_000);
        assert_eq!(followup.len(), 1);
        assert_eq!(followup[0].label, "John 3:18");
        assert!(followup[0].from_context);
        assert!(followup[0].snippet.contains("not condemned"));

        // Multi-verse follow-up inside TTL
        let range_followup = pipeline.process_transcript(
            &db,
            DEFAULT_TRANSLATION,
            "verses 18 through 20",
            90_000,
        );
        assert_eq!(range_followup.len(), 1);
        assert_eq!(range_followup[0].label, "John 3:18-20");
        assert_eq!(range_followup[0].verses.len(), 3);

        // Out-of-bounds follow-up rejected cleanly
        let invalid_followup =
            pipeline.process_transcript(&db, DEFAULT_TRANSLATION, "verse 99", 95_000);
        assert!(invalid_followup.is_empty());

        // Follow-up AFTER TTL expires (t = 200_000 ms > 1_000 + 150_000) -> ignored
        let expired =
            pipeline.process_transcript(&db, DEFAULT_TRANSLATION, "look at verse 18", 200_000);
        assert!(expired.is_empty());
    }

    #[test]
    fn deduplicates_repeated_partial_hypotheses_into_single_event() {
        let db = seed_test_db();
        let mut pipeline = VoicePipeline::new(150);
        let mut transcriber = MockTranscriber::new(vec![
            "john three sixteen".to_string(),
            "john three sixteen for god".to_string(),
            "john three sixteen for god so loved".to_string(),
        ]);

        let dummy_frame = vec![0.05f32; 480];
        let e1 = pipeline.process_audio_frame(&mut transcriber, &db, DEFAULT_TRANSLATION, &dummy_frame, 10_000);
        let e2 = pipeline.process_audio_frame(&mut transcriber, &db, DEFAULT_TRANSLATION, &dummy_frame, 10_300);
        let e3 = pipeline.process_audio_frame(&mut transcriber, &db, DEFAULT_TRANSLATION, &dummy_frame, 10_600);

        assert_eq!(e1.len(), 1);
        assert_eq!(e1[0].label, "John 3:16");
        assert!(e2.is_empty(), "duplicate partial hypothesis should be suppressed");
        assert!(e3.is_empty(), "duplicate partial hypothesis should be suppressed");
    }

    #[test]
    fn lightweight_vad_skips_silence() {
        let mut vad = LightweightVad::default();
        let silence = vec![0.0005f32; 480];
        assert!(!vad.is_speech(&silence));
    }

    fn seed_romans_8_and_john_3() -> BibleDb {
        let db = seed_test_db();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            45,
            "Romans",
            8,
            28,
            "And we know that all things work together for good to them that love God,",
        )
        .unwrap();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            45,
            "Romans",
            8,
            29,
            "For whom he did foreknow, he also did predestinate to be conformed to the image of his Son,",
        )
        .unwrap();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            45,
            "Romans",
            8,
            30,
            "Moreover whom he did predestinate, them he also called:",
        )
        .unwrap();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            45,
            "Romans",
            8,
            31,
            "What shall we then say to these things? If God be for us, who can be against us?",
        )
        .unwrap();
        db
    }

    #[test]
    fn auto_live_disabled_emits_suggestions_without_promoting_live() {
        let db = seed_romans_8_and_john_3();
        let settings = crate::state::VoiceSettings {
            auto_live_enabled: false,
            ..Default::default()
        };
        let mut pipeline = VoicePipeline::with_settings(&settings);

        let out = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "John three sixteen",
            true,
            10_000,
        );
        assert_eq!(out.suggestions.len(), 1);
        assert_eq!(out.suggestions[0].label, "John 3:16");
        assert!(
            out.auto_live_chunks.is_none(),
            "auto_live_enabled=false must never auto-promote to Live"
        );
    }

    #[test]
    fn auto_live_debounces_unstable_partials_and_promotes_when_stable() {
        let db = seed_romans_8_and_john_3();
        let settings = crate::state::VoiceSettings {
            auto_live_enabled: true,
            auto_live_debounce_ms: 400,
            auto_live_cooldown_ms: 4_000,
            verses_per_slide: 2,
            ..Default::default()
        };
        let mut pipeline = VoicePipeline::with_settings(&settings);

        // t=10_000: first partial -> debouncing (held back)
        let o1 = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "john three sixteen",
            false,
            10_000,
        );
        assert!(o1.auto_live_chunks.is_none());

        // t=10_250: still under 400 ms debounce window -> held back
        let o2 = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "john three sixteen for god",
            false,
            10_250,
        );
        assert!(o2.auto_live_chunks.is_none());

        // t=10_450: >= 400 ms stable -> promotes to Live!
        let o3 = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "john three sixteen for god so loved",
            false,
            10_450,
        );
        let chunks = o3
            .auto_live_chunks
            .expect("stable partial across debounce window should promote to Live");
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].label, "John 3:16");
        assert_eq!(chunks[0].source, DispatchSource::Voice);
    }

    #[test]
    fn auto_live_cooldown_suppresses_repeat_but_allows_different_reference() {
        let db = seed_romans_8_and_john_3();
        let settings = crate::state::VoiceSettings {
            auto_live_enabled: true,
            auto_live_debounce_ms: 400,
            auto_live_cooldown_ms: 4_000,
            verses_per_slide: 2,
            ..Default::default()
        };
        let mut pipeline = VoicePipeline::with_settings(&settings);

        // Finalized John 3:16 promotes immediately at t=10_000
        let first = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "John 3:16",
            true,
            10_000,
        );
        assert!(first.auto_live_chunks.is_some());

        // Repeated John 3:16 at t=12_000 (inside 4_000 ms cooldown) -> suppressed
        let repeat = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "John 3:16",
            true,
            12_000,
        );
        assert!(
            repeat.auto_live_chunks.is_none(),
            "identical ref inside cooldown must be suppressed"
        );

        // Different reference Psalm 23:1 at t=12_500 -> promotes immediately!
        let different = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "Psalm 23 verse 1",
            true,
            12_500,
        );
        let diff_chunks = different
            .auto_live_chunks
            .expect("different reference must promote even during prior ref cooldown");
        assert_eq!(diff_chunks[0].label, "Psalms 23:1");
    }

    #[test]
    fn range_chunking_and_undo_after_auto_live_voice_switch() {
        let db = seed_romans_8_and_john_3();
        let settings = crate::state::VoiceSettings {
            auto_live_enabled: true,
            auto_live_debounce_ms: 400,
            auto_live_cooldown_ms: 4_000,
            verses_per_slide: 2,
            ..Default::default()
        };
        let mut pipeline = VoicePipeline::with_settings(&settings);
        let mut pres = crate::state::PresentationState::default();

        // Start with John 3:16 Live (manual)
        let jn16 = db
            .get_single_verse(DEFAULT_TRANSLATION, 43, 3, 16)
            .unwrap()
            .unwrap();
        let jn_slide = crate::state::DisplaySlide::from_verses(vec![jn16], DispatchSource::Manual)
            .unwrap();
        pres.apply_dispatch(crate::state::DispatchTarget::Live, jn_slide);
        assert_eq!(pres.live.as_ref().unwrap().label, "John 3:16");

        // Spoken range "Romans 8:28 to 30" with verses_per_slide=2 -> [8:28-29, 8:30]
        let out = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "Romans 8:28 to 30",
            true,
            20_000,
        );
        let chunks = out.auto_live_chunks.expect("range should promote to Live");
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].label, "Romans 8:28-29");
        assert_eq!(chunks[1].label, "Romans 8:30");

        pres.apply_live_chunks(chunks);
        assert_eq!(pres.live.as_ref().unwrap().label, "Romans 8:28-29");
        assert_eq!(pres.live.as_ref().unwrap().source, DispatchSource::Voice);
        let status = pres.live_range_status.as_ref().unwrap();
        assert_eq!(status.current_index, 0);
        assert_eq!(status.total_slides, 2);

        // Undo right after auto-live switch restores exact prior Live verse (John 3:16)
        assert!(pres.undo_live());
        assert_eq!(pres.live.as_ref().unwrap().label, "John 3:16");

        // Re-apply chunks and verify stepping through range queue chunk-by-chunk
        let out2 = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "Romans 8:28 to 30",
            true,
            30_000,
        );
        pres.apply_live_chunks(out2.auto_live_chunks.unwrap());
        assert!(pres.step_range_queue(1));
        assert_eq!(pres.live.as_ref().unwrap().label, "Romans 8:30");
        assert_eq!(pres.live_range_status.as_ref().unwrap().current_index, 1);

        // Stepping past end of range clears queue and returns false so SQLite stepping takes over
        assert!(!pres.step_range_queue(1));
        assert!(pres.live_range_status.is_none());
    }

    #[test]
    fn bundled_sherpa_onnx_c_api_loads_and_accepts_pcm_cleanly() {
        use super::asr::{detect_active_engine, resolve_default_sherpa_dir, SherpaOnnxTranscriber, Transcriber};
        use crate::state::VoiceEngineKind;

        let dir = resolve_default_sherpa_dir()
            .expect("bundled resources/sherpa-onnx directory should be auto-detected");
        let (engine, label) = detect_active_engine(None);
        assert_eq!(engine, VoiceEngineKind::SherpaOnnxLocal);
        assert_eq!(label, "Sherpa-ONNX Local");

        let mut asr = SherpaOnnxTranscriber::try_load(&dir)
            .expect("SherpaOnnxTranscriber should load DLL and Zipformer model cleanly");
        // Feed 0.3s of silence (4800 samples at 16 kHz) to verify C ABI waveform/decode/drop
        let silence = vec![0.0f32; 4_800];
        let res = asr.accept_pcm_16k_event(&silence);
        assert!(res.is_ok(), "accept_pcm_16k_event failed: {res:?}");
    }

    #[test]
    fn noisy_transcripts_across_old_and_new_testament_match_accurately() {
        let cases: &[(&str, &str, u16, u16, u16)] = &[
            ("sums twenty three one", "Psalms", 23, 1, 1),
            ("have a cook chapter two verse two", "Habakkuk", 2, 2, 2),
            ("file lemon verse six", "Philemon", 1, 6, 6),
            ("collisions three twenty three", "Colossians", 3, 23, 23),
            ("first of john four eight", "1 John", 4, 8, 8),
            ("romans eight twenty eight through thirty", "Romans", 8, 28, 30),
            ("psalm one nineteen one oh five", "Psalms", 119, 105, 105),
            ("psalm hundred nineteen one hundred five", "Psalms", 119, 105, 105),
            ("zephania three seventeen", "Zephaniah", 3, 17, 17),
            ("zecharia four verse six", "Zechariah", 4, 6, 6),
            ("malakai three ten", "Malachi", 3, 10, 10),
            ("deuteronomy six four through five", "Deuteronomy", 6, 4, 5),
            ("ecclesiasts three one", "Ecclesiastes", 3, 1, 1),
            ("first thessalonian five sixteen through eighteen", "1 Thessalonians", 5, 16, 18),
            ("second corinthian five seventeen", "2 Corinthians", 5, 17, 17),
            ("galations five twenty two", "Galatians", 5, 22, 22),
            ("ephesians two eight through nine", "Ephesians", 2, 8, 9),
            ("phillipians four thirteen", "Philippians", 4, 13, 13),
            ("hebrew eleven one", "Hebrews", 11, 1, 1),
            ("revelations twenty one four", "Revelation", 21, 4, 4),
            ("john three sixteen beginning at verse sixteen", "John", 3, 16, 16),
            ("proverb three five through six", "Proverbs", 3, 5, 6),
        ];

        for &(transcript, expected_book, exp_ch, exp_vs, exp_ve) in cases {
            let cands = extract_spoken_candidates(transcript);
            assert!(
                !cands.is_empty(),
                "expected match for noisy transcript: '{transcript}'"
            );
            match &cands[0] {
                SpokenCandidate::FullReference { parsed, .. } => {
                    assert_eq!(parsed.book_name, expected_book, "book mismatch for '{transcript}'");
                    assert_eq!(parsed.chapter, exp_ch, "chapter mismatch for '{transcript}'");
                    assert_eq!(parsed.verse_start, exp_vs, "verse_start mismatch for '{transcript}'");
                    assert_eq!(parsed.verse_end, exp_ve, "verse_end mismatch for '{transcript}'");
                }
                other => panic!("expected FullReference for '{transcript}', got {other:?}"),
            }
        }
    }

    #[test]
    fn negative_casual_speech_collisions_are_rejected() {
        for phrase in [
            "talked to mark about three numbers",
            "he got a job at two",
            "talked to John for three minutes",
            "mark my words",
            "she sang two songs",
            "we saw job two days ago",
            "three kings walked by",
            "ruth called at four",
        ] {
            let cands = extract_spoken_candidates(phrase);
            assert!(
                cands.is_empty(),
                "casual phrase '{phrase}' should NOT match a Bible reference, got {cands:?}"
            );
        }
    }

    #[test]
    fn rolling_window_combines_split_two_chunk_references_and_clears_after_match() {
        let db = seed_romans_8_and_john_3();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            35,
            "Habakkuk",
            2,
            2,
            "And the LORD answered me, and said, Write the vision, and make it plain upon tables,",
        )
        .unwrap();

        let mut pipeline = VoicePipeline::new(150);

        // Chunk 1 (final): leading phrase with split book prefix
        let out1 = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "turn with me to first",
            true,
            10_000,
        );
        assert!(out1.suggestions.is_empty());

        // Chunk 2 (partial, 1.5s later): remainder completes "first corinthians 13 4-7"
        let out2 = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "corinthians thirteen four through seven",
            false,
            11_500,
        );
        assert_eq!(out2.suggestions.len(), 1);
        assert_eq!(out2.suggestions[0].label, "1 Corinthians 13:4-7");

        // Chunk 3 (after consumed rolling buffer cleared): unrelated words do NOT re-trigger
        let out3 = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "let us pray together",
            true,
            12_000,
        );
        assert!(out3.suggestions.is_empty());

        // Split two-chunk Habakkuk test: "turn with me to" + "habakkuk chapter two verse two"
        let h1 = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "turn with me to",
            true,
            20_000,
        );
        assert!(h1.suggestions.is_empty());
        let h2 = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "habakkuk chapter two verse two",
            true,
            21_200,
        );
        assert_eq!(h2.suggestions.len(), 1);
        assert_eq!(h2.suggestions[0].label, "Habakkuk 2:2");
    }

    #[test]
    fn ranked_alternatives_pick_best_matching_hypothesis() {
        let db = seed_romans_8_and_john_3();
        let mut pipeline = VoicePipeline::new(150);
        let alts = vec![
            "some random noise".to_string(),
            "psalms 23 1".to_string(),
        ];
        let (winning, out) =
            pipeline.process_alternatives_with_gate(&db, DEFAULT_TRANSLATION, &alts, true, 50_000);
        assert_eq!(winning, "psalms 23 1");
        assert_eq!(out.suggestions.len(), 1);
        assert_eq!(out.suggestions[0].label, "Psalms 23:1");
    }

    #[test]
    fn teen_tens_confusion_neighbors_surface_valid_guesses_only() {
        use crate::state::MatchReason;

        // Romans 8 has 39 verses: "Romans eight fifteen" -> Romans 8:15 valid, 8:50 out-of-bounds
        let rom = extract_spoken_candidates("Romans eight fifteen");
        assert_eq!(rom.len(), 1);
        match &rom[0] {
            SpokenCandidate::FullReference { parsed, reason, .. } => {
                assert_eq!(parsed.book_name, "Romans");
                assert_eq!(parsed.chapter, 8);
                assert_eq!(parsed.verse_start, 15);
                assert_eq!(*reason, MatchReason::Exact);
            }
            other => panic!("expected FullReference, got {other:?}"),
        }

        // John 6 has 71 verses: "John six fifteen" -> BOTH John 6:15 (exact) and John 6:50 (nearest-number)
        let jn6 = extract_spoken_candidates("John six fifteen");
        assert!(jn6.len() >= 2, "expected exact + nearest-number neighbor, got {jn6:?}");
        let labels: Vec<String> = jn6
            .iter()
            .filter_map(|c| match c {
                SpokenCandidate::FullReference { normalized_query, .. } => {
                    Some(normalized_query.clone())
                }
                _ => None,
            })
            .collect();
        assert!(labels.contains(&"John 6:15".to_string()));
        assert!(labels.contains(&"John 6:50".to_string()));

        // John 3 has 36 verses: misheard "John three forty" rescues John 3:14 as nearest-number!
        let rescued = extract_spoken_candidates("John three forty");
        assert_eq!(rescued.len(), 1);
        match &rescued[0] {
            SpokenCandidate::FullReference { parsed, reason, .. } => {
                assert_eq!(parsed.book_name, "John");
                assert_eq!(parsed.chapter, 3);
                assert_eq!(parsed.verse_start, 14);
                assert_eq!(*reason, MatchReason::NearestNumber);
            }
            other => panic!("expected rescued FullReference, got {other:?}"),
        }
    }

    #[test]
    fn spoken_quote_fallback_matches_via_fts5_and_never_triggers_auto_live() {
        use crate::state::{MatchKind, MatchReason};

        let db = seed_romans_8_and_john_3();
        let settings = crate::state::VoiceSettings {
            auto_live_enabled: true,
            auto_live_debounce_ms: 0,
            ..Default::default()
        };
        let mut pipeline = VoicePipeline::with_settings(&settings);

        let out = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "the lord is my shepherd i shall not want",
            true,
            60_000,
        );
        assert_eq!(out.suggestions.len(), 1);
        assert_eq!(out.suggestions[0].label, "Psalms 23:1");
        assert_eq!(out.suggestions[0].match_kind, MatchKind::Quote);
        assert_eq!(out.suggestions[0].reason, MatchReason::Quote);
        assert!(
            out.auto_live_chunks.is_none(),
            "quote guesses must NEVER trigger Auto-Live"
        );
    }

    #[test]
    fn low_confidence_nearest_guesses_never_trigger_auto_live() {
        use crate::state::MatchReason;

        let db = seed_romans_8_and_john_3();
        db.insert_verse(
            DEFAULT_TRANSLATION,
            43,
            "John",
            3,
            14,
            "And as Moses lifted up the serpent in the wilderness,",
        )
        .unwrap();
        let settings = crate::state::VoiceSettings {
            auto_live_enabled: true,
            auto_live_debounce_ms: 0,
            ..Default::default()
        };
        let mut pipeline = VoicePipeline::with_settings(&settings);

        // "John three forty" -> nearest-number guess John 3:14 (clickable only, NO Auto-Live!)
        let out = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "John three forty",
            true,
            70_000,
        );
        assert_eq!(out.suggestions.len(), 1);
        assert_eq!(out.suggestions[0].label, "John 3:14");
        assert_eq!(out.suggestions[0].reason, MatchReason::NearestNumber);
        assert!(
            out.auto_live_chunks.is_none(),
            "nearest-number guesses must NEVER trigger Auto-Live"
        );

        // Misheard non-phonetic fuzzy book + number ("philippianx four thirteen" -> Philippians 4:13, sim=0.91)
        db.insert_verse(
            DEFAULT_TRANSLATION,
            50,
            "Philippians",
            4,
            13,
            "I can do all things through Christ which strengtheneth me.",
        )
        .unwrap();
        let fuzzy_out = pipeline.process_transcript_with_gate(
            &db,
            DEFAULT_TRANSLATION,
            "philippianx four thirteen",
            true,
            80_000,
        );
        assert!(!fuzzy_out.suggestions.is_empty());
        assert_eq!(fuzzy_out.suggestions[0].label, "Philippians 4:13");
        assert_eq!(fuzzy_out.suggestions[0].reason, MatchReason::NearestBook);
        assert!(
            fuzzy_out.auto_live_chunks.is_none(),
            "fuzzy nearest-book guesses must NEVER trigger Auto-Live"
        );
    }

    #[test]
    fn phonetic_slips_digit_resplitting_bounds_rejection_and_alias_overrides() {
        use super::context::VerseBoundsCache;
        use super::normalize::{extract_spoken_candidates_with_bounds, AliasMap};

        let bounds = VerseBoundsCache::from_canon();

        // Phonetic slip: "Philippines four thirteen" -> Philippians 4:13
        let phil = extract_spoken_candidates_with_bounds("Philippines four thirteen", &bounds, None);
        assert!(!phil.is_empty());
        match &phil[0] {
            SpokenCandidate::FullReference { parsed, .. } => {
                assert_eq!(parsed.book_name, "Philippians");
                assert_eq!(parsed.chapter, 4);
                assert_eq!(parsed.verse_start, 13);
            }
            other => panic!("expected FullReference, got {other:?}"),
        }

        // Single-word homophone trap: bare "philippines" with NO valid chapter/verse must NOT match!
        assert!(
            extract_spoken_candidates_with_bounds("welcome to the philippines today", &bounds, None)
                .is_empty()
        );

        // Spoken paired numbers & compact digit re-splitting: "Isaiah forty thirty-one" & "Isaiah 4031" -> 40:31
        for phrase in ["Isaiah forty thirty-one", "Isaiah 4031"] {
            let isa = extract_spoken_candidates_with_bounds(phrase, &bounds, None);
            assert!(!isa.is_empty(), "expected match for '{phrase}'");
            match &isa[0] {
                SpokenCandidate::FullReference { parsed, .. } => {
                    assert_eq!(parsed.book_name, "Isaiah");
                    assert_eq!(parsed.chapter, 40);
                    assert_eq!(parsed.verse_start, 31);
                }
                other => panic!("expected FullReference for '{phrase}', got {other:?}"),
            }
        }

        // Out-of-bounds rejection: Philippians only has 4 chapters -> "Philippians 40:13" rejected
        assert!(
            extract_spoken_candidates_with_bounds("Philippians 40:13", &bounds, None).is_empty(),
            "Philippians 40:13 must be rejected as out of bounds"
        );

        // User alias-map override without recompiling
        let custom = AliasMap::from_json_str(r#"{"my custom slip": "Habakkuk"}"#).unwrap();
        let overridden = extract_spoken_candidates_with_bounds(
            "my custom slip chapter two verse two",
            &bounds,
            Some(&custom),
        );
        assert!(!overridden.is_empty());
        match &overridden[0] {
            SpokenCandidate::FullReference { parsed, .. } => {
                assert_eq!(parsed.book_name, "Habakkuk");
                assert_eq!(parsed.chapter, 2);
                assert_eq!(parsed.verse_start, 2);
            }
            other => panic!("expected FullReference, got {other:?}"),
        }
    }

    #[test]
    fn sherpa_hotwords_gated_on_bpe_vocab_and_ab_eval_harness_smoke_test() {
        use super::asr::{generate_hotwords_file, resolve_default_sherpa_dir, resolve_sherpa_files};
        use super::eval::{
            evaluate_mode_with_transcriber, format_ab_report, write_wav_16k_mono, EvalClipSpec,
            EvalMode,
        };

        // Current bundled model has no bpe.vocab -> supports_bpe_hotwords() must be false (stays on greedy_search)
        let dir = resolve_default_sherpa_dir().unwrap();
        let files = resolve_sherpa_files(&dir).unwrap();
        assert!(files.is_transducer());
        assert!(!files.supports_bpe_hotwords());

        // Hotwords generator matches tokens.txt uppercase casing and includes spoken variants
        let tmp = tempfile::tempdir().unwrap();
        let hw_path = generate_hotwords_file(tmp.path(), &files.tokens).unwrap();
        let hw_text = std::fs::read_to_string(&hw_path).unwrap();
        assert!(hw_text.contains("FIRST CORINTHIANS"));
        assert!(hw_text.contains("SECOND TIMOTHY"));
        assert!(hw_text.contains("HABAKKUK"));

        // Offline A/B evaluation harness smoke test with synthetic WAV + MockTranscriber
        let wav_path = tmp.path().join("clip1.wav");
        write_wav_16k_mono(&wav_path, &vec![0.05f32; 1600]).unwrap();
        let db = seed_romans_8_and_john_3();
        let clips = vec![EvalClipSpec {
            wav: "clip1.wav".to_string(),
            expected: "John 3:16".to_string(),
        }];

        let rep = evaluate_mode_with_transcriber(
            EvalMode::DenoiseRs,
            tmp.path(),
            &clips,
            &db,
            None,
            None,
            |_| Ok(Box::new(MockTranscriber::new(vec!["john three sixteen".to_string()]))),
        )
        .unwrap();
        assert_eq!(rep.exact_hits, 1);
        assert_eq!(rep.top3_hits, 1);
        assert!(format_ab_report(&[rep]).contains("[denoise.rs]"));
    }

    #[test]
    fn silero_vad_whisper_and_wav_base64_work_cleanly() {
        use super::whisper::{
            encode_pcm_f32_to_wav_base64, resolve_silero_vad_path, resolve_whisper_files,
            SherpaOnnxSileroVad, SherpaOnnxWhisperRecognizer,
        };

        // WAV base64 encoder starts with "UklGR" ("RIFF" in base64).
        let b64 = encode_pcm_f32_to_wav_base64(&[0.0, 0.25, -0.25, 0.5], 16_000);
        assert!(b64.starts_with("UklGR"));

        // If silero_vad.onnx is present locally, verify FFI init & PCM acceptance.
        if let Some((dll, vad_model)) = resolve_silero_vad_path(None) {
            let mut vad = SherpaOnnxSileroVad::load(&dll, &vad_model)
                .expect("silero_vad.onnx should load cleanly");
            let silence = vec![0.0f32; 1600];
            vad.accept_pcm(&silence);
            assert!(!vad.is_speech_detected());
            assert!(vad.pop_segment().is_none());
        }

        // If whisper small.en is present locally, verify FFI init & decode cleanly.
        if let Some(files) = resolve_whisper_files(None) {
            let whisper = SherpaOnnxWhisperRecognizer::load(&files)
                .expect("whisper small.en int8 should load cleanly");
            let silence = vec![0.0f32; 16_000];
            let text = whisper
                .decode_segment(&silence)
                .expect("whisper decode_segment should succeed");
            assert!(text.len() < 200);
        }
    }
}
