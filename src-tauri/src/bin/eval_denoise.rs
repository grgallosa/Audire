use std::env;
use std::path::{Path, PathBuf};

use audire_lib::bible::db::{BibleDb, DEFAULT_TRANSLATION};
use audire_lib::voice::asr::resolve_default_sherpa_dir;
use audire_lib::voice::eval::{format_ab_report, run_ab_evaluation, EvalClipSpec};

/// Offline CLI harness to A/B test recorded WAV clips across:
///   1. Raw audio
///   2. Built-in `denoise.rs` (80 Hz HPF + AGC/limiter)
///   3. Sherpa-ONNX GTCRN speech enhancement (when a `.onnx` path is passed)
///
/// Usage:
///   cargo run --offline --manifest-path src-tauri/Cargo.toml --bin eval_denoise -- <wav_dir> [gtcrn.onnx]
///
/// Expects `<wav_dir>/labels.json` containing:
///   [{ "wav": "clip1.wav", "expected": "Philippians 4:13" }, ...]
fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!(
            "Usage: eval_denoise <wav_dir> [gtcrn_model.onnx]\n\
             Expects <wav_dir>/labels.json with [{{\"wav\": \"...\", \"expected\": \"John 3:16\"}}]"
        );
        std::process::exit(2);
    }

    let wav_dir = PathBuf::from(&args[1]);
    let gtcrn_path = args.get(2).map(PathBuf::from);
    let labels_path = wav_dir.join("labels.json");

    let labels_raw = std::fs::read_to_string(&labels_path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {e}", labels_path.display());
        std::process::exit(1);
    });
    let clips: Vec<EvalClipSpec> = serde_json::from_str(&labels_raw).unwrap_or_else(|e| {
        eprintln!("Invalid labels.json: {e}");
        std::process::exit(1);
    });

    let sherpa_dir = resolve_default_sherpa_dir().unwrap_or_else(|| {
        eprintln!("Sherpa-ONNX model directory not found in resources/sherpa-onnx");
        std::process::exit(1);
    });

    let mut db = BibleDb::open_in_memory().expect("open in-memory db");
    let kjv_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("resources")
        .join("kjv.json");
    db.seed_from_kjv_file(DEFAULT_TRANSLATION, &kjv_path)
        .expect("seed KJV");

    match run_ab_evaluation(&wav_dir, &clips, &db, &sherpa_dir, gtcrn_path.as_deref()) {
        Ok(reports) => print!("{}", format_ab_report(&reports)),
        Err(err) => {
            eprintln!("Evaluation failed: {err}");
            std::process::exit(1);
        }
    }
}
