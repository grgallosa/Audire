use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::bible::db::{BibleDb, DEFAULT_TRANSLATION};
use crate::bible::parser::{parse_query, QueryParseOutcome};

use super::asr::{SherpaOnnxTranscriber, SherpaRuntimeConfig, Transcriber};
use super::denoise::{AudioCleaner, DenoiseConfig, DEFAULT_ENHANCE_WET_MIX};
use super::pipeline::VoicePipeline;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EvalMode {
    Raw,
    DenoiseRs,
    Gtcrn,
}

impl EvalMode {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::DenoiseRs => "denoise.rs",
            Self::Gtcrn => "sherpa-gtcrn",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalClipSpec {
    pub wav: String,
    pub expected: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalMiss {
    pub wav: String,
    pub raw_transcript: String,
    pub normalized: String,
    pub expected: String,
    pub predicted: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalModeReport {
    pub mode: EvalMode,
    pub total_clips: usize,
    pub exact_hits: usize,
    pub top3_hits: usize,
    pub exact_hit_rate: f32,
    pub top3_hit_rate: f32,
    pub avg_latency_ms: f64,
    pub misses: Vec<EvalMiss>,
}

/// Pure-Rust 16-bit PCM mono WAV reader (zero external crates).
/// Supports standard RIFF/WAVE files with 16-bit PCM (`audio_format == 1`).
pub fn read_wav_16k_mono(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path)
        .map_err(|e| format!("Failed to read WAV {}: {e}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("Not a valid RIFF/WAVE file: {}", path.display()));
    }

    let mut pos = 12usize;
    let mut channels: u16 = 1;
    let mut bits_per_sample: u16 = 16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        pos += 8;
        if pos + chunk_size > bytes.len() {
            break;
        }

        if chunk_id == b"fmt " && chunk_size >= 16 {
            let audio_format = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            if audio_format != 1 {
                return Err(format!(
                    "Unsupported WAV format {audio_format} (expected 16-bit PCM)"
                ));
            }
            channels = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]);
            bits_per_sample = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[pos..pos + chunk_size]);
            break;
        }

        pos += chunk_size + (chunk_size % 2);
    }

    let data = data_slice.ok_or_else(|| "WAV file missing data chunk".to_string())?;
    if bits_per_sample != 16 || channels == 0 {
        return Err(format!(
            "Unsupported WAV layout: {bits_per_sample}-bit, {channels} channels"
        ));
    }

    let frame_bytes = (channels as usize) * 2;
    let frame_count = data.len() / frame_bytes;
    let mut samples = Vec::with_capacity(frame_count);

    for f in 0..frame_count {
        let mut sum = 0.0f32;
        for ch in 0..(channels as usize) {
            let offset = f * frame_bytes + ch * 2;
            let s = i16::from_le_bytes([data[offset], data[offset + 1]]);
            sum += s as f32 / 32768.0;
        }
        samples.push(sum / channels as f32);
    }

    Ok(samples)
}

/// Write a 16 kHz mono 16-bit PCM WAV file (helper for tests and fixture generation).
pub fn write_wav_16k_mono(path: &Path, samples: &[f32]) -> Result<(), String> {
    let data_len = (samples.len() * 2) as u32;
    let riff_len = 36 + data_len;
    let mut buf = Vec::with_capacity(44 + data_len as usize);

    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_len.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&16_000u32.to_le_bytes()); // sample rate
    buf.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
    buf.extend_from_slice(&2u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_len.to_le_bytes());

    for &s in samples {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        buf.extend_from_slice(&clamped.to_le_bytes());
    }

    std::fs::write(path, buf).map_err(|e| format!("Failed to write WAV: {e}"))
}

fn canonicalize_expected(expected: &str) -> String {
    match parse_query(expected) {
        Ok(QueryParseOutcome::Reference { parsed, .. }) => parsed.display_label(),
        _ => expected.trim().to_string(),
    }
}

/// Evaluate a slice of clips under a given `EvalMode` using any `Transcriber` implementation.
pub fn evaluate_mode_with_transcriber<F>(
    mode: EvalMode,
    wav_dir: &Path,
    clips: &[EvalClipSpec],
    db: &BibleDb,
    asr_model_path: Option<&str>,
    gtcrn_model_path: Option<&str>,
    mut make_transcriber: F,
) -> Result<EvalModeReport, String>
where
    F: FnMut(&EvalClipSpec) -> Result<Box<dyn Transcriber>, String>,
{
    let mut exact_hits = 0usize;
    let mut top3_hits = 0usize;
    let mut total_latency_ms = 0.0f64;
    let mut misses = Vec::new();

    for (idx, clip) in clips.iter().enumerate() {
        let wav_path = PathBuf::from(&clip.wav);
        let full_path = if wav_path.is_absolute() {
            wav_path
        } else {
            wav_dir.join(&clip.wav)
        };
        let mut samples = read_wav_16k_mono(&full_path)?;

        let denoise_cfg = match mode {
            EvalMode::Raw => DenoiseConfig {
                enabled: false,
                enhance_model_path: None,
                wet_mix: DEFAULT_ENHANCE_WET_MIX,
            },
            EvalMode::DenoiseRs => DenoiseConfig {
                enabled: true,
                enhance_model_path: None,
                wet_mix: DEFAULT_ENHANCE_WET_MIX,
            },
            EvalMode::Gtcrn => DenoiseConfig {
                enabled: true,
                enhance_model_path: gtcrn_model_path.map(|s| s.to_string()),
                wet_mix: DEFAULT_ENHANCE_WET_MIX,
            },
        };

        let mut cleaner = AudioCleaner::new(&denoise_cfg, asr_model_path);
        let mut asr = make_transcriber(clip)?;
        let mut pipeline = VoicePipeline::new(150);

        let started = Instant::now();
        let mut transcript_parts: Vec<String> = Vec::new();
        let mut last_partial = String::new();

        for chunk in samples.chunks_mut(480) {
            cleaner.process_frame(chunk);
            if let Ok(Some(ev)) = asr.accept_pcm_16k_event(chunk) {
                let text = ev.text.trim().to_string();
                if text.is_empty() {
                    continue;
                }
                if ev.is_final {
                    transcript_parts.push(text);
                    last_partial.clear();
                } else {
                    last_partial = text;
                }
            }
        }
        if let Ok(Some(tail)) = asr.flush() {
            if !tail.trim().is_empty() {
                transcript_parts.push(tail.trim().to_string());
                last_partial.clear();
            }
        }
        if !last_partial.is_empty() {
            transcript_parts.push(last_partial);
        }

        let raw_transcript = transcript_parts.join(" ").trim().to_string();
        let out = pipeline.process_transcript_with_gate(
            db,
            DEFAULT_TRANSLATION,
            &raw_transcript,
            true,
            (idx as u64 + 1) * 10_000,
        );
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        total_latency_ms += elapsed_ms;

        let expected_norm = canonicalize_expected(&clip.expected);
        let predicted_labels: Vec<String> = out.suggestions.iter().map(|s| s.label.clone()).collect();
        let top1 = predicted_labels.first().cloned().unwrap_or_default();

        let is_exact = top1.eq_ignore_ascii_case(&expected_norm);
        let is_top3 = predicted_labels
            .iter()
            .any(|p| p.eq_ignore_ascii_case(&expected_norm));

        if is_exact {
            exact_hits += 1;
        }
        if is_top3 {
            top3_hits += 1;
        }
        if !is_exact {
            misses.push(EvalMiss {
                wav: clip.wav.clone(),
                raw_transcript,
                normalized: out.normalized_candidates.join(", "),
                expected: expected_norm,
                predicted: if top1.is_empty() {
                    "<none>".to_string()
                } else {
                    top1
                },
            });
        }
    }

    let total = clips.len();
    let denom = total.max(1) as f32;
    Ok(EvalModeReport {
        mode,
        total_clips: total,
        exact_hits,
        top3_hits,
        exact_hit_rate: exact_hits as f32 / denom,
        top3_hit_rate: top3_hits as f32 / denom,
        avg_latency_ms: total_latency_ms / (total.max(1) as f64),
        misses,
    })
}

/// Run the full A/B evaluation across `Raw`, `DenoiseRs`, and (if `gtcrn_path` is provided) `Gtcrn`
/// using the local Sherpa-ONNX recognizer.
pub fn run_ab_evaluation(
    wav_dir: &Path,
    clips: &[EvalClipSpec],
    db: &BibleDb,
    sherpa_model_dir: &Path,
    gtcrn_path: Option<&Path>,
) -> Result<Vec<EvalModeReport>, String> {
    let mut modes = vec![EvalMode::Raw, EvalMode::DenoiseRs];
    if gtcrn_path.is_some_and(|p| p.exists()) {
        modes.push(EvalMode::Gtcrn);
    }

    let asr_str = sherpa_model_dir.to_string_lossy().to_string();
    let gtcrn_str = gtcrn_path.map(|p| p.to_string_lossy().to_string());
    let mut reports = Vec::with_capacity(modes.len());

    for mode in modes {
        let report = evaluate_mode_with_transcriber(
            mode,
            wav_dir,
            clips,
            db,
            Some(&asr_str),
            gtcrn_str.as_deref(),
            |_| {
                SherpaOnnxTranscriber::try_load_with_config(
                    sherpa_model_dir,
                    SherpaRuntimeConfig::default(),
                )
                .map(|t| Box::new(t) as Box<dyn Transcriber>)
                .map_err(|e| e.to_string())
            },
        )?;
        reports.push(report);
    }

    Ok(reports)
}

pub fn format_ab_report(reports: &[EvalModeReport]) -> String {
    let mut out = String::new();
    for r in reports {
        out.push_str(&format!(
            "[{}] clips={} | exact={}/{} ({:.1}%) | top3={}/{} ({:.1}%) | avg_latency={:.1} ms\n",
            r.mode.label(),
            r.total_clips,
            r.exact_hits,
            r.total_clips,
            r.exact_hit_rate * 100.0,
            r.top3_hits,
            r.total_clips,
            r.top3_hit_rate * 100.0,
            r.avg_latency_ms
        ));
        for miss in &r.misses {
            out.push_str(&format!(
                "  MISS {} | raw_transcript=\"{}\" | normalized=\"{}\" | expected=\"{}\" | predicted=\"{}\"\n",
                miss.wav, miss.raw_transcript, miss.normalized, miss.expected, miss.predicted
            ));
        }
    }
    out
}
