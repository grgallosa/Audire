use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::null;

use crate::voice::asr::{resolve_default_sherpa_dir, AsrError};

#[derive(Debug, Clone)]
pub struct WhisperFiles {
    pub dll: PathBuf,
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub tokens: PathBuf,
}

fn find_first_matching(dir: &Path, predicates: &[&dyn Fn(&str) -> bool]) -> Option<PathBuf> {
    let entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();

    for pred in predicates {
        for path in &entries {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                let lower = name.to_ascii_lowercase();
                if pred(&lower) {
                    return Some(path.clone());
                }
            }
        }
    }
    None
}

fn sherpa_search_roots(configured_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(dir) = configured_dir {
        roots.push(dir.to_path_buf());
    }
    if let Some(default_dir) = resolve_default_sherpa_dir() {
        if !roots.contains(&default_dir) {
            roots.push(default_dir);
        }
    }
    let dev_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("resources")
        .join("sherpa-onnx");
    if !roots.contains(&dev_dir) {
        roots.push(dev_dir);
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            for cand in [
                exe_dir.join("resources").join("sherpa-onnx"),
                exe_dir.join("sherpa-onnx"),
            ] {
                if !roots.contains(&cand) {
                    roots.push(cand);
                }
            }
        }
    }
    roots
}

fn find_dll_in_roots(roots: &[PathBuf]) -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    let dll_name = "sherpa-onnx-c-api.dll";
    #[cfg(not(target_os = "windows"))]
    let dll_name = "libsherpa-onnx-c-api.so";

    for root in roots {
        let direct = root.join(dll_name);
        if direct.is_file() {
            return Some(direct);
        }
        if let Some(parent) = root.parent() {
            let up = parent.join(dll_name);
            if up.is_file() {
                return Some(up);
            }
        }
    }
    None
}

/// Locate `silero_vad.onnx` in the configured or bundled Sherpa-ONNX directories.
pub fn resolve_silero_vad_path(configured_dir: Option<&Path>) -> Option<(PathBuf, PathBuf)> {
    let roots = sherpa_search_roots(configured_dir);
    let dll = find_dll_in_roots(&roots)?;
    for root in &roots {
        for cand in [
            root.join("silero_vad.onnx"),
            root.join("silero-vad.onnx"),
        ] {
            if cand.is_file() {
                return Some((dll, cand));
            }
        }
    }
    None
}

/// Locate a Sherpa-ONNX Whisper model (e.g. `sherpa-onnx-whisper-small.en`) and `sherpa-onnx-c-api.dll`.
pub fn resolve_whisper_files(configured_dir: Option<&Path>) -> Option<WhisperFiles> {
    let roots = sherpa_search_roots(configured_dir);
    let dll = find_dll_in_roots(&roots)?;

    let mut candidate_dirs: Vec<PathBuf> = Vec::new();
    for root in &roots {
        candidate_dirs.push(root.join("sherpa-onnx-whisper-small.en"));
        candidate_dirs.push(root.join("sherpa-onnx-whisper-base.en"));
        candidate_dirs.push(root.join("sherpa-onnx-whisper-tiny.en"));
        candidate_dirs.push(root.join("whisper"));
        candidate_dirs.push(root.clone());
    }

    for dir in candidate_dirs {
        if !dir.is_dir() {
            continue;
        }
        // Only match Whisper-named encoder/decoder (not streaming transducer joiner models).
        if find_first_matching(&dir, &[&|n| n.contains("joiner") && n.ends_with(".onnx")]).is_some()
        {
            continue;
        }
        let encoder = find_first_matching(
            &dir,
            &[
                &|n| n.contains("encoder") && n.ends_with(".int8.onnx"),
                &|n| n.contains("encoder") && n.ends_with(".onnx"),
            ],
        );
        let decoder = find_first_matching(
            &dir,
            &[
                &|n| n.contains("decoder") && n.ends_with(".int8.onnx"),
                &|n| n.contains("decoder") && n.ends_with(".onnx"),
            ],
        );
        let tokens = find_first_matching(
            &dir,
            &[
                &|n| n.contains("tokens") && n.ends_with(".txt"),
                &|n| n == "tokens.txt",
            ],
        );

        if let (Some(encoder), Some(decoder), Some(tokens)) = (encoder, decoder, tokens) {
            return Some(WhisperFiles {
                dll: dll.clone(),
                encoder,
                decoder,
                tokens,
            });
        }
    }

    None
}

// ---------------- Pure-Rust WAV + Base64 Encoder (Zero Extra Crates) ----------------

/// Encode 16 kHz mono `f32` PCM samples (`-1.0..=1.0`) as a 16-bit PCM WAV file in base64.
pub fn encode_pcm_f32_to_wav_base64(samples: &[f32], sample_rate: u32) -> String {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate * 2;
    let mut wav = Vec::with_capacity(44 + samples.len() * 2);

    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_size.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // AudioFormat = PCM
    wav.extend_from_slice(&1u16.to_le_bytes()); // NumChannels = 1
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes()); // BlockAlign = 2
    wav.extend_from_slice(&16u16.to_le_bytes()); // BitsPerSample = 16
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in samples {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        wav.extend_from_slice(&clamped.to_le_bytes());
    }

    base64_encode(&wav)
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;

        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Fallback energy-VAD speech segmenter when `silero_vad.onnx` is unavailable.
pub struct FallbackSpeechSegmenter {
    in_speech: bool,
    silence_frames: usize,
    buffer: Vec<f32>,
    pre_roll: Vec<f32>,
}

impl Default for FallbackSpeechSegmenter {
    fn default() -> Self {
        Self {
            in_speech: false,
            silence_frames: 0,
            buffer: Vec::new(),
            pre_roll: Vec::new(),
        }
    }
}

impl FallbackSpeechSegmenter {
    /// Feed one 30ms (480-sample) frame and its VAD flag; returns a completed speech segment.
    pub fn push_frame(&mut self, frame: &[f32], is_speech: bool) -> Option<Vec<f32>> {
        const MAX_PRE_ROLL: usize = 4_800; // 300 ms
        const MIN_SEGMENT_SAMPLES: usize = 6_400; // 400 ms
        const MAX_SEGMENT_SAMPLES: usize = 16_000 * 8; // 8 s
        const END_SILENCE_FRAMES: usize = 15; // ~450 ms

        if is_speech {
            if !self.in_speech {
                self.in_speech = true;
                self.silence_frames = 0;
                self.buffer.clear();
                self.buffer.extend_from_slice(&self.pre_roll);
            } else {
                self.silence_frames = 0;
            }
            self.buffer.extend_from_slice(frame);
            if self.buffer.len() >= MAX_SEGMENT_SAMPLES {
                let seg = std::mem::take(&mut self.buffer);
                self.in_speech = false;
                return Some(seg);
            }
            return None;
        }

        if self.in_speech {
            self.buffer.extend_from_slice(frame);
            self.silence_frames += 1;
            if self.silence_frames >= END_SILENCE_FRAMES {
                self.in_speech = false;
                self.silence_frames = 0;
                let seg = std::mem::take(&mut self.buffer);
                if seg.len() >= MIN_SEGMENT_SAMPLES {
                    return Some(seg);
                }
            }
        } else {
            self.pre_roll.extend_from_slice(frame);
            if self.pre_roll.len() > MAX_PRE_ROLL {
                let excess = self.pre_roll.len() - MAX_PRE_ROLL;
                self.pre_roll.drain(0..excess);
            }
        }

        None
    }
}

// ---------------- Sherpa-ONNX v1.12.30 / v2.0.4 C-API Offline Whisper & Silero VAD ----------------

#[cfg(target_os = "windows")]
mod win_ffi {
    use super::*;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryW(lp_lib_file_name: *const u16) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn SetDllDirectoryW(lp_path_name: *const u16) -> i32;
    }

    pub struct DynLib {
        handle: *mut c_void,
    }

    unsafe impl Send for DynLib {}
    unsafe impl Sync for DynLib {}

    impl DynLib {
        pub unsafe fn load(dll_path: &Path) -> Result<Self, String> {
            if let Some(dir) = dll_path.parent() {
                let mut dir_w: Vec<u16> = dir
                    .to_string_lossy()
                    .encode_utf16()
                    .chain(std::iter::once(0))
                    .collect();
                let _ = SetDllDirectoryW(dir_w.as_mut_ptr());
            }
            let path_w: Vec<u16> = dll_path
                .to_string_lossy()
                .encode_utf16()
                .chain(std::iter::once(0))
                .collect();
            let handle = LoadLibraryW(path_w.as_ptr());
            if handle.is_null() {
                return Err(format!("LoadLibraryW failed for {}", dll_path.display()));
            }
            Ok(Self { handle })
        }

        pub unsafe fn symbol<T: Copy>(&self, name: &str) -> Result<T, String> {
            let cname = CString::new(name).map_err(|_| "Invalid symbol name".to_string())?;
            let ptr = GetProcAddress(self.handle, cname.as_ptr());
            if ptr.is_null() {
                return Err(format!("Missing symbol `{name}` in sherpa-onnx-c-api.dll"));
            }
            Ok(std::mem::transmute_copy(&ptr))
        }
    }

    impl Drop for DynLib {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    let _ = FreeLibrary(self.handle);
                }
            }
        }
    }

    // ---- Shared Config Structs (exact match to sherpa-onnx v1.12.30 c-api.h) ----

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxFeatureConfig {
        sample_rate: i32,
        feature_dim: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxHomophoneReplacerConfig {
        dict_dir: *const c_char,
        lexicon: *const c_char,
        rule_fsts: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineTransducerModelConfig {
        encoder: *const c_char,
        decoder: *const c_char,
        joiner: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineParaformerModelConfig {
        model: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineNemoEncDecCtcModelConfig {
        model: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineWhisperModelConfig {
        encoder: *const c_char,
        decoder: *const c_char,
        language: *const c_char,
        task: *const c_char,
        tail_paddings: i32,
        enable_token_timestamps: i32,
        enable_segment_timestamps: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineCanaryModelConfig {
        encoder: *const c_char,
        decoder: *const c_char,
        src_lang: *const c_char,
        tgt_lang: *const c_char,
        use_pnc: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineFireRedAsrModelConfig {
        encoder: *const c_char,
        decoder: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineFireRedAsrCtcModelConfig {
        model: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineMoonshineModelConfig {
        preprocessor: *const c_char,
        encoder: *const c_char,
        uncached_decoder: *const c_char,
        cached_decoder: *const c_char,
        merged_decoder: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineTdnnModelConfig {
        model: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineLMConfig {
        model: *const c_char,
        scale: f32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineSenseVoiceModelConfig {
        model: *const c_char,
        language: *const c_char,
        use_itn: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineDolphinModelConfig {
        model: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineZipformerCtcModelConfig {
        model: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineWenetCtcModelConfig {
        model: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineOmnilingualAsrCtcModelConfig {
        model: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineFunASRNanoModelConfig {
        encoder_adaptor: *const c_char,
        llm: *const c_char,
        embedding: *const c_char,
        tokenizer: *const c_char,
        system_prompt: *const c_char,
        user_prompt: *const c_char,
        max_new_tokens: i32,
        temperature: f32,
        top_p: f32,
        seed: i32,
        language: *const c_char,
        itn: i32,
        hotwords: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineMedAsrCtcModelConfig {
        model: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineQwen3ASRModelConfig {
        conv_frontend: *const c_char,
        encoder: *const c_char,
        decoder: *const c_char,
        tokenizer: *const c_char,
        max_total_len: i32,
        max_new_tokens: i32,
        temperature: f32,
        top_p: f32,
        seed: i32,
        hotwords: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineCohereTranscribeModelConfig {
        encoder: *const c_char,
        decoder: *const c_char,
        language: *const c_char,
        use_punct: i32,
        use_itn: i32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineW2vBertCtcModelConfig {
        model: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxKaldiModelConfig {
        model_dir: *const c_char,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SherpaOnnxOfflineCtcFstDecoderConfig {
        graph: *const c_char,
        max_active: i32,
    }

    #[repr(C)]
    struct SherpaOnnxOfflineModelConfig {
        transducer: SherpaOnnxOfflineTransducerModelConfig,
        paraformer: SherpaOnnxOfflineParaformerModelConfig,
        nemo_ctc: SherpaOnnxOfflineNemoEncDecCtcModelConfig,
        whisper: SherpaOnnxOfflineWhisperModelConfig,
        tdnn: SherpaOnnxOfflineTdnnModelConfig,
        tokens: *const c_char,
        num_threads: i32,
        debug: i32,
        provider: *const c_char,
        model_type: *const c_char,
        modeling_unit: *const c_char,
        bpe_vocab: *const c_char,
        telespeech_ctc: *const c_char,
        sense_voice: SherpaOnnxOfflineSenseVoiceModelConfig,
        moonshine: SherpaOnnxOfflineMoonshineModelConfig,
        fire_red_asr: SherpaOnnxOfflineFireRedAsrModelConfig,
        dolphin: SherpaOnnxOfflineDolphinModelConfig,
        zipformer_ctc: SherpaOnnxOfflineZipformerCtcModelConfig,
        canary: SherpaOnnxOfflineCanaryModelConfig,
        wenet_ctc: SherpaOnnxOfflineWenetCtcModelConfig,
        omnilingual: SherpaOnnxOfflineOmnilingualAsrCtcModelConfig,
        medasr: SherpaOnnxOfflineMedAsrCtcModelConfig,
        funasr_nano: SherpaOnnxOfflineFunASRNanoModelConfig,
        fire_red_asr_ctc: SherpaOnnxOfflineFireRedAsrCtcModelConfig,
        qwen3_asr: SherpaOnnxOfflineQwen3ASRModelConfig,
        cohere_transcribe: SherpaOnnxOfflineCohereTranscribeModelConfig,
        w2v_bert_ctc: SherpaOnnxOfflineW2vBertCtcModelConfig,
        kaldi: SherpaOnnxKaldiModelConfig,
    }

    #[repr(C)]
    struct SherpaOnnxOfflineRecognizerConfig {
        feat_config: SherpaOnnxFeatureConfig,
        model_config: SherpaOnnxOfflineModelConfig,
        lm_config: SherpaOnnxOfflineLMConfig,
        decoding_method: *const c_char,
        max_active_paths: i32,
        hotwords_file: *const c_char,
        hotwords_score: f32,
        rule_fsts: *const c_char,
        rule_fars: *const c_char,
        blank_penalty: f32,
        hr: SherpaOnnxHomophoneReplacerConfig,
        ctc_fst_decoder_config: SherpaOnnxOfflineCtcFstDecoderConfig,
    }

    #[repr(C)]
    struct SherpaOnnxOfflineRecognizerResult {
        text: *const c_char,
        timestamps: *mut f32,
        count: i32,
        tokens: *const c_char,
        tokens_arr: *const *const c_char,
        json: *const c_char,
        lang: *const c_char,
        emotion: *const c_char,
        event: *const c_char,
    }

    type FnCreateOfflineRecognizer =
        unsafe extern "C" fn(*const SherpaOnnxOfflineRecognizerConfig) -> *const c_void;
    type FnDestroyOfflineRecognizer = unsafe extern "C" fn(*const c_void);
    type FnCreateOfflineStream = unsafe extern "C" fn(*const c_void) -> *const c_void;
    type FnDestroyOfflineStream = unsafe extern "C" fn(*const c_void);
    type FnAcceptWaveformOffline = unsafe extern "C" fn(*const c_void, i32, *const f32, i32);
    type FnDecodeOfflineStream = unsafe extern "C" fn(*const c_void, *const c_void);
    type FnGetOfflineStreamResult =
        unsafe extern "C" fn(*const c_void) -> *const SherpaOnnxOfflineRecognizerResult;
    type FnDestroyOfflineRecognizerResult =
        unsafe extern "C" fn(*const SherpaOnnxOfflineRecognizerResult);

    // ---- Silero VAD Structs (exact match to sherpa-onnx v1.12.30 c-api.h) ----

    #[repr(C)]
    struct SherpaOnnxSileroVadModelConfig {
        model: *const c_char,
        threshold: f32,
        min_silence_duration: f32,
        min_speech_duration: f32,
        window_size: i32,
        max_speech_duration: f32,
    }

    #[repr(C)]
    struct SherpaOnnxTenVadModelConfig {
        model: *const c_char,
        threshold: f32,
        min_silence_duration: f32,
        min_speech_duration: f32,
        window_size: i32,
        max_speech_duration: f32,
    }

    #[repr(C)]
    struct SherpaOnnxVadModelConfig {
        silero_vad: SherpaOnnxSileroVadModelConfig,
        sample_rate: i32,
        num_threads: i32,
        provider: *const c_char,
        debug: i32,
        ten_vad: SherpaOnnxTenVadModelConfig,
    }

    #[repr(C)]
    struct SherpaOnnxSpeechSegment {
        start: i32,
        samples: *mut f32,
        n: i32,
    }

    type FnCreateVad =
        unsafe extern "C" fn(*const SherpaOnnxVadModelConfig, f32) -> *const c_void;
    type FnDestroyVad = unsafe extern "C" fn(*const c_void);
    type FnVadAcceptWaveform = unsafe extern "C" fn(*const c_void, *const f32, i32);
    type FnVadEmpty = unsafe extern "C" fn(*const c_void) -> i32;
    type FnVadDetected = unsafe extern "C" fn(*const c_void) -> i32;
    type FnVadFront = unsafe extern "C" fn(*const c_void) -> *const SherpaOnnxSpeechSegment;
    type FnVadPop = unsafe extern "C" fn(*const c_void);
    type FnDestroySegment = unsafe extern "C" fn(*const SherpaOnnxSpeechSegment);

    /// Local offline Whisper recognizer powered by Sherpa-ONNX C-API.
    pub struct SherpaOnnxWhisperRecognizer {
        _lib: DynLib,
        recognizer: *const c_void,
        fn_destroy_recognizer: FnDestroyOfflineRecognizer,
        fn_create_stream: FnCreateOfflineStream,
        fn_destroy_stream: FnDestroyOfflineStream,
        fn_accept_waveform: FnAcceptWaveformOffline,
        fn_decode: FnDecodeOfflineStream,
        fn_get_result: FnGetOfflineStreamResult,
        fn_destroy_result: FnDestroyOfflineRecognizerResult,
    }

    unsafe impl Send for SherpaOnnxWhisperRecognizer {}

    impl SherpaOnnxWhisperRecognizer {
        pub fn load(files: &WhisperFiles) -> Result<Self, AsrError> {
            unsafe {
                let lib = DynLib::load(&files.dll).map_err(AsrError::Runtime)?;
                let fn_create_recognizer: FnCreateOfflineRecognizer = lib
                    .symbol("SherpaOnnxCreateOfflineRecognizer")
                    .map_err(AsrError::Runtime)?;
                let fn_destroy_recognizer: FnDestroyOfflineRecognizer = lib
                    .symbol("SherpaOnnxDestroyOfflineRecognizer")
                    .map_err(AsrError::Runtime)?;
                let fn_create_stream: FnCreateOfflineStream = lib
                    .symbol("SherpaOnnxCreateOfflineStream")
                    .map_err(AsrError::Runtime)?;
                let fn_destroy_stream: FnDestroyOfflineStream = lib
                    .symbol("SherpaOnnxDestroyOfflineStream")
                    .map_err(AsrError::Runtime)?;
                let fn_accept_waveform: FnAcceptWaveformOffline = lib
                    .symbol("SherpaOnnxAcceptWaveformOffline")
                    .map_err(AsrError::Runtime)?;
                let fn_decode: FnDecodeOfflineStream = lib
                    .symbol("SherpaOnnxDecodeOfflineStream")
                    .map_err(AsrError::Runtime)?;
                let fn_get_result: FnGetOfflineStreamResult = lib
                    .symbol("SherpaOnnxGetOfflineStreamResult")
                    .map_err(AsrError::Runtime)?;
                let fn_destroy_result: FnDestroyOfflineRecognizerResult = lib
                    .symbol("SherpaOnnxDestroyOfflineRecognizerResult")
                    .map_err(AsrError::Runtime)?;

                let c_encoder = CString::new(files.encoder.to_string_lossy().as_ref())
                    .map_err(|_| AsrError::Runtime("Invalid whisper encoder path".to_string()))?;
                let c_decoder = CString::new(files.decoder.to_string_lossy().as_ref())
                    .map_err(|_| AsrError::Runtime("Invalid whisper decoder path".to_string()))?;
                let c_tokens = CString::new(files.tokens.to_string_lossy().as_ref())
                    .map_err(|_| AsrError::Runtime("Invalid whisper tokens path".to_string()))?;
                let c_lang = CString::new("en").unwrap();
                let c_task = CString::new("transcribe").unwrap();
                let c_provider = CString::new("cpu").unwrap();
                let c_decoding = CString::new("greedy_search").unwrap();
                let c_empty = CString::new("").unwrap();

                let mut config: SherpaOnnxOfflineRecognizerConfig = std::mem::zeroed();
                config.feat_config = SherpaOnnxFeatureConfig {
                    sample_rate: 16_000,
                    feature_dim: 80,
                };
                config.model_config.whisper = SherpaOnnxOfflineWhisperModelConfig {
                    encoder: c_encoder.as_ptr(),
                    decoder: c_decoder.as_ptr(),
                    language: c_lang.as_ptr(),
                    task: c_task.as_ptr(),
                    tail_paddings: -1,
                    enable_token_timestamps: 0,
                    enable_segment_timestamps: 0,
                };
                config.model_config.tokens = c_tokens.as_ptr();
                config.model_config.num_threads = 4;
                config.model_config.debug = 0;
                config.model_config.provider = c_provider.as_ptr();
                config.model_config.model_type = c_empty.as_ptr();
                config.decoding_method = c_decoding.as_ptr();
                config.max_active_paths = 4;

                let recognizer = fn_create_recognizer(&config);
                if recognizer.is_null() {
                    return Err(AsrError::Runtime(
                        "SherpaOnnxCreateOfflineRecognizer returned null for Whisper model"
                            .to_string(),
                    ));
                }

                Ok(Self {
                    _lib: lib,
                    recognizer,
                    fn_destroy_recognizer,
                    fn_create_stream,
                    fn_destroy_stream,
                    fn_accept_waveform,
                    fn_decode,
                    fn_get_result,
                    fn_destroy_result,
                })
            }
        }

        pub fn decode_segment(&self, samples: &[f32]) -> Result<String, AsrError> {
            if samples.len() < 1_600 {
                return Ok(String::new());
            }
            unsafe {
                let stream = (self.fn_create_stream)(self.recognizer);
                if stream.is_null() {
                    return Err(AsrError::Runtime(
                        "SherpaOnnxCreateOfflineStream returned null".to_string(),
                    ));
                }
                (self.fn_accept_waveform)(stream, 16_000, samples.as_ptr(), samples.len() as i32);
                (self.fn_decode)(self.recognizer, stream);
                let res_ptr = (self.fn_get_result)(stream);
                let text = if !res_ptr.is_null() && !(*res_ptr).text.is_null() {
                    CStr::from_ptr((*res_ptr).text)
                        .to_string_lossy()
                        .trim()
                        .to_string()
                } else {
                    String::new()
                };
                if !res_ptr.is_null() {
                    (self.fn_destroy_result)(res_ptr);
                }
                (self.fn_destroy_stream)(stream);
                Ok(text)
            }
        }
    }

    impl Drop for SherpaOnnxWhisperRecognizer {
        fn drop(&mut self) {
            unsafe {
                if !self.recognizer.is_null() {
                    (self.fn_destroy_recognizer)(self.recognizer);
                }
            }
        }
    }

    /// Silero VAD powered by Sherpa-ONNX C-API (512-sample windows at 16 kHz).
    pub struct SherpaOnnxSileroVad {
        _lib: DynLib,
        vad: *const c_void,
        pending: Vec<f32>,
        fn_destroy: FnDestroyVad,
        fn_accept: FnVadAcceptWaveform,
        fn_empty: FnVadEmpty,
        fn_detected: FnVadDetected,
        fn_front: FnVadFront,
        fn_pop: FnVadPop,
        fn_destroy_segment: FnDestroySegment,
    }

    unsafe impl Send for SherpaOnnxSileroVad {}

    impl SherpaOnnxSileroVad {
        pub fn load(dll_path: &Path, model_path: &Path) -> Result<Self, AsrError> {
            unsafe {
                let lib = DynLib::load(dll_path).map_err(AsrError::Runtime)?;
                let fn_create: FnCreateVad = lib
                    .symbol("SherpaOnnxCreateVoiceActivityDetector")
                    .map_err(AsrError::Runtime)?;
                let fn_destroy: FnDestroyVad = lib
                    .symbol("SherpaOnnxDestroyVoiceActivityDetector")
                    .map_err(AsrError::Runtime)?;
                let fn_accept: FnVadAcceptWaveform = lib
                    .symbol("SherpaOnnxVoiceActivityDetectorAcceptWaveform")
                    .map_err(AsrError::Runtime)?;
                let fn_empty: FnVadEmpty = lib
                    .symbol("SherpaOnnxVoiceActivityDetectorEmpty")
                    .map_err(AsrError::Runtime)?;
                let fn_detected: FnVadDetected = lib
                    .symbol("SherpaOnnxVoiceActivityDetectorDetected")
                    .map_err(AsrError::Runtime)?;
                let fn_front: FnVadFront = lib
                    .symbol("SherpaOnnxVoiceActivityDetectorFront")
                    .map_err(AsrError::Runtime)?;
                let fn_pop: FnVadPop = lib
                    .symbol("SherpaOnnxVoiceActivityDetectorPop")
                    .map_err(AsrError::Runtime)?;
                let fn_destroy_segment: FnDestroySegment = lib
                    .symbol("SherpaOnnxDestroySpeechSegment")
                    .map_err(AsrError::Runtime)?;

                let c_model = CString::new(model_path.to_string_lossy().as_ref())
                    .map_err(|_| AsrError::Runtime("Invalid silero_vad path".to_string()))?;
                let c_provider = CString::new("cpu").unwrap();

                let config = SherpaOnnxVadModelConfig {
                    silero_vad: SherpaOnnxSileroVadModelConfig {
                        model: c_model.as_ptr(),
                        threshold: 0.45,
                        min_silence_duration: 0.45,
                        min_speech_duration: 0.25,
                        window_size: 512,
                        max_speech_duration: 10.0,
                    },
                    sample_rate: 16_000,
                    num_threads: 1,
                    provider: c_provider.as_ptr(),
                    debug: 0,
                    ten_vad: SherpaOnnxTenVadModelConfig {
                        model: null(),
                        threshold: 0.5,
                        min_silence_duration: 0.5,
                        min_speech_duration: 0.25,
                        window_size: 256,
                        max_speech_duration: 10.0,
                    },
                };

                let vad = fn_create(&config, 30.0);
                if vad.is_null() {
                    return Err(AsrError::Runtime(
                        "SherpaOnnxCreateVoiceActivityDetector returned null".to_string(),
                    ));
                }

                Ok(Self {
                    _lib: lib,
                    vad,
                    pending: Vec::with_capacity(1024),
                    fn_destroy,
                    fn_accept,
                    fn_empty,
                    fn_detected,
                    fn_front,
                    fn_pop,
                    fn_destroy_segment,
                })
            }
        }

        /// Feed arbitrary 16 kHz PCM samples into Silero VAD (chunked to 512-sample windows).
        pub fn accept_pcm(&mut self, samples: &[f32]) {
            self.pending.extend_from_slice(samples);
            while self.pending.len() >= 512 {
                unsafe {
                    (self.fn_accept)(self.vad, self.pending.as_ptr(), 512);
                }
                self.pending.drain(0..512);
            }
        }

        pub fn is_speech_detected(&self) -> bool {
            unsafe { (self.fn_detected)(self.vad) != 0 }
        }

        pub fn pop_segment(&mut self) -> Option<Vec<f32>> {
            unsafe {
                if (self.fn_empty)(self.vad) != 0 {
                    return None;
                }
                let seg_ptr = (self.fn_front)(self.vad);
                if seg_ptr.is_null() {
                    (self.fn_pop)(self.vad);
                    return None;
                }
                let n = (*seg_ptr).n.max(0) as usize;
                let samples = if n > 0 && !(*seg_ptr).samples.is_null() {
                    std::slice::from_raw_parts((*seg_ptr).samples, n).to_vec()
                } else {
                    Vec::new()
                };
                (self.fn_destroy_segment)(seg_ptr);
                (self.fn_pop)(self.vad);
                if samples.is_empty() {
                    None
                } else {
                    Some(samples)
                }
            }
        }
    }

    impl Drop for SherpaOnnxSileroVad {
        fn drop(&mut self) {
            unsafe {
                if !self.vad.is_null() {
                    (self.fn_destroy)(self.vad);
                }
            }
        }
    }
}

#[cfg(target_os = "windows")]
pub use win_ffi::{SherpaOnnxSileroVad, SherpaOnnxWhisperRecognizer};

#[cfg(not(target_os = "windows"))]
pub struct SherpaOnnxWhisperRecognizer;

#[cfg(not(target_os = "windows"))]
impl SherpaOnnxWhisperRecognizer {
    pub fn load(_files: &WhisperFiles) -> Result<Self, AsrError> {
        Err(AsrError::Runtime(
            "Sherpa-ONNX Whisper loader is currently implemented for Windows".to_string(),
        ))
    }

    pub fn decode_segment(&self, _samples: &[f32]) -> Result<String, AsrError> {
        Ok(String::new())
    }
}

#[cfg(not(target_os = "windows"))]
pub struct SherpaOnnxSileroVad;

#[cfg(not(target_os = "windows"))]
impl SherpaOnnxSileroVad {
    pub fn load(_dll_path: &Path, _model_path: &Path) -> Result<Self, AsrError> {
        Err(AsrError::Runtime(
            "Sherpa-ONNX Silero VAD loader is currently implemented for Windows".to_string(),
        ))
    }

    pub fn accept_pcm(&mut self, _samples: &[f32]) {}
    pub fn is_speech_detected(&self) -> bool {
        false
    }
    pub fn pop_segment(&mut self) -> Option<Vec<f32>> {
        None
    }
}
