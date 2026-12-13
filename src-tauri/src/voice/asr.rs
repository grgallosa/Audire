use std::collections::{HashSet, VecDeque};
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::{null, null_mut};

use thiserror::Error;

use crate::bible::canon::BOOKS;
use crate::state::VoiceEngineKind;

pub const DEFAULT_HOTWORDS_SCORE: f32 = 2.0;

#[derive(Debug, Error)]
pub enum AsrError {
    #[error("ASR model path is not configured")]
    NotConfigured,
    #[error("ASR model directory does not exist: {0}")]
    ModelPathNotFound(String),
    #[error("Incomplete Sherpa-ONNX model directory (expected tokens.txt and transducer or CTC .onnx): {0}")]
    IncompleteModel(String),
    #[error("Sherpa-ONNX runtime library (sherpa-onnx-c-api.dll) not found in {0}")]
    RuntimeMissing(String),
    #[error("ASR engine error: {0}")]
    Runtime(String),
}

/// Result returned by a streaming `Transcriber` step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TranscriberOutput {
    pub text: String,
    pub is_final: bool,
}

/// Pluggable streaming speech recognizer interface.
pub trait Transcriber: Send {
    fn engine_kind(&self) -> VoiceEngineKind;
    fn engine_label(&self) -> &'static str;
    fn accept_pcm_16k(&mut self, samples: &[f32]) -> Result<Option<String>, AsrError>;
    fn accept_pcm_16k_event(
        &mut self,
        samples: &[f32],
    ) -> Result<Option<TranscriberOutput>, AsrError> {
        Ok(self.accept_pcm_16k(samples)?.map(|text| TranscriberOutput {
            text,
            is_final: false,
        }))
    }
    fn flush(&mut self) -> Result<Option<String>, AsrError>;
    fn reset(&mut self);
}

/// Deterministic transcriber for offline unit tests and scripted transcript injection.
pub struct MockTranscriber {
    queue: VecDeque<String>,
}

impl MockTranscriber {
    pub fn new(transcripts: Vec<String>) -> Self {
        Self {
            queue: transcripts.into(),
        }
    }
}

impl Transcriber for MockTranscriber {
    fn engine_kind(&self) -> VoiceEngineKind {
        VoiceEngineKind::SherpaOnnxLocal
    }

    fn engine_label(&self) -> &'static str {
        "Sherpa-ONNX Local"
    }

    fn accept_pcm_16k(&mut self, _samples: &[f32]) -> Result<Option<String>, AsrError> {
        Ok(self.queue.pop_front())
    }

    fn flush(&mut self) -> Result<Option<String>, AsrError> {
        Ok(self.queue.pop_front())
    }

    fn reset(&mut self) {
        self.queue.clear();
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SherpaModelKind {
    Transducer {
        encoder: PathBuf,
        decoder: PathBuf,
        joiner: PathBuf,
    },
    Zipformer2Ctc {
        model: PathBuf,
    },
}

#[derive(Debug, Clone)]
pub struct SherpaModelFiles {
    pub dll_path: PathBuf,
    pub tokens: PathBuf,
    pub bpe_vocab: Option<PathBuf>,
    pub kind: SherpaModelKind,
}

impl SherpaModelFiles {
    pub fn is_transducer(&self) -> bool {
        matches!(self.kind, SherpaModelKind::Transducer { .. })
    }

    /// Hotwords apply ONLY to transducer models when `bpe.vocab` is present on disk.
    pub fn supports_bpe_hotwords(&self) -> bool {
        self.is_transducer() && self.bpe_vocab.is_some()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SherpaRuntimeConfig {
    pub hotwords_score: f32,
}

impl Default for SherpaRuntimeConfig {
    fn default() -> Self {
        Self {
            hotwords_score: DEFAULT_HOTWORDS_SCORE,
        }
    }
}

fn find_onnx_matching(dir: &Path, prefix: &str) -> Option<PathBuf> {
    let entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension().and_then(|s| s.to_str()) == Some("onnx")
                && p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().starts_with(prefix))
        })
        .collect();

    entries
        .iter()
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.contains(".int8."))
        })
        .cloned()
        .or_else(|| entries.into_iter().next())
}

/// Locate Sherpa-ONNX runtime DLL, tokens, optional `bpe.vocab`, and transducer or CTC model files.
pub fn resolve_sherpa_files(root_dir: &Path) -> Result<SherpaModelFiles, AsrError> {
    if !root_dir.exists() || !root_dir.is_dir() {
        return Err(AsrError::ModelPathNotFound(
            root_dir.to_string_lossy().to_string(),
        ));
    }

    #[cfg(target_os = "windows")]
    let dll_name = "sherpa-onnx-c-api.dll";
    #[cfg(not(target_os = "windows"))]
    let dll_name = "libsherpa-onnx-c-api.so";

    let dll_path = root_dir.join(dll_name);
    if !dll_path.exists() {
        return Err(AsrError::RuntimeMissing(
            root_dir.to_string_lossy().to_string(),
        ));
    }

    let tokens = root_dir.join("tokens.txt");
    if !tokens.exists() {
        return Err(AsrError::IncompleteModel(
            root_dir.to_string_lossy().to_string(),
        ));
    }

    let bpe_vocab = {
        let candidate = root_dir.join("bpe.vocab");
        if candidate.exists() && candidate.is_file() {
            Some(candidate)
        } else {
            None
        }
    };

    let encoder = find_onnx_matching(root_dir, "encoder");
    let decoder = find_onnx_matching(root_dir, "decoder");
    let joiner = find_onnx_matching(root_dir, "joiner");

    if let (Some(encoder), Some(decoder), Some(joiner)) = (encoder, decoder, joiner) {
        return Ok(SherpaModelFiles {
            dll_path,
            tokens,
            bpe_vocab,
            kind: SherpaModelKind::Transducer {
                encoder,
                decoder,
                joiner,
            },
        });
    }

    if let Some(ctc_model) = find_onnx_matching(root_dir, "model") {
        return Ok(SherpaModelFiles {
            dll_path,
            tokens,
            bpe_vocab,
            kind: SherpaModelKind::Zipformer2Ctc { model: ctc_model },
        });
    }

    Err(AsrError::IncompleteModel(
        root_dir.to_string_lossy().to_string(),
    ))
}

static BUNDLED_RESOURCE_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

/// Register Tauri's resolved `resource_dir()` so packaged builds locate `resources/sherpa-onnx`.
pub fn set_bundled_resource_dir(dir: PathBuf) {
    let _ = BUNDLED_RESOURCE_DIR.set(dir);
}

/// Auto-discover bundled Sherpa-ONNX directory in `resources/sherpa-onnx`.
pub fn resolve_default_sherpa_dir() -> Option<PathBuf> {
    if let Some(res_dir) = BUNDLED_RESOURCE_DIR.get() {
        for candidate in [
            res_dir.join("resources").join("sherpa-onnx"),
            res_dir.join("sherpa-onnx"),
        ] {
            if resolve_sherpa_files(&candidate).is_ok() {
                return Some(candidate);
            }
        }
    }

    let dev_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("resources")
        .join("sherpa-onnx");
    if resolve_sherpa_files(&dev_dir).is_ok() {
        return Some(dev_dir);
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            for candidate in [
                exe_dir.join("resources").join("sherpa-onnx"),
                exe_dir.join("sherpa-onnx"),
            ] {
                if resolve_sherpa_files(&candidate).is_ok() {
                    return Some(candidate);
                }
            }
        }
    }

    None
}

/// Resolve the effective Sherpa-ONNX model directory (explicit user setting or bundled default).
pub fn effective_model_dir(configured: Option<&str>) -> Option<PathBuf> {
    if let Some(raw) = configured {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Some(PathBuf::from(trimmed));
        }
    }
    resolve_default_sherpa_dir()
}

/// Resolve which engine badge should be reported for the current configured model path.
pub fn detect_active_engine(model_path: Option<&str>) -> (VoiceEngineKind, &'static str) {
    if let Some(dir) = effective_model_dir(model_path) {
        if resolve_sherpa_files(&dir).is_ok() {
            return (VoiceEngineKind::SherpaOnnxLocal, "Sherpa-ONNX Local");
        }
    }
    (VoiceEngineKind::WebViewSpeech, "WebView Speech")
}

/// Detect whether `tokens.txt` is predominantly uppercase (standard for English BPE Zipformer).
fn tokens_are_uppercase(tokens_path: &Path) -> bool {
    let Ok(raw) = std::fs::read_to_string(tokens_path) else {
        return true;
    };
    let mut upper = 0usize;
    let mut lower = 0usize;
    for line in raw.lines().take(200) {
        if let Some(tok) = line.split_whitespace().next() {
            if tok.starts_with('<') {
                continue;
            }
            for ch in tok.chars() {
                if ch.is_ascii_uppercase() {
                    upper += 1;
                } else if ch.is_ascii_lowercase() {
                    lower += 1;
                }
            }
        }
    }
    upper >= lower
}

/// Generate a plain-text hotwords file (matching `tokens.txt` casing) covering all 66 canonical
/// book names and common spoken variants (`First Corinthians`, `Second Timothy`, `Psalms`, etc.)
/// for use with Sherpa-ONNX `modified_beam_search` + `modeling_unit = "bpe"` + `bpe.vocab`.
pub fn generate_hotwords_file(model_dir: &Path, tokens_path: &Path) -> Result<PathBuf, AsrError> {
    let uppercase = tokens_are_uppercase(tokens_path);
    let mut phrases: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let mut push_phrase = |raw: &str| {
        let formatted = if uppercase {
            raw.to_ascii_uppercase()
        } else {
            raw.to_ascii_lowercase()
        };
        if seen.insert(formatted.clone()) {
            phrases.push(formatted);
        }
    };

    for book in BOOKS {
        push_phrase(book.name);
        if let Some(rest) = book.name.strip_prefix("1 ") {
            push_phrase(&format!("First {rest}"));
        } else if let Some(rest) = book.name.strip_prefix("2 ") {
            push_phrase(&format!("Second {rest}"));
        } else if let Some(rest) = book.name.strip_prefix("3 ") {
            push_phrase(&format!("Third {rest}"));
        }
    }

    for extra in ["Psalm", "Psalms", "Song of Songs", "Chapter", "Verse", "Verses"] {
        push_phrase(extra);
    }

    let out_path = model_dir.join("audire_hotwords.txt");
    std::fs::write(&out_path, phrases.join("\n"))
        .map_err(|e| AsrError::Runtime(format!("Failed to write hotwords file: {e}")))?;
    Ok(out_path)
}

// ---------------- Sherpa-ONNX v2.0.4 C-API Dynamic FFI ----------------

#[repr(C)]
struct SherpaOnnxOnlineTransducerModelConfig {
    encoder: *const c_char,
    decoder: *const c_char,
    joiner: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOnlineParaformerModelConfig {
    encoder: *const c_char,
    decoder: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOnlineZipformer2CtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOnlineNemoCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOnlineToneCtcModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxKaldiModelConfig {
    model_dir: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOnlineModelConfig {
    transducer: SherpaOnnxOnlineTransducerModelConfig,
    paraformer: SherpaOnnxOnlineParaformerModelConfig,
    zipformer2_ctc: SherpaOnnxOnlineZipformer2CtcModelConfig,
    tokens: *const c_char,
    num_threads: i32,
    provider: *const c_char,
    debug: i32,
    model_type: *const c_char,
    modeling_unit: *const c_char,
    bpe_vocab: *const c_char,
    tokens_buf: *const c_char,
    tokens_buf_size: i32,
    nemo_ctc: SherpaOnnxOnlineNemoCtcModelConfig,
    t_one_ctc: SherpaOnnxOnlineToneCtcModelConfig,
    kaldi: SherpaOnnxKaldiModelConfig,
}

#[repr(C)]
struct SherpaOnnxFeatureConfig {
    sample_rate: i32,
    feature_dim: i32,
}

#[repr(C)]
struct SherpaOnnxOnlineCtcFstDecoderConfig {
    graph: *const c_char,
    max_active: i32,
}

#[repr(C)]
struct SherpaOnnxHomophoneReplacerConfig {
    dict_dir: *const c_char,
    lexicon: *const c_char,
    rule_fsts: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOnlineRecognizerConfig {
    feat_config: SherpaOnnxFeatureConfig,
    model_config: SherpaOnnxOnlineModelConfig,
    decoding_method: *const c_char,
    max_active_paths: i32,
    enable_endpoint: i32,
    rule1_min_trailing_silence: f32,
    rule2_min_trailing_silence: f32,
    rule3_min_utterance_length: f32,
    hotwords_file: *const c_char,
    hotwords_score: f32,
    ctc_fst_decoder_config: SherpaOnnxOnlineCtcFstDecoderConfig,
    rule_fsts: *const c_char,
    rule_fars: *const c_char,
    blank_penalty: f32,
    hotwords_buf: *const c_char,
    hotwords_buf_size: i32,
    hr: SherpaOnnxHomophoneReplacerConfig,
}

#[repr(C)]
struct SherpaOnnxOnlineRecognizerResult {
    text: *const c_char,
    tokens: *const c_char,
    tokens_arr: *const *const c_char,
    timestamps: *mut f32,
    count: i32,
    json: *const c_char,
}

type FnCreateRecognizer =
    unsafe extern "C" fn(*const SherpaOnnxOnlineRecognizerConfig) -> *const c_void;
type FnDestroyRecognizer = unsafe extern "C" fn(*const c_void);
type FnCreateStream = unsafe extern "C" fn(*const c_void) -> *const c_void;
type FnDestroyStream = unsafe extern "C" fn(*const c_void);
type FnAcceptWaveform = unsafe extern "C" fn(*const c_void, i32, *const f32, i32);
type FnIsReady = unsafe extern "C" fn(*const c_void, *const c_void) -> i32;
type FnDecode = unsafe extern "C" fn(*const c_void, *const c_void);
type FnGetResult =
    unsafe extern "C" fn(*const c_void, *const c_void) -> *const SherpaOnnxOnlineRecognizerResult;
type FnDestroyResult = unsafe extern "C" fn(*const SherpaOnnxOnlineRecognizerResult);
type FnIsEndpoint = unsafe extern "C" fn(*const c_void, *const c_void) -> i32;
type FnReset = unsafe extern "C" fn(*const c_void, *const c_void);

#[cfg(target_os = "windows")]
mod win_dl {
    use std::ffi::{c_char, c_void, CString};
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;

    const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;

    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(
            lp_lib_file_name: *const u16,
            h_file: *mut c_void,
            dw_flags: u32,
        ) -> *mut c_void;
        fn GetProcAddress(h_module: *mut c_void, lp_proc_name: *const c_char) -> *mut c_void;
        fn FreeLibrary(h_lib_module: *mut c_void) -> i32;
        fn GetLastError() -> u32;
    }

    pub struct DynLib {
        handle: *mut c_void,
    }

    unsafe impl Send for DynLib {}

    impl DynLib {
        pub fn load(path: &Path) -> Result<Self, String> {
            let wide: Vec<u16> = path
                .as_os_str()
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            let handle = unsafe {
                LoadLibraryExW(
                    wide.as_ptr(),
                    std::ptr::null_mut(),
                    LOAD_WITH_ALTERED_SEARCH_PATH,
                )
            };
            if handle.is_null() {
                let err = unsafe { GetLastError() };
                return Err(format!(
                    "LoadLibraryExW failed for {} (Win32 error {err})",
                    path.display()
                ));
            }
            Ok(Self { handle })
        }

        pub unsafe fn symbol<T>(&self, name: &str) -> Result<T, String> {
            let cname = CString::new(name).map_err(|_| format!("Invalid symbol name {name}"))?;
            let ptr = GetProcAddress(self.handle, cname.as_ptr());
            if ptr.is_null() {
                return Err(format!("Missing symbol {name} in sherpa-onnx-c-api.dll"));
            }
            Ok(std::mem::transmute_copy(&ptr))
        }
    }

    impl Drop for DynLib {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe {
                    FreeLibrary(self.handle);
                }
            }
        }
    }
}

/// Real local offline streaming Sherpa-ONNX recognizer loaded dynamically at runtime.
pub struct SherpaOnnxTranscriber {
    #[cfg(target_os = "windows")]
    _lib: win_dl::DynLib,
    recognizer: *const c_void,
    stream: *const c_void,
    fn_destroy_recognizer: FnDestroyRecognizer,
    fn_destroy_stream: FnDestroyStream,
    fn_accept_waveform: FnAcceptWaveform,
    fn_is_ready: FnIsReady,
    fn_decode: FnDecode,
    fn_get_result: FnGetResult,
    fn_destroy_result: FnDestroyResult,
    fn_is_endpoint: FnIsEndpoint,
    fn_reset: FnReset,
    last_partial: String,
    hotwords_active: bool,
}

unsafe impl Send for SherpaOnnxTranscriber {}

impl SherpaOnnxTranscriber {
    pub fn try_load(model_dir: &Path) -> Result<Self, AsrError> {
        Self::try_load_with_config(model_dir, SherpaRuntimeConfig::default())
    }

    #[cfg(target_os = "windows")]
    pub fn try_load_with_config(
        model_dir: &Path,
        runtime_cfg: SherpaRuntimeConfig,
    ) -> Result<Self, AsrError> {
        let files = resolve_sherpa_files(model_dir)?;
        let lib = win_dl::DynLib::load(&files.dll_path).map_err(AsrError::Runtime)?;

        unsafe {
            let fn_create_recognizer: FnCreateRecognizer = lib
                .symbol("SherpaOnnxCreateOnlineRecognizer")
                .map_err(AsrError::Runtime)?;
            let fn_destroy_recognizer: FnDestroyRecognizer = lib
                .symbol("SherpaOnnxDestroyOnlineRecognizer")
                .map_err(AsrError::Runtime)?;
            let fn_create_stream: FnCreateStream = lib
                .symbol("SherpaOnnxCreateOnlineStream")
                .map_err(AsrError::Runtime)?;
            let fn_destroy_stream: FnDestroyStream = lib
                .symbol("SherpaOnnxDestroyOnlineStream")
                .map_err(AsrError::Runtime)?;
            let fn_accept_waveform: FnAcceptWaveform = lib
                .symbol("SherpaOnnxOnlineStreamAcceptWaveform")
                .map_err(AsrError::Runtime)?;
            let fn_is_ready: FnIsReady = lib
                .symbol("SherpaOnnxIsOnlineStreamReady")
                .map_err(AsrError::Runtime)?;
            let fn_decode: FnDecode = lib
                .symbol("SherpaOnnxDecodeOnlineStream")
                .map_err(AsrError::Runtime)?;
            let fn_get_result: FnGetResult = lib
                .symbol("SherpaOnnxGetOnlineStreamResult")
                .map_err(AsrError::Runtime)?;
            let fn_destroy_result: FnDestroyResult = lib
                .symbol("SherpaOnnxDestroyOnlineRecognizerResult")
                .map_err(AsrError::Runtime)?;
            let fn_is_endpoint: FnIsEndpoint = lib
                .symbol("SherpaOnnxOnlineStreamIsEndpoint")
                .map_err(AsrError::Runtime)?;
            let fn_reset: FnReset = lib
                .symbol("SherpaOnnxOnlineStreamReset")
                .map_err(AsrError::Runtime)?;

            let c_tokens = CString::new(files.tokens.to_string_lossy().as_ref())
                .map_err(|_| AsrError::Runtime("Invalid tokens path".to_string()))?;
            let c_provider = CString::new("cpu").unwrap();
            let c_empty = CString::new("").unwrap();

            let (c_encoder, c_decoder, c_joiner, c_ctc_model) = match &files.kind {
                SherpaModelKind::Transducer {
                    encoder,
                    decoder,
                    joiner,
                } => (
                    Some(
                        CString::new(encoder.to_string_lossy().as_ref())
                            .map_err(|_| AsrError::Runtime("Invalid encoder path".to_string()))?,
                    ),
                    Some(
                        CString::new(decoder.to_string_lossy().as_ref())
                            .map_err(|_| AsrError::Runtime("Invalid decoder path".to_string()))?,
                    ),
                    Some(
                        CString::new(joiner.to_string_lossy().as_ref())
                            .map_err(|_| AsrError::Runtime("Invalid joiner path".to_string()))?,
                    ),
                    None,
                ),
                SherpaModelKind::Zipformer2Ctc { model } => (
                    None,
                    None,
                    None,
                    Some(
                        CString::new(model.to_string_lossy().as_ref())
                            .map_err(|_| AsrError::Runtime("Invalid CTC model path".to_string()))?,
                    ),
                ),
            };

            // Only enable modified_beam_search + hotwords_file + modeling_unit="bpe" when the
            // active model is a transducer AND bpe.vocab exists on disk; otherwise stay on
            // greedy_search cleanly.
            let hotwords_file_path = if files.supports_bpe_hotwords() {
                generate_hotwords_file(model_dir, &files.tokens).ok()
            } else {
                None
            };
            let use_hotwords = hotwords_file_path.is_some();

            let c_decoding = CString::new(if use_hotwords {
                "modified_beam_search"
            } else {
                "greedy_search"
            })
            .unwrap();
            let c_modeling_unit =
                CString::new(if use_hotwords { "bpe" } else { "" }).unwrap();
            let c_bpe_vocab = CString::new(
                files
                    .bpe_vocab
                    .as_ref()
                    .filter(|_| use_hotwords)
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            )
            .unwrap();
            let c_hotwords_file = CString::new(
                hotwords_file_path
                    .as_ref()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default(),
            )
            .unwrap();

            let config = SherpaOnnxOnlineRecognizerConfig {
                feat_config: SherpaOnnxFeatureConfig {
                    sample_rate: 16_000,
                    feature_dim: 80,
                },
                model_config: SherpaOnnxOnlineModelConfig {
                    transducer: SherpaOnnxOnlineTransducerModelConfig {
                        encoder: c_encoder.as_ref().map_or(null(), |s| s.as_ptr()),
                        decoder: c_decoder.as_ref().map_or(null(), |s| s.as_ptr()),
                        joiner: c_joiner.as_ref().map_or(null(), |s| s.as_ptr()),
                    },
                    paraformer: SherpaOnnxOnlineParaformerModelConfig {
                        encoder: null(),
                        decoder: null(),
                    },
                    zipformer2_ctc: SherpaOnnxOnlineZipformer2CtcModelConfig {
                        model: c_ctc_model.as_ref().map_or(null(), |s| s.as_ptr()),
                    },
                    tokens: c_tokens.as_ptr(),
                    num_threads: 2,
                    provider: c_provider.as_ptr(),
                    debug: 0,
                    model_type: c_empty.as_ptr(),
                    modeling_unit: c_modeling_unit.as_ptr(),
                    bpe_vocab: c_bpe_vocab.as_ptr(),
                    tokens_buf: null(),
                    tokens_buf_size: 0,
                    nemo_ctc: SherpaOnnxOnlineNemoCtcModelConfig { model: null() },
                    t_one_ctc: SherpaOnnxOnlineToneCtcModelConfig { model: null() },
                    kaldi: SherpaOnnxKaldiModelConfig { model_dir: null() },
                },
                decoding_method: c_decoding.as_ptr(),
                max_active_paths: 4,
                enable_endpoint: 1,
                rule1_min_trailing_silence: 2.0,
                rule2_min_trailing_silence: 0.9,
                rule3_min_utterance_length: 20.0,
                hotwords_file: c_hotwords_file.as_ptr(),
                hotwords_score: runtime_cfg.hotwords_score.clamp(0.5, 5.0),
                ctc_fst_decoder_config: SherpaOnnxOnlineCtcFstDecoderConfig {
                    graph: c_empty.as_ptr(),
                    max_active: 3000,
                },
                rule_fsts: c_empty.as_ptr(),
                rule_fars: c_empty.as_ptr(),
                blank_penalty: 0.0,
                hotwords_buf: null(),
                hotwords_buf_size: 0,
                hr: SherpaOnnxHomophoneReplacerConfig {
                    dict_dir: c_empty.as_ptr(),
                    lexicon: c_empty.as_ptr(),
                    rule_fsts: c_empty.as_ptr(),
                },
            };

            let recognizer = fn_create_recognizer(&config);
            if recognizer.is_null() {
                return Err(AsrError::Runtime(
                    "SherpaOnnxCreateOnlineRecognizer returned null".to_string(),
                ));
            }

            let stream = fn_create_stream(recognizer);
            if stream.is_null() {
                fn_destroy_recognizer(recognizer);
                return Err(AsrError::Runtime(
                    "SherpaOnnxCreateOnlineStream returned null".to_string(),
                ));
            }

            Ok(Self {
                _lib: lib,
                recognizer,
                stream,
                fn_destroy_recognizer,
                fn_destroy_stream,
                fn_accept_waveform,
                fn_is_ready,
                fn_decode,
                fn_get_result,
                fn_destroy_result,
                fn_is_endpoint,
                fn_reset,
                last_partial: String::new(),
                hotwords_active: use_hotwords,
            })
        }
    }

    #[cfg(not(target_os = "windows"))]
    pub fn try_load_with_config(
        _model_dir: &Path,
        _runtime_cfg: SherpaRuntimeConfig,
    ) -> Result<Self, AsrError> {
        Err(AsrError::Runtime(
            "Dynamic Sherpa-ONNX loader is currently wired for Windows".to_string(),
        ))
    }

    pub fn is_hotwords_active(&self) -> bool {
        self.hotwords_active
    }

    fn read_stream_text(&self) -> String {
        unsafe {
            let res = (self.fn_get_result)(self.recognizer, self.stream);
            if res.is_null() {
                return String::new();
            }
            let text = if (*res).text.is_null() {
                String::new()
            } else {
                CStr::from_ptr((*res).text)
                    .to_string_lossy()
                    .trim()
                    .to_string()
            };
            (self.fn_destroy_result)(res);
            text
        }
    }
}

impl Drop for SherpaOnnxTranscriber {
    fn drop(&mut self) {
        unsafe {
            if !self.stream.is_null() {
                (self.fn_destroy_stream)(self.stream);
                self.stream = null_mut();
            }
            if !self.recognizer.is_null() {
                (self.fn_destroy_recognizer)(self.recognizer);
                self.recognizer = null_mut();
            }
        }
    }
}

impl Transcriber for SherpaOnnxTranscriber {
    fn engine_kind(&self) -> VoiceEngineKind {
        VoiceEngineKind::SherpaOnnxLocal
    }

    fn engine_label(&self) -> &'static str {
        "Sherpa-ONNX Local"
    }

    fn accept_pcm_16k(&mut self, samples: &[f32]) -> Result<Option<String>, AsrError> {
        Ok(self.accept_pcm_16k_event(samples)?.map(|ev| ev.text))
    }

    fn accept_pcm_16k_event(
        &mut self,
        samples: &[f32],
    ) -> Result<Option<TranscriberOutput>, AsrError> {
        if samples.is_empty() {
            return Ok(None);
        }
        unsafe {
            (self.fn_accept_waveform)(
                self.stream,
                16_000,
                samples.as_ptr(),
                samples.len() as i32,
            );
            while (self.fn_is_ready)(self.recognizer, self.stream) != 0 {
                (self.fn_decode)(self.recognizer, self.stream);
            }
        }

        let is_endpoint = unsafe { (self.fn_is_endpoint)(self.recognizer, self.stream) != 0 };
        let text = self.read_stream_text();

        if is_endpoint {
            unsafe {
                (self.fn_reset)(self.recognizer, self.stream);
            }
            self.last_partial.clear();
            if !text.is_empty() {
                return Ok(Some(TranscriberOutput {
                    text,
                    is_final: true,
                }));
            }
            return Ok(None);
        }

        if !text.is_empty() && text != self.last_partial {
            self.last_partial = text.clone();
            return Ok(Some(TranscriberOutput {
                text,
                is_final: false,
            }));
        }

        Ok(None)
    }

    fn flush(&mut self) -> Result<Option<String>, AsrError> {
        let text = self.read_stream_text();
        self.reset();
        if text.is_empty() {
            Ok(None)
        } else {
            Ok(Some(text))
        }
    }

    fn reset(&mut self) {
        unsafe {
            (self.fn_reset)(self.recognizer, self.stream);
        }
        self.last_partial.clear();
    }
}
