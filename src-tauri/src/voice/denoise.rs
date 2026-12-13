use std::ffi::{c_char, c_void, CString};
use std::path::Path;
use std::ptr::{null, null_mut};

use super::asr::effective_model_dir;

pub const SAMPLE_RATE_HZ: f32 = 16_000.0;
pub const HPF_CUTOFF_HZ: f32 = 80.0;
pub const DEFAULT_ENHANCE_WET_MIX: f32 = 0.7;
const PEAK_LIMIT: f32 = 0.95;

#[derive(Debug, Clone)]
pub struct DenoiseConfig {
    pub enabled: bool,
    pub enhance_model_path: Option<String>,
    pub wet_mix: f32,
}

impl Default for DenoiseConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            enhance_model_path: None,
            wet_mix: DEFAULT_ENHANCE_WET_MIX,
        }
    }
}

/// First-order 80 Hz high-pass filter to strip AC/fan rumble and mic handling thumps.
#[derive(Debug, Clone)]
struct HighPassFilter {
    alpha: f32,
    prev_in: f32,
    prev_out: f32,
}

impl HighPassFilter {
    fn new(cutoff_hz: f32, sample_rate_hz: f32) -> Self {
        let rc = 1.0 / (2.0 * std::f32::consts::PI * cutoff_hz);
        let dt = 1.0 / sample_rate_hz;
        let alpha = rc / (rc + dt);
        Self {
            alpha,
            prev_in: 0.0,
            prev_out: 0.0,
        }
    }

    fn process_in_place(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() {
            let x = *s;
            let y = self.alpha * (self.prev_out + x - self.prev_in);
            self.prev_in = x;
            self.prev_out = y;
            *s = y;
        }
    }
}

/// Gentle RMS auto-gain normalizer with a hard peak limiter clamped below clipping.
#[derive(Debug, Clone)]
struct AutoGainLimiter {
    current_gain: f32,
    target_rms: f32,
    min_active_rms: f32,
    min_gain: f32,
    max_gain: f32,
}

impl Default for AutoGainLimiter {
    fn default() -> Self {
        Self {
            current_gain: 1.0,
            target_rms: 0.12,
            min_active_rms: 0.004,
            min_gain: 0.5,
            max_gain: 6.0,
        }
    }
}

impl AutoGainLimiter {
    fn process_in_place(&mut self, samples: &mut [f32]) {
        if samples.is_empty() {
            return;
        }

        let mean_sq = samples.iter().map(|&s| s * s).sum::<f32>() / samples.len() as f32;
        let rms = mean_sq.sqrt();

        if rms >= self.min_active_rms {
            let desired = (self.target_rms / rms).clamp(self.min_gain, self.max_gain);
            let coeff = if desired < self.current_gain {
                0.28 // faster attack on loud peaks
            } else {
                0.10 // gentle release on quiet speech
            };
            self.current_gain += (desired - self.current_gain) * coeff;
        } else {
            // Gently relax back toward unity during silence so noise floor isn't boosted.
            self.current_gain += (1.0 - self.current_gain) * 0.05;
        }

        let gain = self.current_gain;
        for s in samples.iter_mut() {
            *s = (*s * gain).clamp(-PEAK_LIMIT, PEAK_LIMIT);
        }
    }
}

// ---------------- Optional Sherpa-ONNX Online GTCRN Speech Enhancement FFI ----------------

#[repr(C)]
struct SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig {
    model: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig {
    model: *const c_char,
    attenuation_limit_db: f32,
}

#[repr(C)]
struct SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig {
    enroll_model: *const c_char,
    chunk_model: *const c_char,
    voice_sample: *const c_char,
}

#[repr(C)]
struct SherpaOnnxOfflineSpeechDenoiserModelConfig {
    gtcrn: SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig,
    num_threads: i32,
    debug: i32,
    provider: *const c_char,
    dpdfnet: SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig,
    voxlock: SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig,
}

#[repr(C)]
struct SherpaOnnxOnlineSpeechDenoiserConfig {
    model: SherpaOnnxOfflineSpeechDenoiserModelConfig,
}

#[repr(C)]
struct SherpaOnnxDenoisedAudio {
    samples: *const f32,
    n: i32,
    sample_rate: i32,
}

type FnCreateOnlineDenoiser =
    unsafe extern "C" fn(*const SherpaOnnxOnlineSpeechDenoiserConfig) -> *const c_void;
type FnDestroyOnlineDenoiser = unsafe extern "C" fn(*const c_void);
type FnRunOnlineDenoiser =
    unsafe extern "C" fn(*const c_void, *const f32, i32, i32) -> *const SherpaOnnxDenoisedAudio;
type FnDestroyDenoisedAudio = unsafe extern "C" fn(*const SherpaOnnxDenoisedAudio);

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
                return Err(format!("Failed to load {}", path.display()));
            }
            Ok(Self { handle })
        }

        pub unsafe fn symbol<T>(&self, name: &str) -> Result<T, String> {
            let cname = CString::new(name).map_err(|_| format!("Invalid symbol {name}"))?;
            let ptr = GetProcAddress(self.handle, cname.as_ptr());
            if ptr.is_null() {
                return Err(format!("Missing symbol {name}"));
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

struct GtcrnOnlineEnhancer {
    #[cfg(target_os = "windows")]
    _lib: win_dl::DynLib,
    handle: *const c_void,
    fn_destroy: FnDestroyOnlineDenoiser,
    fn_run: FnRunOnlineDenoiser,
    fn_destroy_audio: FnDestroyDenoisedAudio,
    wet_mix: f32,
}

unsafe impl Send for GtcrnOnlineEnhancer {}

impl GtcrnOnlineEnhancer {
    #[cfg(target_os = "windows")]
    fn try_load(model_path: &Path, sherpa_dir: Option<&Path>, wet_mix: f32) -> Result<Self, String> {
        if !model_path.exists() || !model_path.is_file() {
            return Err(format!(
                "GTCRN enhancement model not found: {}",
                model_path.display()
            ));
        }

        let dll_path = model_path
            .parent()
            .map(|p| p.join("sherpa-onnx-c-api.dll"))
            .filter(|p| p.exists())
            .or_else(|| {
                sherpa_dir
                    .map(|d| d.join("sherpa-onnx-c-api.dll"))
                    .filter(|p| p.exists())
            })
            .ok_or_else(|| "sherpa-onnx-c-api.dll not found for GTCRN enhancement".to_string())?;

        let lib = win_dl::DynLib::load(&dll_path)?;

        unsafe {
            let fn_create: FnCreateOnlineDenoiser =
                lib.symbol("SherpaOnnxCreateOnlineSpeechDenoiser")?;
            let fn_destroy: FnDestroyOnlineDenoiser =
                lib.symbol("SherpaOnnxDestroyOnlineSpeechDenoiser")?;
            let fn_run: FnRunOnlineDenoiser = lib.symbol("SherpaOnnxOnlineSpeechDenoiserRun")?;
            let fn_destroy_audio: FnDestroyDenoisedAudio =
                lib.symbol("SherpaOnnxDestroyDenoisedAudio")?;

            let c_model = CString::new(model_path.to_string_lossy().as_ref())
                .map_err(|_| "Invalid GTCRN model path".to_string())?;
            let c_provider = CString::new("cpu").unwrap();

            let config = SherpaOnnxOnlineSpeechDenoiserConfig {
                model: SherpaOnnxOfflineSpeechDenoiserModelConfig {
                    gtcrn: SherpaOnnxOfflineSpeechDenoiserGtcrnModelConfig {
                        model: c_model.as_ptr(),
                    },
                    num_threads: 1,
                    debug: 0,
                    provider: c_provider.as_ptr(),
                    dpdfnet: SherpaOnnxOfflineSpeechDenoiserDpdfNetModelConfig {
                        model: null(),
                        attenuation_limit_db: 0.0,
                    },
                    voxlock: SherpaOnnxOfflineSpeechDenoiserVoxLockModelConfig {
                        enroll_model: null(),
                        chunk_model: null(),
                        voice_sample: null(),
                    },
                },
            };

            let handle = fn_create(&config);
            if handle.is_null() {
                return Err(format!(
                    "SherpaOnnxCreateOnlineSpeechDenoiser failed for {}",
                    model_path.display()
                ));
            }

            Ok(Self {
                _lib: lib,
                handle,
                fn_destroy,
                fn_run,
                fn_destroy_audio,
                wet_mix: wet_mix.clamp(0.0, 1.0),
            })
        }
    }

    #[cfg(not(target_os = "windows"))]
    fn try_load(_model_path: &Path, _sherpa_dir: Option<&Path>, _wet_mix: f32) -> Result<Self, String> {
        Err("GTCRN dynamic loader is wired for Windows".to_string())
    }

    fn process_in_place(&mut self, samples: &mut [f32]) {
        if samples.is_empty() {
            return;
        }
        unsafe {
            let res = (self.fn_run)(
                self.handle,
                samples.as_ptr(),
                samples.len() as i32,
                SAMPLE_RATE_HZ as i32,
            );
            if res.is_null() {
                return;
            }
            let out_len = ((*res).n.max(0) as usize).min(samples.len());
            if !(*res).samples.is_null() && out_len > 0 {
                let enhanced = std::slice::from_raw_parts((*res).samples, out_len);
                let wet = self.wet_mix;
                let dry = 1.0 - wet;
                for i in 0..out_len {
                    samples[i] = (wet * enhanced[i] + dry * samples[i]).clamp(-PEAK_LIMIT, PEAK_LIMIT);
                }
            }
            (self.fn_destroy_audio)(res);
        }
    }
}

impl Drop for GtcrnOnlineEnhancer {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                (self.fn_destroy)(self.handle);
                self.handle = null_mut();
            }
        }
    }
}

/// Pre-VAD / pre-ASR 16 kHz mono PCM audio cleanup pipeline.
pub struct AudioCleaner {
    enabled: bool,
    hpf: HighPassFilter,
    agc: AutoGainLimiter,
    enhancer: Option<GtcrnOnlineEnhancer>,
    load_warning: Option<String>,
}

impl AudioCleaner {
    pub fn new(config: &DenoiseConfig, asr_model_path: Option<&str>) -> Self {
        let mut enhancer = None;
        let mut load_warning = None;

        if config.enabled {
            if let Some(raw_path) = config
                .enhance_model_path
                .as_deref()
                .map(str::trim)
                .filter(|p| !p.is_empty())
            {
                let sherpa_dir = effective_model_dir(asr_model_path);
                match GtcrnOnlineEnhancer::try_load(
                    Path::new(raw_path),
                    sherpa_dir.as_deref(),
                    config.wet_mix,
                ) {
                    Ok(gtcrn) => enhancer = Some(gtcrn),
                    Err(err) => load_warning = Some(err),
                }
            }
        }

        Self {
            enabled: config.enabled,
            hpf: HighPassFilter::new(HPF_CUTOFF_HZ, SAMPLE_RATE_HZ),
            agc: AutoGainLimiter::default(),
            enhancer,
            load_warning,
        }
    }

    pub fn is_gtcrn_active(&self) -> bool {
        self.enabled && self.enhancer.is_some()
    }

    pub fn load_warning(&self) -> Option<&str> {
        self.load_warning.as_deref()
    }

    /// Clean a 16 kHz mono PCM frame in place. When disabled, passes samples through untouched.
    pub fn process_frame(&mut self, samples: &mut [f32]) {
        if !self.enabled || samples.is_empty() {
            return;
        }
        self.hpf.process_in_place(samples);
        self.agc.process_in_place(samples);
        if let Some(ref mut gtcrn) = self.enhancer {
            gtcrn.process_in_place(samples);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generate_sine(freq_hz: f32, amplitude: f32, num_samples: usize) -> Vec<f32> {
        (0..num_samples)
            .map(|i| {
                let t = i as f32 / SAMPLE_RATE_HZ;
                amplitude * (2.0 * std::f32::consts::PI * freq_hz * t).sin()
            })
            .collect()
    }

    fn rms(samples: &[f32]) -> f32 {
        (samples.iter().map(|&s| s * s).sum::<f32>() / samples.len() as f32).sqrt()
    }

    #[test]
    fn high_pass_attenuates_40hz_rumble_and_preserves_1khz_speech() {
        let mut hpf_low = HighPassFilter::new(HPF_CUTOFF_HZ, SAMPLE_RATE_HZ);
        let mut rumble = generate_sine(40.0, 0.4, 3_200);
        let in_rumble_rms = rms(&rumble[1_600..]);
        hpf_low.process_in_place(&mut rumble);
        let out_rumble_rms = rms(&rumble[1_600..]);
        assert!(
            out_rumble_rms < in_rumble_rms * 0.6,
            "expected 40 Hz rumble to be attenuated significantly: in={in_rumble_rms}, out={out_rumble_rms}"
        );

        let mut hpf_speech = HighPassFilter::new(HPF_CUTOFF_HZ, SAMPLE_RATE_HZ);
        let mut speech = generate_sine(1_000.0, 0.4, 3_200);
        let in_speech_rms = rms(&speech[1_600..]);
        hpf_speech.process_in_place(&mut speech);
        let out_speech_rms = rms(&speech[1_600..]);
        assert!(
            out_speech_rms > in_speech_rms * 0.95,
            "expected 1 kHz speech energy to be preserved: in={in_speech_rms}, out={out_speech_rms}"
        );
    }

    #[test]
    fn auto_gain_lifts_quiet_speech_and_clamps_within_unit_bounds() {
        let mut cleaner = AudioCleaner::new(&DenoiseConfig::default(), None);

        // Quiet 1 kHz speech-band signal (~0.02 amplitude -> ~0.014 RMS)
        let quiet_in = generate_sine(1_000.0, 0.02, 480);
        let in_rms = rms(&quiet_in);
        let mut last_frame = quiet_in.clone();
        for _ in 0..25 {
            last_frame = quiet_in.clone();
            cleaner.process_frame(&mut last_frame);
        }
        let lifted_rms = rms(&last_frame);
        assert!(
            lifted_rms > in_rms * 2.0,
            "expected quiet speech to be lifted: in={in_rms}, out={lifted_rms}"
        );
        assert!(
            last_frame.iter().all(|&s| (-1.0..=1.0).contains(&s)),
            "lifted samples must stay within [-1.0, 1.0]"
        );

        // Sudden loud spike must be hard-limited below clipping
        let mut loud = generate_sine(1_000.0, 1.8, 480);
        cleaner.process_frame(&mut loud);
        assert!(
            loud.iter().all(|&s| (-1.0..=1.0).contains(&s)),
            "loud peaks must never exceed [-1.0, 1.0]"
        );
    }

    #[test]
    fn bypass_mode_passes_samples_through_untouched() {
        let cfg = DenoiseConfig {
            enabled: false,
            enhance_model_path: None,
            wet_mix: DEFAULT_ENHANCE_WET_MIX,
        };
        let mut cleaner = AudioCleaner::new(&cfg, None);
        let original = generate_sine(40.0, 0.35, 480);
        let mut buf = original.clone();
        cleaner.process_frame(&mut buf);
        assert_eq!(buf, original, "bypass mode must leave samples identical");
    }

    #[test]
    fn missing_gtcrn_model_bypasses_enhancement_cleanly() {
        let cfg = DenoiseConfig {
            enabled: true,
            enhance_model_path: Some("C:/nonexistent/gtcrn_simple.onnx".to_string()),
            wet_mix: DEFAULT_ENHANCE_WET_MIX,
        };
        let mut cleaner = AudioCleaner::new(&cfg, None);
        assert!(!cleaner.is_gtcrn_active());
        assert!(cleaner.load_warning().is_some());

        let mut buf = generate_sine(1_000.0, 0.1, 480);
        cleaner.process_frame(&mut buf);
        assert!(buf.iter().all(|&s| (-1.0..=1.0).contains(&s)));
    }
}
