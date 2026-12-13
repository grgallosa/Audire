use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use thiserror::Error;

pub const SAMPLE_RATE_HZ: u32 = 16_000;
pub const FRAME_SAMPLES: usize = 480; // 30 ms at 16 kHz mono

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("No audio input devices available")]
    NoDevices,
    #[error("Failed to open microphone device (code {0})")]
    OpenFailed(u32),
    #[error("Audio capture unavailable on this platform")]
    Unavailable,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MicrophoneInfo {
    pub id: String,
    pub name: String,
    pub is_default: bool,
}

/// Lightweight frame-level VAD that skips silence and steady sustained music beds
/// using adaptive noise-floor tracking, speech-band zero-crossing rate, and RMS modulation.
#[derive(Debug, Clone)]
pub struct LightweightVad {
    noise_floor: f32,
    recent_rms: [f32; 8],
    rms_cursor: usize,
    hangover_frames: u8,
}

impl Default for LightweightVad {
    fn default() -> Self {
        Self {
            noise_floor: 0.008,
            recent_rms: [0.0; 8],
            rms_cursor: 0,
            hangover_frames: 0,
        }
    }
}

impl LightweightVad {
    /// Returns true when the 16 kHz mono PCM frame likely contains human speech.
    pub fn is_speech(&mut self, samples: &[f32]) -> bool {
        if samples.is_empty() {
            return false;
        }

        let mut energy = 0.0f32;
        let mut zero_crossings = 0usize;
        let mut prev = samples[0];
        for &s in samples {
            energy += s * s;
            if (s >= 0.0 && prev < 0.0) || (s < 0.0 && prev >= 0.0) {
                zero_crossings += 1;
            }
            prev = s;
        }

        let rms = (energy / samples.len() as f32).sqrt();
        let zcr = zero_crossings as f32 / samples.len() as f32;

        self.recent_rms[self.rms_cursor] = rms;
        self.rms_cursor = (self.rms_cursor + 1) % self.recent_rms.len();

        // Slowly adapt noise floor downward or during quiet frames.
        if rms < self.noise_floor * 1.4 {
            self.noise_floor = (self.noise_floor * 0.94 + rms * 0.06).clamp(0.003, 0.08);
        }

        // Compute short-window RMS variance to skip flat, sustained ambient music beds.
        let mean_rms: f32 = self.recent_rms.iter().sum::<f32>() / self.recent_rms.len() as f32;
        let max_rms = self
            .recent_rms
            .iter()
            .copied()
            .fold(0.0f32, f32::max);
        let min_rms = self
            .recent_rms
            .iter()
            .copied()
            .fold(f32::MAX, f32::min);
        let modulation = if mean_rms > 0.0001 {
            (max_rms - min_rms) / mean_rms
        } else {
            0.0
        };

        let above_floor = rms > (self.noise_floor * 2.2).max(0.015);
        let speech_zcr = (0.02..=0.38).contains(&zcr);
        let not_flat_bed = modulation > 0.14 || rms > self.noise_floor * 4.0;

        if above_floor && speech_zcr && not_flat_bed {
            self.hangover_frames = 6; // ~180 ms hangover to preserve word endings
            true
        } else if self.hangover_frames > 0 {
            self.hangover_frames -= 1;
            true
        } else {
            false
        }
    }
}

pub struct AudioCaptureHandle {
    stop_flag: Arc<AtomicBool>,
    join_handle: Option<JoinHandle<()>>,
}

impl AudioCaptureHandle {
    pub fn stop(&mut self) {
        self.stop_flag.store(true, Ordering::SeqCst);
        if let Some(handle) = self.join_handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for AudioCaptureHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(target_os = "windows")]
mod winmm {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr::null_mut;

    use super::*;

    const WAVE_MAPPER: u32 = 0xFFFF_FFFF;
    const WAVE_FORMAT_PCM: u16 = 1;
    const CALLBACK_NULL: u32 = 0;
    const WHDR_DONE: u32 = 0x0000_0001;
    const MMSYSERR_NOERROR: u32 = 0;

    #[repr(C)]
    struct WaveFormatEx {
        w_format_tag: u16,
        n_channels: u16,
        n_samples_per_sec: u32,
        n_avg_bytes_per_sec: u32,
        n_block_align: u16,
        w_bits_per_sample: u16,
        cb_size: u16,
    }

    #[repr(C)]
    struct WaveHdr {
        lp_data: *mut i8,
        dw_buffer_length: u32,
        dw_bytes_recorded: u32,
        dw_user: usize,
        dw_flags: u32,
        dw_loops: u32,
        lp_next: *mut WaveHdr,
        reserved: usize,
    }

    #[repr(C)]
    struct WaveInCapsW {
        w_mid: u16,
        w_pid: u16,
        v_driver_version: u32,
        sz_pname: [u16; 32],
        dw_formats: u32,
        w_channels: u16,
        w_reserved1: u16,
    }

    #[link(name = "winmm")]
    extern "system" {
        fn waveInGetNumDevs() -> u32;
        fn waveInGetDevCapsW(u_device_id: usize, pwic: *mut WaveInCapsW, cbwic: u32) -> u32;
        fn waveInOpen(
            phwi: *mut *mut c_void,
            u_device_id: u32,
            pwfx: *const WaveFormatEx,
            dw_callback: usize,
            dw_instance: usize,
            fdw_open: u32,
        ) -> u32;
        fn waveInPrepareHeader(hwi: *mut c_void, pwh: *mut WaveHdr, cbwh: u32) -> u32;
        fn waveInUnprepareHeader(hwi: *mut c_void, pwh: *mut WaveHdr, cbwh: u32) -> u32;
        fn waveInAddBuffer(hwi: *mut c_void, pwh: *mut WaveHdr, cbwh: u32) -> u32;
        fn waveInStart(hwi: *mut c_void) -> u32;
        fn waveInStop(hwi: *mut c_void) -> u32;
        fn waveInReset(hwi: *mut c_void) -> u32;
        fn waveInClose(hwi: *mut c_void) -> u32;
    }

    pub fn list_microphones() -> Vec<MicrophoneInfo> {
        let count = unsafe { waveInGetNumDevs() };
        let mut devices = Vec::with_capacity(count as usize);

        for idx in 0..count {
            let mut caps = WaveInCapsW {
                w_mid: 0,
                w_pid: 0,
                v_driver_version: 0,
                sz_pname: [0u16; 32],
                dw_formats: 0,
                w_channels: 0,
                w_reserved1: 0,
            };
            let res = unsafe {
                waveInGetDevCapsW(idx as usize, &mut caps, size_of::<WaveInCapsW>() as u32)
            };
            if res == MMSYSERR_NOERROR {
                let nul_pos = caps
                    .sz_pname
                    .iter()
                    .position(|&c| c == 0)
                    .unwrap_or(caps.sz_pname.len());
                let name = String::from_utf16_lossy(&caps.sz_pname[..nul_pos])
                    .trim()
                    .to_string();
                devices.push(MicrophoneInfo {
                    id: format!("winmm:{idx}"),
                    name: if name.is_empty() {
                        format!("Microphone {}", idx + 1)
                    } else {
                        name
                    },
                    is_default: idx == 0,
                });
            }
        }

        devices
    }

    pub fn start_capture<F>(
        device_id: Option<&str>,
        mut cleaner: super::super::denoise::AudioCleaner,
        mut on_frame: F,
    ) -> Result<AudioCaptureHandle, AudioError>
    where
        F: FnMut(&[f32], bool) + Send + 'static,
    {
        let device_index = device_id
            .and_then(|id| id.strip_prefix("winmm:"))
            .and_then(|num| num.parse::<u32>().ok())
            .unwrap_or(WAVE_MAPPER);

        let format = WaveFormatEx {
            w_format_tag: WAVE_FORMAT_PCM,
            n_channels: 1,
            n_samples_per_sec: SAMPLE_RATE_HZ,
            n_avg_bytes_per_sec: SAMPLE_RATE_HZ * 2,
            n_block_align: 2,
            w_bits_per_sample: 16,
            cb_size: 0,
        };

        // Verify device opens cleanly before returning to caller.
        let mut test_handle: *mut c_void = null_mut();
        let open_res = unsafe {
            waveInOpen(
                &mut test_handle,
                device_index,
                &format,
                0,
                0,
                CALLBACK_NULL,
            )
        };
        if open_res != MMSYSERR_NOERROR {
            return Err(AudioError::OpenFailed(open_res));
        }
        let handle_addr = test_handle as usize;

        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);

        let join_handle = thread::spawn(move || {
            let hwi = handle_addr as *mut c_void;
            const NUM_BUFFERS: usize = 4;
            let buf_bytes = (FRAME_SAMPLES * size_of::<i16>()) as u32;

            let mut pcm_buffers: Vec<Vec<i16>> = (0..NUM_BUFFERS)
                .map(|_| vec![0i16; FRAME_SAMPLES])
                .collect();
            let mut headers: Vec<WaveHdr> = pcm_buffers
                .iter_mut()
                .map(|buf| WaveHdr {
                    lp_data: buf.as_mut_ptr() as *mut i8,
                    dw_buffer_length: buf_bytes,
                    dw_bytes_recorded: 0,
                    dw_user: 0,
                    dw_flags: 0,
                    dw_loops: 0,
                    lp_next: null_mut(),
                    reserved: 0,
                })
                .collect();

            unsafe {
                for hdr in &mut headers {
                    waveInPrepareHeader(hwi, hdr, size_of::<WaveHdr>() as u32);
                    waveInAddBuffer(hwi, hdr, size_of::<WaveHdr>() as u32);
                }
                waveInStart(hwi);
            }

            let mut vad = LightweightVad::default();
            let mut float_buf = vec![0.0f32; FRAME_SAMPLES];

            while !stop_clone.load(Ordering::Relaxed) {
                let mut processed_any = false;
                for i in 0..NUM_BUFFERS {
                    if (headers[i].dw_flags & WHDR_DONE) != 0 {
                        processed_any = true;
                        let sample_count =
                            (headers[i].dw_bytes_recorded as usize / 2).min(FRAME_SAMPLES);
                        for s_idx in 0..sample_count {
                            float_buf[s_idx] = pcm_buffers[i][s_idx] as f32 / 32768.0;
                        }
                        let slice = &mut float_buf[..sample_count];
                        // Pre-VAD / pre-ASR audio cleanup (80 Hz HPF, AGC/limiter, optional GTCRN).
                        cleaner.process_frame(slice);
                        let is_speech = vad.is_speech(slice);
                        on_frame(slice, is_speech);

                        headers[i].dw_bytes_recorded = 0;
                        headers[i].dw_flags &= !WHDR_DONE;
                        unsafe {
                            waveInAddBuffer(hwi, &mut headers[i], size_of::<WaveHdr>() as u32);
                        }
                    }
                }
                if !processed_any {
                    thread::sleep(Duration::from_millis(10));
                }
            }

            unsafe {
                waveInStop(hwi);
                waveInReset(hwi);
                for hdr in &mut headers {
                    waveInUnprepareHeader(hwi, hdr, size_of::<WaveHdr>() as u32);
                }
                waveInClose(hwi);
            }
        });

        Ok(AudioCaptureHandle {
            stop_flag,
            join_handle: Some(join_handle),
        })
    }
}

pub fn list_microphones() -> Vec<MicrophoneInfo> {
    #[cfg(target_os = "windows")]
    {
        winmm::list_microphones()
    }
    #[cfg(not(target_os = "windows"))]
    {
        Vec::new()
    }
}

pub fn start_capture<F>(
    device_id: Option<&str>,
    cleaner: super::denoise::AudioCleaner,
    on_frame: F,
) -> Result<AudioCaptureHandle, AudioError>
where
    F: FnMut(&[f32], bool) + Send + 'static,
{
    #[cfg(target_os = "windows")]
    {
        winmm::start_capture(device_id, cleaner, on_frame)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = (device_id, cleaner, on_frame);
        Err(AudioError::Unavailable)
    }
}
