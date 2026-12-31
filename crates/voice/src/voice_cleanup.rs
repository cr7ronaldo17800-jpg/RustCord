// RustCord addition (not from Serein); MIT OR Apache-2.0 like the rest of the crate.
//! Real-time 48 kHz Studio voice cleanup pipeline (Stages 2, 4B, 4C, 5B, 7),
//! live 4-stage diagnostic meters, 5-second voice & room calibration wizard, and
//! transparent status reporting.
//!
//! Exact signal order inside `Processing::apply` (strictly BEFORE Soundboard Anywhere):
//!   1. Bypass `agc.rs`, `sonora-ns`, `nnnoiseless` (optional `sonora-aec3` stays pre-denoiser)
//!   2. `HighPass90` — 90 Hz 2nd-order Butterworth rumble filter
//!   3. Core AI Denoiser — DPDFNet-8 / DPDFNet-2 48 kHz HR (or DeepFilterNet3)
//!   4. Close-Mic & "My Voice Only" Isolation — Silero VAD v5 + 20 ms Lookahead Proximity Gate
//!   5. Gate-Aware Studio Voice Engine — Spectral De-Reverb (`dereverb.rs`) + Broadcast Polish
//!      (warmth/de-mud/presence/air EQ + De-Esser + Gate-Aware 3.5:1 Optical Vocal Leveler)
//!   6. [Existing Soundboard Anywhere Injector — DO NOT MODIFY]
//!   7. `soft_limit_minus_1db` — final true-peak soft limiter (-1.0 dBFS)

use crate::Frame;
use std::f32::consts::{FRAC_1_SQRT_2, PI};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

const SR: f32 = 48_000.0;
/// 20 ms lookahead ring buffer at 48 kHz (opens smoothly before first consonant exits).
const LOOKAHEAD: usize = 960;
/// `-1.0 dBFS` ceiling (`10^(-1 / 20)`).
const MINUS_1_DBFS: f32 = 0.891_250_9;
/// `-60 dB` closed-gate silence floor (`10^(-60 / 20)`).
const CLOSED_GAIN: f32 = 0.001;

/// Calibration durations in 20 ms frames.
const CAL_SILENCE_FRAMES: u32 = 150; // 3.0 s
const CAL_SPEECH_FRAMES: u32 = 250; // 5.0 s

/// Background voice rejection preset for Silero VAD v5 + Close-Mic Proximity Gate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum VoiceRejection {
    /// Gate disabled (DPDFNet + optional De-Reverb/Polish only).
    Off = 0,
    /// Moderate VAD + close-mic gating (good for quiet rooms / low-CPU gaming).
    Medium = 1,
    /// Recommended: stronger VAD, 5 dB hysteresis, proximity/directness check.
    #[default]
    Aggressive = 2,
    /// Strictest isolation for noisy rooms and nearby background talkers/TV.
    Strict = 3,
}

impl VoiceRejection {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Off,
            1 => Self::Medium,
            3 => Self::Strict,
            _ => Self::Aggressive,
        }
    }

    pub fn from_setting(s: &str) -> Self {
        match s.trim() {
            "off" => Self::Off,
            "medium" => Self::Medium,
            "strict" => Self::Strict,
            _ => Self::Aggressive,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Medium => "medium",
            Self::Aggressive => "aggressive",
            Self::Strict => "strict",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Medium => "Medium",
            Self::Aggressive => "Aggressive",
            Self::Strict => "Strict",
        }
    }
}

/// Live configuration shared between the Rencord plugin, Voice & Video UI, and audio worker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceCleanupConfig {
    /// Suppression strength / latency-aligned wet-dry mix (`0.0..=1.0`, default `1.0`).
    pub wet_dry: f32,
    /// Close-Mic & Silero VAD background voice rejection preset.
    pub rejection: VoiceRejection,
    /// Calibrated close-mic threshold in dBFS (`-65.0..=-6.0`, default `-36.0`).
    pub close_mic_threshold_db: f32,
    /// Spectral late-tail room echo removal (`0.0..=1.0`, default `0.55`).
    pub dereverb: f32,
    /// Gate-aware broadcast EQ + De-Esser + 3.5:1 optical vocal leveler (`default: true`).
    pub studio_polish: bool,
    /// Automatically step down from `DPDFNet-8` to `DPDFNet-2` on high CPU (`default: false`).
    pub auto_downshift: bool,
}

impl Default for VoiceCleanupConfig {
    fn default() -> Self {
        Self {
            wet_dry: 1.0,
            rejection: VoiceRejection::Aggressive,
            close_mic_threshold_db: -36.0,
            dereverb: 0.55,
            studio_polish: true,
            auto_downshift: false,
        }
    }
}

/// Real-time 4-stage diagnostic meters (all lock-free atomic reads).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CleanupMeters {
    pub raw_db: f32,
    pub post_dpdf_db: f32,
    pub gate_open: bool,
    pub vad_prob: f32,
    pub output_db: f32,
}

impl Default for CleanupMeters {
    fn default() -> Self {
        Self {
            raw_db: -100.0,
            post_dpdf_db: -100.0,
            gate_open: false,
            vad_prob: 0.0,
            output_db: -100.0,
        }
    }
}

/// Transparent live runtime state shown in the UI badge (no silent fallbacks).
#[derive(Clone, Debug, PartialEq)]
pub enum VoiceCleanupState {
    Idle,
    Downloading {
        model: &'static str,
        percent: u8,
        stage: String,
    },
    Loading {
        model: &'static str,
    },
    Active {
        engine: &'static str,
        ms_per_frame: f32,
    },
    AutoSwitched {
        engine: &'static str,
        reason: &'static str,
        ms_per_frame: f32,
    },
    Fallback {
        engine: &'static str,
        reason: String,
    },
    Error(String),
}

impl VoiceCleanupState {
    /// Concise badge text suitable for settings and the voice panel popout.
    pub fn badge_text(&self) -> String {
        match self {
            Self::Idle => "Idle".into(),
            Self::Downloading { model, percent, stage } => {
                if stage.is_empty() {
                    format!("Downloading {model} ({percent}%)...")
                } else {
                    format!("Downloading {stage} ({percent}%)...")
                }
            }
            Self::Loading { model } => format!("Loading {model}..."),
            Self::Active { engine, ms_per_frame } => {
                if *ms_per_frame > 0.01 {
                    format!("Active: {engine} ({ms_per_frame:.1} ms/frame)")
                } else {
                    format!("Active: {engine}")
                }
            }
            Self::AutoSwitched { engine, reason, ms_per_frame } => {
                if *ms_per_frame > 0.01 {
                    format!("Auto-switched to {engine} ({reason}, {ms_per_frame:.1} ms/frame)")
                } else {
                    format!("Auto-switched to {engine} ({reason})")
                }
            }
            Self::Fallback { engine, reason } => format!("Fallback: {engine} ({reason})"),
            Self::Error(msg) => format!("Error: {msg}"),
        }
    }
}

/// Result produced by the 5-second "Calibrate My Voice & Room" wizard.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CalibrationResult {
    pub room_floor_db: f32,
    pub speech_db: f32,
    pub recommended_threshold_db: f32,
}

/// Live progress snapshot of the calibration wizard.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CalibrationState {
    Idle,
    /// Step 1 (3 s): Stay silent so room noise / fan / background plays.
    RoomSilence { elapsed_s: f32, total_s: f32 },
    /// Step 2 (5 s): Speak normally at your usual mic distance.
    UserSpeech { elapsed_s: f32, total_s: f32 },
    /// Completed with measured levels and recommended close-mic threshold.
    Done(CalibrationResult),
}

static WET_DRY: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
static REJECTION: AtomicU8 = AtomicU8::new(VoiceRejection::Aggressive as u8);
static CLOSE_MIC_DB: AtomicU32 = AtomicU32::new((-36.0f32).to_bits());
static DEREVERB: AtomicU32 = AtomicU32::new(0.55f32.to_bits());
static STUDIO_POLISH: AtomicBool = AtomicBool::new(true);
static AUTO_DOWNSHIFT: AtomicBool = AtomicBool::new(false);
static RAW_MIC_BYPASS: AtomicBool = AtomicBool::new(false);
static CLEANUP_STATE: Mutex<VoiceCleanupState> = Mutex::new(VoiceCleanupState::Idle);
static VAD_BADGE: Mutex<String> = Mutex::new(String::new());

// Live 4-stage telemetry atomics (updated by audio worker, read by UI).
static METER_RAW_DB: AtomicU32 = AtomicU32::new((-100.0f32).to_bits());
static METER_POST_DPDF_DB: AtomicU32 = AtomicU32::new((-100.0f32).to_bits());
static METER_GATE_OPEN: AtomicBool = AtomicBool::new(false);
static METER_VAD_PROB: AtomicU32 = AtomicU32::new(0.0f32.to_bits());
static METER_OUT_DB: AtomicU32 = AtomicU32::new((-100.0f32).to_bits());

// Calibration wizard shared state.
static CAL_ACTIVE_PHASE: AtomicU8 = AtomicU8::new(0); // 0=idle, 1=silence, 2=speech, 3=done
static CAL_FRAMES: AtomicU32 = AtomicU32::new(0);
static CAL_FLOOR_DB: AtomicU32 = AtomicU32::new((-60.0f32).to_bits());
static CAL_SPEECH_DB: AtomicU32 = AtomicU32::new((-20.0f32).to_bits());
static CAL_REC_THRESH_DB: AtomicU32 = AtomicU32::new((-36.0f32).to_bits());
static CAL_ACC: Mutex<CalAccumulator> = Mutex::new(CalAccumulator {
    silence_vals: Vec::new(),
    speech_vals: Vec::new(),
});

struct CalAccumulator {
    silence_vals: Vec<f32>,
    speech_vals: Vec<f32>,
}

/// Update the voice cleanup parameters (lock-free, effective on next frame).
pub fn set_voice_cleanup(cfg: &VoiceCleanupConfig) {
    let wet = if cfg.wet_dry.is_finite() { cfg.wet_dry.clamp(0.0, 1.0) } else { 1.0 };
    let db = if cfg.close_mic_threshold_db.is_finite() {
        cfg.close_mic_threshold_db.clamp(-65.0, -6.0)
    } else {
        -36.0
    };
    let drv = if cfg.dereverb.is_finite() { cfg.dereverb.clamp(0.0, 1.0) } else { 0.55 };
    WET_DRY.store(wet.to_bits(), Ordering::Release);
    REJECTION.store(cfg.rejection as u8, Ordering::Release);
    CLOSE_MIC_DB.store(db.to_bits(), Ordering::Release);
    DEREVERB.store(drv.to_bits(), Ordering::Release);
    STUDIO_POLISH.store(cfg.studio_polish, Ordering::Release);
    AUTO_DOWNSHIFT.store(cfg.auto_downshift, Ordering::Release);
}

/// Current voice cleanup parameters.
pub fn voice_cleanup() -> VoiceCleanupConfig {
    VoiceCleanupConfig {
        wet_dry: f32::from_bits(WET_DRY.load(Ordering::Acquire)),
        rejection: VoiceRejection::from_u8(REJECTION.load(Ordering::Acquire)),
        close_mic_threshold_db: f32::from_bits(CLOSE_MIC_DB.load(Ordering::Acquire)),
        dereverb: f32::from_bits(DEREVERB.load(Ordering::Acquire)),
        studio_polish: STUDIO_POLISH.load(Ordering::Acquire),
        auto_downshift: AUTO_DOWNSHIFT.load(Ordering::Acquire),
    }
}

/// Toggle `Raw Mic` vs `Studio Processed` during the Voice & Video loopback Mic Test.
/// Never affects live calls.
pub fn set_raw_mic_bypass(raw: bool) {
    RAW_MIC_BYPASS.store(raw, Ordering::Release);
}

/// Whether the Voice & Video Mic Test currently plays raw unprocessed audio.
pub fn raw_mic_bypass() -> bool {
    RAW_MIC_BYPASS.load(Ordering::Acquire)
}

/// Snapshot of the transparent live voice-cleanup status badge.
pub fn voice_cleanup_status() -> VoiceCleanupState {
    CLEANUP_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

pub(crate) fn set_cleanup_state(state: VoiceCleanupState) {
    let mut slot = CLEANUP_STATE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *slot = state;
}

pub(crate) fn set_vad_download_progress(percent: u8, stage: &str) {
    let mut slot = VAD_BADGE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *slot = format!("Downloading {stage} ({percent}%)...");
}

pub(crate) fn set_vad_badge(text: &str) {
    let mut slot = VAD_BADGE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if slot.as_str() != text {
        slot.clear();
        slot.push_str(text);
    }
}

/// Status string for Silero VAD v5 (`""`, `"Silero VAD v5"`, `"Downloading ..."`, or `"Error: ..."`).
pub fn silero_vad_status() -> String {
    VAD_BADGE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Combined transparent live badge string (e.g. `DPDFNet-8 48kHz (4.1 ms) + Silero VAD v5 + Studio Polish`).
pub fn combined_status_badge() -> (String, u8) {
    let core = voice_cleanup_status();
    let vad = silero_vad_status();
    let cfg = voice_cleanup();
    match core {
        VoiceCleanupState::Error(e) => (format!("Error: {e}"), 2), // red
        VoiceCleanupState::Downloading { .. } | VoiceCleanupState::Loading { .. } => {
            (core.badge_text(), 1) // amber
        }
        VoiceCleanupState::AutoSwitched { .. } | VoiceCleanupState::Fallback { .. } => {
            if vad.starts_with("Error:") {
                (format!("{} | {vad}", core.badge_text()), 2)
            } else {
                (core.badge_text(), 1)
            }
        }
        VoiceCleanupState::Idle => ("Idle".into(), 0),
        VoiceCleanupState::Active { engine, ms_per_frame } => {
            if vad.starts_with("Error:") {
                return (format!("{engine} | {vad}"), 2);
            }
            let mut text = if ms_per_frame > 0.01 {
                format!("{engine} ({ms_per_frame:.1} ms)")
            } else {
                engine.to_string()
            };
            if cfg.rejection != VoiceRejection::Off {
                if !vad.is_empty() {
                    text.push_str(" + ");
                    text.push_str(&vad);
                }
            }
            if cfg.dereverb > 0.01 {
                text.push_str(&format!(" + De-Reverb {:.0}%", cfg.dereverb * 100.0));
            }
            if cfg.studio_polish {
                text.push_str(" + Studio Polish");
            }
            let severity = if vad.starts_with("Downloading") || vad.starts_with("Loading") {
                1
            } else {
                3 // green active
            };
            (text, severity)
        }
    }
}

/// Update live diagnostic meters from the audio worker (lock-free).
pub(crate) fn store_meters(raw_db: f32, post_dpdf_db: f32, gate_open: bool, vad_prob: f32, output_db: f32) {
    METER_RAW_DB.store(raw_db.clamp(-100.0, 0.0).to_bits(), Ordering::Relaxed);
    METER_POST_DPDF_DB.store(post_dpdf_db.clamp(-100.0, 0.0).to_bits(), Ordering::Relaxed);
    METER_GATE_OPEN.store(gate_open, Ordering::Relaxed);
    METER_VAD_PROB.store(vad_prob.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    METER_OUT_DB.store(output_db.clamp(-100.0, 0.0).to_bits(), Ordering::Relaxed);
}

/// Read the latest 4-stage live diagnostic meters.
pub fn cleanup_meters() -> CleanupMeters {
    CleanupMeters {
        raw_db: f32::from_bits(METER_RAW_DB.load(Ordering::Relaxed)),
        post_dpdf_db: f32::from_bits(METER_POST_DPDF_DB.load(Ordering::Relaxed)),
        gate_open: METER_GATE_OPEN.load(Ordering::Relaxed),
        vad_prob: f32::from_bits(METER_VAD_PROB.load(Ordering::Relaxed)),
        output_db: f32::from_bits(METER_OUT_DB.load(Ordering::Relaxed)),
    }
}

/// Restore persisted calibration markers (room floor and speech RMS) on startup.
pub fn set_calibration_markers(room_floor_db: f32, speech_db: f32) {
    if room_floor_db.is_finite() {
        CAL_FLOOR_DB.store(room_floor_db.clamp(-95.0, -5.0).to_bits(), Ordering::Relaxed);
    }
    if speech_db.is_finite() {
        CAL_SPEECH_DB.store(speech_db.clamp(-80.0, 0.0).to_bits(), Ordering::Relaxed);
    }
}

pub fn calibrated_room_floor_db() -> f32 {
    f32::from_bits(CAL_FLOOR_DB.load(Ordering::Relaxed))
}

pub fn calibrated_speech_db() -> f32 {
    f32::from_bits(CAL_SPEECH_DB.load(Ordering::Relaxed))
}

/// Start the 5-second voice & room calibration wizard (3 s silence -> 5 s normal speech).
pub fn start_calibration() {
    let mut acc = CAL_ACC
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    acc.silence_vals.clear();
    acc.speech_vals.clear();
    acc.silence_vals.reserve(CAL_SILENCE_FRAMES as usize);
    acc.speech_vals.reserve(CAL_SPEECH_FRAMES as usize);
    CAL_FRAMES.store(0, Ordering::Release);
    CAL_ACTIVE_PHASE.store(1, Ordering::Release);
}

/// Cancel an active calibration wizard.
pub fn cancel_calibration() {
    CAL_ACTIVE_PHASE.store(0, Ordering::Release);
    CAL_FRAMES.store(0, Ordering::Release);
}

/// Poll the current state of the calibration wizard.
pub fn calibration_state() -> CalibrationState {
    let phase = CAL_ACTIVE_PHASE.load(Ordering::Acquire);
    let frames = CAL_FRAMES.load(Ordering::Acquire);
    match phase {
        1 => CalibrationState::RoomSilence {
            elapsed_s: (frames as f32 * 0.02).min(3.0),
            total_s: 3.0,
        },
        2 => CalibrationState::UserSpeech {
            elapsed_s: (frames as f32 * 0.02).min(5.0),
            total_s: 5.0,
        },
        3 => CalibrationState::Done(CalibrationResult {
            room_floor_db: f32::from_bits(CAL_FLOOR_DB.load(Ordering::Relaxed)),
            speech_db: f32::from_bits(CAL_SPEECH_DB.load(Ordering::Relaxed)),
            recommended_threshold_db: f32::from_bits(CAL_REC_THRESH_DB.load(Ordering::Relaxed)),
        }),
        _ => CalibrationState::Idle,
    }
}

/// Feed one 20 ms post-DPDFNet frame level (dBFS) to the calibration wizard when active.
/// Zero overhead when idle (single relaxed atomic load).
pub(crate) fn feed_calibration_frame(post_dpdf_db: f32) {
    let phase = CAL_ACTIVE_PHASE.load(Ordering::Relaxed);
    if phase != 1 && phase != 2 {
        return;
    }
    let level = post_dpdf_db.clamp(-100.0, 0.0);
    let mut acc = CAL_ACC
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if phase == 1 {
        acc.silence_vals.push(level);
        let n = acc.silence_vals.len() as u32;
        CAL_FRAMES.store(n, Ordering::Release);
        if n >= CAL_SILENCE_FRAMES {
            // 90th-percentile of room floor avoids outliers while capturing steady noise & murmurs.
            acc.silence_vals.sort_by(f32::total_cmp);
            let idx = ((acc.silence_vals.len() * 9) / 10).min(acc.silence_vals.len() - 1);
            CAL_FLOOR_DB.store(acc.silence_vals[idx].to_bits(), Ordering::Relaxed);
            CAL_FRAMES.store(0, Ordering::Release);
            CAL_ACTIVE_PHASE.store(2, Ordering::Release);
        }
    } else if phase == 2 {
        acc.speech_vals.push(level);
        let n = acc.speech_vals.len() as u32;
        CAL_FRAMES.store(n, Ordering::Release);
        if n >= CAL_SPEECH_FRAMES {
            let floor = f32::from_bits(CAL_FLOOR_DB.load(Ordering::Relaxed));
            // Compute average of active speech frames (> floor + 6 dB); fall back to median-top.
            let mut active: Vec<f32> = acc
                .speech_vals
                .iter()
                .copied()
                .filter(|&db| db > floor + 6.0)
                .collect();
            let speech_db = if active.len() >= 10 {
                active.sort_by(f32::total_cmp);
                active[active.len() / 2]
            } else {
                let mut all = acc.speech_vals.clone();
                all.sort_by(f32::total_cmp);
                all[(all.len() * 3) / 4]
            };
            // Bias toward close speech: 11 dB below user's normal RMS, at least +8 dB above floor.
            let recommended = (speech_db - 11.0).max(floor + 8.0).clamp(-60.0, -6.0);
            CAL_SPEECH_DB.store(speech_db.to_bits(), Ordering::Relaxed);
            CAL_REC_THRESH_DB.store(recommended.to_bits(), Ordering::Relaxed);
            CAL_ACTIVE_PHASE.store(3, Ordering::Release);
        }
    }
}

/// Direct Form II Transposed biquad filter (zero allocations, NaN/Inf-safe).
#[derive(Clone, Copy, Debug)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn highpass(freq_hz: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * freq_hz / SR;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: (1.0 + cos_w) * 0.5 / a0,
            b1: -(1.0 + cos_w) / a0,
            b2: (1.0 + cos_w) * 0.5 / a0,
            a1: -2.0 * cos_w / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn bandpass(freq_hz: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * freq_hz / SR;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * q);
        let a0 = 1.0 + alpha;
        Self {
            b0: alpha / a0,
            b1: 0.0,
            b2: -alpha / a0,
            a1: -2.0 * cos_w / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn low_shelf(freq_hz: f32, gain_db: f32, slope: f32) -> Self {
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz / SR;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w * 0.5 * ((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0).max(0.0).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha;
        Self {
            b0: a * ((a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha) / a0,
            b1: 2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w) / a0,
            b2: a * ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
            a1: -2.0 * ((a - 1.0) + (a + 1.0) * cos_w) / a0,
            a2: ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn high_shelf(freq_hz: f32, gain_db: f32, slope: f32) -> Self {
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz / SR;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w * 0.5 * ((a + 1.0 / a) * (1.0 / slope - 1.0) + 2.0).max(0.0).sqrt();
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
        Self {
            b0: a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha) / a0,
            b1: -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w) / a0,
            b2: a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
            a1: 2.0 * ((a - 1.0) - (a + 1.0) * cos_w) / a0,
            a2: ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    fn peaking(freq_hz: f32, gain_db: f32, q: f32) -> Self {
        let a = 10.0f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * freq_hz / SR;
        let (sin_w, cos_w) = w0.sin_cos();
        let alpha = sin_w / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        Self {
            b0: (1.0 + alpha * a) / a0,
            b1: -2.0 * cos_w / a0,
            b2: (1.0 - alpha * a) / a0,
            a1: -2.0 * cos_w / a0,
            a2: (1.0 - alpha / a) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let x = if x.is_finite() { x } else { 0.0 };
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        if y.is_finite() && self.z1.is_finite() && self.z2.is_finite() {
            y
        } else {
            self.z1 = 0.0;
            self.z2 = 0.0;
            0.0
        }
    }
}

/// Stage 2: 2nd-order Butterworth 90 Hz high-pass rumble filter.
/// Strips AC rumble, desk thumps, breath pops, and mic bumps before neural inference.
pub(crate) struct HighPass90 {
    filter: Biquad,
}

impl Default for HighPass90 {
    fn default() -> Self {
        Self {
            filter: Biquad::highpass(90.0, FRAC_1_SQRT_2),
        }
    }
}

impl HighPass90 {
    pub(crate) fn apply(&mut self, frame: &mut Frame) {
        for sample in frame.iter_mut() {
            *sample = self.filter.process(*sample);
        }
    }
}

/// Stage 4B: Calibrated Close-Mic Proximity Gate with 20 ms lookahead ring buffer.
/// Combines:
///   1. Silero VAD v5 speech probability (when ready)
///   2. Pre-leveler calibrated Close-Mic Voice Threshold (with 4–6 dB hysteresis)
///   3. Optional Proximity / Direct-to-Reverb check (Aggressive / Strict modes)
/// Opens smoothly (~4 ms attack) *before* the first consonant exits the 20 ms buffer,
/// holds ~220 ms over intra-word stops, and releases smoothly (~160 ms) to **-60 dB**.
pub(crate) struct LookaheadPauseGate {
    delay: [f32; LOOKAHEAD],
    pos: usize,
    gain: f32,
    is_open: bool,
    hold_samples: u32,
    prox_lp: Biquad,
    slow_energy: f32,
    attack_coeff: f32,
    release_coeff: f32,
}

impl Default for LookaheadPauseGate {
    fn default() -> Self {
        let coeff = |ms: f32| 1.0 - (-1.0 / (ms * 0.001 * SR)).exp();
        Self {
            delay: [0.0; LOOKAHEAD],
            pos: 0,
            gain: CLOSED_GAIN,
            is_open: false,
            hold_samples: 0,
            prox_lp: Biquad::low_shelf(300.0, 6.0, 0.8),
            slow_energy: 1e-6,
            attack_coeff: coeff(4.0),
            release_coeff: coeff(160.0),
        }
    }
}

impl LookaheadPauseGate {
    /// Apply the gate in place; returns `true` when the gate is open (or held open).
    pub(crate) fn apply(
        &mut self,
        frame: &mut Frame,
        rejection: VoiceRejection,
        close_mic_threshold_db: f32,
        vad_prob: Option<f32>,
        voiced_fallback: bool,
    ) -> bool {
        if rejection == VoiceRejection::Off {
            self.gain = 1.0;
            self.is_open = true;
            self.hold_samples = 0;
            return true;
        }
        let (vad_open_th, hysteresis_db, proximity_bonus_db, min_direct_ratio) = match rejection {
            VoiceRejection::Medium => (0.45f32, 6.0f32, 0.0f32, 0.0f32),
            VoiceRejection::Aggressive => (0.60f32, 5.0f32, 0.0f32, 0.25f32),
            VoiceRejection::Strict => (0.75f32, 4.0f32, 3.0f32, 0.45f32),
            VoiceRejection::Off => unreachable!(),
        };

        let mut energy = 0.0f32;
        let mut peak = 0.0f32;
        let mut prox_energy = 0.0f32;
        for &s in frame.iter() {
            if s.is_finite() {
                energy += s * s;
                peak = peak.max(s.abs());
                let p = self.prox_lp.process(s);
                prox_energy += p * p;
            }
        }
        let mean_sq = (energy / frame.len() as f32).max(1e-10);
        let frame_db = 10.0 * mean_sq.log10();

        // Envelope sharpness + low-mid proximity energy help separate direct close speech
        // from diffuse distant echoing voices in the room.
        let crest = peak / mean_sq.sqrt().max(1e-5);
        let prox_ratio = (prox_energy / energy.max(1e-10)).clamp(0.0, 4.0);
        self.slow_energy = self.slow_energy * 0.96 + mean_sq * 0.04;
        let direct_jump = mean_sq / self.slow_energy.max(1e-9);
        let proximity_ok = if min_direct_ratio <= 0.0 {
            true
        } else {
            self.is_open || prox_ratio >= 0.40 || (crest >= 2.1 && direct_jump >= 1.0 + min_direct_ratio)
        };

        let thresh_open = (close_mic_threshold_db + proximity_bonus_db).clamp(-65.0, -6.0);
        let thresh_db = if self.is_open {
            thresh_open - hysteresis_db
        } else {
            thresh_open
        };
        let vad_thresh = if self.is_open {
            (vad_open_th - 0.18).max(0.20)
        } else {
            vad_open_th
        };
        let vad_ok = match vad_prob {
            Some(p) => p >= vad_thresh,
            None => voiced_fallback, // While Silero VAD loads (never silent error; UI badge shows status).
        };

        let should_open = vad_ok && frame_db >= thresh_db && proximity_ok;
        const HOLD_SAMPLES: u32 = 10_560; // 220 ms at 48 kHz.

        for sample in frame.iter_mut() {
            let incoming = if sample.is_finite() { *sample } else { 0.0 };
            let delayed = self.delay[self.pos];
            self.delay[self.pos] = incoming;
            self.pos = (self.pos + 1) % LOOKAHEAD;

            if should_open {
                self.hold_samples = HOLD_SAMPLES;
                self.is_open = true;
            } else if self.hold_samples > 0 {
                self.hold_samples -= 1;
                self.is_open = true;
            } else {
                self.is_open = false;
            }

            let target = if self.is_open { 1.0 } else { CLOSED_GAIN };
            let coeff = if target > self.gain {
                self.attack_coeff
            } else {
                self.release_coeff
            };
            self.gain += coeff * (target - self.gain);
            *sample = delayed * self.gain;
        }
        self.is_open || self.gain > CLOSED_GAIN * 2.0
    }
}

/// Stage 5B: Gate-Aware "Adobe Podcast" Broadcast Vocal Polish Chain.
/// - Warmth low-shelf: `+2.0 dB @ 130 Hz`
/// - De-mud bell: `-3.0 dB @ 280 Hz` (Q = 1.2)
/// - Clarity & Presence bell: `+2.5 dB @ 3.5 kHz` (Q = 1.0)
/// - Air high-shelf: `+1.5 dB @ 10 kHz`
/// - Fast soft De-Esser (sidechain around `7.2 kHz`, up to `-6 dB` attenuation)
/// - Gate-Aware Optical Vocal Leveler / Compressor (3.5:1 soft-knee targeting `-14 dBFS` /
///   `-16 LUFS`, **STRICTLY FROZEN** when the gate is closed so pauses never pump noise!)
pub(crate) struct StudioPolish {
    warm_low: Biquad,
    de_mud: Biquad,
    presence: Biquad,
    air_high: Biquad,
    de_ess_bp: Biquad,
    de_ess_env: f32,
    de_ess_gain: f32,
    leveler_env: f32,
    leveler_gain_db: f32,
    opt_attack: f32,
    opt_release: f32,
    s_attack: f32,
    s_release: f32,
}

impl Default for StudioPolish {
    fn default() -> Self {
        let coeff = |ms: f32| 1.0 - (-1.0 / (ms * 0.001 * SR)).exp();
        Self {
            warm_low: Biquad::low_shelf(130.0, 2.0, 0.8),
            de_mud: Biquad::peaking(280.0, -3.0, 1.2),
            presence: Biquad::peaking(3_500.0, 2.5, 1.0),
            air_high: Biquad::high_shelf(10_000.0, 1.5, 0.8),
            de_ess_bp: Biquad::bandpass(7_200.0, 2.0),
            de_ess_env: 0.0,
            de_ess_gain: 1.0,
            leveler_env: 0.0,
            leveler_gain_db: 0.0,
            opt_attack: coeff(15.0),
            opt_release: coeff(220.0),
            s_attack: coeff(2.0),
            s_release: coeff(45.0),
        }
    }
}

impl StudioPolish {
    /// Process in place. When `gate_open` is `false`, optical leveler state and gain
    /// stay strictly frozen and no boost is applied (zero noise pumping in pauses!).
    pub(crate) fn apply(&mut self, frame: &mut Frame, gate_open: bool) {
        if !gate_open {
            // Freeze leveler and pass closed-gate silence untouched (< -55 dBFS).
            return;
        }
        const THRESH_DB: f32 = -22.0;
        const RATIO: f32 = 3.5;
        const KNEE_DB: f32 = 6.0;
        const TARGET_DB: f32 = -14.0;
        const MAX_MAKEUP_DB: f32 = 6.0;

        for sample in frame.iter_mut() {
            // 1) Broadcast EQ curve.
            let mut x = self.warm_low.process(*sample);
            x = self.de_mud.process(x);
            x = self.presence.process(x);
            x = self.air_high.process(x);

            // 2) Fast soft De-Esser around 6.5–8 kHz.
            let sib = self.de_ess_bp.process(x).abs();
            let sc = if sib > self.de_ess_env {
                self.s_attack
            } else {
                self.s_release
            };
            self.de_ess_env += sc * (sib - self.de_ess_env);
            let sib_db = 20.0 * self.de_ess_env.max(1e-6).log10();
            let de_ess_target_db = if sib_db > -28.0 {
                (-(sib_db + 28.0) * 0.5).max(-6.0)
            } else {
                0.0
            };
            let target_de_ess = 10.0f32.powf(de_ess_target_db / 20.0);
            self.de_ess_gain += 0.08 * (target_de_ess - self.de_ess_gain);
            x *= self.de_ess_gain;

            // 3) Gate-Aware Optical Vocal Leveler / Compressor (3.5:1 soft knee).
            let abs = x.abs();
            let coeff = if abs > self.leveler_env {
                self.opt_attack
            } else {
                self.opt_release
            };
            self.leveler_env += coeff * (abs - self.leveler_env);
            let level_db = 20.0 * self.leveler_env.max(1e-6).log10();
            let over = level_db - THRESH_DB;
            let comp_db = if over <= -KNEE_DB * 0.5 {
                0.0
            } else if over < KNEE_DB * 0.5 {
                let t = over + KNEE_DB * 0.5;
                (1.0 / RATIO - 1.0) * t * t / (2.0 * KNEE_DB)
            } else {
                (1.0 / RATIO - 1.0) * over
            };
            // Gentle auto-makeup toward -14 dBFS / -16 LUFS while speaking.
            let desired_makeup = if level_db > -45.0 {
                (TARGET_DB - (level_db + comp_db)).clamp(0.0, MAX_MAKEUP_DB)
            } else {
                self.leveler_gain_db
            };
            let target_total_db = comp_db + desired_makeup;
            self.leveler_gain_db += 0.002 * (target_total_db - self.leveler_gain_db);
            let gain = 10.0f32.powf(self.leveler_gain_db / 20.0);
            *sample = (x * gain).clamp(-1.5, 1.5);
        }
    }
}

/// Stage 7: Final true-peak safety soft limiter capped smoothly at `-1.0 dBFS` (`0.891`).
#[inline]
pub(crate) fn soft_limit_minus_1db(sample: f32) -> f32 {
    if !sample.is_finite() {
        return 0.0;
    }
    let abs = sample.abs();
    const KNEE: f32 = 0.75;
    if abs <= KNEE {
        sample
    } else {
        let head = MINUS_1_DBFS - KNEE;
        let shaped = KNEE + head * ((abs - KNEE) / head).tanh();
        shaped.min(MINUS_1_DBFS).copysign(sample)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms(samples: &[f32]) -> f32 {
        (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt()
    }

    fn rms_db(samples: &[f32]) -> f32 {
        20.0 * rms(samples).max(1e-9).log10()
    }

    fn sine_rms(freq_hz: f32, amp: f32, frames: usize, apply: &mut impl FnMut(&mut Frame)) -> f32 {
        let mut phase = 0usize;
        let mut out = Vec::with_capacity(frames * 960);
        for _ in 0..frames {
            let mut frame = [0.0f32; 960];
            for s in frame.iter_mut() {
                *s = (2.0 * PI * freq_hz * phase as f32 / SR).sin() * amp;
                phase += 1;
            }
            apply(&mut frame);
            out.extend_from_slice(&frame);
        }
        rms(&out[out.len() / 2..])
    }

    #[test]
    fn highpass_90hz_cuts_rumble_and_preserves_speech_band() {
        let mut hpf_low = HighPass90::default();
        let low_out = sine_rms(30.0, 0.5, 40, &mut |f| hpf_low.apply(f));
        let in_rms = 0.5 / 2.0f32.sqrt();
        let low_drop_db = 20.0 * (in_rms / low_out.max(1e-9)).log10();
        assert!(low_drop_db > 16.0, "30 Hz rumble must drop >16 dB, got {low_drop_db:.1} dB");

        let mut hpf_mid = HighPass90::default();
        let mid_out = sine_rms(1_000.0, 0.5, 40, &mut |f| hpf_mid.apply(f));
        let mid_diff_db = 20.0 * (mid_out / in_rms).log10().abs();
        assert!(mid_diff_db < 0.3, "1 kHz speech must stay flat, diff {mid_diff_db:.2} dB");
    }

    /// Phase 4 Test #2: Close speaker (-14 dBFS) passes cleanly with zero clipped onset,
    /// while distant speaker (-32 dBFS) is attenuated by >= 40 dB.
    #[test]
    fn background_voice_rejection_kills_distant_speaker_without_clipping_onset() {
        let mut gate = LookaheadPauseGate::default();
        let threshold_db = -22.0;

        // 1) Distant room speaker at -32 dBFS (even with high Silero VAD probability 0.90).
        let far_amp = 10.0f32.powf(-32.0 / 20.0) * 2.0f32.sqrt();
        let mut p = 0usize;
        let mut far_out = Vec::new();
        for _ in 0..40 {
            let mut frame: Frame = std::array::from_fn(|_| {
                let v = (2.0 * PI * 300.0 * p as f32 / SR).sin() * far_amp;
                p += 1;
                v
            });
            gate.apply(&mut frame, VoiceRejection::Aggressive, threshold_db, Some(0.90), true);
            far_out.extend_from_slice(&frame);
        }
        let far_drop_db = -32.0 - rms_db(&far_out[20 * 960..]);
        assert!(
            far_drop_db >= 40.0,
            "distant speaker (-32 dBFS) must drop >=40 dB, got {far_drop_db:.1} dB"
        );

        // 2) Close speaker burst at -14 dBFS: 20 ms lookahead opens cleanly before word onset.
        let near_amp = 10.0f32.powf(-14.0 / 20.0) * 2.0f32.sqrt();
        let mut near_frames = Vec::new();
        for _ in 0..8 {
            let mut frame: Frame = std::array::from_fn(|_| {
                let v = (2.0 * PI * 300.0 * p as f32 / SR).sin() * near_amp;
                p += 1;
                v
            });
            gate.apply(&mut frame, VoiceRejection::Aggressive, threshold_db, Some(0.92), true);
            near_frames.push(frame);
        }
        // Frame 0 holds prior delayed silence; frame 1 holds the very first consonant samples.
        let onset_db = rms_db(&near_frames[1]);
        assert!(
            onset_db > -20.0,
            "20 ms lookahead must not clip close-speaker onset (got {onset_db:.1} dBFS)"
        );
    }

    /// Phase 4 Test #3: Closed-gate floor noise must NEVER be boosted by Studio Polish / Leveler.
    #[test]
    fn zero_noise_pumping_during_closed_gate_silence() {
        let mut gate = LookaheadPauseGate::default();
        let mut polish = StudioPolish::default();
        let floor_amp = 10.0f32.powf(-50.0 / 20.0);
        let mut seed = 0x55aa_1234_9876_fedcu64;
        let mut last_out_db = 0.0f32;
        for _ in 0..60 {
            let mut frame: Frame = std::array::from_fn(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * floor_amp
            });
            let open = gate.apply(&mut frame, VoiceRejection::Aggressive, -32.0, Some(0.05), false);
            polish.apply(&mut frame, open);
            last_out_db = rms_db(&frame);
        }
        assert!(
            last_out_db < -55.0,
            "closed-gate output must stay below -55 dBFS (no pumping), got {last_out_db:.1} dBFS"
        );
    }

    #[test]
    fn studio_polish_shapes_eq_and_compresses_smoothly() {
        let mut p_mud = StudioPolish::default();
        let mut p_pres = StudioPolish::default();
        let mud = sine_rms(280.0, 0.05, 40, &mut |f| p_mud.apply(f, true));
        let pres = sine_rms(3_500.0, 0.05, 40, &mut |f| p_pres.apply(f, true));
        assert!(pres > mud * 1.45, "3.5 kHz presence ({pres:.4}) should exceed 280 Hz mud ({mud:.4})");

        let mut p_loud = StudioPolish::default();
        let loud = sine_rms(1_000.0, 0.6, 50, &mut |f| p_loud.apply(f, true));
        assert!(loud.is_finite() && loud < 0.6, "leveler should tame loud peaks (got {loud:.4})");
    }

    #[test]
    fn calibration_wizard_computes_optimal_threshold() {
        let _serial = crate::settings::test_serial();
        start_calibration();
        let floor_db = -52.0f32;
        for _ in 0..CAL_SILENCE_FRAMES {
            feed_calibration_frame(floor_db);
        }
        assert!(matches!(calibration_state(), CalibrationState::UserSpeech { .. }));
        let speech_db = -16.0f32;
        for _ in 0..CAL_SPEECH_FRAMES {
            feed_calibration_frame(speech_db);
        }
        match calibration_state() {
            CalibrationState::Done(res) => {
                assert!((res.room_floor_db - floor_db).abs() < 0.5);
                assert!((res.speech_db - speech_db).abs() < 0.5);
                assert!((res.recommended_threshold_db - (-27.0)).abs() < 0.5);
            }
            other => panic!("expected CalibrationState::Done, got {other:?}"),
        }
        cancel_calibration();
    }

    #[test]
    fn soft_limiter_caps_at_minus_1_dbfs() {
        assert_eq!(soft_limit_minus_1db(0.5), 0.5);
        assert_eq!(soft_limit_minus_1db(f32::NAN), 0.0);
        assert_eq!(soft_limit_minus_1db(f32::INFINITY), 0.0);
        for x in [0.9, 1.5, 5.0, 20.0] {
            let y = soft_limit_minus_1db(x);
            assert!(y > 0.75 && y <= MINUS_1_DBFS + 1e-6);
            assert_eq!(soft_limit_minus_1db(-x), -y);
        }
    }

    /// Phase 4 Test #4: Regression test confirming Soundboard Anywhere's injected PCM stays
    /// strictly AFTER HPF, DPDFNet, Silero VAD + Close-Mic Gate, De-Reverb, Studio Polish,
    /// and the pre-Soundboard `-1 dBFS` limiter. (Does not modify `mic_sound.rs`.)
    #[test]
    fn soundboard_anywhere_bypasses_all_cleanup_dereverb_and_polish_stages() {
        let _serial = crate::settings::test_serial();
        let prev_audio = crate::settings::audio_settings();
        let prev_cleanup = voice_cleanup();
        struct Reset {
            audio: crate::settings::AudioSettings,
            cleanup: VoiceCleanupConfig,
        }
        impl Drop for Reset {
            fn drop(&mut self) {
                crate::settings::set_audio_settings(&self.audio);
                set_voice_cleanup(&self.cleanup);
                set_cleanup_state(VoiceCleanupState::Idle);
            }
        }
        let _reset = Reset { audio: prev_audio, cleanup: prev_cleanup };

        crate::settings::set_audio_settings(&crate::settings::AudioSettings {
            noise_suppression: Some(crate::settings::NoiseSuppressionBackend::DpdfNet8),
            voice_isolation: true,
            echo_cancellation: false,
            automatic_gain_control: true, // must still be bypassed when neural pipeline is active!
            ..Default::default()
        });
        set_voice_cleanup(&VoiceCleanupConfig {
            wet_dry: 1.0,
            rejection: VoiceRejection::Strict,
            close_mic_threshold_db: -20.0,
            dereverb: 0.65,
            studio_polish: true,
            auto_downshift: false,
        });

        let mut processing = crate::settings::Processing::default();
        let mut mic_frame = [0.0f32; 960]; // silent mic — gate fully closed
        let _ = processing.apply(&mut mic_frame);

        let (mut sender, mut player) = crate::mic_sound::channel();
        // 40 Hz sub-bass clip: any accidental HPF/denoiser/dereverb/EQ would crush it.
        let clip: std::sync::Arc<[f32]> = (0..960)
            .map(|i| (2.0 * PI * 40.0 * i as f32 / SR).sin() * 0.6)
            .collect::<Vec<_>>()
            .into();
        let expected_rms = rms(&clip);
        assert!(sender.play_with_mode(clip.clone(), true));

        let mut send_gate = crate::activity::InputGate::default();
        let sent = player.mix_after_gate(&mut send_gate, &mut mic_frame, Some(0), Some(false));
        assert!(sent, "queued soundboard clip must transmit even when gate is closed");
        let out_rms = rms(&mic_frame);
        assert!(
            (out_rms - expected_rms).abs() < 1e-3,
            "injected 40 Hz soundboard PCM must bypass HPF/denoiser/gate/dereverb/polish untouched: expected {expected_rms:.4}, got {out_rms:.4}"
        );
    }
}
