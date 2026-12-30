// RustCord addition (not from Serein); MIT OR Apache-2.0 like the rest of the crate.
//! Real-time 4-stage microphone cleanup pipeline DSP blocks (Stages 1, 3, 4 + final
//! pre-Soundboard `-1 dBFS` soft limiter), plus live diagnostic status and A/B mic bypass.
//!
//! Signal order inside `Processing::apply` (strictly BEFORE Soundboard Anywhere):
//!   1. `HighPass80` — 2nd-order Butterworth 80 Hz rumble filter
//!   2. Core AI Denoiser — DPDFNet-8 / DPDFNet-2 / DeepFilterNet3 / RNNoise / WebRTC NS
//!   3. `LookaheadPauseGate` — 20 ms lookahead "Stay on My Voice" pause & far-voice gate
//!   4. `StudioPolish` — optional broadcast warmth EQ + 3:1 soft-knee vocal compressor
//!   5. `soft_limit_minus_1db` — final safety soft limiter (-1 dBFS) before Soundboard injection

use crate::Frame;
use std::f32::consts::{FRAC_1_SQRT_2, PI};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};
use std::sync::Mutex;

const SR: f32 = 48_000.0;
/// 20 ms lookahead ring buffer at 48 kHz (opens before the first consonant exits).
const LOOKAHEAD: usize = 960;
/// `-1 dBFS` ceiling (`10^(-1 / 20)`).
const MINUS_1_DBFS: f32 = 0.891_250_9;

/// "Stay on My Voice" lookahead pause & far-voice gate preset.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum PauseGateMode {
    /// Disabled (no extra attenuation during pauses or far voices).
    Off = 0,
    /// Gentle: -36 dB pause floor, tolerant far-field rejection.
    #[default]
    Gentle = 1,
    /// Strong: -45 dB pause floor, aggressive far-field speaker & click rejection.
    Strong = 2,
}

impl PauseGateMode {
    fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Off,
            2 => Self::Strong,
            _ => Self::Gentle,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Gentle => "Gentle",
            Self::Strong => "Strong",
        }
    }
}

/// Live configuration shared between the Rencord plugin, Voice & Video UI, and audio worker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceCleanupConfig {
    /// Suppression strength / latency-aligned wet-dry mix (`0.0..=1.0`, default `1.0`).
    pub wet_dry: f32,
    /// Lookahead pause & far-voice gate preset.
    pub pause_gate: PauseGateMode,
    /// Far-voice gate threshold in dBFS (`-65.0..=-15.0`, default `-40.0`).
    pub far_voice_threshold_db: f32,
    /// Optional broadcast warmth EQ + vocal compressor (`default: true`).
    pub studio_polish: bool,
    /// Automatically step down from `DPDFNet-8` to `DPDFNet-2` if sustained CPU load
    /// exceeds 7.5 ms/frame (`default: false` — your chosen engine stays locked).
    pub auto_downshift: bool,
}

impl Default for VoiceCleanupConfig {
    fn default() -> Self {
        Self {
            wet_dry: 1.0,
            pause_gate: PauseGateMode::Gentle,
            far_voice_threshold_db: -40.0,
            studio_polish: true,
            auto_downshift: false,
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

static WET_DRY: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
static PAUSE_GATE_MODE: AtomicU8 = AtomicU8::new(PauseGateMode::Gentle as u8);
static FAR_VOICE_DB: AtomicU32 = AtomicU32::new((-40.0f32).to_bits());
static STUDIO_POLISH: AtomicBool = AtomicBool::new(true);
static AUTO_DOWNSHIFT: AtomicBool = AtomicBool::new(false);
static RAW_MIC_BYPASS: AtomicBool = AtomicBool::new(false);
static CLEANUP_STATE: Mutex<VoiceCleanupState> = Mutex::new(VoiceCleanupState::Idle);

/// Update the 4-stage voice cleanup parameters (lock-free, effective on next frame).
pub fn set_voice_cleanup(cfg: &VoiceCleanupConfig) {
    let wet = if cfg.wet_dry.is_finite() { cfg.wet_dry.clamp(0.0, 1.0) } else { 1.0 };
    let db = if cfg.far_voice_threshold_db.is_finite() {
        cfg.far_voice_threshold_db.clamp(-65.0, -15.0)
    } else {
        -40.0
    };
    WET_DRY.store(wet.to_bits(), Ordering::Release);
    PAUSE_GATE_MODE.store(cfg.pause_gate as u8, Ordering::Release);
    FAR_VOICE_DB.store(db.to_bits(), Ordering::Release);
    STUDIO_POLISH.store(cfg.studio_polish, Ordering::Release);
    AUTO_DOWNSHIFT.store(cfg.auto_downshift, Ordering::Release);
}

/// Current 4-stage voice cleanup parameters.
pub fn voice_cleanup() -> VoiceCleanupConfig {
    VoiceCleanupConfig {
        wet_dry: f32::from_bits(WET_DRY.load(Ordering::Acquire)),
        pause_gate: PauseGateMode::from_u8(PAUSE_GATE_MODE.load(Ordering::Acquire)),
        far_voice_threshold_db: f32::from_bits(FAR_VOICE_DB.load(Ordering::Acquire)),
        studio_polish: STUDIO_POLISH.load(Ordering::Acquire),
        auto_downshift: AUTO_DOWNSHIFT.load(Ordering::Acquire),
    }
}

/// Toggle `Raw Mic` vs `Processed` during the Voice & Video loopback Mic Test.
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

/// Stage 1: 2nd-order Butterworth 80 Hz high-pass rumble filter.
/// Removes desk thumps, mic bumps, breath pops, and AC hum before neural inference.
pub(crate) struct HighPass80 {
    filter: Biquad,
}

impl Default for HighPass80 {
    fn default() -> Self {
        Self {
            filter: Biquad::highpass(80.0, FRAC_1_SQRT_2),
        }
    }
}

impl HighPass80 {
    pub(crate) fn apply(&mut self, frame: &mut Frame) {
        for sample in frame.iter_mut() {
            *sample = self.filter.process(*sample);
        }
    }
}

/// Stage 3: 20 ms lookahead pause & far-voice gate ("Stay on My Voice").
/// Opens smoothly (~5 ms attack) *before* the first consonant exits the delay line,
/// holds briefly over natural intra-word stops, and releases smoothly (~180 ms) down
/// to -36 dB (`Gentle`) or -45 dB (`Strong`) during pauses and far-field voices.
pub(crate) struct LookaheadPauseGate {
    delay: [f32; LOOKAHEAD],
    pos: usize,
    gain: f32,
    hold_samples: u32,
    noise_floor_db: f32,
    floor_seeded: bool,
    env_sq: f32,
    attack_coeff: f32,
    release_coeff: f32,
}

impl Default for LookaheadPauseGate {
    fn default() -> Self {
        let coeff = |ms: f32| 1.0 - (-1.0 / (ms * 0.001 * SR)).exp();
        Self {
            delay: [0.0; LOOKAHEAD],
            pos: 0,
            gain: 1.0,
            hold_samples: 0,
            noise_floor_db: -65.0,
            floor_seeded: false,
            env_sq: 0.0,
            attack_coeff: coeff(5.0),
            release_coeff: coeff(180.0),
        }
    }
}

impl LookaheadPauseGate {
    pub(crate) fn apply(
        &mut self,
        frame: &mut Frame,
        mode: PauseGateMode,
        threshold_db: f32,
        ai_speech_hint: Option<bool>,
    ) {
        if mode == PauseGateMode::Off {
            self.gain = 1.0;
            self.hold_samples = 0;
            return;
        }
        let (floor_gain, effective_thresh_db, min_snr_db, hold_len) = match mode {
            PauseGateMode::Gentle => (0.015_848_93, threshold_db - 6.0, 4.0, 4_800u32), // -36 dB, 100 ms hold
            PauseGateMode::Strong => (0.005_623_41, threshold_db, 8.0, 3_840u32),       // -45 dB, 80 ms hold
            PauseGateMode::Off => unreachable!(),
        };

        // Measure the incoming (20 ms ahead) frame RMS for fast consonant-onset lookahead.
        let mut frame_energy = 0.0f32;
        for &s in frame.iter() {
            if s.is_finite() {
                frame_energy += s * s;
            }
        }
        let frame_db = 10.0 * (frame_energy / frame.len() as f32).max(1e-10).log10();

        if !self.floor_seeded {
            self.noise_floor_db = frame_db.clamp(-85.0, -25.0);
            self.floor_seeded = true;
        } else if frame_db < self.noise_floor_db {
            self.noise_floor_db += 0.25 * (frame_db - self.noise_floor_db);
        } else if self.hold_samples == 0 {
            // Adapt slowly upward on steady floor (fans / continuous distant murmur).
            self.noise_floor_db += 0.03 * (frame_db - self.noise_floor_db);
        }
        self.noise_floor_db = self.noise_floor_db.clamp(-85.0, -20.0);

        let frame_open = frame_db >= effective_thresh_db
            && (frame_db >= self.noise_floor_db + min_snr_db || frame_db >= effective_thresh_db + 12.0)
            && ai_speech_hint != Some(false);

        for sample in frame.iter_mut() {
            let incoming = if sample.is_finite() { *sample } else { 0.0 };
            let delayed = self.delay[self.pos];
            self.delay[self.pos] = incoming;
            self.pos = (self.pos + 1) % LOOKAHEAD;

            // Fast 3 ms envelope detector on the incoming (future) sample.
            self.env_sq += 0.014 * (incoming * incoming - self.env_sq);
            let inst_db = 10.0 * self.env_sq.max(1e-10).log10();
            let onset = inst_db >= effective_thresh_db
                && (inst_db >= self.noise_floor_db + min_snr_db || inst_db >= effective_thresh_db + 12.0);

            if frame_open || onset {
                self.hold_samples = hold_len;
            } else {
                self.hold_samples = self.hold_samples.saturating_sub(1);
            }

            let target = if self.hold_samples > 0 { 1.0 } else { floor_gain };
            let coeff = if target > self.gain {
                self.attack_coeff
            } else {
                self.release_coeff
            };
            self.gain += coeff * (target - self.gain);
            *sample = delayed * self.gain;
        }
    }
}

/// Stage 4: Optional real-time "Studio Voice Polish" (broadcast warmth EQ + 3:1 soft-knee
/// vocal compressor with gentle auto-makeup gain).
pub(crate) struct StudioPolish {
    warm_low: Biquad,
    de_mud: Biquad,
    presence: Biquad,
    env: f32,
    attack_coeff: f32,
    release_coeff: f32,
}

impl Default for StudioPolish {
    fn default() -> Self {
        let coeff = |ms: f32| 1.0 - (-1.0 / (ms * 0.001 * SR)).exp();
        Self {
            warm_low: Biquad::low_shelf(120.0, 1.5, 0.8),
            de_mud: Biquad::peaking(250.0, -2.0, 1.2),
            presence: Biquad::peaking(3_200.0, 2.0, 1.1),
            env: 0.0,
            attack_coeff: coeff(8.0),
            release_coeff: coeff(120.0),
        }
    }
}

impl StudioPolish {
    pub(crate) fn apply(&mut self, frame: &mut Frame) {
        const THRESH_DB: f32 = -18.0;
        const RATIO: f32 = 3.0;
        const KNEE_DB: f32 = 6.0;
        const MAKEUP_DB: f32 = 2.0;

        for sample in frame.iter_mut() {
            let mut x = self.warm_low.process(*sample);
            x = self.de_mud.process(x);
            x = self.presence.process(x);

            let abs = x.abs();
            let coeff = if abs > self.env {
                self.attack_coeff
            } else {
                self.release_coeff
            };
            self.env += coeff * (abs - self.env);

            let level_db = 20.0 * self.env.max(1e-6).log10();
            let over = level_db - THRESH_DB;
            let reduction_db = if over <= -KNEE_DB * 0.5 {
                0.0
            } else if over < KNEE_DB * 0.5 {
                let t = over + KNEE_DB * 0.5;
                (1.0 / RATIO - 1.0) * t * t / (2.0 * KNEE_DB)
            } else {
                (1.0 / RATIO - 1.0) * over
            };
            let gain = 10.0f32.powf((reduction_db + MAKEUP_DB) / 20.0);
            *sample = (x * gain).clamp(-1.5, 1.5);
        }
    }
}

/// Final pre-Soundboard safety soft limiter capped smoothly at `-1 dBFS` (`0.891`).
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
    fn highpass_80hz_cuts_rumble_and_preserves_speech_band() {
        let mut hpf_low = HighPass80::default();
        let low_out = sine_rms(30.0, 0.5, 40, &mut |f| hpf_low.apply(f));
        let in_rms = 0.5 / 2.0f32.sqrt();
        let low_drop_db = 20.0 * (in_rms / low_out.max(1e-9)).log10();
        assert!(low_drop_db > 14.0, "30 Hz rumble must drop >14 dB, got {low_drop_db:.1} dB");

        let mut hpf_mid = HighPass80::default();
        let mid_out = sine_rms(1_000.0, 0.5, 40, &mut |f| hpf_mid.apply(f));
        let mid_diff_db = 20.0 * (mid_out / in_rms).log10().abs();
        assert!(mid_diff_db < 0.3, "1 kHz speech must stay flat, diff {mid_diff_db:.2} dB");
    }

    #[test]
    fn lookahead_pause_gate_silences_floor_without_clipping_speech_onset() {
        let mut gate = LookaheadPauseGate::default();
        // 1) Feed 1.5 s of steady noise floor at -32 dBFS (above threshold, but zero SNR above floor).
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut floor_out = Vec::new();
        for _ in 0..75 {
            let mut frame = [0.0f32; 960];
            for s in frame.iter_mut() {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *s = ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * 0.043;
            }
            gate.apply(&mut frame, PauseGateMode::Strong, -40.0, Some(true));
            floor_out.extend_from_slice(&frame);
        }
        let tail_rms = rms(&floor_out[floor_out.len() - 9_600..]);
        let floor_drop_db = 20.0 * (0.025 / tail_rms.max(1e-9)).log10();
        assert!(floor_drop_db > 30.0, "steady floor must be attenuated >30 dB, got {floor_drop_db:.1} dB");

        // 2) Inject a sudden speech burst at -12 dBFS (0.25 RMS): the 20 ms lookahead must
        //    open before the onset exits the delay line.
        let mut onset_frames = Vec::new();
        let mut p = 0usize;
        for _ in 0..10 {
            let mut frame = [0.0f32; 960];
            for s in frame.iter_mut() {
                *s = (2.0 * PI * 300.0 * p as f32 / SR).sin() * 0.35;
                p += 1;
            }
            gate.apply(&mut frame, PauseGateMode::Strong, -40.0, Some(true));
            onset_frames.push(frame);
        }
        // Frame 0 is the prior delayed floor; frame 1 holds the very first consonant samples.
        let first_word_rms = rms(&onset_frames[1]);
        assert!(
            first_word_rms > 0.15,
            "20 ms lookahead gate must not clip speech onset (got RMS {first_word_rms:.4})"
        );
    }

    #[test]
    fn studio_polish_shapes_eq_and_compresses_smoothly() {
        let mut p_mud = StudioPolish::default();
        let mut p_pres = StudioPolish::default();
        let mud = sine_rms(250.0, 0.05, 40, &mut |f| p_mud.apply(f));
        let pres = sine_rms(3_200.0, 0.05, 40, &mut |f| p_pres.apply(f));
        assert!(pres > mud * 1.35, "3.2 kHz presence ({pres:.4}) should exceed 250 Hz mud ({mud:.4})");

        let mut p_loud = StudioPolish::default();
        let loud = sine_rms(1_000.0, 0.6, 50, &mut |f| p_loud.apply(f));
        assert!(loud.is_finite() && loud < 0.6, "compressor should tame loud peaks (got {loud:.4})");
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

    /// Regression test confirming Soundboard Anywhere's injected PCM stays strictly AFTER
    /// HPF, DPDFNet/AI denoising, the lookahead pause gate, Studio Polish, and the
    /// pre-Soundboard `-1 dBFS` limiter. (Does not modify `mic_sound.rs`.)
    #[test]
    fn soundboard_anywhere_bypasses_all_four_cleanup_stages() {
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
            automatic_gain_control: false,
            ..Default::default()
        });
        set_voice_cleanup(&VoiceCleanupConfig {
            wet_dry: 1.0,
            pause_gate: PauseGateMode::Strong,
            far_voice_threshold_db: -25.0,
            studio_polish: true,
            auto_downshift: false,
        });

        let mut processing = crate::settings::Processing::default();
        let mut mic_frame = [0.0f32; 960]; // silent mic — pause gate fully closed
        let _ = processing.apply(&mut mic_frame);

        let (mut sender, mut player) = crate::mic_sound::channel();
        // Use a 40 Hz sub-bass tone so any accidental HPF / AI denoising / EQ would crush it.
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
            "injected 40 Hz soundboard PCM must bypass HPF/denoiser/gate/polish untouched: expected {expected_rms:.4}, got {out_rms:.4}"
        );
    }
}
