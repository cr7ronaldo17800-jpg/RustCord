// RustCord addition (not from Serein); MIT OR Apache-2.0 like the rest of the crate.
//! Silero VAD v5.1.2 ONNX voice-activity detector running on a lightweight 3:1
//! anti-aliased decimated 16 kHz copy (512-sample = 32 ms chunks + 64-sample context)
//! while the outgoing microphone voice signal remains untouched at full 48 kHz.
//!
//! Real-time safety contract:
//! - Model downloads, SHA-256 verification, and `ort::Session` creation happen strictly
//!   on a dedicated loader thread, delivered via a single-slot lock-free `rtrb` ring.
//! - Steady-state processing (`push_frame`) allocates zero heap memory and never blocks.
//! - Never silently falls back: load/inference errors are surfaced directly to the UI badge.

use crate::Frame;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

/// Pinned immutable upstream Silero VAD v5.1.2 ONNX model.
pub const SILERO_URL: &str =
    "https://raw.githubusercontent.com/snakers4/silero-vad/v5.1.2/src/silero_vad/data/silero_vad.onnx";
pub const SILERO_FILENAME: &str = "silero_vad.onnx";
pub const SILERO_SIZE: u64 = 2_327_524;
pub const SILERO_SHA256: &str = "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f";

/// Silero VAD v5 16 kHz contract.
const VAD_SR: i64 = 16_000;
const CHUNK: usize = 512;
const CONTEXT: usize = 64;
const INPUT_LEN: usize = CONTEXT + CHUNK; // 576
const STATE_LEN: usize = 2 * 1 * 128; // [2, 1, 128]
/// 31-tap Blackman-windowed low-pass FIR (~6.8 kHz cutoff at 48 kHz) before 3:1 decimation.
const FIR_TAPS: usize = 31;

/// Host callback returning `(runtime_dylib_path, silero_onnx_path)`.
pub type SileroProvisionFn =
    Arc<dyn Fn(&dyn Fn(u8, &str)) -> Result<(PathBuf, PathBuf), String> + Send + Sync>;

static SILERO_HOOK: OnceLock<SileroProvisionFn> = OnceLock::new();

/// Register the host auto-downloader/cache resolver for Silero VAD v5.
pub fn set_silero_hook(provision: SileroProvisionFn) {
    let _ = SILERO_HOOK.set(provision);
}

/// Zero-allocation 3:1 anti-aliased decimator (48 kHz → 16 kHz).
pub(crate) struct Decimator3 {
    coeffs: [f32; FIR_TAPS],
    hist: [f32; FIR_TAPS],
    pos: usize,
    phase: u8,
}

impl Default for Decimator3 {
    fn default() -> Self {
        // Cutoff ~6.8 kHz (well below 16 kHz Nyquist = 8 kHz) with Blackman window.
        let fc = 6_800.0f32 / 48_000.0;
        let mid = (FIR_TAPS - 1) as f32 * 0.5;
        let mut coeffs = [0.0f32; FIR_TAPS];
        let mut sum = 0.0f32;
        for (i, c) in coeffs.iter_mut().enumerate() {
            let n = i as f32 - mid;
            let sinc = if n.abs() < 1e-6 {
                2.0 * fc
            } else {
                (2.0 * PI * fc * n).sin() / (PI * n)
            };
            let w = 0.42
                - 0.5 * (2.0 * PI * i as f32 / (FIR_TAPS - 1) as f32).cos()
                + 0.08 * (4.0 * PI * i as f32 / (FIR_TAPS - 1) as f32).cos();
            *c = sinc * w;
            sum += *c;
        }
        if sum.abs() > 1e-6 {
            for c in &mut coeffs {
                *c /= sum;
            }
        }
        Self {
            coeffs,
            hist: [0.0; FIR_TAPS],
            pos: 0,
            phase: 0,
        }
    }
}

impl Decimator3 {
    /// Decimate a 960-sample 48 kHz frame into 320 samples at 16 kHz (zero allocations).
    pub(crate) fn process(&mut self, frame: &Frame, out: &mut [f32; 320]) {
        let mut out_idx = 0usize;
        for &s in frame.iter() {
            self.hist[self.pos] = if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 };
            self.pos = (self.pos + 1) % FIR_TAPS;
            if self.phase == 0 {
                let mut acc = 0.0f32;
                let mut idx = self.pos;
                for &c in &self.coeffs {
                    idx = if idx == 0 { FIR_TAPS - 1 } else { idx - 1 };
                    acc += self.hist[idx] * c;
                }
                out[out_idx] = acc;
                out_idx += 1;
            }
            self.phase = (self.phase + 1) % 3;
        }
    }
}

/// ONNX Runtime session wrapper for Silero VAD v5.
pub(crate) struct SileroModel {
    session: Session,
    state: [f32; STATE_LEN],
    context: [f32; CONTEXT],
    input_buf: [f32; INPUT_LEN],
    state_out: [f32; STATE_LEN],
}

impl SileroModel {
    pub(crate) fn load(model_path: &Path) -> Result<Self, String> {
        let builder = Session::builder().map_err(|e| e.to_string())?;
        let session = builder
            .with_execution_providers([ort::ep::CPU::default().build()])
            .map_err(|e| e.to_string())?
            .with_intra_threads(1)
            .map_err(|e| e.to_string())?
            .with_inter_threads(1)
            .map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| e.to_string())?
            .commit_from_file(model_path)
            .map_err(|e| format!("failed to load Silero VAD {}: {e}", model_path.display()))?;
        Ok(Self {
            session,
            state: [0.0; STATE_LEN],
            context: [0.0; CONTEXT],
            input_buf: [0.0; INPUT_LEN],
            state_out: [0.0; STATE_LEN],
        })
    }

    /// Run one 512-sample (32 ms) 16 kHz chunk; returns speech probability in `0.0..=1.0`.
    pub(crate) fn infer(&mut self, chunk: &[f32; CHUNK]) -> Result<f32, String> {
        self.input_buf[..CONTEXT].copy_from_slice(&self.context);
        self.input_buf[CONTEXT..].copy_from_slice(chunk);

        let sr_val = [VAD_SR];
        let input_t = TensorRef::from_array_view(([1usize, INPUT_LEN], self.input_buf.as_slice()))
            .map_err(|e| e.to_string())?;
        let state_t = TensorRef::from_array_view(([2usize, 1, 128], self.state.as_slice()))
            .map_err(|e| e.to_string())?;
        let sr_t = TensorRef::from_array_view(([] as [usize; 0], sr_val.as_slice()))
            .map_err(|e| e.to_string())?;

        let outputs = self
            .session
            .run(ort::inputs! { "input" => input_t, "state" => state_t, "sr" => sr_t })
            .map_err(|e| e.to_string())?;

        let (_, prob_slice) = outputs
            .get("output")
            .ok_or("Silero VAD missing output 'output'")?
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        let prob = prob_slice.first().copied().unwrap_or(0.0);
        if !prob.is_finite() {
            return Err("Silero VAD produced non-finite probability".into());
        }

        let (_, s_slice) = outputs
            .get("stateN")
            .ok_or("Silero VAD missing output 'stateN'")?
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        if s_slice.len() != STATE_LEN {
            return Err(format!(
                "Silero VAD 'stateN' had {} elements, expected {STATE_LEN}",
                s_slice.len()
            ));
        }
        self.state_out.copy_from_slice(s_slice);
        self.state = self.state_out;
        self.context.copy_from_slice(&self.input_buf[CHUNK..INPUT_LEN]);
        Ok(prob.clamp(0.0, 1.0))
    }
}

/// Real-time status of Silero VAD v5 for the live diagnostic badge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum VadStatus {
    Idle,
    Loading(String),
    Active,
    Error(String),
}

struct LoadResult {
    model: Result<Box<SileroModel>, String>,
}

/// Manages off-thread loading and steady-state zero-alloc inference for Silero VAD v5.
pub(crate) struct SileroRunner {
    model: Option<Box<SileroModel>>,
    incoming: Option<rtrb::Consumer<LoadResult>>,
    started: bool,
    status: VadStatus,
    decimator: Decimator3,
    decim_buf: [f32; 320],
    chunk_buf: [f32; CHUNK],
    chunk_len: usize,
    last_prob: f32,
}

impl Default for SileroRunner {
    fn default() -> Self {
        Self {
            model: None,
            incoming: None,
            started: false,
            status: VadStatus::Idle,
            decimator: Decimator3::default(),
            decim_buf: [0.0; 320],
            chunk_buf: [0.0; CHUNK],
            chunk_len: 0,
            last_prob: 0.0,
        }
    }
}

impl SileroRunner {
    pub(crate) fn status(&self) -> &VadStatus {
        &self.status
    }

    pub(crate) fn is_ready(&self) -> bool {
        self.model.is_some()
    }

    pub(crate) fn last_prob(&self) -> f32 {
        self.last_prob
    }

    fn ensure_started(&mut self) {
        if self.started {
            return;
        }
        self.started = true;
        self.status = VadStatus::Loading("Loading Silero VAD v5...".into());
        let (mut tx, rx) = rtrb::RingBuffer::new(1);
        self.incoming = Some(rx);
        let spawned = std::thread::Builder::new()
            .name("rustcord-silero-loader".into())
            .spawn(move || {
                let res = load_silero();
                let _ = tx.push(LoadResult { model: res });
            });
        if let Err(e) = spawned {
            let msg = format!("Silero VAD thread error: {e}");
            log::warn!("voice cleanup: {msg}");
            self.incoming = None;
            self.status = VadStatus::Error(msg);
        }
    }

    fn poll_loader(&mut self) {
        let Some(rx) = self.incoming.as_mut() else {
            return;
        };
        let Ok(result) = rx.pop() else {
            return;
        };
        self.incoming = None;
        match result.model {
            Ok(m) => {
                log::info!("voice cleanup: Silero VAD v5 ready");
                self.model = Some(m);
                self.status = VadStatus::Active;
            }
            Err(e) => {
                log::warn!("voice cleanup: Silero VAD failed: {e}");
                self.model = None;
                self.status = VadStatus::Error(e);
            }
        }
    }

    /// Push a 960-sample 48 kHz post-DPDFNet frame.
    /// Returns `Some(prob)` when Silero VAD v5 is active, or `None` while loading / errored.
    pub(crate) fn process_frame(&mut self, frame: &Frame) -> Option<f32> {
        self.ensure_started();
        self.poll_loader();
        let model = self.model.as_mut()?;

        self.decimator.process(frame, &mut self.decim_buf);
        let mut updated = false;
        let mut max_prob = 0.0f32;
        let mut err: Option<String> = None;

        for &s in &self.decim_buf {
            self.chunk_buf[self.chunk_len] = s;
            self.chunk_len += 1;
            if self.chunk_len == CHUNK {
                self.chunk_len = 0;
                match model.infer(&self.chunk_buf) {
                    Ok(p) => {
                        max_prob = max_prob.max(p);
                        updated = true;
                    }
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
        }

        if let Some(e) = err {
            log::warn!("voice cleanup: Silero VAD inference error: {e}");
            self.model = None;
            self.status = VadStatus::Error(e);
            return None;
        }
        if updated {
            self.last_prob = max_prob;
        }
        Some(self.last_prob)
    }
}

fn load_silero() -> Result<Box<SileroModel>, String> {
    let (rt, mp) = if let Some(hook) = SILERO_HOOK.get() {
        hook(&|pct, stage| {
            crate::voice_cleanup::set_vad_download_progress(pct, stage);
        })?
    } else {
        let rt = std::env::var("ORT_DYLIB_PATH")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .ok_or("Silero VAD downloader not registered and ORT_DYLIB_PATH is unset")?;
        let mp = std::env::var("RUSTCORD_SILERO_MODEL")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .ok_or("Silero VAD downloader not registered and RUSTCORD_SILERO_MODEL is unset")?;
        (rt, mp)
    };
    crate::dpdfnet::ensure_ort_committed(&rt)?;
    SileroModel::load(&mp).map(Box::new)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimator3_preserves_speech_and_rejects_high_frequency_alias() {
        let mut dec_low = Decimator3::default();
        let mut out_low = [0.0f32; 320];
        let mut low_vals = Vec::new();
        for f in 0..20 {
            let frame: Frame = std::array::from_fn(|i| {
                (2.0 * PI * 1_000.0 * (f * 960 + i) as f32 / 48_000.0).sin() * 0.5
            });
            dec_low.process(&frame, &mut out_low);
            low_vals.extend_from_slice(&out_low);
        }
        let rms_low = (low_vals[640..].iter().map(|s| s * s).sum::<f32>() / (low_vals.len() - 640) as f32).sqrt();
        assert!(rms_low > 0.30, "1 kHz speech must pass decimator cleanly (RMS {rms_low:.4})");

        let mut dec_hi = Decimator3::default();
        let mut out_hi = [0.0f32; 320];
        let mut hi_vals = Vec::new();
        for f in 0..20 {
            let frame: Frame = std::array::from_fn(|i| {
                (2.0 * PI * 14_000.0 * (f * 960 + i) as f32 / 48_000.0).sin() * 0.5
            });
            dec_hi.process(&frame, &mut out_hi);
            hi_vals.extend_from_slice(&out_hi);
        }
        let rms_hi = (hi_vals[640..].iter().map(|s| s * s).sum::<f32>() / (hi_vals.len() - 640) as f32).sqrt();
        assert!(rms_hi < 0.02, "14 kHz alias must be strongly attenuated (RMS {rms_hi:.4})");
    }

    #[test]
    fn silero_vad_v5_separates_silence_from_speech() {
        let (Ok(rt), Ok(mp)) = (std::env::var("ORT_DYLIB_PATH"), std::env::var("RUSTCORD_SILERO_MODEL")) else {
            if std::env::var("RUSTCORD_ASSERT_DPDFNET").as_deref() == Ok("1") {
                panic!("RUSTCORD_ASSERT_DPDFNET=1 but ORT_DYLIB_PATH or RUSTCORD_SILERO_MODEL missing");
            }
            eprintln!("skipping Silero VAD v5 test: assets not provisioned");
            return;
        };
        crate::dpdfnet::ensure_ort_committed(Path::new(&rt)).expect("ORT init");
        let mut model = SileroModel::load(Path::new(&mp)).expect("load Silero VAD v5");
        let silence = [0.0f32; CHUNK];
        let mut max_sil = 0.0f32;
        for _ in 0..10 {
            max_sil = max_sil.max(model.infer(&silence).expect("silence infer"));
        }
        eprintln!("Silero VAD v5 silence max prob: {max_sil:.4}");
        assert!(max_sil < 0.15, "silence probability too high: {max_sil:.4}");

        if let Ok(pcm_path) = std::env::var("RUSTCORD_DPDFNET_SPEECH_PCM") {
            let raw = std::fs::read(&pcm_path).expect("read speech PCM");
            let samples: Vec<f32> = raw
                .chunks_exact(2)
                .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
                .collect();
            let mut dec = Decimator3::default();
            let mut d_buf = [0.0f32; 320];
            let mut pcm16 = Vec::with_capacity(samples.len() / 3 + 320);
            for frame in samples.chunks_exact(960) {
                dec.process(frame.try_into().unwrap(), &mut d_buf);
                pcm16.extend_from_slice(&d_buf);
            }
            let mut max_speech = 0.0f32;
            for chunk in pcm16.chunks_exact(CHUNK) {
                max_speech = max_speech.max(model.infer(chunk.try_into().unwrap()).expect("speech infer"));
            }
            eprintln!("Silero VAD v5 real-speech max prob: {max_speech:.4}");
            assert!(max_speech > 0.7, "expected Silero VAD v5 speech prob >0.7, got {max_speech:.4}");
        }
    }
}
