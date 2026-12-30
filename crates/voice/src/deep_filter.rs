// RustCord addition (not from Serein); MIT OR Apache-2.0 like the rest of the crate.
//! Pure-Rust DeepFilterNet3 noise suppression (`deep-filter-rt` / `tract`) and
//! `sonora-ns` ("Standard") noise suppression for 48 kHz mono microphone audio.
//!
//! Real-time safety contract:
//! - DeepFilterNet3 model weights are loaded and compiled into `DfTract` OFF the
//!   `cpal` capture thread and OFF the audio worker thread (on a dedicated loader
//!   thread), then delivered via a single-slot lock-free `rtrb` ring.
//! - Processing uses fixed 480-sample (10 ms) frames backed by a pre-allocated
//!   carry/ring buffer with zero heap allocations and zero blocking locks on the
//!   hot path.
//! - If model loading or inference fails (or produces non-finite audio), the
//!   runner logs a warning once and signals the caller to fall back cleanly to
//!   `nnnoiseless`.
//! - No hardcoded AVX2 target features are required; `tract` performs portable
//!   execution with runtime CPU feature detection.

use crate::Frame;
use crate::voice_cleanup::{VoiceCleanupState, set_cleanup_state};
use deep_filter_rt::tract::{DfParams, DfTract, RuntimeParams};
use ndarray::{ArrayView2, ArrayViewMut2};
use sha2::{Digest, Sha256};
use sonora::config::{MaxProcessingRate, NoiseSuppression, NoiseSuppressionLevel, Pipeline};
use sonora::{AudioProcessing, Config, StreamConfig};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Fixed 10 ms hop size at 48 kHz (required by DeepFilterNet3 and `sonora-ns`).
pub const HOP: usize = 480;

/// Output ring capacity for arbitrary-length chunk framing (42.6 ms at 48 kHz).
const OUT_RING_CAP: usize = 2048;

/// Verified SHA-256 digests of the embedded DeepFilterNet3 model files bundled
/// in `deep-filter-rt = "0.2.1"` (no network download, no telemetry).
pub const BUNDLED_MODEL_SHA256: &[(&str, &str)] = &[
    ("config.ini", "415eb925d44990d938fb739f514aa3662c1ec0ea836cff044fa1291b82cb4290"),
    ("enc.onnx", "7c5399d3da8a50ebef1c1a0ae421b33376aa5e45d0e92df16da7e83c9c131916"),
    ("erb_dec.onnx", "ab669a1d10afe20911728b33053a452071042317a90581092b325da7b2f9d895"),
    ("df_dec.onnx", "23114ce3b0f6464b763ee62f7bb8aab6b2a129a21eabd5bcfe59413db05f278a"),
];

const MODEL_FILES: [&str; 4] = ["config.ini", "enc.onnx", "erb_dec.onnx", "df_dec.onnx"];
const POST_FILTER_BETA: f32 = 0.02;

/// Configuration for the DeepFilterNet3 noise-suppression backend.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepNoiseSuppressionConfig {
    /// Whether the `deep_noise_suppression` plugin is enabled.
    pub enabled: bool,
    /// Maximum attenuation in dB (`6.0..=100.0`, default `100.0` = unlimited).
    pub atten_lim_db: f32,
    /// Enable DeepFilterNet3's spectral post-filter (`beta = 0.02`).
    pub post_filter: bool,
    /// Optional custom directory containing `config.ini`, `enc.onnx`,
    /// `erb_dec.onnx`, and `df_dec.onnx` (with optional `sha256sums.txt`).
    pub model_path: Option<String>,
}

impl Default for DeepNoiseSuppressionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            atten_lim_db: 100.0,
            post_filter: false,
            model_path: None,
        }
    }
}

/// Live runtime status of DeepFilterNet3 for UI display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum DeepFilterStatus {
    /// Not selected / idle.
    Idle = 0,
    /// Background thread is loading/compiling the model; `nnnoiseless` runs meanwhile.
    Loading = 1,
    /// DeepFilterNet3 is active and processing audio.
    Active = 2,
    /// Loading or inference failed; automatically fallen back to `nnnoiseless`.
    Fallback = 3,
}

impl DeepFilterStatus {
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Loading,
            2 => Self::Active,
            3 => Self::Fallback,
            _ => Self::Idle,
        }
    }
}

static DFN_ENABLED: AtomicBool = AtomicBool::new(false);
static DFN_ATTEN_DB: AtomicU32 = AtomicU32::new(100.0f32.to_bits());
static DFN_POST_FILTER: AtomicBool = AtomicBool::new(false);
static DFN_MODEL_PATH: Mutex<Option<String>> = Mutex::new(None);
static DFN_MODEL_REVISION: AtomicU64 = AtomicU64::new(0);
static DFN_STATUS: AtomicU8 = AtomicU8::new(DeepFilterStatus::Idle as u8);

/// Clamp attenuation limit into the supported `6.0..=100.0` dB range.
pub fn clamp_atten_lim_db(db: f32) -> f32 {
    if db.is_finite() { db.clamp(6.0, 100.0) } else { 100.0 }
}

/// Apply DeepFilterNet3 settings from the Rencord plugin or UI.
/// Parameter changes (`atten_lim_db`, `post_filter`) apply immediately on the
/// next frame without reloading the model; only changing `model_path` triggers
/// a background reload.
pub fn set_deep_noise_suppression(cfg: &DeepNoiseSuppressionConfig) {
    let atten = clamp_atten_lim_db(cfg.atten_lim_db);
    DFN_ENABLED.store(cfg.enabled, Ordering::Release);
    DFN_ATTEN_DB.store(atten.to_bits(), Ordering::Release);
    DFN_POST_FILTER.store(cfg.post_filter, Ordering::Release);
    let cleaned = cfg
        .model_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let mut path_slot = DFN_MODEL_PATH
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if *path_slot != cleaned {
        *path_slot = cleaned;
        DFN_MODEL_REVISION.fetch_add(1, Ordering::AcqRel);
    }
}

/// Current DeepFilterNet3 settings.
pub fn deep_noise_suppression() -> DeepNoiseSuppressionConfig {
    let model_path = DFN_MODEL_PATH
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    DeepNoiseSuppressionConfig {
        enabled: DFN_ENABLED.load(Ordering::Acquire),
        atten_lim_db: f32::from_bits(DFN_ATTEN_DB.load(Ordering::Acquire)),
        post_filter: DFN_POST_FILTER.load(Ordering::Acquire),
        model_path,
    }
}

/// Current runtime status of DeepFilterNet3.
pub fn deep_filter_status() -> DeepFilterStatus {
    DeepFilterStatus::from_u8(DFN_STATUS.load(Ordering::Relaxed))
}

fn current_atten_db() -> f32 {
    f32::from_bits(DFN_ATTEN_DB.load(Ordering::Acquire))
}

fn current_post_filter() -> bool {
    DFN_POST_FILTER.load(Ordering::Acquire)
}

fn current_model_revision() -> u64 {
    DFN_MODEL_REVISION.load(Ordering::Acquire)
}

fn current_model_path() -> Option<String> {
    DFN_MODEL_PATH
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

pub(crate) fn set_idle_status() {
    DFN_STATUS.store(DeepFilterStatus::Idle as u8, Ordering::Relaxed);
}

/// Fixed-size zero-allocation carry + output ring buffer for arbitrary chunk
/// sizes processed in exact [`HOP`] (480-sample) frames.
pub(crate) struct FrameBuffer {
    in_carry: [f32; HOP],
    in_len: usize,
    out_ring: [f32; OUT_RING_CAP],
    out_read: usize,
    out_write: usize,
    out_len: usize,
}

impl Default for FrameBuffer {
    fn default() -> Self {
        Self {
            in_carry: [0.0; HOP],
            in_len: 0,
            out_ring: [0.0; OUT_RING_CAP],
            out_read: 0,
            out_write: 0,
            out_len: 0,
        }
    }
}

impl FrameBuffer {
    #[cfg(test)]
    pub(crate) fn buffered_input(&self) -> usize {
        self.in_len
    }

    #[cfg(test)]
    pub(crate) fn buffered_output(&self) -> usize {
        self.out_len
    }

    fn push_output(&mut self, hop: &[f32; HOP]) {
        for &sample in hop {
            let clean = if sample.is_finite() {
                sample.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            if self.out_len == OUT_RING_CAP {
                // Drop oldest sample to stay bounded without allocating.
                self.out_read = (self.out_read + 1) % OUT_RING_CAP;
                self.out_len -= 1;
            }
            self.out_ring[self.out_write] = clean;
            self.out_write = (self.out_write + 1) % OUT_RING_CAP;
            self.out_len += 1;
        }
    }

    fn pop_output(&mut self) -> f32 {
        if self.out_len == 0 {
            return 0.0;
        }
        let sample = self.out_ring[self.out_read];
        self.out_read = (self.out_read + 1) % OUT_RING_CAP;
        self.out_len -= 1;
        sample
    }

    /// Push `samples` into the carry buffer, running `process_hop` for every
    /// complete 480-sample hop, and write `samples.len()` processed samples back
    /// in place. Allocates nothing.
    pub(crate) fn process_chunk(
        &mut self,
        samples: &mut [f32],
        mut process_hop: impl FnMut(&[f32; HOP], &mut [f32; HOP]) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let mut out_hop = [0.0f32; HOP];
        for &sample in samples.iter() {
            self.in_carry[self.in_len] = if sample.is_finite() {
                sample.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            self.in_len += 1;
            if self.in_len == HOP {
                self.in_len = 0;
                process_hop(&self.in_carry, &mut out_hop)?;
                self.push_output(&out_hop);
            }
        }
        for dst in samples.iter_mut() {
            *dst = self.pop_output();
        }
        Ok(())
    }
}

/// Compute lowercase hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{byte:02x}");
    }
    hex
}

/// Parse an optional `sha256sums.txt` manifest (`<hex>  <filename>` per line).
fn parse_sha256_manifest(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|line| {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                return None;
            }
            let mut parts = line.split_whitespace();
            let hash = parts.next()?;
            let name = parts.next()?.trim_start_matches('*');
            (hash.len() == 64 && hash.bytes().all(|b| b.is_ascii_hexdigit()))
                .then(|| (name.to_string(), hash.to_ascii_lowercase()))
        })
        .collect()
}

/// Read and verify the four DeepFilterNet3 files from a custom directory.
/// If `sha256sums.txt` is present in `dir`, every model file's SHA-256 must
/// match it; mismatches fail loading loudly before passing bytes to `tract`.
pub fn load_model_dir_verified(dir: &Path) -> Result<DfParams, String> {
    if !dir.is_dir() {
        return Err(format!("custom model path '{}' is not a directory", dir.display()));
    }
    let manifest_path = dir.join("sha256sums.txt");
    let expected = if manifest_path.is_file() {
        let text = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("couldn't read {}: {e}", manifest_path.display()))?;
        parse_sha256_manifest(&text)
    } else {
        Vec::new()
    };

    let read_checked = |name: &str| -> Result<Vec<u8>, String> {
        let path = dir.join(name);
        let bytes = std::fs::read(&path)
            .map_err(|e| format!("couldn't read {}: {e}", path.display()))?;
        let digest = sha256_hex(&bytes);
        if let Some((_, want)) = expected.iter().find(|(file, _)| file == name) {
            if &digest != want {
                return Err(format!(
                    "SHA-256 mismatch for {}: expected {want}, got {digest}",
                    path.display()
                ));
            }
        } else if let Some((_, bundled)) = BUNDLED_MODEL_SHA256.iter().find(|(file, _)| *file == name)
            && digest != *bundled
        {
            log::info!(
                "deep noise suppression: using custom {name} (sha256 {digest})"
            );
        }
        Ok(bytes)
    };

    let config = read_checked(MODEL_FILES[0])?;
    let enc = read_checked(MODEL_FILES[1])?;
    let erb_dec = read_checked(MODEL_FILES[2])?;
    let df_dec = read_checked(MODEL_FILES[3])?;

    DfParams::from_bytes(&config, enc, erb_dec, df_dec)
        .map_err(|e| format!("failed to parse DeepFilterNet3 model files: {e}"))
}

fn load_model(model_path: Option<&str>, atten_lim_db: f32, post_filter: bool) -> Result<Box<DfTract>, String> {
    let params = match model_path {
        Some(path) => {
            log::info!("deep noise suppression: loading custom model from {path}");
            load_model_dir_verified(Path::new(path))?
        }
        None => {
            log::info!("deep noise suppression: initializing bundled DeepFilterNet3 model");
            DfParams::default()
        }
    };
    let mut runtime = RuntimeParams::default_with_ch(1)
        .with_atten_lim(clamp_atten_lim_db(atten_lim_db));
    if post_filter {
        runtime = runtime.with_post_filter(POST_FILTER_BETA);
    }
    let model = DfTract::new(params, &runtime)
        .map_err(|e| format!("failed to initialize DeepFilterNet3: {e}"))?;
    if model.sr != 48_000 || model.hop_size != HOP || model.ch != 1 {
        return Err(format!(
            "unsupported DeepFilterNet3 format: {} Hz, {} samples/hop, {} ch",
            model.sr, model.hop_size, model.ch
        ));
    }
    Ok(Box::new(model))
}

struct LoadResult {
    revision: u64,
    model: Result<Box<DfTract>, String>,
}

/// Real-time wrapper around `DfTract` that loads weights on a background thread
/// and falls back cleanly without blocking or allocating on the audio thread.
pub(crate) struct DeepFilterRunner {
    model: Option<Box<DfTract>>,
    incoming: Option<rtrb::Consumer<LoadResult>>,
    frame_buf: FrameBuffer,
    applied_revision: u64,
    applied_atten_db: f32,
    applied_post_filter: bool,
    failed: bool,
    hops_measured: u32,
    ema_ms: f32,
    last_report_hop: u32,
    /// When `true`, skip spawning `DfTract` (used by unit tests verifying fallback).
    #[cfg(test)]
    force_fail: bool,
}

impl Default for DeepFilterRunner {
    fn default() -> Self {
        Self {
            model: None,
            incoming: None,
            frame_buf: FrameBuffer::default(),
            applied_revision: u64::MAX,
            applied_atten_db: 100.0,
            applied_post_filter: false,
            failed: false,
            hops_measured: 0,
            ema_ms: 0.0,
            last_report_hop: 0,
            #[cfg(test)]
            force_fail: false,
        }
    }
}

impl DeepFilterRunner {
    #[cfg(test)]
    pub(crate) fn failed_stub() -> Self {
        Self {
            failed: true,
            force_fail: true,
            applied_revision: current_model_revision(),
            ..Default::default()
        }
    }

    #[cfg(test)]
    pub(crate) fn is_failed(&self) -> bool {
        self.failed
    }

    #[cfg(test)]
    pub(crate) fn is_ready(&self) -> bool {
        self.model.is_some()
    }

    fn ensure_loader(&mut self) {
        #[cfg(test)]
        if self.force_fail {
            DFN_STATUS.store(DeepFilterStatus::Fallback as u8, Ordering::Relaxed);
            return;
        }
        let rev = current_model_revision();
        if self.applied_revision != rev {
            self.applied_revision = rev;
            self.failed = false;
            self.model = None;
            self.frame_buf = FrameBuffer::default();
            let atten = current_atten_db();
            let post_filter = current_post_filter();
            let model_path = current_model_path();
            self.applied_atten_db = atten;
            self.applied_post_filter = post_filter;
            let (mut tx, rx) = rtrb::RingBuffer::new(1);
            self.incoming = Some(rx);
            DFN_STATUS.store(DeepFilterStatus::Loading as u8, Ordering::Relaxed);
            set_cleanup_state(VoiceCleanupState::Loading { model: "DeepFilterNet3" });
            let spawned = std::thread::Builder::new()
                .name("rustcord-dfn3-loader".into())
                .spawn(move || {
                    let model = load_model(model_path.as_deref(), atten, post_filter);
                    let _ = tx.push(LoadResult { revision: rev, model });
                });
            if let Err(e) = spawned {
                log::warn!("deep noise suppression: couldn't spawn loader thread ({e}); falling back to nnnoiseless");
                self.incoming = None;
                self.failed = true;
                DFN_STATUS.store(DeepFilterStatus::Fallback as u8, Ordering::Relaxed);
                set_cleanup_state(VoiceCleanupState::Fallback {
                    engine: "RNNoise",
                    reason: format!("DeepFilterNet3 thread failed: {e}"),
                });
            }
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
        if result.revision != self.applied_revision {
            return;
        }
        match result.model {
            Ok(mut model) => {
                let atten = current_atten_db();
                let post_filter = current_post_filter();
                model.set_atten_lim(atten);
                model.set_pf_beta(if post_filter { POST_FILTER_BETA } else { 0.0 });
                self.applied_atten_db = atten;
                self.applied_post_filter = post_filter;
                self.model = Some(model);
                self.failed = false;
                self.hops_measured = 0;
                self.ema_ms = 0.0;
                self.last_report_hop = 0;
                DFN_STATUS.store(DeepFilterStatus::Active as u8, Ordering::Relaxed);
                set_cleanup_state(VoiceCleanupState::Active {
                    engine: "DeepFilterNet3",
                    ms_per_frame: 0.0,
                });
                log::info!("deep noise suppression: DeepFilterNet3 ready");
            }
            Err(e) => {
                log::warn!("deep noise suppression: {e}; falling back to nnnoiseless");
                self.model = None;
                self.failed = true;
                DFN_STATUS.store(DeepFilterStatus::Fallback as u8, Ordering::Relaxed);
                set_cleanup_state(VoiceCleanupState::Fallback {
                    engine: "RNNoise",
                    reason: e,
                });
            }
        }
    }

    /// Process a 20 ms mono 48 kHz `Frame` in place (two 480-sample hops).
    /// Returns:
    /// - `Ok(Some(lsnr_db))` when DeepFilterNet3 processed the frame.
    /// - `Ok(None)` when the model is still loading (caller falls back to `nnnoiseless`).
    /// - `Err(reason)` when loading or inference failed (caller falls back to `nnnoiseless`).
    pub(crate) fn process(&mut self, frame: &mut Frame) -> Result<Option<f32>, &'static str> {
        self.ensure_loader();
        self.poll_loader();
        if self.failed {
            return Err("DeepFilterNet3 unavailable");
        }
        let Some(model) = self.model.as_mut() else {
            return Ok(None);
        };
        let atten = current_atten_db();
        if (atten - self.applied_atten_db).abs() >= 0.05 {
            self.applied_atten_db = atten;
            model.set_atten_lim(atten);
        }
        let post_filter = current_post_filter();
        if post_filter != self.applied_post_filter {
            self.applied_post_filter = post_filter;
            model.set_pf_beta(if post_filter { POST_FILTER_BETA } else { 0.0 });
        }

        let mut max_lsnr = -15.0f32;
        let mut hops = self.hops_measured;
        let mut ema = self.ema_ms;
        let run = self.frame_buf.process_chunk(frame, |in_hop, out_hop| {
            let t0 = Instant::now();
            let noisy = ArrayView2::from_shape((1, HOP), in_hop)
                .map_err(|_| "invalid input shape")?;
            let enh = ArrayViewMut2::from_shape((1, HOP), out_hop)
                .map_err(|_| "invalid output shape")?;
            let lsnr = model
                .process(noisy, enh)
                .map_err(|_| "DeepFilterNet3 inference failed")?;
            let ms = t0.elapsed().as_secs_f32() * 1000.0;
            hops = hops.saturating_add(1);
            ema = if hops == 1 { ms } else { ema * 0.9 + ms * 0.1 };
            if !lsnr.is_finite() || out_hop.iter().any(|s| !s.is_finite()) {
                return Err("DeepFilterNet3 produced non-finite audio");
            }
            max_lsnr = max_lsnr.max(lsnr);
            Ok(())
        });
        self.hops_measured = hops;
        self.ema_ms = ema;

        match run {
            Ok(()) => {
                DFN_STATUS.store(DeepFilterStatus::Active as u8, Ordering::Relaxed);
                if self.hops_measured.saturating_sub(self.last_report_hop) >= 25 {
                    self.last_report_hop = self.hops_measured;
                    set_cleanup_state(VoiceCleanupState::Active {
                        engine: "DeepFilterNet3",
                        ms_per_frame: self.ema_ms,
                    });
                }
                Ok(Some(max_lsnr))
            }
            Err(reason) => {
                log::warn!("deep noise suppression: {reason}; falling back to nnnoiseless");
                self.model = None;
                self.failed = true;
                DFN_STATUS.store(DeepFilterStatus::Fallback as u8, Ordering::Relaxed);
                set_cleanup_state(VoiceCleanupState::Fallback {
                    engine: "RNNoise",
                    reason: reason.to_string(),
                });
                Err(reason)
            }
        }
    }
}

/// Pure-Rust WebRTC noise suppression (`sonora-ns`) for the `Standard` backend.
pub(crate) struct SonoraNs {
    apm: AudioProcessing,
    scratch: [f32; HOP],
}

impl Default for SonoraNs {
    fn default() -> Self {
        let config = Config {
            pipeline: Pipeline {
                maximum_internal_processing_rate: MaxProcessingRate::Rate48kHz,
                multi_channel_render: false,
                multi_channel_capture: false,
                ..Pipeline::default()
            },
            noise_suppression: Some(NoiseSuppression {
                level: NoiseSuppressionLevel::High,
                analyze_linear_aec_output_when_available: false,
            }),
            ..Config::default()
        };
        let mono = StreamConfig::new(48_000, 1);
        Self {
            apm: AudioProcessing::builder()
                .config(config)
                .capture_config(mono)
                .render_config(mono)
                .build(),
            scratch: [0.0; HOP],
        }
    }
}

impl SonoraNs {
    pub(crate) fn apply(&mut self, frame: &mut Frame) {
        for hop in frame.chunks_exact_mut(HOP) {
            for (dst, &src) in self.scratch.iter_mut().zip(hop.iter()) {
                *dst = if src.is_finite() { src.clamp(-1.0, 1.0) } else { 0.0 };
            }
            let _ = self.apm.process_capture_f32(&[&self.scratch], &mut [hop]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn white_noise(len: usize, amplitude: f32) -> Vec<f32> {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amplitude
            })
            .collect()
    }

    fn rms(samples: &[f32]) -> f32 {
        (samples.iter().map(|s| s * s).sum::<f32>() / samples.len().max(1) as f32).sqrt()
    }

    #[test]
    fn carry_buffer_frames_arbitrary_chunks_into_exact_480_sample_hops() {
        let mut buf = FrameBuffer::default();
        let mut hop_sizes = Vec::new();
        let mut total_in = 0usize;
        let mut total_out = 0usize;

        // Feed irregular chunk sizes that do not divide 480.
        for chunk_len in [100, 250, 130, 300, 512, 960, 148] {
            let mut chunk: Vec<f32> = (0..chunk_len).map(|i| ((total_in + i) % 100) as f32 * 0.005).collect();
            total_in += chunk_len;
            buf.process_chunk(&mut chunk, |inp, out| {
                hop_sizes.push(inp.len());
                *out = *inp;
                Ok(())
            })
            .unwrap();
            total_out += chunk.len();
        }
        assert_eq!(total_in, 2400);
        assert_eq!(total_out, 2400);
        assert_eq!(hop_sizes, vec![480; 5], "2400 samples yield exactly five 480-sample hops");
        assert_eq!(buf.buffered_input(), 0);
        // The first 350 samples arrived before hop #1 completed, so 350 samples remain queued.
        assert_eq!(buf.buffered_output(), 350);

        // Partial carry persists cleanly across calls until a full 480-sample hop arrives.
        let mut buf = FrameBuffer::default();
        let mut partial = vec![0.25; 200];
        let mut calls = 0usize;
        buf.process_chunk(&mut partial, |_, out| {
            calls += 1;
            out.fill(0.25);
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, 0);
        assert_eq!(buf.buffered_input(), 200);
        assert!(partial.iter().all(|s| *s == 0.0));

        let mut rest = vec![0.25; 280];
        buf.process_chunk(&mut rest, |_, out| {
            calls += 1;
            out.fill(0.5);
            Ok(())
        })
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(buf.buffered_input(), 0);
        assert_eq!(buf.buffered_output(), 200);
    }

    #[test]
    fn custom_model_loader_checks_sha256_manifest() {
        let dir = std::env::temp_dir().join(format!("rustcord-dfn3-sha-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for name in MODEL_FILES {
            std::fs::write(dir.join(name), b"not-real-onnx").unwrap();
        }
        let bad_hash = "0".repeat(64);
        std::fs::write(dir.join("sha256sums.txt"), format!("{bad_hash}  enc.onnx\n")).unwrap();
        let err = load_model_dir_verified(&dir)
            .err()
            .expect("expected SHA-256 mismatch error");
        assert!(err.contains("SHA-256 mismatch"), "expected hash mismatch error, got: {err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_clamps_attenuation_and_tracks_model_revision() {
        let _serial = crate::settings::test_serial();
        let rev0 = current_model_revision();
        set_deep_noise_suppression(&DeepNoiseSuppressionConfig {
            enabled: true,
            atten_lim_db: 1.0,
            post_filter: true,
            model_path: Some("  C:/custom/model  ".into()),
        });
        let cfg = deep_noise_suppression();
        assert!(cfg.enabled);
        assert_eq!(cfg.atten_lim_db, 6.0);
        assert!(cfg.post_filter);
        assert_eq!(cfg.model_path.as_deref(), Some("C:/custom/model"));
        assert!(current_model_revision() > rev0);

        let rev1 = current_model_revision();
        set_deep_noise_suppression(&DeepNoiseSuppressionConfig {
            atten_lim_db: 250.0,
            post_filter: false,
            ..cfg
        });
        assert_eq!(current_model_revision(), rev1, "slider/toggle changes must not reload model");
        assert_eq!(deep_noise_suppression().atten_lim_db, 100.0);

        set_deep_noise_suppression(&DeepNoiseSuppressionConfig::default());
    }

    #[test]
    fn deepfilternet3_attenuates_white_noise() {
        let mut model = load_model(None, 100.0, false).expect("bundled DeepFilterNet3 loads");
        let input = white_noise(150 * HOP, 0.1);
        let mut output = Vec::with_capacity(input.len());
        let mut enh = [0.0f32; HOP];
        for hop in input.chunks_exact(HOP) {
            let noisy_view = ArrayView2::from_shape((1, HOP), hop).unwrap();
            let enh_view = ArrayViewMut2::from_shape((1, HOP), &mut enh).unwrap();
            model.process(noisy_view, enh_view).expect("inference succeeds");
            output.extend_from_slice(&enh);
        }
        let settle = 50 * HOP;
        let in_rms = rms(&input[settle..]);
        let out_rms = rms(&output[settle..]);
        let reduction_db = 20.0 * (in_rms / out_rms.max(1e-9)).log10();
        assert!(
            reduction_db > 10.0,
            "DeepFilterNet3 should suppress white noise by >10 dB, got {reduction_db:.1} dB"
        );
    }

    #[test]
    fn deep_filter_falls_back_to_nnnoiseless_when_unavailable() {
        let _serial = crate::settings::test_serial();
        let mut runner = DeepFilterRunner::failed_stub();
        let mut frame = [0.1f32; 960];
        assert!(runner.process(&mut frame).is_err());
        assert!(runner.is_failed());
        assert!(!runner.is_ready());
        assert_eq!(deep_filter_status(), DeepFilterStatus::Fallback);
        set_idle_status();
    }
}
