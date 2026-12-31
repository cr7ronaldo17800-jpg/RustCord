// RustCord addition (not from Serein); MIT OR Apache-2.0 like the rest of the crate.
//! Stateful streaming DPDFNet 48 kHz High-Resolution noise suppression (`Ceva-IP/DPDFNet`,
//! Apache-2.0) powered by ONNX Runtime (`ort` dynamic loading) + `rustfft`.
//!
//! Real-time safety contract:
//! - Model downloads, SHA-256 verification, dynamic library loading, and `ort::Session`
//!   creation run strictly on a dedicated background loader thread, never inside the
//!   `cpal` callback or audio worker loop.
//! - The audio worker communicates with the loader via a single-slot lock-free `rtrb` ring.
//! - Steady-state per-hop processing (`process_hop`) performs zero heap allocations and
//!   uses no blocking locks (state vectors are pre-allocated and swapped).
//! - No hardcoded AVX2 / `-mavx2` flags are used; `ort` and `rustfft` dispatch SIMD at runtime.
//! - Adaptive CPU safety monitors rolling inference time against the 10 ms hop budget:
//!   if `DPDFNet-8` sustains >7.5 ms/hop (75%), it automatically downshifts to `DPDFNet-2`
//!   and reports the exact reason in the live UI status badge instead of glitching or
//!   silently falling back to RNNoise.

use crate::Frame;
use crate::deep_filter::FrameBuffer;
use crate::voice_cleanup::{VoiceCleanupState, set_cleanup_state};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use rustfft::num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::f32::consts::PI;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// FFT window length (20 ms at 48 kHz).
pub const N_FFT: usize = 960;
/// Hop length (10 ms at 48 kHz, 50% overlap).
pub const HOP: usize = 480;
/// One-sided frequency bin count (`N_FFT / 2 + 1`).
pub const FREQ_BINS: usize = N_FFT / 2 + 1;
/// Interleaved real/imaginary spectrum length (`FREQ_BINS * 2`).
pub const SPEC_LEN: usize = FREQ_BINS * 2;

/// VoiceHold ("Stay on My Voice") recurrent state retention constants.
const HOLD_SILENT_DB: f32 = -75.0;
const HOLD_SPEECH_DB: f32 = -60.0;
const HOLD_RESTORE_EVERY_HOPS: u32 = 200;
/// Output-side convolution tail never overwritten by VoiceHold (same for DPDFNet-2 & 8).
const HOLD_OUTPUT_TAIL: usize = 30_720 + 2_886 + 2_880 + 4_810;

/// Adaptive CPU guard: downshift DPDFNet-8 -> DPDFNet-2 after sustained >75% of 10 ms budget.
const HOP_BUDGET_MS: f32 = 10.0;
const DOWNSHIFT_THRESHOLD_MS: f32 = HOP_BUDGET_MS * 0.75;
const DOWNSHIFT_WARMUP_HOPS: u32 = 8;
const DOWNSHIFT_SUSTAIN_HOPS: u32 = 30;
const STATUS_REPORT_INTERVAL_HOPS: u32 = 25;

/// Minor ONNX Runtime ABI version required by the linked `ort` crate (`api-18`).
pub const ORT_MINOR_VERSION: u32 = ort::MINOR_VERSION;

/// Selectable DPDFNet 48 kHz High-Resolution model profile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DpdfModel {
    /// `dpdfnet8_48khz_hr.onnx` (14.2 MB, highest speech/noise separation).
    DpdfNet8,
    /// `dpdfnet2_48khz_hr.onnx` (10.0 MB, ~2.5x lighter CPU usage).
    DpdfNet2,
}

impl DpdfModel {
    pub const fn filename(self) -> &'static str {
        match self {
            Self::DpdfNet8 => "dpdfnet8_48khz_hr.onnx",
            Self::DpdfNet2 => "dpdfnet2_48khz_hr.onnx",
        }
    }

    pub const fn display_name(self) -> &'static str {
        match self {
            Self::DpdfNet8 => "DPDFNet-8 48kHz",
            Self::DpdfNet2 => "DPDFNet-2 48kHz",
        }
    }

    pub const fn short_name(self) -> &'static str {
        match self {
            Self::DpdfNet8 => "DPDFNet-8",
            Self::DpdfNet2 => "DPDFNet-2",
        }
    }

    pub const fn download_url(self) -> &'static str {
        match self {
            Self::DpdfNet8 => "https://huggingface.co/Ceva-IP/DPDFNet/resolve/main/onnx/dpdfnet8_48khz_hr.onnx",
            Self::DpdfNet2 => "https://huggingface.co/Ceva-IP/DPDFNet/resolve/main/onnx/dpdfnet2_48khz_hr.onnx",
        }
    }

    pub const fn expected_size(self) -> u64 {
        match self {
            Self::DpdfNet8 => 14_857_107,
            Self::DpdfNet2 => 10_493_337,
        }
    }

    pub const fn expected_sha256(self) -> &'static str {
        match self {
            Self::DpdfNet8 => "7b3afbb260a08fe9af3d16e3bda992971be1e7e951d1dee7c2d235f5c43f5631",
            Self::DpdfNet2 => "7f0575a5cec0ba4ffd8f8bd657e06d007e4ccdd955d76faab922b9d3291dc14b",
        }
    }
}

/// Host callback that validates and commits the ONNX Runtime dynamic library before
/// `Session::builder()` is ever called.
pub type RuntimeInitFn = Arc<dyn Fn(&Path) -> Result<(), String> + Send + Sync>;

/// Host callback that locates (or auto-downloads with SHA-256 verification) the ONNX
/// Runtime shared library and the requested DPDFNet `.onnx` model.
/// Returns `(runtime_dylib_path, model_onnx_path)`.
pub type AssetProvisionFn =
    Arc<dyn Fn(DpdfModel, &dyn Fn(u8, &str)) -> Result<(PathBuf, PathBuf), String> + Send + Sync>;

static RUNTIME_INIT_HOOK: OnceLock<RuntimeInitFn> = OnceLock::new();
static PROVISION_HOOK: OnceLock<AssetProvisionFn> = OnceLock::new();
static INIT_DONE: Mutex<bool> = Mutex::new(false);

/// Register host hooks for preflight-validating ONNX Runtime and auto-downloading models.
/// Safe to call once at startup.
pub fn set_dpdfnet_hooks(init_runtime: RuntimeInitFn, provision: AssetProvisionFn) {
    let _ = RUNTIME_INIT_HOOK.set(init_runtime);
    let _ = PROVISION_HOOK.set(provision);
}

/// Safe wrapper around `ort::init_from`. Callers MUST preflight-validate `path` first
/// (in `ort 2.0.0-rc.12`, a failed `init_from` deadlocks while building its own error).
/// Returns `Ok(true)` if this call installed the environment, or `Ok(false)` if one was
/// already committed.
pub fn init_ort_from(path: &Path) -> Result<bool, String> {
    let builder = ort::init_from(path)
        .map_err(|e| format!("ONNX Runtime failed to load from {}: {e}", path.display()))?;
    let installed = builder.commit();
    *INIT_DONE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = true;
    Ok(installed)
}

pub(crate) fn ensure_ort_committed(dylib: &Path) -> Result<(), String> {
    if *INIT_DONE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) {
        return Ok(());
    }
    if let Some(hook) = RUNTIME_INIT_HOOK.get() {
        hook(dylib)?;
        *INIT_DONE.lock().unwrap_or_else(std::sync::PoisonError::into_inner) = true;
        Ok(())
    } else {
        // Fallback for unit tests that already verified ORT_DYLIB_PATH externally.
        init_ort_from(dylib).map(|_| ())
    }
}

/// Hold a reference to ort's process-wide environment until process exit to avoid
/// double-free on exit with older ONNX Runtime releases (< 1.23).
fn keep_environment() {
    static KEPT: OnceLock<Arc<ort::environment::Environment>> = OnceLock::new();
    if KEPT.get().is_none()
        && let Ok(env) = ort::environment::current()
    {
        let _ = KEPT.set(env);
    }
}

fn parse_csv_f32(s: &str) -> Vec<f32> {
    s.split(',')
        .filter_map(|t| t.trim().parse::<f32>().ok())
        .collect()
}

/// Vorbis analysis/synthesis window (COLA at 50% overlap for `N_FFT = 960`, `HOP = 480`).
pub(crate) fn vorbis_window() -> [f32; N_FFT] {
    std::array::from_fn(|n| {
        let s = (0.5 * PI * (n as f32 + 0.5) / HOP as f32).sin();
        (0.5 * PI * s * s).sin()
    })
}

/// Causal streaming STFT analysis (`center = false`, 50% overlap, Vorbis window).
pub(crate) struct Analysis {
    window: [f32; N_FFT],
    ring: [f32; N_FFT],
    fft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex32>,
}

impl Analysis {
    pub(crate) fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        Self {
            window: vorbis_window(),
            ring: [0.0; N_FFT],
            fft: planner.plan_fft_forward(N_FFT),
            scratch: vec![Complex32::new(0.0, 0.0); N_FFT],
        }
    }

    #[cfg(test)]
    pub(crate) fn reset(&mut self) {
        self.ring.fill(0.0);
    }

    pub(crate) fn push_hop(&mut self, hop: &[f32; HOP], out_spec: &mut [f32; SPEC_LEN]) {
        self.ring.copy_within(HOP.., 0);
        for (dst, &src) in self.ring[N_FFT - HOP..].iter_mut().zip(hop.iter()) {
            *dst = if src.is_finite() { src } else { 0.0 };
        }
        for i in 0..N_FFT {
            self.scratch[i] = Complex32::new(self.ring[i] * self.window[i], 0.0);
        }
        self.fft.process(&mut self.scratch);
        for k in 0..FREQ_BINS {
            out_spec[2 * k] = self.scratch[k].re;
            out_spec[2 * k + 1] = self.scratch[k].im;
        }
    }
}

/// Causal streaming ISTFT + overlap-add (`rustfft` inverse scaled by `1 / N_FFT`).
pub(crate) struct Synthesis {
    window: [f32; N_FFT],
    ola: [f32; N_FFT],
    ifft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex32>,
}

impl Synthesis {
    pub(crate) fn new() -> Self {
        let mut planner = FftPlanner::<f32>::new();
        Self {
            window: vorbis_window(),
            ola: [0.0; N_FFT],
            ifft: planner.plan_fft_inverse(N_FFT),
            scratch: vec![Complex32::new(0.0, 0.0); N_FFT],
        }
    }

    #[cfg(test)]
    pub(crate) fn reset(&mut self) {
        self.ola.fill(0.0);
    }

    pub(crate) fn add_frame(&mut self, spec: &[f32; SPEC_LEN], out_hop: &mut [f32; HOP]) {
        for k in 0..FREQ_BINS {
            self.scratch[k] = Complex32::new(spec[2 * k], spec[2 * k + 1]);
        }
        for j in FREQ_BINS..N_FFT {
            self.scratch[j] = self.scratch[N_FFT - j].conj();
        }
        self.ifft.process(&mut self.scratch);
        let norm = 1.0 / (N_FFT as f32);
        self.ola.copy_within(HOP.., 0);
        self.ola[N_FFT - HOP..].fill(0.0);
        for i in 0..N_FFT {
            self.ola[i] += self.scratch[i].re * norm * self.window[i];
        }
        out_hop.copy_from_slice(&self.ola[..HOP]);
    }
}

/// Frame energy in dBFS from a one-sided Vorbis-windowed spectrum.
pub(crate) fn spec_frame_db(spec: &[f32; SPEC_LEN]) -> f32 {
    let sum: f32 = spec.iter().map(|v| v * v).sum();
    let mean_bin = 2.0 * sum / (2 * (FREQ_BINS - 1)) as f32;
    10.0 * (mean_bin / HOP as f32 + 1e-12).log10()
}

/// Recurrent memory hold so DPDFNet stays locked onto the near talker across long pauses
/// and persistent far-field voices.
struct VoiceHold {
    on: bool,
    remembered: Vec<f32>,
    has_memory: bool,
    silent_hops: u32,
}

impl VoiceHold {
    fn new(state_size: usize) -> Self {
        Self {
            on: false,
            remembered: vec![0.0; state_size.saturating_sub(HOLD_OUTPUT_TAIL)],
            has_memory: false,
            silent_hops: 0,
        }
    }

    fn set_on(&mut self, on: bool) {
        self.on = on;
        if !on {
            self.has_memory = false;
            self.silent_hops = 0;
        }
    }

    fn after_hop(&mut self, state: &mut [f32], out_db: f32) {
        let n = self.remembered.len();
        if !self.on || n == 0 || state.len() < n {
            return;
        }
        if out_db < HOLD_SILENT_DB {
            self.silent_hops = self.silent_hops.saturating_add(1);
            if self.has_memory && self.silent_hops.is_multiple_of(HOLD_RESTORE_EVERY_HOPS) {
                state[..n].copy_from_slice(&self.remembered);
            }
        } else {
            self.silent_hops = 0;
        }
        if out_db > HOLD_SPEECH_DB {
            self.remembered.copy_from_slice(&state[..n]);
            self.has_memory = true;
        }
    }
}

/// Single-threaded CPU ONNX Runtime session for DPDFNet.
pub(crate) struct OnnxModel {
    session: Session,
    pub(crate) state_size: usize,
    pub(crate) init_state: Vec<f32>,
}

impl OnnxModel {
    pub(crate) fn load(model_path: &Path) -> Result<Self, String> {
        let builder = Session::builder().map_err(|e| e.to_string())?;
        keep_environment();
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
            .map_err(|e| format!("failed to load {}: {e}", model_path.display()))?;
        Self::from_session(session)
    }

    fn from_session(session: Session) -> Result<Self, String> {
        let meta = session.metadata().map_err(|e| e.to_string())?;
        let state_size: usize = meta
            .custom("state_size")
            .and_then(|s| s.trim().parse().ok())
            .or_else(|| {
                session
                    .inputs()
                    .get(1)
                    .and_then(|outlet| outlet.dtype().tensor_shape())
                    .and_then(|shape| shape.last().copied())
                    .filter(|&d| d > 0)
                    .map(|d| d as usize)
            })
            .ok_or("DPDFNet model missing 'state_size' metadata and shape")?;

        let erb_sz: usize = meta
            .custom("erb_norm_state_size")
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(481);
        let spec_sz: usize = meta
            .custom("spec_norm_state_size")
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(96);
        let erb_init = meta
            .custom("erb_norm_init")
            .map(|s| parse_csv_f32(&s))
            .unwrap_or_default();
        let spec_init = meta
            .custom("spec_norm_init")
            .map(|s| parse_csv_f32(&s))
            .unwrap_or_default();
        drop(meta);

        let mut init_state = vec![0.0f32; state_size];
        if erb_init.len() == erb_sz && erb_sz <= state_size {
            init_state[..erb_sz].copy_from_slice(&erb_init);
        }
        if spec_init.len() == spec_sz && erb_sz + spec_sz <= state_size {
            init_state[erb_sz..erb_sz + spec_sz].copy_from_slice(&spec_init);
        }

        let inputs: Vec<&str> = session.inputs().iter().map(|i| i.name()).collect();
        let outputs: Vec<&str> = session.outputs().iter().map(|o| o.name()).collect();
        log::info!("voice cleanup: ONNX inputs={inputs:?} outputs={outputs:?} state_size={state_size}");
        Ok(Self {
            session,
            state_size,
            init_state,
        })
    }

    pub(crate) fn run(
        &mut self,
        spec: &[f32; SPEC_LEN],
        state_in: &[f32],
        spec_e: &mut [f32; SPEC_LEN],
        state_out: &mut Vec<f32>,
    ) -> Result<(), String> {
        let spec_t = TensorRef::from_array_view(([1usize, 1, FREQ_BINS, 2], spec.as_slice()))
            .map_err(|e| e.to_string())?;
        let state_t = TensorRef::from_array_view(([state_in.len()], state_in))
            .map_err(|e| e.to_string())?;
        let outputs = self
            .session
            .run(ort::inputs! { "spec" => spec_t, "state_in" => state_t })
            .map_err(|e| e.to_string())?;

        let (_, e_slice) = outputs
            .get("spec_e")
            .ok_or("model missing output 'spec_e'")?
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        if e_slice.len() != spec_e.len() {
            return Err(format!(
                "model output 'spec_e' has {} elements, expected {}",
                e_slice.len(),
                spec_e.len()
            ));
        }
        spec_e.copy_from_slice(e_slice);

        let (_, s_slice) = outputs
            .get("state_out")
            .ok_or("model missing output 'state_out'")?
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        if s_slice.len() != state_out.capacity() && state_out.capacity() < s_slice.len() {
            return Err(format!(
                "model output 'state_out' length {} exceeds pre-allocated state {}",
                s_slice.len(),
                state_out.capacity()
            ));
        }
        state_out.clear();
        state_out.extend_from_slice(s_slice);
        Ok(())
    }
}

/// Complete stateful DPDFNet streaming denoiser for one model.
pub(crate) struct DpdfDenoiser {
    kind: DpdfModel,
    model: OnnxModel,
    analysis: Analysis,
    synthesis: Synthesis,
    hold: VoiceHold,
    state: Vec<f32>,
    state_out: Vec<f32>,
    spec: [f32; SPEC_LEN],
    spec_e: [f32; SPEC_LEN],
    dry_delay: [f32; HOP],
}

impl DpdfDenoiser {
    pub(crate) fn new(kind: DpdfModel, model: OnnxModel) -> Self {
        let state = model.init_state.clone();
        let state_out = vec![0.0f32; model.state_size];
        let hold = VoiceHold::new(model.state_size);
        Self {
            kind,
            model,
            analysis: Analysis::new(),
            synthesis: Synthesis::new(),
            hold,
            state,
            state_out,
            spec: [0.0; SPEC_LEN],
            spec_e: [0.0; SPEC_LEN],
            dry_delay: [0.0; HOP],
        }
    }

    pub(crate) fn kind(&self) -> DpdfModel {
        self.kind
    }

    pub(crate) fn set_voice_hold(&mut self, on: bool) {
        self.hold.set_on(on);
    }

    /// Process exactly one 480-sample (10 ms) hop with latency-aligned wet/dry mixing.
    /// Returns the enhanced frame energy in dBFS.
    pub(crate) fn process_hop(
        &mut self,
        input: &[f32; HOP],
        output: &mut [f32; HOP],
        wet_mix: f32,
    ) -> Result<f32, String> {
        self.analysis.push_hop(input, &mut self.spec);
        let run = self
            .model
            .run(&self.spec, &self.state, &mut self.spec_e, &mut self.state_out);
        let out_db = match run {
            Ok(()) => {
                if self.spec_e.iter().any(|v| !v.is_finite()) {
                    return Err("DPDFNet produced non-finite spectrum".into());
                }
                std::mem::swap(&mut self.state, &mut self.state_out);
                let db = spec_frame_db(&self.spec_e);
                self.hold.after_hop(&mut self.state, db);
                db
            }
            Err(e) => {
                self.spec_e.fill(0.0);
                self.synthesis.add_frame(&self.spec_e, output);
                return Err(e);
            }
        };
        self.synthesis.add_frame(&self.spec_e, output);
        let wet = if wet_mix.is_finite() { wet_mix.clamp(0.0, 1.0) } else { 1.0 };
        let dry = 1.0 - wet;
        for i in 0..HOP {
            let enh = if output[i].is_finite() { output[i] } else { 0.0 };
            let delayed_dry = self.dry_delay[i];
            self.dry_delay[i] = if input[i].is_finite() { input[i] } else { 0.0 };
            output[i] = (enh * wet + delayed_dry * dry).clamp(-1.0, 1.0);
        }
        Ok(out_db)
    }
}

struct LoadResult {
    requested: DpdfModel,
    generation: u64,
    downshifted: bool,
    denoiser: Result<Box<DpdfDenoiser>, String>,
}

/// Manages off-thread DPDFNet download/load, lock-free handoff, latency telemetry, and
/// automatic CPU downshift from `DPDFNet-8` to `DPDFNet-2`.
pub(crate) struct DpdfRunner {
    denoiser: Option<Box<DpdfDenoiser>>,
    incoming: Option<rtrb::Consumer<LoadResult>>,
    frame_buf: FrameBuffer,
    active_request: Option<DpdfModel>,
    generation: u64,
    auto_downshifted: bool,
    error: Option<String>,
    hops_measured: u32,
    ema_ms: f32,
    over_budget_hops: u32,
    last_status_hop: u32,
}

impl Default for DpdfRunner {
    fn default() -> Self {
        Self {
            denoiser: None,
            incoming: None,
            frame_buf: FrameBuffer::default(),
            active_request: None,
            generation: 0,
            auto_downshifted: false,
            error: None,
            hops_measured: 0,
            ema_ms: 0.0,
            over_budget_hops: 0,
            last_status_hop: 0,
        }
    }
}

impl DpdfRunner {
    fn start_load(&mut self, model: DpdfModel, downshifted: bool) {
        self.generation = self.generation.wrapping_add(1);
        let generation = self.generation;
        if !downshifted {
            self.error = None;
            self.auto_downshifted = false;
        }
        self.hops_measured = 0;
        self.ema_ms = 0.0;
        self.over_budget_hops = 0;
        self.last_status_hop = 0;

        let (mut tx, rx) = rtrb::RingBuffer::new(1);
        self.incoming = Some(rx);

        if downshifted {
            set_cleanup_state(VoiceCleanupState::AutoSwitched {
                engine: model.display_name(),
                reason: "CPU load >7.5 ms/frame on DPDFNet-8",
                ms_per_frame: self.ema_ms,
            });
        } else {
            set_cleanup_state(VoiceCleanupState::Loading {
                model: model.display_name(),
            });
        }

        let spawned = std::thread::Builder::new()
            .name("rustcord-dpdf-loader".into())
            .spawn(move || {
                let res = load_dpdfnet_model(model);
                let _ = tx.push(LoadResult {
                    requested: model,
                    generation,
                    downshifted,
                    denoiser: res,
                });
            });
        if let Err(e) = spawned {
            let msg = format!("Could not start DPDFNet loader thread: {e}");
            log::warn!("voice cleanup: {msg}");
            self.incoming = None;
            self.error = Some(msg.clone());
            set_cleanup_state(VoiceCleanupState::Error(msg));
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
        if result.generation != self.generation {
            return;
        }
        match result.denoiser {
            Ok(d) => {
                self.denoiser = Some(d);
                self.frame_buf = FrameBuffer::default();
                self.error = None;
                self.hops_measured = 0;
                self.ema_ms = 0.0;
                self.over_budget_hops = 0;
                self.last_status_hop = 0;
                if result.downshifted {
                    self.auto_downshifted = true;
                    log::warn!(
                        "voice cleanup: auto-switched to {} due to CPU load",
                        result.requested.display_name()
                    );
                    set_cleanup_state(VoiceCleanupState::AutoSwitched {
                        engine: result.requested.display_name(),
                        reason: "CPU load",
                        ms_per_frame: 0.0,
                    });
                } else {
                    log::info!("voice cleanup: {} ready", result.requested.display_name());
                    set_cleanup_state(VoiceCleanupState::Active {
                        engine: result.requested.display_name(),
                        ms_per_frame: 0.0,
                    });
                }
            }
            Err(e) => {
                log::warn!("voice cleanup: {} failed: {e}", result.requested.display_name());
                if !result.downshifted {
                    self.denoiser = None;
                    self.error = Some(e.clone());
                    set_cleanup_state(VoiceCleanupState::Error(e));
                } else {
                    // Keep the existing model running if downshift target failed, but report error.
                    let msg = format!("DPDFNet-2 downshift failed: {e}");
                    set_cleanup_state(VoiceCleanupState::Error(msg));
                }
            }
        }
    }

    /// Process a 20 ms mono 48 kHz `Frame` in place using the requested DPDFNet model.
    /// While loading (or on error), the input audio passes through cleanly with HPF + gate +
    /// polish applied by the caller (no silent RNNoise substitution!).
    /// Returns `Ok(Some(speech_likely))` when DPDFNet ran, `Ok(None)` while downloading/loading,
    /// or `Err(())` when an explicit error state is active.
    pub(crate) fn process(
        &mut self,
        requested: DpdfModel,
        frame: &mut Frame,
        wet_mix: f32,
        voice_hold: bool,
        auto_downshift: bool,
    ) -> Result<Option<bool>, ()> {
        if self.active_request != Some(requested) || (!auto_downshift && self.auto_downshifted) {
            self.active_request = Some(requested);
            self.auto_downshifted = false;
            self.denoiser = None;
            self.start_load(requested, false);
        }
        self.poll_loader();

        if self.error.is_some() {
            return Err(());
        }
        let Some(denoiser) = self.denoiser.as_mut() else {
            return Ok(None);
        };
        denoiser.set_voice_hold(voice_hold);

        let mut speech_likely = false;
        let mut hop_err: Option<String> = None;
        let mut trigger_downshift = false;
        let mut hops_measured = self.hops_measured;
        let mut ema_ms = self.ema_ms;
        let mut over_budget = if auto_downshift { self.over_budget_hops } else { 0 };
        let active_kind = denoiser.kind();

        let _ = self.frame_buf.process_chunk(frame, |in_hop, out_hop| {
            let t0 = Instant::now();
            match denoiser.process_hop(in_hop, out_hop, wet_mix) {
                Ok(out_db) => {
                    let ms = t0.elapsed().as_secs_f32() * 1000.0;
                    hops_measured = hops_measured.saturating_add(1);
                    if hops_measured == 1 {
                        ema_ms = ms;
                    } else {
                        ema_ms = ema_ms * 0.9 + ms * 0.1;
                    }
                    if out_db > -55.0 {
                        speech_likely = true;
                    }
                    if auto_downshift && active_kind == DpdfModel::DpdfNet8 && hops_measured > DOWNSHIFT_WARMUP_HOPS {
                        if ema_ms > DOWNSHIFT_THRESHOLD_MS {
                            over_budget = over_budget.saturating_add(1);
                            if over_budget >= DOWNSHIFT_SUSTAIN_HOPS {
                                trigger_downshift = true;
                            }
                        } else {
                            over_budget = over_budget.saturating_sub(1);
                        }
                    }
                    Ok(())
                }
                Err(e) => {
                    hop_err = Some(e);
                    Err("DPDFNet inference failed")
                }
            }
        });

        self.hops_measured = hops_measured;
        self.ema_ms = ema_ms;
        self.over_budget_hops = over_budget;

        if let Some(e) = hop_err {
            log::warn!("voice cleanup: inference error on {}: {e}", active_kind.display_name());
            self.denoiser = None;
            self.error = Some(e.clone());
            set_cleanup_state(VoiceCleanupState::Error(e));
            return Err(());
        }

        if auto_downshift && trigger_downshift && self.incoming.is_none() && !self.auto_downshifted {
            self.auto_downshifted = true;
            log::warn!(
                "voice cleanup: DPDFNet-8 averaged {ema_ms:.1} ms/frame (>7.5 ms budget); downshifting to DPDFNet-2"
            );
            self.start_load(DpdfModel::DpdfNet2, true);
            return Ok(Some(speech_likely));
        }

        if self.incoming.is_none()
            && self.hops_measured.saturating_sub(self.last_status_hop) >= STATUS_REPORT_INTERVAL_HOPS
        {
            self.last_status_hop = self.hops_measured;
            if self.auto_downshifted {
                set_cleanup_state(VoiceCleanupState::AutoSwitched {
                    engine: active_kind.display_name(),
                    reason: "CPU load",
                    ms_per_frame: self.ema_ms,
                });
            } else {
                set_cleanup_state(VoiceCleanupState::Active {
                    engine: active_kind.display_name(),
                    ms_per_frame: self.ema_ms,
                });
            }
        }

        Ok(Some(speech_likely))
    }
}

fn load_dpdfnet_model(model: DpdfModel) -> Result<Box<DpdfDenoiser>, String> {
    let (runtime_path, model_path) = if let Some(provision) = PROVISION_HOOK.get() {
        let model_label = model.display_name();
        provision(model, &move |pct, stage| {
            set_cleanup_state(VoiceCleanupState::Downloading {
                model: model_label,
                percent: pct,
                stage: stage.to_string(),
            });
        })?
    } else {
        let rt = std::env::var("ORT_DYLIB_PATH")
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .ok_or("DPDFNet downloader is not registered and ORT_DYLIB_PATH is unset")?;
        let env_key = match model {
            DpdfModel::DpdfNet8 => "RUSTCORD_DPDFNET_MODEL",
            DpdfModel::DpdfNet2 => "RUSTCORD_DPDFNET2_MODEL",
        };
        let mp = std::env::var(env_key)
            .ok()
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .ok_or_else(|| format!("DPDFNet downloader is not registered and {env_key} is unset"))?;
        (rt, mp)
    };

    set_cleanup_state(VoiceCleanupState::Loading {
        model: model.display_name(),
    });
    ensure_ort_committed(&runtime_path)?;
    let onnx = OnnxModel::load(&model_path)?;
    Ok(Box::new(DpdfDenoiser::new(model, onnx)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn white_noise(len: usize, amplitude: f32) -> Vec<f32> {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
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
    fn stft_vorbis_roundtrip_is_cola_with_exact_one_hop_delay() {
        let mut ana = Analysis::new();
        let mut syn = Synthesis::new();
        let total = HOP * 40;
        let input: Vec<f32> = (0..total)
            .map(|n| (n as f32 * 0.031).sin() * 0.45 + (n as f32 * 0.0041).sin() * 0.25)
            .collect();
        let mut out = vec![0.0f32; total];
        let mut spec = [0.0f32; SPEC_LEN];
        let mut hop_out = [0.0f32; HOP];
        for h in 0..(total / HOP) {
            let hop_in: &[f32; HOP] = input[h * HOP..(h + 1) * HOP].try_into().unwrap();
            ana.push_hop(hop_in, &mut spec);
            syn.add_frame(&spec, &mut hop_out);
            out[h * HOP..(h + 1) * HOP].copy_from_slice(&hop_out);
        }
        let mut max_err = 0.0f32;
        for n in (2 * HOP)..(total - HOP) {
            max_err = max_err.max((out[n + HOP] - input[n]).abs());
        }
        assert!(max_err < 1e-3, "Vorbis STFT reconstruction error too large: {max_err}");

        // Impulse must land at exactly +480 samples with unit peak amplitude.
        ana.reset();
        syn.reset();
        let impulse_at = 18 * HOP + 137;
        let mut imp_out = Vec::with_capacity(total);
        for h in 0..(total / HOP) {
            let mut hop_in = [0.0f32; HOP];
            if impulse_at >= h * HOP && impulse_at < (h + 1) * HOP {
                hop_in[impulse_at - h * HOP] = 1.0;
            }
            ana.push_hop(&hop_in, &mut spec);
            syn.add_frame(&spec, &mut hop_out);
            imp_out.extend_from_slice(&hop_out);
        }
        let (peak_idx, peak_val) = imp_out
            .iter()
            .enumerate()
            .fold((0usize, 0.0f32), |best, (i, &v)| if v.abs() > best.1 { (i, v.abs()) } else { best });
        assert_eq!(peak_idx - impulse_at, HOP, "STFT round-trip delay must be exactly 480 samples");
        assert!((peak_val - 1.0).abs() < 1e-4, "COLA peak must be 1.0, got {peak_val}");
    }

    #[test]
    fn frame_buffer_aligns_960_sample_frames_with_zero_sample_drift() {
        let mut fb = FrameBuffer::default();
        let mut total_hops = 0usize;
        for i in 0..10 {
            let mut frame = [0.0f32; 960];
            for (j, s) in frame.iter_mut().enumerate() {
                *s = ((i * 960 + j) as f32 * 0.01).sin() * 0.5;
            }
            fb.process_chunk(&mut frame, |inp, out| {
                total_hops += 1;
                *out = *inp;
                Ok(())
            })
            .unwrap();
            assert_eq!(fb.buffered_input(), 0, "960-sample frames must leave zero input carry");
            assert_eq!(fb.buffered_output(), 0, "960-sample frames must emit exact 960 samples");
        }
        assert_eq!(total_hops, 20);
    }

    #[test]
    fn voice_hold_restores_state_every_200_silent_hops_without_touching_tail() {
        let tail_start = 10;
        let state_size = tail_start + HOLD_OUTPUT_TAIL;
        let mut hold = VoiceHold::new(state_size);
        hold.set_on(true);
        let mut state = vec![1.5f32; state_size];
        state[tail_start..].fill(9.0);
        // Active speech saves the prefix.
        hold.after_hop(&mut state, -40.0);
        state[..tail_start].fill(0.0);
        state[tail_start..].fill(7.0);
        // 199 silent hops must not restore yet.
        for _ in 0..(HOLD_RESTORE_EVERY_HOPS - 1) {
            hold.after_hop(&mut state, -90.0);
        }
        assert!(state[..tail_start].iter().all(|&x| x == 0.0));
        // Hop 200 restores the remembered prefix while preserving the output tail.
        hold.after_hop(&mut state, -90.0);
        assert!(state[..tail_start].iter().all(|&x| x == 1.5));
        assert!(state[tail_start..].iter().all(|&x| x == 7.0));
    }

    fn run_onnx_asset_test(kind: DpdfModel, env_key: &str) {
        let (Ok(rt), Ok(mp)) = (std::env::var("ORT_DYLIB_PATH"), std::env::var(env_key)) else {
            if std::env::var("RUSTCORD_ASSERT_DPDFNET").as_deref() == Ok("1") {
                panic!("RUSTCORD_ASSERT_DPDFNET=1 but ORT_DYLIB_PATH or {env_key} missing");
            }
            eprintln!("skipping {} ONNX test: assets not provisioned", kind.display_name());
            return;
        };
        static INIT: OnceLock<Result<(), String>> = OnceLock::new();
        INIT.get_or_init(|| init_ort_from(Path::new(&rt)).map(|_| ()))
            .as_ref()
            .expect("ORT init");
        let model = OnnxModel::load(Path::new(&mp)).expect("load DPDFNet ONNX");
        if kind == DpdfModel::DpdfNet8 {
            assert_eq!(model.state_size, 90_228);
            let nonzero = model.init_state.iter().filter(|&&x| x != 0.0).count();
            assert_eq!(nonzero, 577, "expected 577 metadata-seeded state elements");
        }
        let mut denoiser = DpdfDenoiser::new(kind, model);
        denoiser.set_voice_hold(true);

        // 1) Pure broadband noise + pink noise + 120 Hz fan hum must drop >=15 dB.
        let mut mixed_noise = white_noise(120 * HOP, 0.06);
        let mut b0 = 0.0f32;
        for (i, s) in mixed_noise.iter_mut().enumerate() {
            b0 = 0.94 * b0 + *s * 0.15;
            let hum = (2.0 * PI * 120.0 * i as f32 / 48_000.0).sin() * 0.04;
            *s = (*s * 0.5 + b0 + hum).clamp(-1.0, 1.0);
        }
        let mut noise_out = Vec::with_capacity(mixed_noise.len());
        let mut hop_out = [0.0f32; HOP];
        for hop in mixed_noise.chunks_exact(HOP) {
            denoiser
                .process_hop(hop.try_into().unwrap(), &mut hop_out, 1.0)
                .expect("noise inference");
            noise_out.extend_from_slice(&hop_out);
        }
        let settle = 40 * HOP;
        let noise_drop_db =
            20.0 * (rms(&mixed_noise[settle..]) / rms(&noise_out[settle..]).max(1e-9)).log10();
        eprintln!(
            "{} broadband+pink+120Hz hum reduction: {noise_drop_db:.1} dB",
            kind.display_name()
        );
        assert!(
            noise_drop_db >= 15.0,
            "{} should suppress broadband+pink+hum noise >=15 dB, got {noise_drop_db:.1} dB",
            kind.display_name()
        );

        // 2) Impulsive clicks (like sharp key strikes) must also be strongly suppressed.
        let mut clicks = vec![0.0f32; 60 * HOP];
        for c in (0..60).step_by(8) {
            let start = c * HOP + 50;
            for k in 0..200 {
                let env = (-(k as f32) / 30.0).exp();
                clicks[start + k] = (if k % 2 == 0 { 1.0 } else { -1.0 }) * 0.4 * env;
            }
        }
        let mut clicks_out = Vec::with_capacity(clicks.len());
        for hop in clicks.chunks_exact(HOP) {
            denoiser
                .process_hop(hop.try_into().unwrap(), &mut hop_out, 1.0)
                .expect("click inference");
            clicks_out.extend_from_slice(&hop_out);
        }
        let click_drop_db = 20.0 * (rms(&clicks[16 * HOP..]) / rms(&clicks_out[16 * HOP..]).max(1e-9)).log10();
        eprintln!("{} click reduction: {click_drop_db:.1} dB", kind.display_name());
        assert!(
            click_drop_db > 10.0,
            "{} should suppress impulsive clicks >10 dB, got {click_drop_db:.1} dB",
            kind.display_name()
        );

        // 3) Real speech preservation when a 48 kHz mono 16-bit PCM fixture is provisioned
        //    (e.g., synthesized by Windows SpeechSynthesizer on the CI runner).
        if let Ok(pcm_path) = std::env::var("RUSTCORD_DPDFNET_SPEECH_PCM") {
            let raw = std::fs::read(&pcm_path).expect("read speech PCM");
            let mut speech: Vec<f32> = raw
                .chunks_exact(2)
                .map(|b| f32::from(i16::from_le_bytes([b[0], b[1]])) / 32_768.0)
                .collect();
            let usable = (speech.len() / HOP) * HOP;
            speech.truncate(usable);
            assert!(usable >= 60 * HOP, "speech fixture too short: {usable} samples");
            let bg = white_noise(usable, 0.02);
            let noisy: Vec<f32> = speech.iter().zip(bg.iter()).map(|(s, n)| (s + n).clamp(-1.0, 1.0)).collect();

            // Fresh model so prior click/noise tests do not bias VoiceHold state.
            let fresh_model = OnnxModel::load(Path::new(&mp)).expect("reload DPDFNet ONNX");
            let mut fresh = DpdfDenoiser::new(kind, fresh_model);
            fresh.set_voice_hold(true);

            let mut out = Vec::with_capacity(usable);
            for hop in noisy.chunks_exact(HOP) {
                fresh
                    .process_hop(hop.try_into().unwrap(), &mut hop_out, 1.0)
                    .expect("noisy speech inference");
                assert!(hop_out.iter().all(|s| s.is_finite()));
                out.extend_from_slice(&hop_out);
            }
            // Compare active speech RMS (shifted by 1-hop STFT latency).
            let speech_rms = rms(&speech[..usable - HOP]);
            let out_rms = rms(&out[HOP..]);
            let ratio = out_rms / speech_rms.max(1e-6);
            eprintln!(
                "{} real-speech preservation: clean RMS={speech_rms:.4}, denoised RMS={out_rms:.4}, ratio={ratio:.2}",
                kind.display_name()
            );
            assert!(
                ratio > 0.35,
                "{} should preserve speech energy (ratio={ratio:.2}, in={speech_rms:.4}, out={out_rms:.4})",
                kind.display_name()
            );
        }
    }

    #[test]
    fn dpdfnet8_onnx_suppresses_noise_and_preserves_speech() {
        run_onnx_asset_test(DpdfModel::DpdfNet8, "RUSTCORD_DPDFNET_MODEL");
    }

    #[test]
    fn dpdfnet2_onnx_suppresses_noise_and_preserves_speech() {
        run_onnx_asset_test(DpdfModel::DpdfNet2, "RUSTCORD_DPDFNET2_MODEL");
    }
}
