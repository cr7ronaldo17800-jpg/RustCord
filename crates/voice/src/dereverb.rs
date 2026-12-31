// RustCord addition (not from Serein); MIT OR Apache-2.0 like the rest of the crate.
//! Lightweight real-time 48 kHz spectral late-tail de-reverberation (room echo reducer).
//!
//! Uses a causal Vorbis-windowed STFT (`N_FFT = 960`, `HOP = 480`, zero allocations in
//! steady state) to track each frequency bin's exponentially decaying late-reflection tail
//! and suppress hollow room echoes with a smooth, musical Wiener-like spectral gain
//! controlled by `amount` (`0.0..=1.0`, default `0.55`).

use crate::Frame;
use crate::dpdfnet::{Analysis, FREQ_BINS, HOP, SPEC_LEN, Synthesis};

/// Zero-allocation causal spectral de-reverb stage (48 kHz mono `f32`).
pub(crate) struct DeReverb {
    analysis: Analysis,
    synthesis: Synthesis,
    spec: [f32; SPEC_LEN],
    late_power: [f32; FREQ_BINS],
    prev_gain: [f32; FREQ_BINS],
    in_hop: [f32; HOP],
    out_hop: [f32; HOP],
}

impl Default for DeReverb {
    fn default() -> Self {
        Self {
            analysis: Analysis::new(),
            synthesis: Synthesis::new(),
            spec: [0.0; SPEC_LEN],
            late_power: [0.0; FREQ_BINS],
            prev_gain: [1.0; FREQ_BINS],
            in_hop: [0.0; HOP],
            out_hop: [0.0; HOP],
        }
    }
}

impl DeReverb {
    /// Suppress late room reflections in place. `amount` is `0.0..=1.0` (`0.0` = bypass).
    pub(crate) fn apply(&mut self, frame: &mut Frame, amount: f32) {
        let amt = if amount.is_finite() { amount.clamp(0.0, 1.0) } else { 0.0 };
        if amt <= 0.005 {
            return;
        }
        // Decay rate scales gently with requested strength (covers typical ~120–350 ms room tails).
        let decay = 0.78 + 0.14 * amt;
        let over_sub = 0.5 + 1.35 * amt;
        let floor = 1.0 - 0.85 * amt; // Never completely zeroes bins (avoids watery artifacts).

        for chunk in frame.chunks_exact_mut(HOP) {
            self.in_hop.copy_from_slice(chunk);
            self.analysis.push_hop(&self.in_hop, &mut self.spec);
            for k in 0..FREQ_BINS {
                let re = self.spec[2 * k];
                let im = self.spec[2 * k + 1];
                let power = re * re + im * im;
                // Late reflection estimate: exponential decay of prior energy (1-hop delayed tail).
                let est_late = self.late_power[k] * over_sub;
                let wiener = if power > 1e-12 {
                    ((power - est_late) / power).clamp(floor, 1.0)
                } else {
                    floor
                };
                // Smooth gain slightly to avoid musical-noise chirpiness.
                let smooth = if wiener > self.prev_gain[k] {
                    self.prev_gain[k] * 0.35 + wiener * 0.65
                } else {
                    self.prev_gain[k] * 0.65 + wiener * 0.35
                };
                self.prev_gain[k] = smooth;
                self.spec[2 * k] = re * smooth;
                self.spec[2 * k + 1] = im * smooth;
                // Update late-tail tracker with current frame's direct-to-late power.
                self.late_power[k] = (self.late_power[k] * decay).max(power * (0.28 + 0.12 * amt));
            }
            self.synthesis.add_frame(&self.spec, &mut self.out_hop);
            for (dst, &src) in chunk.iter_mut().zip(self.out_hop.iter()) {
                *dst = if src.is_finite() { src.clamp(-1.0, 1.0) } else { 0.0 };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn rms(s: &[f32]) -> f32 {
        (s.iter().map(|x| x * x).sum::<f32>() / s.len().max(1) as f32).sqrt()
    }

    #[test]
    fn dereverb_attenuates_decaying_room_tail_while_keeping_direct_onset() {
        let mut dr = DeReverb::default();
        // 40 ms burst followed by 300 ms exponentially decaying room echo tail.
        let mut samples = Vec::with_capacity(20 * 960);
        for i in 0..(20 * 960) {
            let t = i as f32 / 48_000.0;
            let tone = (2.0 * PI * 440.0 * t).sin() + 0.5 * (2.0 * PI * 1_100.0 * t).sin();
            let env = if t < 0.04 {
                0.35
            } else {
                0.35 * (-(t - 0.04) / 0.14).exp()
            };
            samples.push(tone * env);
        }
        let mut out = Vec::with_capacity(samples.len());
        for chunk in samples.chunks_exact(960) {
            let mut f: Frame = chunk.try_into().unwrap();
            dr.apply(&mut f, 0.75);
            out.extend_from_slice(&f);
        }
        let direct_in = rms(&samples[960..2 * 960]);
        let direct_out = rms(&out[960 + HOP..2 * 960 + HOP]);
        let tail_in = rms(&samples[6 * 960..12 * 960]);
        let tail_out = rms(&out[6 * 960 + HOP..12 * 960 + HOP]);
        assert!(direct_out > direct_in * 0.65, "direct onset must stay strong ({direct_out:.4} vs {direct_in:.4})");
        assert!(tail_out < tail_in * 0.70, "decaying tail must be attenuated ({tail_out:.4} vs {tail_in:.4})");
    }
}
