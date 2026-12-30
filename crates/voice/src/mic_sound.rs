// RustCord addition (not from Serein); MIT OR Apache-2.0 like the rest of the crate.
//! Soundboard sounds and live application audio played into your own outgoing voice
//! (RustCord's MicSoundboard plugin), for calls where Discord's soundboard can't be used.
//!
//! The client decodes a sound before it plays (mono, 48 kHz, its volume applied) and
//! hands the finished buffer over through a preallocated ring; live application audio
//! arrives as a continuous stream of mono 48 kHz samples through a second ring. The audio
//! worker adds both to the processed microphone, after echo cancellation, noise
//! suppression and the microphone volume, so noise suppression can't take them out, and
//! after the send gate, so a closed gate (Push to Talk up, a quiet room) sends them alone
//! and never the microphone; then the Opus encoder. Nothing on the worker's side
//! allocates or frees: the client keeps a copy of every sound it handed over and lets go
//! of it itself once the worker is done. While nothing plays, the worker's whole cost is
//! two relaxed atomic loads and one branch per 20 ms frame.
use crate::activity::InputGate;
use crate::Frame;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    Arc,
};

/// A sound ready to mix: mono 48 kHz samples with its volume applied.
pub(crate) type MicSound = Arc<[f32]>;

/// Sounds that can wait for the worker at once (it takes them every 20 ms).
const WAITING: usize = 4;
/// Sounds that can play over each other; one more is skipped.
const VOICES: usize = 4;
/// Live application audio that can wait for the worker: 8192 samples, about 170 ms.
const LIVE: usize = 8192;

/// A sound queued for the audio worker: its PCM buffer and whether it replaces
/// any currently playing injected sounds (`allow_overlap = false`).
struct QueuedSound {
    samples: MicSound,
    replace: bool,
}

/// A mic sound plays in the running call: its frames count as speech for your own
/// speaking indicator, whatever the input sensitivity or Push to Talk say.
static PLAYING: AtomicBool = AtomicBool::new(false);
/// Whether Soundboard Anywhere respects self-mute (default `true`: sounds never leak
/// while muted). When `false`, injected sounds can play alone while self-muted.
static RESPECT_SELF_MUTE: AtomicBool = AtomicBool::new(true);

/// Whether a mic sound plays in the running call.
pub(crate) fn playing() -> bool {
    PLAYING.load(Ordering::Relaxed)
}

pub(crate) fn clear_playing() {
    PLAYING.store(false, Ordering::Relaxed);
}

/// Set whether injected soundboard sounds are silenced while self-muted.
pub fn set_respect_self_mute(respect: bool) {
    RESPECT_SELF_MUTE.store(respect, Ordering::Release);
}

/// Whether injected soundboard sounds are silenced while self-muted.
pub fn respect_self_mute() -> bool {
    RESPECT_SELF_MUTE.load(Ordering::Acquire)
}

/// The client's end: hands sounds to the worker.
pub(crate) struct Sender {
    ring: rtrb::Producer<QueuedSound>,
    /// Live application audio samples (mono 48 kHz, volume applied).
    live: rtrb::Producer<f32>,
    /// Sounds handed over so far, counted after each one is in the ring.
    queued: Arc<AtomicU64>,
    /// Live samples handed over so far, counted after they are in the ring.
    live_queued: Arc<AtomicU64>,
    /// Bumped whenever the user clicks "Stop Sound" so the worker clears everything
    /// immediately without locking.
    stop_gen: Arc<AtomicU64>,
    /// A copy of each sound handed over, so the worker never drops the last one (which
    /// would free it on the worker). Those the worker is done with go on the next hand-over.
    kept: Vec<MicSound>,
}

/// The audio worker's end: mixes the sounds into the microphone.
pub(crate) struct Player {
    ring: rtrb::Consumer<QueuedSound>,
    /// Live application audio samples (mono 48 kHz, volume applied).
    live: rtrb::Consumer<f32>,
    queued: Arc<AtomicU64>,
    live_queued: Arc<AtomicU64>,
    stop_gen: Arc<AtomicU64>,
    seen_stop_gen: u64,
    /// Sounds taken from the ring so far.
    taken: u64,
    /// Live samples taken from the ring so far.
    live_taken: u64,
    /// `queued` reads this while nothing plays; `u64::MAX` while something does.
    idle_at: u64,
    /// The sounds playing and how far each has got.
    voices: [Option<(MicSound, usize)>; VOICES],
}

/// A connected pair for one call.
pub(crate) fn channel() -> (Sender, Player) {
    let (ring, incoming) = rtrb::RingBuffer::new(WAITING);
    let (live, live_incoming) = rtrb::RingBuffer::new(LIVE);
    let queued = Arc::new(AtomicU64::new(0));
    let live_queued = Arc::new(AtomicU64::new(0));
    let stop_gen = Arc::new(AtomicU64::new(0));
    let sender = Sender {
        ring,
        live,
        queued: queued.clone(),
        live_queued: live_queued.clone(),
        stop_gen: stop_gen.clone(),
        kept: Vec::with_capacity(WAITING + VOICES),
    };
    let player = Player {
        ring: incoming,
        live: live_incoming,
        queued,
        live_queued,
        stop_gen,
        seen_stop_gen: 0,
        taken: 0,
        live_taken: 0,
        idle_at: 0,
        voices: Default::default(),
    };
    (sender, player)
}

impl Sender {
    /// Hand `sound` to the worker (overlapping any active sounds); false if empty or full.
    #[cfg(test)]
    pub fn play(&mut self, sound: MicSound) -> bool {
        self.play_with_mode(sound, false)
    }

    /// Hand `sound` to the worker. When `replace` is `true`, previously playing sounds
    /// are stopped before this one begins (race-free FIFO order).
    pub fn play_with_mode(&mut self, sound: MicSound, replace: bool) -> bool {
        // Only this copy left: the worker has finished with it (or skipped it).
        self.kept.retain(|kept| Arc::strong_count(kept) > 1);
        if sound.is_empty()
            || self
                .ring
                .push(QueuedSound { samples: sound.clone(), replace })
                .is_err()
        {
            return false;
        }
        self.kept.push(sound);
        self.queued.fetch_add(1, Ordering::Release);
        true
    }

    /// Immediately request clearing every active and queued sound on the audio worker.
    pub fn stop_all(&mut self) {
        self.stop_gen.fetch_add(1, Ordering::AcqRel);
        self.kept.retain(|kept| Arc::strong_count(kept) > 1);
    }

    /// Hand live application audio to the worker: mono 48 kHz samples with its volume
    /// applied. Samples the ring has no room for are dropped, bounding the delay; returns
    /// how many were queued.
    pub fn push_live(&mut self, samples: &[f32]) -> usize {
        let mut pushed = 0;
        for &sample in samples {
            if self.live.push(sample).is_err() {
                break;
            }
            pushed += 1;
        }
        if pushed != 0 {
            self.live_queued.fetch_add(pushed as u64, Ordering::Release);
        }
        pushed
    }
}

impl Player {
    /// True while any sound or live sample is queued or currently playing.
    #[inline]
    pub fn has_audio(&self) -> bool {
        self.queued.load(Ordering::Relaxed) != self.idle_at
            || self.live_queued.load(Ordering::Relaxed) != self.live_taken
            || self.voices.iter().any(Option::is_some)
    }

    #[inline]
    fn poll_stop(&mut self) {
        let current = self.stop_gen.load(Ordering::Acquire);
        if current != self.seen_stop_gen {
            self.seen_stop_gen = current;
            self.stop();
        }
    }

    /// Add the sounds playing to `frame` (the processed microphone, 20 ms); true if any
    /// did, so the frame goes out as speech. Nothing playing costs two loads and a branch.
    #[inline]
    pub fn mix(&mut self, frame: &mut Frame) -> bool {
        self.poll_stop();
        if self.queued.load(Ordering::Relaxed) == self.idle_at
            && self.live_queued.load(Ordering::Relaxed) == self.live_taken
        {
            PLAYING.store(false, Ordering::Relaxed);
            return false;
        }
        self.mix_playing(frame)
    }

    /// Run the send gate over `frame` (the processed microphone) at `threshold` (as
    /// [`InputGate::apply`] takes it, `None` sending everything), then add
    /// the sounds playing; true if the frame goes out. A sound goes out whatever the gate
    /// says, but the microphone only where the gate lets it through: a closed gate left
    /// silence, so the sound plays alone.
    #[inline]
    pub fn mix_after_gate(
        &mut self,
        gate: &mut InputGate,
        frame: &mut Frame,
        threshold: Option<i16>,
        speech: Option<bool>,
    ) -> bool {
        let open = gate.apply(frame, threshold, speech);
        if self.mix(frame) && !open {
            // (The frames the gate kept as a word's lead-in have had their turn, under the
            // sound: they aren't sent again when the gate opens.)
            gate.forget();
            return true;
        }
        open
    }

    #[inline(never)]
    fn mix_playing(&mut self, frame: &mut Frame) -> bool {
        while let Ok(entry) = self.ring.pop() {
            self.taken += 1;
            if entry.replace {
                self.voices = Default::default();
            }
            // (With every voice busy the sound is skipped: dropping it only lets go of a
            // copy, the client keeps another.)
            if let Some(free) = self.voices.iter_mut().find(|voice| voice.is_none()) {
                *free = Some((entry.samples, 0));
            }
        }
        let mut mixed = false;
        for voice in &mut self.voices {
            let Some((sound, at)) = voice else {
                continue;
            };
            *at = add(frame, sound, *at);
            mixed = true;
            if *at >= sound.len() {
                *voice = None;
            }
        }
        // Live application audio fills the frame from its start, as many samples as the
        // ring holds (the rest of the frame is the microphone alone).
        let mut live = false;
        for sample in frame.iter_mut() {
            let Ok(next) = self.live.pop() else {
                break;
            };
            *sample += next;
            self.live_taken += 1;
            live = true;
        }
        if mixed || live {
            soft_limit(frame);
        }
        let more_voices = self.voices.iter().any(Option::is_some);
        let more_live = self.live_taken != self.live_queued.load(Ordering::Relaxed);
        self.idle_at = if more_voices { u64::MAX } else { self.taken };
        PLAYING.store(mixed || live || more_voices || more_live, Ordering::Relaxed);
        mixed || live
    }

    /// Stop every sound, and skip those waiting: the microphone was muted, reopened or
    /// flushed, so what is left would come out late. Never resumed.
    pub fn stop(&mut self) {
        self.seen_stop_gen = self.stop_gen.load(Ordering::Acquire);
        while self.ring.pop().is_ok() {
            self.taken += 1;
        }
        while self.live.pop().is_ok() {
            self.live_taken += 1;
        }
        self.voices = Default::default();
        PLAYING.store(false, Ordering::Relaxed);
        self.idle_at = self.taken;
    }
}

/// Add `sound` from sample `at` onwards to `frame`; returns where it got to.
fn add(frame: &mut [f32], sound: &[f32], at: usize) -> usize {
    let rest = sound.get(at..).unwrap_or_default();
    let n = rest.len().min(frame.len());
    for (out, sample) in frame[..n].iter_mut().zip(rest) {
        *out += sample;
    }
    at + n
}

/// Soft-limit a mixed frame so speech + soundboard audio never hard-clips.
/// Unity slope up to 0.8 preserves exact amplitude; peaks roll off smoothly into (-1, 1).
fn soft_limit(frame: &mut [f32]) {
    for sample in frame {
        *sample = crate::limiter::soft(*sample);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sound(samples: &[f32]) -> MicSound {
        Arc::from(samples)
    }

    impl Player {
        /// Something plays (the shared [`PLAYING`] flag is the running call's, which
        /// tests running at the same time would share).
        fn busy(&self) -> bool {
            self.voices.iter().any(Option::is_some)
        }
    }

    #[test]
    fn a_sound_is_added_to_the_microphone_and_soft_limited() {
        let (mut send, mut play) = channel();
        let mut frame = [0.25; 960];
        assert!(!play.mix(&mut frame), "nothing plays");
        assert_eq!(frame, [0.25; 960]);
        assert!(send.play(sound(&[0.5; 960])));
        assert!(play.mix(&mut frame));
        assert!(frame.iter().all(|s| (*s - 0.75).abs() < 1e-6), "sums below knee unchanged");
        // Loud sound over a loud microphone: softly limited into (-1, 1) without hard clipping.
        assert!(send.play(sound(&[0.9, -0.9, 0.3])));
        let mut loud = [0.5; 960];
        loud[1] = -0.5;
        assert!(play.mix(&mut loud));
        assert!(loud[0] > 0.9 && loud[0] < 1.0);
        assert!(loud[1] < -0.9 && loud[1] > -1.0);
        assert_eq!(&loud[2..4], &[0.8, 0.5]);
    }

    #[test]
    fn a_sound_ends_part_way_through_a_frame_and_then_nothing_plays() {
        let (mut send, mut play) = channel();
        // 960 + 100 samples: one whole frame, then 100 samples of the next.
        let samples: Vec<f32> = (0..1060).map(|i| if i < 960 { 0.1 } else { 0.2 }).collect();
        assert!(send.play(Arc::from(samples)));
        let mut first = [0.0; 960];
        assert!(play.mix(&mut first));
        assert!(play.busy(), "still playing after the first frame");
        let mut second = [0.0; 960];
        assert!(play.mix(&mut second));
        assert!(second[..100].iter().all(|s| (*s - 0.2).abs() < 1e-6));
        assert!(second[100..].iter().all(|s| *s == 0.0), "stops at its end");
        assert!(!play.busy());
        let mut third = [0.0; 960];
        assert!(!play.mix(&mut third), "idle again");
        assert_eq!(play.idle_at, play.taken);
    }

    #[test]
    fn sounds_play_over_each_other() {
        let (mut send, mut play) = channel();
        assert!(send.play(sound(&[0.1; 2000])));
        let mut frame = [0.0; 960];
        play.mix(&mut frame);
        assert!(send.play(sound(&[0.2; 500])));
        let mut frame = [0.0; 960];
        assert!(play.mix(&mut frame));
        assert!((frame[0] - 0.3).abs() < 1e-6 && (frame[499] - 0.3).abs() < 1e-6);
        assert!((frame[500] - 0.1).abs() < 1e-6, "the short one ended");
    }

    #[test]
    fn stopping_drops_what_plays_and_what_waits() {
        let (mut send, mut play) = channel();
        assert!(send.play(sound(&[0.5; 5000])));
        play.mix(&mut [0.0; 960]);
        assert!(send.play(sound(&[0.5; 5000])));
        play.stop();
        assert!(!play.busy());
        let mut frame = [0.0; 960];
        assert!(!play.mix(&mut frame), "nothing resumes");
        assert_eq!(frame, [0.0; 960]);
        // The next sound plays from its start.
        assert!(send.play(sound(&[0.25; 960])));
        assert!(play.mix(&mut frame) && frame[0] == 0.25);
    }

    #[test]
    fn the_worker_never_holds_the_last_copy() {
        let (mut send, mut play) = channel();
        let first = sound(&[0.1; 100]);
        let watch = Arc::downgrade(&first);
        assert!(send.play(first));
        play.mix(&mut [0.0; 960]);
        // Only the sender's copy is left: the worker let go of its own without freeing.
        assert_eq!(watch.strong_count(), 1);
        assert!(send.play(sound(&[0.1; 100])));
        assert_eq!(
            watch.strong_count(),
            0,
            "freed by the sender on the next hand-over"
        );
        assert!(!send.play(sound(&[])), "an empty sound is refused");
    }

    #[test]
    fn a_full_ring_refuses_more() {
        let (mut send, _play) = channel();
        for _ in 0..WAITING {
            assert!(send.play(sound(&[0.1; 10])));
        }
        assert!(!send.play(sound(&[0.1; 10])));
    }

    #[test]
    fn a_closed_gate_sends_the_sound_alone() {
        let (mut send, mut play) = channel();
        let mut gate = InputGate::default();
        // Push to Talk up (the gate's i16::MAX): the microphone stays home, the sound goes.
        let mut frame = [0.5; 960];
        assert!(send.play(sound(&[0.1; 1920])));
        assert!(play.mix_after_gate(&mut gate, &mut frame, Some(i16::MAX), None));
        assert!(
            frame.iter().all(|s| (*s - 0.1).abs() < 1e-6),
            "the sound, not the mic"
        );
        // Speech opens the gate mid-sound: both, and the frame the gate kept from before
        // isn't sent again as a lead-in (it went out under the sound).
        let mut frame = [0.5; 960];
        assert!(play.mix_after_gate(&mut gate, &mut frame, Some(-55), None));
        assert!(gate.take_lead().is_empty());
        assert!(frame[959] > 0.55, "the microphone ramps in under the sound");
        // Without a sound a closed gate sends nothing, as before.
        let mut frame = [0.5; 960];
        assert!(!play.mix_after_gate(&mut InputGate::default(), &mut frame, Some(i16::MAX), None));
        assert_eq!(frame, [0.0; 960]);
        // An open microphone (Studio) goes out untouched, however quiet.
        let mut frame = [0.0001; 960];
        assert!(play.mix_after_gate(&mut InputGate::default(), &mut frame, None, None));
        assert_eq!(frame, [0.0001; 960]);
    }

    #[test]
    fn live_audio_streams_continuously_and_goes_idle() {
        let (mut send, mut play) = channel();
        // 2000 samples: two whole frames and 80 samples.
        let samples: Vec<f32> = (0..2000)
            .map(|i| {
                if i < 960 {
                    0.1
                } else if i < 1920 {
                    0.2
                } else {
                    0.3
                }
            })
            .collect();
        assert_eq!(send.push_live(&samples), 2000);
        let mut first = [0.25; 960];
        assert!(play.mix(&mut first));
        assert!(
            first.iter().all(|s| (*s - 0.35).abs() < 1e-6),
            "first frame adds the mic and the stream"
        );
        let mut second = [0.0; 960];
        assert!(play.mix(&mut second));
        assert!(
            second.iter().all(|s| (*s - 0.2).abs() < 1e-6),
            "next frame plays the rest of the stream"
        );
        assert_eq!(play.live_taken, 1920, "still 80 samples to play");
        let mut third = [0.0; 960];
        assert!(play.mix(&mut third));
        assert!(third[..80].iter().all(|s| (*s - 0.3).abs() < 1e-6));
        assert!(third[80..].iter().all(|s| *s == 0.0));
        assert_eq!(play.live_taken, 2000);
        let mut fourth = [0.0; 960];
        assert!(!play.mix(&mut fourth), "idle again");
        assert_eq!(fourth, [0.0; 960]);
    }

    #[test]
    fn live_audio_mixes_with_sounds_and_soft_limits() {
        let (mut send, mut play) = channel();
        assert_eq!(send.push_live(&[0.7; 960]), 960);
        assert!(send.play(sound(&[0.6; 960])));
        let mut frame = [0.1; 960];
        assert!(play.mix(&mut frame));
        assert!(
            frame.iter().all(|s| *s > 0.9 && *s < 1.0),
            "soft-limited inside full scale"
        );
        assert_eq!(send.push_live(&[]), 0);
    }

    #[test]
    fn replace_mode_stops_previous_sound_and_stop_all_clears_buffer() {
        let (mut send, mut play) = channel();
        assert!(send.play(sound(&[0.2; 2000])));
        let mut frame = [0.0; 960];
        assert!(play.mix(&mut frame));
        assert!((frame[0] - 0.2).abs() < 1e-6);

        // Replace mode drops the previous sound before starting the new one.
        assert!(send.play_with_mode(sound(&[0.4; 960]), true));
        let mut replaced = [0.0; 960];
        assert!(play.mix(&mut replaced));
        assert!(replaced.iter().all(|s| (*s - 0.4).abs() < 1e-6));

        // Remote stop_all clears active and queued audio on the next worker tick.
        assert!(send.play(sound(&[0.5; 3000])));
        send.stop_all();
        let mut cleared = [0.0; 960];
        assert!(!play.mix(&mut cleared));
        assert_eq!(cleared, [0.0; 960]);
    }

    #[test]
    fn post_dsp_injection_bypasses_noise_suppression_and_preserves_tone() {
        let _serial = crate::settings::test_serial();
        let mut processing = crate::settings::Processing::default();
        crate::settings::set_audio_settings(&crate::settings::AudioSettings {
            voice_isolation: true,
            noise_suppression: Some(crate::settings::NoiseSuppressionBackend::VoiceIsolation),
            ..Default::default()
        });
        let (mut send, mut play) = channel();
        // High-frequency steady tone that noise suppression would attenuate.
        let injected: Vec<f32> = (0..960)
            .map(|i| 0.4 * (std::f32::consts::TAU * 6_000.0 * i as f32 / 48_000.0).sin())
            .collect();
        assert!(send.play(Arc::from(injected.clone())));

        let mut frame = [0.0f32; 960];
        processing.apply(&mut frame);
        let speech = processing.isolation_speech();
        let mut gate = InputGate::default();
        assert!(play.mix_after_gate(&mut gate, &mut frame, Some(-20), speech));
        // Because injection runs after noise suppression and after the gate, the exact
        // amplitude (well below the 0.8 soft-limiter knee) is preserved untouched.
        assert!(frame.iter().zip(&injected).all(|(got, want)| (got - want).abs() < 1e-6));
        assert!(respect_self_mute());
        set_respect_self_mute(false);
        assert!(!respect_self_mute());
        set_respect_self_mute(true);
        crate::settings::set_audio_settings(&crate::settings::AudioSettings::default());
    }

    #[test]
    fn a_full_live_ring_bounds_the_delay() {
        let (mut send, _play) = channel();
        assert_eq!(send.push_live(&vec![0.1; LIVE + 10]), LIVE);
        assert_eq!(send.push_live(&[0.1; 10]), 0, "nothing more fits");
    }

    #[test]
    fn stopping_drops_live_audio() {
        let (mut send, mut play) = channel();
        assert_eq!(send.push_live(&[0.5; 2000]), 2000);
        play.mix(&mut [0.0; 960]);
        play.stop();
        let mut frame = [0.0; 960];
        assert!(!play.mix(&mut frame), "nothing resumes");
        assert_eq!(frame, [0.0; 960]);
        assert_eq!(send.push_live(&[0.25; 960]), 960);
        assert!(play.mix(&mut frame) && frame[0] == 0.25);
    }

    /// The worker's cost per 20 ms frame, idle and with a sound playing:
    /// `cargo test -p voice --release --lib -- --ignored --nocapture mic_sound_cost`.
    #[test]
    #[ignore]
    fn mic_sound_cost() {
        let (mut send, mut play) = channel();
        let mut frame = [0.01; 960];
        let rounds = 200_000u32;
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            std::hint::black_box(play.mix(std::hint::black_box(&mut frame)));
        }
        let idle = start.elapsed() / rounds;
        // A 5 s sound, restarted whenever it ends.
        let long = sound(&vec![0.001; 240_000]);
        let start = std::time::Instant::now();
        for _ in 0..rounds {
            if !play.busy() {
                send.play(long.clone());
            }
            std::hint::black_box(play.mix(std::hint::black_box(&mut frame)));
        }
        let busy = start.elapsed() / rounds;
        println!("mic sound per 20 ms frame: idle {idle:?}, playing {busy:?}");
    }
}
