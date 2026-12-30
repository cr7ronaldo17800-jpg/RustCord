//! Soundboard Anywhere: unlocks clicking sounds from any server in the
//! Soundboard picker and plays them cleanly in voice calls via Discord's
//! native API first (in `Auto` mode) or post-DSP voice injection.
//!
//! Off by default (`default_enabled: false`).

use crate::plugins::mic_soundboard::{self as mic, Blocked, Facts, Route};
use crate::{Category, Plugin, PluginMeta, PluginSettings, SettingDef};

pub const ID: &str = "soundboard_anywhere";

/// How sounds are routed when clicked in the Soundboard picker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Call Discord's native API first when allowed, falling back to voice injection.
    Auto,
    /// Always inject decoded audio directly into the outgoing voice stream.
    AlwaysInject,
}

pub struct SoundboardAnywhere;

impl Plugin for SoundboardAnywhere {
    fn meta(&self) -> PluginMeta {
        PluginMeta {
            id: ID,
            name: "Soundboard Anywhere",
            description: "Unlock clicking sounds from any server in the Soundboard picker and play them cleanly in voice calls via native API or post-DSP voice injection.",
            authors: &["RustCord"],
            vencord_equivalent: None,
            default_enabled: false,
            category: Category::VoiceAndVideo,
        }
    }

    fn settings(&self) -> Vec<SettingDef> {
        vec![
            SettingDef::bool(
                "enabled",
                "Enable Soundboard Anywhere",
                "Unlock clicking sounds from any server in the Soundboard picker.",
                true,
            ),
            SettingDef::select(
                "mode",
                "Mode",
                "Auto tries Discord's native API first when permitted and falls back to voice injection on rejection.",
                "auto",
                &[
                    ("auto", "Auto (Native API first, fallback to Voice Injection)"),
                    ("inject", "Always Voice Injection"),
                ],
            ),
            SettingDef::number(
                "transmitVolume",
                "Transmit volume (%)",
                "Volume of injected soundboard sounds sent to the voice call (0–200%).",
                100.0,
                0.0,
                200.0,
            ),
            SettingDef::bool(
                "selfMonitor",
                "Self-monitoring",
                "Hear injected soundboard sounds in your own headphones/speakers while transmitting.",
                true,
            ),
            SettingDef::number(
                "monitorVolume",
                "Local preview volume (%)",
                "Volume of self-monitored / previewed soundboard sounds (0–200%).",
                100.0,
                0.0,
                200.0,
            ),
            SettingDef::bool(
                "respectMute",
                "Respect self-mute",
                "Prevent injected sounds from transmitting while you are self-muted.",
                true,
            ),
            SettingDef::bool(
                "allowOverlap",
                "Allow overlapping sounds",
                "When off, clicking a new sound stops the previous injected sound immediately.",
                true,
            ),
        ]
    }
}

/// Typed snapshot of the `soundboard_anywhere` plugin settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub enabled: bool,
    pub mode: Mode,
    /// Transmit gain multiplier (`0.0..=2.0`, default `1.0`).
    pub transmit_volume: f32,
    pub self_monitor: bool,
    /// Local self-monitoring gain multiplier (`0.0..=2.0`, default `1.0`).
    pub monitor_volume: f32,
    pub respect_mute: bool,
    pub allow_overlap: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            enabled: true,
            mode: Mode::Auto,
            transmit_volume: 1.0,
            self_monitor: true,
            monitor_volume: 1.0,
            respect_mute: true,
            allow_overlap: true,
        }
    }
}

impl Options {
    pub fn new(s: &PluginSettings) -> Self {
        let clamp_pct = |key: &str| {
            let v = s.number(key);
            if v.is_finite() { (v / 100.0).clamp(0.0, 2.0) as f32 } else { 1.0 }
        };
        let mode = match s.text("mode").as_str() {
            "inject" => Mode::AlwaysInject,
            _ => Mode::Auto,
        };
        Self {
            enabled: s.bool("enabled"),
            mode,
            transmit_volume: clamp_pct("transmitVolume"),
            self_monitor: s.bool("selfMonitor"),
            monitor_volume: clamp_pct("monitorVolume"),
            respect_mute: s.bool("respectMute"),
            allow_overlap: s.bool("allowOverlap"),
        }
    }

    pub fn always_inject(&self) -> bool {
        self.mode == Mode::AlwaysInject
    }

    /// Outgoing voice-injection gain (`sound_volume` * `transmit_volume`).
    pub fn transmit_gain(&self, sound_volume: f32) -> f32 {
        let sv = if sound_volume.is_finite() { sound_volume.clamp(0.0, 1.0) } else { 0.0 };
        (sv * self.transmit_volume).clamp(0.0, 2.0)
    }

    /// Local self-monitor gain (`sound_volume` * `monitor_volume` * `output_percent / 100`).
    pub fn monitor_gain(&self, sound_volume: f32, output_percent: f32) -> f32 {
        let sv = if sound_volume.is_finite() { sound_volume.clamp(0.0, 1.0) } else { 0.0 };
        let out = if output_percent.is_finite() { (output_percent / 100.0).clamp(0.0, 2.0) } else { 1.0 };
        (sv * self.monitor_volume * out).clamp(0.0, 2.0)
    }

    /// Decide whether a click plays via Discord's native API, via post-DSP
    /// voice injection, or is blocked (respecting `self_mute` when configured).
    pub fn route(&self, f: &Facts) -> Route {
        if f.self_deaf || f.server_deaf {
            return Route::Blocked(Blocked::Deafened);
        }
        let discord = mic::discord_allows(f) && !f.server_mute && !f.suppress;
        if discord && !self.always_inject() {
            return Route::Discord;
        }
        if f.server_mute {
            Route::Blocked(Blocked::ServerMuted)
        } else if f.suppress || (f.in_server && f.perms.is_some_and(|p| p & mic::SPEAK == 0)) {
            Route::Blocked(Blocked::CantSpeak)
        } else if f.self_mute && self.respect_mute {
            Route::Blocked(Blocked::Muted)
        } else {
            Route::Mic
        }
    }

    /// Whether a sound will play via voice injection rather than Discord's native API.
    pub fn uses_injection(&self, f: &Facts) -> bool {
        self.always_inject() || !mic::discord_allows(f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SettingValue;

    fn base_facts() -> Facts {
        Facts {
            in_server: true,
            perms: Some(u64::MAX),
            own_sound: true,
            available: true,
            ..Facts::default()
        }
    }

    #[test]
    fn defaults_and_clamping() {
        let meta = SoundboardAnywhere.meta();
        assert_eq!(meta.id, ID);
        assert!(!meta.default_enabled);
        let mut s = PluginSettings::new(SoundboardAnywhere.settings(), Default::default());
        assert_eq!(Options::new(&s), Options::default());

        s.set("mode", SettingValue::Text("inject".into()));
        s.set("transmitVolume", SettingValue::Number(250.0));
        s.set("selfMonitor", SettingValue::Bool(false));
        s.set("monitorVolume", SettingValue::Number(-10.0));
        s.set("respectMute", SettingValue::Bool(false));
        s.set("allowOverlap", SettingValue::Bool(false));
        let opts = Options::new(&s);
        assert_eq!(opts.mode, Mode::AlwaysInject);
        assert_eq!(opts.transmit_volume, 2.0);
        assert!(!opts.self_monitor);
        assert_eq!(opts.monitor_volume, 0.0);
        assert!(!opts.respect_mute);
        assert!(!opts.allow_overlap);
    }

    #[test]
    fn routing_honors_mode_permissions_and_respect_mute() {
        let auto = Options::default();
        assert_eq!(auto.route(&base_facts()), Route::Discord);
        assert_eq!(
            auto.route(&Facts { own_sound: false, nitro: false, ..base_facts() }),
            Route::Mic
        );
        assert_eq!(
            auto.route(&Facts { own_sound: false, nitro: true, perms: Some(!mic::USE_EXTERNAL_SOUNDS), ..base_facts() }),
            Route::Mic
        );
        assert_eq!(
            auto.route(&Facts { own_sound: false, nitro: false, self_mute: true, ..base_facts() }),
            Route::Blocked(Blocked::Muted)
        );

        let unmuted_inject = Options { respect_mute: false, mode: Mode::AlwaysInject, ..auto.clone() };
        assert_eq!(unmuted_inject.route(&Facts { self_mute: true, ..base_facts() }), Route::Mic);
        // Server mute, deafen, and Stage suppress are still blocked.
        assert_eq!(unmuted_inject.route(&Facts { server_mute: true, ..base_facts() }), Route::Blocked(Blocked::ServerMuted));
        assert_eq!(unmuted_inject.route(&Facts { self_deaf: true, ..base_facts() }), Route::Blocked(Blocked::Deafened));
        assert_eq!(unmuted_inject.route(&Facts { suppress: true, ..base_facts() }), Route::Blocked(Blocked::CantSpeak));
    }
}
