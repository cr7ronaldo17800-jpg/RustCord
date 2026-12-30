//! Deep Noise Suppression: 4-stage real-time 48 kHz voice cleanup powered by
//! **DPDFNet 48 kHz HR** (`Ceva-IP/DPDFNet`, Apache-2.0 via ONNX Runtime dynamic
//! loading) or **DeepFilterNet3** (`tract`), paired with an 80 Hz rumble filter,
//! a 20 ms lookahead "Stay on My Voice" pause & far-voice gate, and optional
//! Studio Voice Polish (broadcast warmth EQ + vocal compressor).
//!
//! Off by default (`default_enabled: false`). Zero silent fallbacks: the live
//! status badge always displays the exact active model, download progress,
//! CPU auto-downshift reason, or error message.

use crate::{Category, Plugin, PluginMeta, PluginSettings, SettingDef};

pub const ID: &str = "deep_noise_suppression";

pub const ENGINE_OPTIONS: &[(&str, &str)] = &[
    ("dpdfnet8", "DPDFNet-8 Ultra (48 kHz HR — Best)"),
    ("dpdfnet2", "DPDFNet-2 Balanced (48 kHz HR — Low CPU)"),
    ("deepfilternet3", "DeepFilterNet3 (Bundled Pure Rust)"),
    ("rnnoise", "Voice Isolation (RNNoise)"),
    ("off", "Off"),
];

pub const PAUSE_GATE_OPTIONS: &[(&str, &str)] = &[
    ("off", "Off"),
    ("gentle", "Gentle (-36 dB pause floor)"),
    ("strong", "Strong (-45 dB pause & far-voice gate)"),
];

pub struct DeepNoiseSuppression;

impl Plugin for DeepNoiseSuppression {
    fn meta(&self) -> PluginMeta {
        PluginMeta {
            id: ID,
            name: "Deep Noise Suppression",
            description: "4-stage real-time voice cleanup: 80 Hz rumble filter, DPDFNet 48 kHz HR (Ultra/Balanced) or DeepFilterNet3, lookahead 'Stay on My Voice' pause & far-voice gate, and optional Studio Voice Polish.",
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
                "Enable Deep Noise Suppression",
                "Activate the 4-stage AI voice cleanup pipeline.",
                true,
            ),
            SettingDef::select(
                "engine",
                "AI Denoiser Engine",
                "DPDFNet-8 Ultra gives the strongest speech/noise separation (auto-downloads 14.2 MB + ONNX Runtime once, SHA-256 verified). DPDFNet-2 uses ~2.5x less CPU.",
                "dpdfnet8",
                ENGINE_OPTIONS,
            ),
            SettingDef::number(
                "wetDryPercent",
                "Suppression Strength (%)",
                "Latency-aligned Wet/Dry mix (0% = dry mic, 100% = full suppression).",
                100.0,
                0.0,
                100.0,
            ),
            SettingDef::select(
                "pauseGate",
                "Stay on My Voice (Pause & Far-Voice Gate)",
                "20 ms lookahead gate that suppresses distant background voices and silences pauses without clipping word starts.",
                "gentle",
                PAUSE_GATE_OPTIONS,
            ),
            SettingDef::number(
                "farVoiceDb",
                "Far-Voice Gate Threshold (dBFS)",
                "Voices and room sounds below this threshold are attenuated during pauses (-65 to -15 dBFS).",
                -40.0,
                -65.0,
                -15.0,
            ),
            SettingDef::bool(
                "studioPolish",
                "Studio Voice Polish",
                "Subtle broadcast warmth EQ (+1.5 dB @ 120 Hz, -2 dB @ 250 Hz, +2 dB @ 3.2 kHz) and gentle 3:1 soft-knee vocal compressor.",
                true,
            ),
            SettingDef::bool(
                "autoDownshift",
                "Auto-switch to DPDFNet-2 on high CPU",
                "Off by default so your chosen engine stays locked permanently. Turn on to automatically step down from DPDFNet-8 to DPDFNet-2 if inference exceeds 7.5 ms/frame.",
                false,
            ),
            SettingDef::number(
                "attenLimitDb",
                "DeepFilterNet3 Attenuation Limit (dB)",
                "Maximum noise reduction for the DeepFilterNet3 engine (6.0–100.0 dB; 100.0 = unlimited).",
                100.0,
                6.0,
                100.0,
            ),
            SettingDef::bool(
                "postFilter",
                "DeepFilterNet3 Post-filter",
                "Apply DeepFilterNet3's spectral post-filter for extra suppression in very noisy rooms.",
                false,
            ),
            SettingDef::text(
                "modelPath",
                "DeepFilterNet3 Custom Model Directory",
                "Optional path to a folder containing config.ini, enc.onnx, erb_dec.onnx, df_dec.onnx (and optional sha256sums.txt). Leave empty for bundled weights.",
                "Optional custom model directory",
                false,
            ),
        ]
    }
}

/// Typed engine selection matching `ENGINE_OPTIONS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineChoice {
    DpdfNet8,
    DpdfNet2,
    DeepFilterNet3,
    Rnnoise,
    Off,
}

impl EngineChoice {
    pub fn from_setting(val: &str) -> Self {
        match val.trim() {
            "dpdfnet2" => Self::DpdfNet2,
            "deepfilternet3" => Self::DeepFilterNet3,
            "rnnoise" => Self::Rnnoise,
            "off" => Self::Off,
            _ => Self::DpdfNet8,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DpdfNet8 => "dpdfnet8",
            Self::DpdfNet2 => "dpdfnet2",
            Self::DeepFilterNet3 => "deepfilternet3",
            Self::Rnnoise => "rnnoise",
            Self::Off => "off",
        }
    }
}

/// Typed pause/far-voice gate preset matching `PAUSE_GATE_OPTIONS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateChoice {
    Off,
    Gentle,
    Strong,
}

impl GateChoice {
    pub fn from_setting(val: &str) -> Self {
        match val.trim() {
            "off" => Self::Off,
            "strong" => Self::Strong,
            _ => Self::Gentle,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Gentle => "gentle",
            Self::Strong => "strong",
        }
    }
}

/// Typed snapshot of the `deep_noise_suppression` plugin settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub enabled: bool,
    pub engine: EngineChoice,
    pub wet_dry: f32,
    pub pause_gate: GateChoice,
    pub far_voice_db: f32,
    pub studio_polish: bool,
    pub auto_downshift: bool,
    pub atten_limit_db: f32,
    pub post_filter: bool,
    pub model_path: Option<String>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            enabled: true,
            engine: EngineChoice::DpdfNet8,
            wet_dry: 1.0,
            pause_gate: GateChoice::Gentle,
            far_voice_db: -40.0,
            studio_polish: true,
            auto_downshift: false,
            atten_limit_db: 100.0,
            post_filter: false,
            model_path: None,
        }
    }
}

impl Options {
    pub fn new(s: &PluginSettings) -> Self {
        let raw_db = s.number("attenLimitDb");
        let atten_limit_db = if raw_db.is_finite() {
            raw_db.clamp(6.0, 100.0) as f32
        } else {
            100.0
        };
        let raw_wet = s.number("wetDryPercent");
        let wet_dry = if raw_wet.is_finite() {
            (raw_wet.clamp(0.0, 100.0) / 100.0) as f32
        } else {
            1.0
        };
        let raw_far = s.number("farVoiceDb");
        let far_voice_db = if raw_far.is_finite() {
            raw_far.clamp(-65.0, -15.0) as f32
        } else {
            -40.0
        };
        let model_path = Some(s.text("modelPath").trim().to_string()).filter(|p| !p.is_empty());
        Self {
            enabled: s.bool("enabled"),
            engine: EngineChoice::from_setting(&s.text("engine")),
            wet_dry,
            pause_gate: GateChoice::from_setting(&s.text("pauseGate")),
            far_voice_db,
            studio_polish: s.bool("studioPolish"),
            auto_downshift: s.bool("autoDownshift"),
            atten_limit_db,
            post_filter: s.bool("postFilter"),
            model_path,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SettingValue;

    #[test]
    fn defaults_are_safe_and_off_until_enabled() {
        let meta = DeepNoiseSuppression.meta();
        assert_eq!(meta.id, ID);
        assert!(!meta.default_enabled);
        let s = PluginSettings::new(DeepNoiseSuppression.settings(), Default::default());
        assert_eq!(Options::new(&s), Options::default());
    }

    #[test]
    fn settings_clamp_values_and_parse_choices() {
        let mut s = PluginSettings::new(DeepNoiseSuppression.settings(), Default::default());
        s.set("enabled", SettingValue::Bool(false));
        s.set("engine", SettingValue::Text("dpdfnet2".into()));
        s.set("wetDryPercent", SettingValue::Number(150.0));
        s.set("pauseGate", SettingValue::Text("strong".into()));
        s.set("farVoiceDb", SettingValue::Number(-5.0));
        s.set("studioPolish", SettingValue::Bool(false));
        s.set("autoDownshift", SettingValue::Bool(true));
        s.set("attenLimitDb", SettingValue::Number(2.0));
        s.set("postFilter", SettingValue::Bool(true));
        s.set("modelPath", SettingValue::Text("  /models/dfn3  ".into()));
        let opts = Options::new(&s);
        assert!(!opts.enabled);
        assert_eq!(opts.engine, EngineChoice::DpdfNet2);
        assert_eq!(opts.wet_dry, 1.0);
        assert_eq!(opts.pause_gate, GateChoice::Strong);
        assert_eq!(opts.far_voice_db, -15.0);
        assert!(!opts.studio_polish);
        assert!(opts.auto_downshift);
        assert_eq!(opts.atten_limit_db, 6.0);
        assert!(opts.post_filter);
        assert_eq!(opts.model_path.as_deref(), Some("/models/dfn3"));

        s.set("wetDryPercent", SettingValue::Number(f64::NAN));
        s.set("farVoiceDb", SettingValue::Number(f64::NAN));
        s.set("attenLimitDb", SettingValue::Number(f64::NAN));
        s.set("modelPath", SettingValue::Text("   ".into()));
        let opts = Options::new(&s);
        assert_eq!(opts.wet_dry, 1.0);
        assert_eq!(opts.far_voice_db, -40.0);
        assert_eq!(opts.atten_limit_db, 100.0);
        assert_eq!(opts.model_path, None);
    }
}
