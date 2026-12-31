//! Deep Noise Suppression: dead-silent real-time 48 kHz Studio Voice pipeline powered by
//! **DPDFNet 48 kHz HR** (`Ceva-IP/DPDFNet`, Apache-2.0) + **Silero VAD v5.1.2** +
//! **Calibrated Close-Mic Proximity Gate** + **Spectral De-Reverb** + **Gate-Aware
//! Studio Voice Polish** (EQ, De-Esser, 3.5:1 Optical Vocal Leveler).
//!
//! Off by default (`default_enabled: false`). AGC (`agc.rs`), `sonora-ns`, and `nnnoiseless`
//! are strictly bypassed whenever DPDFNet is active. Zero silent fallbacks: any ONNX load
//! error appears in red in the live diagnostic badge.

use crate::{Category, Plugin, PluginMeta, PluginSettings, SettingDef};

pub const ID: &str = "deep_noise_suppression";

pub const ENGINE_OPTIONS: &[(&str, &str)] = &[
    ("dpdfnet8", "DPDFNet-8 Ultra (48 kHz HR — Best)"),
    ("dpdfnet2", "DPDFNet-2 Balanced (48 kHz HR — Low CPU)"),
    ("deepfilternet3", "DeepFilterNet3 (Bundled Pure Rust)"),
    ("rnnoise", "Voice Isolation (RNNoise)"),
    ("off", "Off"),
];

pub const REJECTION_OPTIONS: &[(&str, &str)] = &[
    ("off", "Off"),
    ("medium", "Medium"),
    ("aggressive", "Aggressive (Recommended)"),
    ("strict", "Strict (Noisy Room / People Talking)"),
];

pub struct DeepNoiseSuppression;

impl Plugin for DeepNoiseSuppression {
    fn meta(&self) -> PluginMeta {
        PluginMeta {
            id: ID,
            name: "Deep Noise Suppression",
            description: "Studio-grade 48 kHz voice isolation: 90 Hz HPF, DPDFNet-8/2 HR, Silero VAD v5 + Close-Mic Gate (kills background voices & room noise to -60 dB), spectral De-Reverb, and gate-aware Studio Vocal Polish.",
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
                "Activate the Studio AI voice cleanup pipeline (bypasses AGC, WebRTC NS, and RNNoise).",
                true,
            ),
            SettingDef::select(
                "engine",
                "AI Denoiser Engine",
                "DPDFNet-8 Ultra gives the strongest separation (auto-downloads 14.2 MB + ONNX Runtime once, SHA-256 verified). DPDFNet-2 uses ~2.5x less CPU.",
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
                "rejection",
                "Background Voice Rejection",
                "Silero VAD v5 + calibrated Close-Mic Proximity Gate (-60 dB closed floor). Aggressive/Strict also add direct-to-reverb proximity checks.",
                "aggressive",
                REJECTION_OPTIONS,
            ),
            SettingDef::number(
                "farVoiceDb",
                "Close-Mic Gate Threshold (dBFS)",
                "Post-DPDFNet pre-leveler level required to open the gate (-65 to -6 dBFS). Use the Calibration Wizard in Voice & Video settings to set this automatically.",
                -36.0,
                -65.0,
                -6.0,
            ),
            SettingDef::number(
                "dereverbPercent",
                "Room Echo Removal (De-Reverb %)",
                "Gate-aware spectral late-tail attenuation (0% = off, 55% = natural dry studio).",
                55.0,
                0.0,
                100.0,
            ),
            SettingDef::bool(
                "studioPolish",
                "Studio Voice Polish",
                "Gate-aware warmth/de-mud/presence/air EQ, soft De-Esser, and 3.5:1 optical vocal leveler (strictly frozen when gate is closed).",
                true,
            ),
            SettingDef::bool(
                "autoDownshift",
                "Auto-switch to DPDFNet-2 on high CPU",
                "Off by default so your chosen engine stays locked permanently. Turn on to automatically step down from DPDFNet-8 to DPDFNet-2 if CPU time exceeds 7.5 ms/frame.",
                false,
            ),
            SettingDef::number(
                "roomFloorDb",
                "Calibrated Room Floor (dBFS)",
                "Measured automatically by the Calibration Wizard.",
                -60.0,
                -95.0,
                -5.0,
            ),
            SettingDef::number(
                "speechDb",
                "Calibrated Speech Level (dBFS)",
                "Measured automatically by the Calibration Wizard.",
                -20.0,
                -80.0,
                0.0,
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

/// Typed background voice rejection preset matching `REJECTION_OPTIONS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RejectionChoice {
    Off,
    Medium,
    Aggressive,
    Strict,
}

impl RejectionChoice {
    pub fn from_setting(val: &str) -> Self {
        match val.trim() {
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
}

/// Typed snapshot of the `deep_noise_suppression` plugin settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub enabled: bool,
    pub engine: EngineChoice,
    pub wet_dry: f32,
    pub rejection: RejectionChoice,
    pub far_voice_db: f32,
    pub dereverb: f32,
    pub studio_polish: bool,
    pub auto_downshift: bool,
    pub room_floor_db: f32,
    pub speech_db: f32,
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
            rejection: RejectionChoice::Aggressive,
            far_voice_db: -36.0,
            dereverb: 0.55,
            studio_polish: true,
            auto_downshift: false,
            room_floor_db: -60.0,
            speech_db: -20.0,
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
            raw_far.clamp(-65.0, -6.0) as f32
        } else {
            -36.0
        };
        let raw_drv = s.number("dereverbPercent");
        let dereverb = if raw_drv.is_finite() {
            (raw_drv.clamp(0.0, 100.0) / 100.0) as f32
        } else {
            0.55
        };
        let raw_floor = s.number("roomFloorDb");
        let room_floor_db = if raw_floor.is_finite() {
            raw_floor.clamp(-95.0, -5.0) as f32
        } else {
            -60.0
        };
        let raw_sp = s.number("speechDb");
        let speech_db = if raw_sp.is_finite() {
            raw_sp.clamp(-80.0, 0.0) as f32
        } else {
            -20.0
        };
        let model_path = Some(s.text("modelPath").trim().to_string()).filter(|p| !p.is_empty());
        Self {
            enabled: s.bool("enabled"),
            engine: EngineChoice::from_setting(&s.text("engine")),
            wet_dry,
            rejection: RejectionChoice::from_setting(&s.text("rejection")),
            far_voice_db,
            dereverb,
            studio_polish: s.bool("studioPolish"),
            auto_downshift: s.bool("autoDownshift"),
            room_floor_db,
            speech_db,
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
        s.set("rejection", SettingValue::Text("strict".into()));
        s.set("farVoiceDb", SettingValue::Number(0.0));
        s.set("dereverbPercent", SettingValue::Number(140.0));
        s.set("studioPolish", SettingValue::Bool(false));
        s.set("autoDownshift", SettingValue::Bool(true));
        s.set("attenLimitDb", SettingValue::Number(2.0));
        s.set("postFilter", SettingValue::Bool(true));
        s.set("modelPath", SettingValue::Text("  /models/dfn3  ".into()));
        let opts = Options::new(&s);
        assert!(!opts.enabled);
        assert_eq!(opts.engine, EngineChoice::DpdfNet2);
        assert_eq!(opts.wet_dry, 1.0);
        assert_eq!(opts.rejection, RejectionChoice::Strict);
        assert_eq!(opts.far_voice_db, -6.0);
        assert_eq!(opts.dereverb, 1.0);
        assert!(!opts.studio_polish);
        assert!(opts.auto_downshift);
        assert_eq!(opts.atten_limit_db, 6.0);
        assert!(opts.post_filter);
        assert_eq!(opts.model_path.as_deref(), Some("/models/dfn3"));

        s.set("wetDryPercent", SettingValue::Number(f64::NAN));
        s.set("farVoiceDb", SettingValue::Number(f64::NAN));
        s.set("dereverbPercent", SettingValue::Number(f64::NAN));
        s.set("attenLimitDb", SettingValue::Number(f64::NAN));
        s.set("modelPath", SettingValue::Text("   ".into()));
        let opts = Options::new(&s);
        assert_eq!(opts.wet_dry, 1.0);
        assert_eq!(opts.far_voice_db, -36.0);
        assert!((opts.dereverb - 0.55).abs() < 1e-6);
        assert_eq!(opts.atten_limit_db, 100.0);
        assert_eq!(opts.model_path, None);
    }
}
