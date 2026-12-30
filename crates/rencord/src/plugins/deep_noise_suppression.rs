//! Deep Noise Suppression: Krisp-grade pure-Rust AI noise suppression powered
//! by DeepFilterNet3 (`tract` inference) inside `crates/voice`.
//!
//! Off by default (`default_enabled: false`). Runs entirely locally with
//! bundled SHA-256-verified weights and zero telemetry, automatically falling
//! back to RNNoise (`nnnoiseless`) if loading or inference fails.

use crate::{Category, Plugin, PluginMeta, PluginSettings, SettingDef};

pub const ID: &str = "deep_noise_suppression";

pub struct DeepNoiseSuppression;

impl Plugin for DeepNoiseSuppression {
    fn meta(&self) -> PluginMeta {
        PluginMeta {
            id: ID,
            name: "Deep Noise Suppression",
            description: "Krisp-grade AI noise suppression powered by DeepFilterNet3 (pure Rust, local only, no telemetry). Falls back to Voice Isolation (RNNoise) if unavailable.",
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
                "Use DeepFilterNet3 for microphone noise suppression instead of RNNoise or WebRTC NS.",
                true,
            ),
            SettingDef::number(
                "attenLimitDb",
                "Attenuation limit (dB)",
                "Maximum background noise reduction in decibels (6.0–100.0 dB; 100.0 = unlimited).",
                100.0,
                6.0,
                100.0,
            ),
            SettingDef::bool(
                "postFilter",
                "Post-filter",
                "Apply DeepFilterNet3's spectral post-filter for extra suppression in very noisy rooms.",
                false,
            ),
            SettingDef::text(
                "modelPath",
                "Custom model directory",
                "Optional path to a folder containing config.ini, enc.onnx, erb_dec.onnx, df_dec.onnx (and optional sha256sums.txt). Leave empty to use the bundled weights.",
                "Optional custom model directory",
                false,
            ),
        ]
    }
}

/// Typed snapshot of the `deep_noise_suppression` plugin settings.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub enabled: bool,
    pub atten_limit_db: f32,
    pub post_filter: bool,
    pub model_path: Option<String>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            enabled: true,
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
        let model_path = Some(s.text("modelPath").trim().to_string()).filter(|p| !p.is_empty());
        Self {
            enabled: s.bool("enabled"),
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
    fn settings_clamp_attenuation_and_trim_model_path() {
        let mut s = PluginSettings::new(DeepNoiseSuppression.settings(), Default::default());
        s.set("enabled", SettingValue::Bool(false));
        s.set("attenLimitDb", SettingValue::Number(2.0));
        s.set("postFilter", SettingValue::Bool(true));
        s.set("modelPath", SettingValue::Text("  /models/dfn3  ".into()));
        let opts = Options::new(&s);
        assert!(!opts.enabled);
        assert_eq!(opts.atten_limit_db, 6.0);
        assert!(opts.post_filter);
        assert_eq!(opts.model_path.as_deref(), Some("/models/dfn3"));

        s.set("attenLimitDb", SettingValue::Number(f64::NAN));
        s.set("modelPath", SettingValue::Text("   ".into()));
        let opts = Options::new(&s);
        assert_eq!(opts.atten_limit_db, 100.0);
        assert_eq!(opts.model_path, None);
    }
}
