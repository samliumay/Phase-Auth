//! Typed configuration structs and enums for Phase-Auth.

use std::fmt;
use std::str::FromStr;

use serde::{Deserialize, Serialize};

pub const DEFAULT_SAMPLE_RATE: usize = 16_000;
pub const DEFAULT_MAX_DELAY_S: f64 = 0.02;
pub const DEFAULT_SEED: u64 = 20_261_201;
pub const MAX_CLOCK_TOLERANCE: i64 = 10;
pub const MAX_SYNTH_DURATION_S: usize = 300;

/// Seven representative training channels (intentionally excluding unseen codecs/noise
/// to evaluate generalization across all 14 test channels).
pub const TRAIN_CHANNELS: [ChannelKind; 7] = [
    ChannelKind::Clean,
    ChannelKind::NoiseWhite20,
    ChannelKind::Reverb03,
    ChannelKind::Opus16k,
    ChannelKind::Opus12k,
    ChannelKind::G722,
    ChannelKind::Amr12k2,
];

/// Complete 14-channel evaluation suite.
pub const TEST_CHANNELS: [ChannelKind; 14] = [
    ChannelKind::Clean,
    ChannelKind::NoiseWhite20,
    ChannelKind::NoiseWhite10,
    ChannelKind::Babble10,
    ChannelKind::Reverb03,
    ChannelKind::Reverb06,
    ChannelKind::Opus32k,
    ChannelKind::Opus16k,
    ChannelKind::Opus12k,
    ChannelKind::Opus6k,
    ChannelKind::G722,
    ChannelKind::Amr12k2,
    ChannelKind::Amr4k75,
    ChannelKind::Gsm,
];

/// Channels used in the A1–A5 attack security matrix.
pub const ATTACK_EVAL_CHANNELS: [ChannelKind; 4] = [
    ChannelKind::Clean,
    ChannelKind::Opus16k,
    ChannelKind::Opus12k,
    ChannelKind::Amr12k2,
];

/// All eight A1–A5 attack kinds.
pub const ALL_ATTACKS: [AttackKind; 8] = [
    AttackKind::Unmarked,
    AttackKind::WrongKey,
    AttackKind::Stale1,
    AttackKind::Stale3,
    AttackKind::OtherCall,
    AttackKind::Reflection,
    AttackKind::RandomStrong,
    AttackKind::GriffinLim,
];

/// Absent-class attacks used to fit `gmm_absent` (other attacks are never seen in training).
pub const GMM_ABSENT_ATTACKS: [AttackKind; 2] = [AttackKind::Unmarked, AttackKind::WrongKey];

/// Parameters for the keyed cascaded second-order all-pass phase carrier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CarrierConfig {
    pub fs: usize,
    pub window_s: f64,
    pub crossfade_s: f64,
    pub margin_s: f64,
    pub sections: usize,
    pub f_low_hz: f64,
    pub f_high_hz: f64,
    pub min_spacing_hz: f64,
    pub strength: f64,
    pub max_pole_radius: f64,
    pub threshold_freqs_hz: Vec<f64>,
    pub threshold_ms: Vec<f64>,
}

impl Default for CarrierConfig {
    fn default() -> Self {
        Self {
            fs: DEFAULT_SAMPLE_RATE,
            window_s: 1.0,
            crossfade_s: 0.02,
            margin_s: 0.05,
            sections: 3,
            f_low_hz: 400.0,
            f_high_hz: 3200.0,
            min_spacing_hz: 350.0,
            strength: 1.0,
            max_pole_radius: 0.985,
            threshold_freqs_hz: vec![500.0, 1000.0, 2000.0, 4000.0, 8000.0],
            threshold_ms: vec![3.2, 2.1, 0.9, 1.3, 1.9],
        }
    }
}

impl CarrierConfig {
    pub fn window_samples(&self) -> usize {
        (self.window_s * (self.fs as f64)).round() as usize
    }

    pub fn crossfade_samples(&self) -> usize {
        (self.crossfade_s * (self.fs as f64)).round() as usize
    }

    pub fn margin_samples(&self) -> usize {
        (self.margin_s * (self.fs as f64)).round() as usize
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.fs == 0 {
            return Err("CarrierConfig.fs must be positive".to_string());
        }
        if !self.window_s.is_finite() || self.window_s <= 0.0 {
            return Err(format!(
                "CarrierConfig.window_s must be positive, got {}",
                self.window_s
            ));
        }
        if self.window_samples() == 0 {
            return Err(format!(
                "CarrierConfig.window_s ({}) yields 0 samples at fs={}",
                self.window_s, self.fs
            ));
        }
        if !self.crossfade_s.is_finite()
            || self.crossfade_s < 0.0
            || !self.margin_s.is_finite()
            || self.margin_s < 0.0
        {
            return Err("CarrierConfig.crossfade_s and margin_s must be non-negative".to_string());
        }
        if self.sections == 0 {
            return Err("CarrierConfig.sections must be >= 1".to_string());
        }
        let nyq = 0.5 * (self.fs as f64);
        if !(0.0 < self.f_low_hz && self.f_low_hz < self.f_high_hz && self.f_high_hz < nyq) {
            return Err(format!(
                "Expected 0 < f_low_hz < f_high_hz < {nyq}, got [{}, {}]",
                self.f_low_hz, self.f_high_hz
            ));
        }
        if !self.min_spacing_hz.is_finite() || self.min_spacing_hz < 0.0 {
            return Err("CarrierConfig.min_spacing_hz must be non-negative".to_string());
        }
        if ((self.sections - 1) as f64) * self.min_spacing_hz >= (self.f_high_hz - self.f_low_hz) {
            return Err(
                "Pole range [f_low_hz, f_high_hz] cannot fit sections with min_spacing_hz"
                    .to_string(),
            );
        }
        if !self.strength.is_finite() || self.strength <= 0.0 {
            return Err(format!(
                "CarrierConfig.strength must be positive, got {}",
                self.strength
            ));
        }
        if !self.max_pole_radius.is_finite() || !(0.05..1.0).contains(&self.max_pole_radius) {
            return Err(format!(
                "CarrierConfig.max_pole_radius must lie in [0.05, 1.0), got {}",
                self.max_pole_radius
            ));
        }
        if self.threshold_freqs_hz.is_empty()
            || self.threshold_freqs_hz.len() != self.threshold_ms.len()
        {
            return Err(
                "threshold_freqs_hz and threshold_ms must have the same non-zero length"
                    .to_string(),
            );
        }
        if self
            .threshold_freqs_hz
            .iter()
            .any(|&f| !f.is_finite() || f <= 0.0)
            || self
                .threshold_ms
                .iter()
                .any(|&t| !t.is_finite() || t <= 0.0)
        {
            return Err(
                "threshold_freqs_hz and threshold_ms must contain finite positive values"
                    .to_string(),
            );
        }
        for pair in self.threshold_freqs_hz.windows(2) {
            if pair[1] <= pair[0] {
                return Err(format!(
                    "threshold_freqs_hz must be strictly increasing, got {} followed by {}",
                    pair[0], pair[1]
                ));
            }
        }
        Ok(())
    }
}

/// Parameters for blind LPC-STFT feature extraction, Dual-GMM scoring, and M-of-N gating.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectorConfig {
    pub lpc_order: usize,
    pub frame_s: f64,
    pub hop_s: f64,
    pub band_low_hz: f64,
    pub band_high_hz: f64,
    pub decoys: usize,
    pub clock_tolerance: i64,
    pub min_voiced_fraction: f64,
    pub active_db: f64,
    pub gmm_components: usize,
    pub target_far: f64,
    pub n_windows: usize,
    pub quality_gate_top_frac: f64,
}

impl Default for DetectorConfig {
    fn default() -> Self {
        Self {
            lpc_order: 16,
            frame_s: 0.032,
            hop_s: 0.016,
            band_low_hz: 250.0,
            band_high_hz: 3500.0,
            decoys: 8,
            clock_tolerance: 1,
            min_voiced_fraction: 0.25,
            active_db: 30.0,
            gmm_components: 8,
            target_far: 0.01,
            n_windows: 5,
            quality_gate_top_frac: 1.0,
        }
    }
}

impl DetectorConfig {
    pub fn frame_len(&self, fs: usize) -> usize {
        (self.frame_s * (fs as f64)).round() as usize
    }

    pub fn hop_len(&self, fs: usize) -> usize {
        (self.hop_s * (fs as f64)).round() as usize
    }

    pub fn validate(&self, fs: usize) -> Result<(), String> {
        if self.lpc_order == 0 {
            return Err("DetectorConfig.lpc_order must be >= 1".to_string());
        }
        if !self.frame_s.is_finite() || self.frame_s <= 0.0 {
            return Err("DetectorConfig.frame_s must be positive".to_string());
        }
        if !self.hop_s.is_finite() || self.hop_s <= 0.0 || self.hop_s > self.frame_s {
            return Err("DetectorConfig.hop_s must lie in (0, frame_s]".to_string());
        }
        let nyq = 0.5 * (fs as f64);
        if !(0.0 <= self.band_low_hz
            && self.band_low_hz < self.band_high_hz
            && self.band_high_hz <= nyq)
        {
            return Err(format!(
                "Expected 0 <= band_low_hz < band_high_hz <= {nyq}, got [{}, {}]",
                self.band_low_hz, self.band_high_hz
            ));
        }
        if self.decoys == 0 {
            return Err("DetectorConfig.decoys must be >= 1".to_string());
        }
        if !(0..=MAX_CLOCK_TOLERANCE).contains(&self.clock_tolerance) {
            return Err(format!(
                "DetectorConfig.clock_tolerance must lie in 0..={MAX_CLOCK_TOLERANCE}, got {}",
                self.clock_tolerance
            ));
        }
        if !(0.0..=1.0).contains(&self.min_voiced_fraction) {
            return Err("DetectorConfig.min_voiced_fraction must lie in [0, 1]".to_string());
        }
        if !self.active_db.is_finite() || self.active_db <= 0.0 {
            return Err("DetectorConfig.active_db must be positive".to_string());
        }
        if self.gmm_components == 0 {
            return Err("DetectorConfig.gmm_components must be >= 1".to_string());
        }
        if !(0.0..=1.0).contains(&self.target_far) {
            return Err("DetectorConfig.target_far must lie in [0, 1]".to_string());
        }
        if self.n_windows == 0 {
            return Err("DetectorConfig.n_windows must be >= 1".to_string());
        }
        if !(self.quality_gate_top_frac > 0.0 && self.quality_gate_top_frac <= 1.0) {
            return Err("DetectorConfig.quality_gate_top_frac must lie in (0, 1]".to_string());
        }
        if self.frame_len(fs) <= self.lpc_order {
            return Err("DetectorConfig.frame_len must exceed lpc_order".to_string());
        }
        Ok(())
    }
}

/// Hyperparameters for A4/A5 adversarial attack synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AttackConfig {
    pub random_strong_sections: usize,
    pub random_strong_radius: f64,
    pub griffin_lim_iters: usize,
}

impl Default for AttackConfig {
    fn default() -> Self {
        Self {
            random_strong_sections: 6,
            random_strong_radius: 0.97,
            griffin_lim_iters: 32,
        }
    }
}

impl AttackConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.random_strong_sections == 0 {
            return Err("AttackConfig.random_strong_sections must be >= 1".to_string());
        }
        if !self.random_strong_radius.is_finite()
            || !(0.0..1.0).contains(&self.random_strong_radius)
        {
            return Err("AttackConfig.random_strong_radius must lie in (0, 1)".to_string());
        }
        Ok(())
    }
}

/// Sliding M-of-N call-level authentication decision rule.
///
/// A peer is accepted once `n` active windows have been observed and at least `m`
/// of the most recent `n` active windows strictly satisfy `score > threshold`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MOfNRule {
    pub threshold: f64,
    pub m: usize,
    pub n: usize,
}

impl Default for MOfNRule {
    fn default() -> Self {
        Self {
            threshold: 0.9487,
            m: 4,
            n: 5,
        }
    }
}

impl MOfNRule {
    pub fn new(threshold: f64, m: usize, n: usize) -> Result<Self, String> {
        let rule = Self { threshold, m, n };
        rule.validate()?;
        Ok(rule)
    }

    pub fn validate(self) -> Result<Self, String> {
        if !self.threshold.is_finite() {
            return Err("MOfNRule.threshold must be finite".to_string());
        }
        if self.n == 0 || self.n > 64 {
            return Err(format!("MOfNRule.n must be in 1..=64, got {}", self.n));
        }
        if self.m == 0 || self.m > self.n {
            return Err(format!(
                "MOfNRule.m ({}) must satisfy 1 <= m <= n ({})",
                self.m, self.n
            ));
        }
        Ok(self)
    }
}

/// All 14 simulated transmission channels in the Phase-Auth evaluation suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelKind {
    Clean,
    NoiseWhite20,
    NoiseWhite10,
    Babble10,
    Reverb03,
    Reverb06,
    Opus32k,
    Opus16k,
    Opus12k,
    Opus6k,
    G722,
    Amr12k2,
    Amr4k75,
    Gsm,
}

impl ChannelKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::NoiseWhite20 => "noise_white_20",
            Self::NoiseWhite10 => "noise_white_10",
            Self::Babble10 => "babble_10",
            Self::Reverb03 => "reverb_03",
            Self::Reverb06 => "reverb_06",
            Self::Opus32k => "opus_32k",
            Self::Opus16k => "opus_16k",
            Self::Opus12k => "opus_12k",
            Self::Opus6k => "opus_6k",
            Self::G722 => "g722",
            Self::Amr12k2 => "amr_12k2",
            Self::Amr4k75 => "amr_4k75",
            Self::Gsm => "gsm",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Clean => "Clean (No Codec)",
            Self::NoiseWhite20 => "White Noise (20 dB SNR)",
            Self::NoiseWhite10 => "White Noise (10 dB SNR)",
            Self::Babble10 => "6-Talker Babble (10 dB SNR)",
            Self::Reverb03 => "Room Reverb (RT60 0.3 s)",
            Self::Reverb06 => "Room Reverb (RT60 0.6 s)",
            Self::Opus32k => "Opus 32 kbps (HD VoIP)",
            Self::Opus16k => "Opus 16 kbps (VoIP)",
            Self::Opus12k => "Opus 12 kbps (Low-Bitrate VoIP)",
            Self::Opus6k => "Opus 6 kbps (Ultra-Low VoIP)",
            Self::G722 => "G.722 64 kbps (Wideband PSTN)",
            Self::Amr12k2 => "AMR-NB 12.2 kbps (Cellular)",
            Self::Amr4k75 => "AMR-NB 4.75 kbps (Low Cellular)",
            Self::Gsm => "GSM-FR 13 kbps (Legacy 2G)",
        }
    }

    pub fn is_codec(self) -> bool {
        matches!(
            self,
            Self::Opus32k
                | Self::Opus16k
                | Self::Opus12k
                | Self::Opus6k
                | Self::G722
                | Self::Amr12k2
                | Self::Amr4k75
                | Self::Gsm
        )
    }
}

impl fmt::Display for ChannelKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ChannelKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "clean" => Ok(Self::Clean),
            "noise_white_20" => Ok(Self::NoiseWhite20),
            "noise_white_10" => Ok(Self::NoiseWhite10),
            "babble_10" => Ok(Self::Babble10),
            "reverb_03" => Ok(Self::Reverb03),
            "reverb_06" => Ok(Self::Reverb06),
            "opus_32k" => Ok(Self::Opus32k),
            "opus_16k" => Ok(Self::Opus16k),
            "opus_12k" => Ok(Self::Opus12k),
            "opus_6k" => Ok(Self::Opus6k),
            "g722" => Ok(Self::G722),
            "amr_12k2" => Ok(Self::Amr12k2),
            "amr_4k75" => Ok(Self::Amr4k75),
            "gsm" => Ok(Self::Gsm),
            other => Err(format!("Unknown channel kind: '{other}'")),
        }
    }
}

/// All eight adversarial attack classes covering threat families A1–A5.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttackKind {
    Unmarked,
    WrongKey,
    Stale1,
    Stale3,
    OtherCall,
    Reflection,
    RandomStrong,
    GriffinLim,
}

impl AttackKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Unmarked => "unmarked",
            Self::WrongKey => "wrong_key",
            Self::Stale1 => "stale_1",
            Self::Stale3 => "stale_3",
            Self::OtherCall => "other_call",
            Self::Reflection => "reflection",
            Self::RandomStrong => "random_strong",
            Self::GriffinLim => "griffin_lim",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Unmarked => "A1 — Unmarked / Spoofed Voice",
            Self::WrongKey => "A1 — Wrong Session Key",
            Self::Stale1 => "A2 — Stale Replay (w - 1, inside tolerance)",
            Self::Stale3 => "A2 — Stale Replay (w - 3, outside tolerance)",
            Self::OtherCall => "A2 — Cross-Call Replay (Different Counters)",
            Self::Reflection => "A3 — Opposite-Direction Reflection",
            Self::RandomStrong => "A4 — Random Strong All-Pass Dispersion",
            Self::GriffinLim => "A5 — Griffin-Lim Phase Destruction",
        }
    }
}

impl fmt::Display for AttackKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AttackKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "unmarked" => Ok(Self::Unmarked),
            "wrong_key" => Ok(Self::WrongKey),
            "stale_1" => Ok(Self::Stale1),
            "stale_3" => Ok(Self::Stale3),
            "other_call" => Ok(Self::OtherCall),
            "reflection" => Ok(Self::Reflection),
            "random_strong" => Ok(Self::RandomStrong),
            "griffin_lim" => Ok(Self::GriffinLim),
            other => Err(format!("Unknown attack kind: '{other}'")),
        }
    }
}
