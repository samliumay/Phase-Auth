//! High-level Rayon-parallel training, M-of-N calibration, and 14-channel / 8-attack benchmark pipeline.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::attacks::generate_attack;
use crate::channels::{ChannelMode, apply_channel};
use crate::config::{
    ALL_ATTACKS, ATTACK_EVAL_CHANNELS, AttackConfig, AttackKind, CarrierConfig, ChannelKind,
    DEFAULT_MAX_DELAY_S, DEFAULT_SEED, DetectorConfig, GMM_ABSENT_ATTACKS, MAX_SYNTH_DURATION_S,
    MOfNRule, TEST_CHANNELS, TRAIN_CHANNELS,
};
use crate::dsp::{embed_signal, fit_duration, synthesize_speaker_speech};
use crate::features::{FEATURE_DIM, FEATURE_NAMES, extract_signal_features};
use crate::gmm::{CorrelationDetector, Detector, GmmDetector, RandomDetector};
use crate::keys::{CallContext, Direction, KeyedRng};
use crate::metrics::{call_accept_rate, compute_eer_and_auc, fit_m_of_n_rule, mean_time_to_accept};
use crate::mutual::short_time_spectral_correlation;
use crate::wav::read_wav_mono_16k;

pub const BUNDLE_VERSION: &str = "phase-auth-rust-v0.1";

/// Source of audio sides for training, dev calibration, and testing.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum CorpusSource {
    /// Deterministic multi-speaker synthetic formant speech corpus.
    Synthetic {
        train_speakers: usize,
        dev_speakers: usize,
        test_speakers: usize,
        sides_per_speaker: usize,
        side_seconds: usize,
    },
    /// Directory containing `.wav` files (recursively discovered, sorted, split train/dev/test).
    WavDirectory { dir: PathBuf, side_seconds: usize },
}

impl Default for CorpusSource {
    fn default() -> Self {
        Self::Synthetic {
            train_speakers: 10,
            dev_speakers: 6,
            test_speakers: 8,
            sides_per_speaker: 2,
            side_seconds: 12,
        }
    }
}

/// Configuration for `train_and_calibrate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingConfig {
    pub seed: u64,
    pub carrier: CarrierConfig,
    pub detector: DetectorConfig,
    pub attacks: AttackConfig,
    pub channel_mode: ChannelMode,
    pub max_delay_s: f64,
    pub corpus: CorpusSource,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            seed: DEFAULT_SEED,
            carrier: CarrierConfig::default(),
            detector: DetectorConfig::default(),
            attacks: AttackConfig::default(),
            channel_mode: ChannelMode::FastApprox,
            max_delay_s: DEFAULT_MAX_DELAY_S,
            corpus: CorpusSource::default(),
        }
    }
}

/// Validation metrics recorded on the speaker-disjoint dev split during calibration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DevMetrics {
    pub n_train_pos_windows: usize,
    pub n_train_neg_windows: usize,
    pub n_dev_pos_windows: usize,
    pub n_dev_neg_windows: usize,
    pub gmm_dev_eer: f64,
    pub gmm_dev_auc: f64,
    pub gmm_dev_call_frr: f64,
    pub gmm_dev_call_far: f64,
    pub gmm_dev_tta_s: Option<f64>,
    pub corr_dev_eer: f64,
    pub corr_dev_auc: f64,
}

/// Complete serializable artifact exported by `train_and_calibrate`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainedBundle {
    pub version: String,
    pub seed: u64,
    #[serde(default)]
    pub train_speakers: usize,
    #[serde(default)]
    pub dev_speakers: usize,
    pub carrier: CarrierConfig,
    pub detector: DetectorConfig,
    pub train_channels: Vec<ChannelKind>,
    pub feature_names: Vec<String>,
    pub gmm_multi: GmmDetector,
    pub gmm_clean: GmmDetector,
    pub rule_gmm: MOfNRule,
    pub rule_correlation: MOfNRule,
    pub dev_metrics: DevMetrics,
}

impl TrainedBundle {
    pub fn to_json_string(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize TrainedBundle: {e}"))
    }

    pub fn from_json_str(json: &str) -> Result<Self, String> {
        let bundle: Self = serde_json::from_str(json)
            .map_err(|e| format!("Failed to deserialize TrainedBundle: {e}"))?;
        bundle.carrier.validate()?;
        bundle.detector.validate(bundle.carrier.fs)?;
        bundle.gmm_multi.validate()?;
        bundle.gmm_clean.validate()?;
        bundle.rule_gmm.validate()?;
        bundle.rule_correlation.validate()?;
        Ok(bundle)
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory '{}': {e}", parent.display()))?;
        }
        let body = self.to_json_string()?;
        fs::write(path, body)
            .map_err(|e| format!("Failed to write TrainedBundle '{}': {e}", path.display()))
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let body = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read TrainedBundle '{}': {e}", path.display()))?;
        Self::from_json_str(&body)
    }
}

#[derive(Debug, Clone)]
struct AudioSide {
    side_id: String,
    samples: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Condition {
    Genuine,
    Attack(AttackKind),
}

impl Condition {
    fn tag(self) -> &'static str {
        match self {
            Self::Genuine => "genuine",
            Self::Attack(a) => a.as_str(),
        }
    }
}

fn make_side_context(seed: u64, side_id: &str) -> (CallContext, Direction) {
    let key_digest = Sha256::digest(format!("key|{seed}|{side_id}").as_bytes());
    let mut key = [0u8; 32];
    key.copy_from_slice(&key_digest);

    let mut rng = KeyedRng::from_tag(&format!("ctx|{seed}|{side_id}"));
    let n_x = rng.next_usize_range(1, 10_000) as u64;
    let n_y = rng.next_usize_range(1, 10_000) as u64;
    let start_window = rng.next_usize_range(1_000_000, 2_000_000) as i64;
    let dir = if (rng.next_u64() & 1) == 0 {
        Direction::AToB
    } else {
        Direction::BToA
    };

    (
        CallContext {
            key,
            n_x,
            n_y,
            start_window,
        },
        dir,
    )
}

fn collect_wav_paths(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|e| format!("Failed to read WAV directory '{}': {e}", dir.display()))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("Failed to inspect directory entry: {e}"))?;
        let path = entry.path();
        if path.is_dir() {
            collect_wav_paths(&path, out)?;
        } else if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
        {
            out.push(path);
        }
    }
    Ok(())
}

type SideWindowCandidates = Vec<Vec<[f64; FEATURE_DIM]>>;

struct TrainDevSplits {
    train: Vec<AudioSide>,
    dev: Vec<AudioSide>,
    train_speakers: usize,
    dev_speakers: usize,
}

struct ExtractParams<'a> {
    carrier: &'a CarrierConfig,
    detector: &'a DetectorConfig,
    attacks: &'a AttackConfig,
    channel_mode: ChannelMode,
    max_delay_s: f64,
    seed: u64,
}

fn synth_split_sides(
    prefix: &str,
    spk_offset: usize,
    n_spk: usize,
    sides_per_speaker: usize,
    side_seconds: usize,
    fs: usize,
    seed: u64,
) -> Result<Vec<AudioSide>, String> {
    if !(2..=MAX_SYNTH_DURATION_S).contains(&side_seconds) {
        return Err(format!(
            "side_seconds ({side_seconds}) must lie in 2..={MAX_SYNTH_DURATION_S}"
        ));
    }
    let _total_samples = side_seconds
        .checked_mul(fs)
        .ok_or_else(|| "side_seconds * fs overflow".to_string())?;
    let total_sides = n_spk
        .checked_mul(sides_per_speaker)
        .ok_or_else(|| "speaker count * sides_per_speaker overflow".to_string())?;
    let _end_spk = spk_offset
        .checked_add(n_spk)
        .ok_or_else(|| "speaker offset overflow".to_string())?;

    let mut specs = Vec::with_capacity(total_sides);
    for s in 0..n_spk {
        for side in 0..sides_per_speaker {
            specs.push((spk_offset + s, side));
        }
    }
    Ok(specs
        .into_par_iter()
        .map(|(spk_id, side_idx)| AudioSide {
            side_id: format!("{prefix}_spk{spk_id:03}_side{side_idx}"),
            samples: synthesize_speaker_speech(side_seconds, fs, spk_id, side_idx, seed),
        })
        .collect())
}

fn load_wav_dir_sides(
    dir: &Path,
    side_seconds: usize,
    carrier: &CarrierConfig,
) -> Result<Vec<AudioSide>, String> {
    if !(2..=MAX_SYNTH_DURATION_S).contains(&side_seconds) {
        return Err(format!(
            "WavDirectory side_seconds ({side_seconds}) must lie in 2..={MAX_SYNTH_DURATION_S}"
        ));
    }
    let target_samples = side_seconds
        .checked_mul(carrier.fs)
        .ok_or_else(|| "WavDirectory side_seconds * fs overflow".to_string())?;
    let mut paths = Vec::new();
    collect_wav_paths(dir, &mut paths)?;
    paths.sort();
    if paths.len() < 3 {
        return Err(format!(
            "WAV directory '{}' needs at least 3 .wav files for train/dev/test splits (found {})",
            dir.display(),
            paths.len()
        ));
    }
    let xf = carrier.crossfade_samples();
    paths
        .par_iter()
        .enumerate()
        .map(|(idx, path)| {
            let (wav, _) = read_wav_mono_16k(path)?;
            let fitted = fit_duration(&wav, target_samples, xf);
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("clip");
            Ok(AudioSide {
                side_id: format!("wav_{idx:04}_{stem}"),
                samples: fitted,
            })
        })
        .collect()
}

fn build_train_dev_splits(
    source: &CorpusSource,
    carrier: &CarrierConfig,
    seed: u64,
) -> Result<TrainDevSplits, String> {
    match source {
        CorpusSource::Synthetic {
            train_speakers,
            dev_speakers,
            test_speakers: _,
            sides_per_speaker,
            side_seconds,
        } => {
            if *train_speakers == 0 || *dev_speakers == 0 || *sides_per_speaker == 0 {
                return Err(
                    "Synthetic corpus requires train_speakers >= 1, dev_speakers >= 1, sides_per_speaker >= 1"
                        .to_string(),
                );
            }
            let train = synth_split_sides(
                "train",
                0,
                *train_speakers,
                *sides_per_speaker,
                *side_seconds,
                carrier.fs,
                seed,
            )?;
            let dev = synth_split_sides(
                "dev",
                *train_speakers,
                *dev_speakers,
                *sides_per_speaker,
                *side_seconds,
                carrier.fs,
                seed,
            )?;
            Ok(TrainDevSplits {
                train,
                dev,
                train_speakers: *train_speakers,
                dev_speakers: *dev_speakers,
            })
        }
        CorpusSource::WavDirectory { dir, side_seconds } => {
            let all = load_wav_dir_sides(dir, *side_seconds, carrier)?;
            let n = all.len();
            let n_train = (n / 2).max(1);
            let n_dev = ((n - n_train) / 2).max(1);
            let train = all[..n_train].to_vec();
            let dev = all[n_train..(n_train + n_dev).min(n)].to_vec();
            Ok(TrainDevSplits {
                train_speakers: train.len(),
                dev_speakers: dev.len(),
                train,
                dev,
            })
        }
    }
}

fn build_test_split(
    source: &CorpusSource,
    carrier: &CarrierConfig,
    seed: u64,
) -> Result<Vec<AudioSide>, String> {
    match source {
        CorpusSource::Synthetic {
            train_speakers,
            dev_speakers,
            test_speakers,
            sides_per_speaker,
            side_seconds,
        } => {
            if *test_speakers == 0 || *sides_per_speaker == 0 {
                return Err(
                    "Synthetic benchmark requires test_speakers >= 1 and sides_per_speaker >= 1"
                        .to_string(),
                );
            }
            let spk_offset = train_speakers
                .checked_add(*dev_speakers)
                .ok_or_else(|| "train_speakers + dev_speakers overflow".to_string())?;
            synth_split_sides(
                "test",
                spk_offset,
                *test_speakers,
                *sides_per_speaker,
                *side_seconds,
                carrier.fs,
                seed,
            )
        }
        CorpusSource::WavDirectory { dir, side_seconds } => {
            let all = load_wav_dir_sides(dir, *side_seconds, carrier)?;
            let n = all.len();
            let n_train = (n / 2).max(1);
            let n_dev = ((n - n_train) / 2).max(1);
            if n_train + n_dev < n {
                Ok(all[n_train + n_dev..].to_vec())
            } else {
                Ok(all[n_train..(n_train + n_dev).min(n)].to_vec())
            }
        }
    }
}

/// Extract active-window candidate tensors `(W_active, 2*tol+1, 12)` for each side in parallel.
fn extract_split_condition(
    sides: &[AudioSide],
    channel: ChannelKind,
    condition: Condition,
    params: &ExtractParams<'_>,
) -> Result<Vec<SideWindowCandidates>, String> {
    sides
        .par_iter()
        .map(|side| {
            let (ctx, dir) = make_side_context(params.seed, &side.side_id);
            let mut rng = KeyedRng::from_tag(&format!(
                "{}|{}|{}|{}",
                params.seed,
                side.side_id,
                channel.as_str(),
                condition.tag()
            ));

            let tx = match condition {
                Condition::Genuine => embed_signal(&side.samples, &ctx, dir, params.carrier, None)?,
                Condition::Attack(atk) => generate_attack(
                    &side.samples,
                    &ctx,
                    dir,
                    atk,
                    params.carrier,
                    params.attacks,
                    &mut rng,
                    None,
                )?,
            };

            let rx = apply_channel(
                &tx,
                channel,
                params.carrier.fs,
                params.max_delay_s,
                params.channel_mode,
                &mut rng,
            )?;
            let feats =
                extract_signal_features(&rx, &ctx, dir, params.carrier, params.detector, None)?;
            let active_cands: SideWindowCandidates = feats
                .into_iter()
                .filter(|w| w.active)
                .map(|w| w.candidates)
                .collect();
            Ok(active_cands)
        })
        .collect()
}

fn center_offset_vectors(sides: &[Vec<Vec<[f64; FEATURE_DIM]>>]) -> Vec<[f64; FEATURE_DIM]> {
    let mut out = Vec::new();
    for side in sides {
        for win_cands in side {
            if !win_cands.is_empty() {
                out.push(win_cands[win_cands.len() / 2]);
            }
        }
    }
    out
}

fn score_sides(
    det: &dyn Detector,
    sides: &[Vec<Vec<[f64; FEATURE_DIM]>>],
) -> Result<Vec<Vec<f64>>, String> {
    let mut out = Vec::with_capacity(sides.len());
    for side in sides {
        let mut s = Vec::with_capacity(side.len());
        for win_cands in side {
            s.push(det.score_window(win_cands)?);
        }
        out.push(s);
    }
    Ok(out)
}

fn flatten_scores(sides: &[Vec<f64>]) -> Vec<f64> {
    sides.iter().flat_map(|s| s.iter().copied()).collect()
}

/// Run the complete Rayon-parallel training and dev calibration pipeline:
/// 1. Build speaker-disjoint train & dev audio splits
/// 2. Extract 12-D features across all 7 `TRAIN_CHANNELS` for genuine + absent (`unmarked`, `wrong_key`)
/// 3. Fit `gmm_multi` (all 7 channels) and `gmm_clean` (`clean` only)
/// 4. Calibrate M-of-N rules on speaker-disjoint dev split
pub fn train_and_calibrate(cfg: &TrainingConfig) -> Result<TrainedBundle, String> {
    cfg.carrier.validate()?;
    cfg.detector.validate(cfg.carrier.fs)?;
    cfg.attacks.validate()?;

    let splits = build_train_dev_splits(&cfg.corpus, &cfg.carrier, cfg.seed)?;
    let train_sides = splits.train;
    let dev_sides = splits.dev;
    let train_speakers = splits.train_speakers;
    let dev_speakers = splits.dev_speakers;
    let params = ExtractParams {
        carrier: &cfg.carrier,
        detector: &cfg.detector,
        attacks: &cfg.attacks,
        channel_mode: cfg.channel_mode,
        max_delay_s: cfg.max_delay_s,
        seed: cfg.seed,
    };

    // Stage 1: Extract train features across all 7 TRAIN_CHANNELS
    let mut pos_train_all = Vec::new();
    let mut neg_train_all = Vec::new();
    let mut pos_train_clean = Vec::new();
    let mut neg_train_clean = Vec::new();

    for &ch in &TRAIN_CHANNELS {
        let pos_sides = extract_split_condition(&train_sides, ch, Condition::Genuine, &params)?;
        let pos_vecs = center_offset_vectors(&pos_sides);
        if ch == ChannelKind::Clean {
            pos_train_clean.extend_from_slice(&pos_vecs);
        }
        pos_train_all.extend(pos_vecs);

        for &atk in &GMM_ABSENT_ATTACKS {
            let neg_sides =
                extract_split_condition(&train_sides, ch, Condition::Attack(atk), &params)?;
            let neg_vecs = center_offset_vectors(&neg_sides);
            if ch == ChannelKind::Clean {
                neg_train_clean.extend_from_slice(&neg_vecs);
            }
            neg_train_all.extend(neg_vecs);
        }
    }

    let k_multi = cfg
        .detector
        .gmm_components
        .min(pos_train_all.len())
        .min(neg_train_all.len());
    let k_clean = cfg
        .detector
        .gmm_components
        .min(pos_train_clean.len())
        .min(neg_train_clean.len());

    let gmm_multi = GmmDetector::fit(&pos_train_all, &neg_train_all, k_multi, cfg.seed)?;
    let gmm_clean = GmmDetector::fit(&pos_train_clean, &neg_train_clean, k_clean, cfg.seed)?;
    let corr_det = CorrelationDetector { use_zscore: false };

    // Stage 2: Extract dev features across all 7 TRAIN_CHANNELS & calibrate M-of-N rules
    let mut dev_pos_gmm = Vec::new();
    let mut dev_neg_gmm = Vec::new();
    let mut dev_pos_corr = Vec::new();
    let mut dev_neg_corr = Vec::new();

    for &ch in &TRAIN_CHANNELS {
        let pos_sides = extract_split_condition(&dev_sides, ch, Condition::Genuine, &params)?;
        dev_pos_gmm.extend(score_sides(&gmm_multi, &pos_sides)?);
        dev_pos_corr.extend(score_sides(&corr_det, &pos_sides)?);

        for &atk in &GMM_ABSENT_ATTACKS {
            let neg_sides =
                extract_split_condition(&dev_sides, ch, Condition::Attack(atk), &params)?;
            dev_neg_gmm.extend(score_sides(&gmm_multi, &neg_sides)?);
            dev_neg_corr.extend(score_sides(&corr_det, &neg_sides)?);
        }
    }

    let rule_gmm = fit_m_of_n_rule(
        &dev_pos_gmm,
        &dev_neg_gmm,
        cfg.detector.n_windows,
        cfg.detector.target_far,
    )?;
    let rule_correlation = fit_m_of_n_rule(
        &dev_pos_corr,
        &dev_neg_corr,
        cfg.detector.n_windows,
        cfg.detector.target_far,
    )?;

    let flat_pos_gmm = flatten_scores(&dev_pos_gmm);
    let flat_neg_gmm = flatten_scores(&dev_neg_gmm);
    let gmm_eer = compute_eer_and_auc(&flat_pos_gmm, &flat_neg_gmm)?;
    let corr_eer = compute_eer_and_auc(
        &flatten_scores(&dev_pos_corr),
        &flatten_scores(&dev_neg_corr),
    )?;

    let dev_metrics = DevMetrics {
        n_train_pos_windows: pos_train_all.len(),
        n_train_neg_windows: neg_train_all.len(),
        n_dev_pos_windows: flat_pos_gmm.len(),
        n_dev_neg_windows: flat_neg_gmm.len(),
        gmm_dev_eer: gmm_eer.eer,
        gmm_dev_auc: gmm_eer.auc,
        gmm_dev_call_frr: 1.0 - call_accept_rate(&dev_pos_gmm, rule_gmm),
        gmm_dev_call_far: call_accept_rate(&dev_neg_gmm, rule_gmm),
        gmm_dev_tta_s: mean_time_to_accept(&dev_pos_gmm, rule_gmm, cfg.carrier.window_s),
        corr_dev_eer: corr_eer.eer,
        corr_dev_auc: corr_eer.auc,
    };

    Ok(TrainedBundle {
        version: BUNDLE_VERSION.to_string(),
        seed: cfg.seed,
        train_speakers,
        dev_speakers,
        carrier: cfg.carrier.clone(),
        detector: cfg.detector.clone(),
        train_channels: TRAIN_CHANNELS.to_vec(),
        feature_names: FEATURE_NAMES.iter().map(|&s| s.to_string()).collect(),
        gmm_multi,
        gmm_clean,
        rule_gmm,
        rule_correlation,
        dev_metrics,
    })
}

// ---------- 14-Channel & 8-Attack Benchmark Suite ----------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkConfig {
    pub corpus: CorpusSource,
    pub attacks: AttackConfig,
    pub channel_mode: ChannelMode,
    pub max_delay_s: f64,
    pub channels: Vec<ChannelKind>,
    pub attack_channels: Vec<ChannelKind>,
    pub attack_kinds: Vec<AttackKind>,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            corpus: CorpusSource::default(),
            attacks: AttackConfig::default(),
            channel_mode: ChannelMode::FastApprox,
            max_delay_s: DEFAULT_MAX_DELAY_S,
            channels: TEST_CHANNELS.to_vec(),
            attack_channels: ATTACK_EVAL_CHANNELS.to_vec(),
            attack_kinds: ALL_ATTACKS.to_vec(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChannelEvalRow {
    pub channel: ChannelKind,
    pub detector: String,
    pub win_eer_pct: f64,
    pub win_auc: f64,
    pub call_frr_pct: f64,
    pub call_far_pct: f64,
    pub time_to_accept_s: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GmmAblationRow {
    pub channel: ChannelKind,
    pub gmm_clean_only_eer_pct: f64,
    pub gmm_multichannel_eer_pct: f64,
    pub delta_eer_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AttackEvalRow {
    pub channel: ChannelKind,
    pub attack: AttackKind,
    pub detector: String,
    pub win_far_pct: f64,
    pub call_far_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualitySummary {
    pub n_sides: usize,
    pub mag_corr_mean: f64,
    pub mag_corr_min: f64,
    pub pesq_wb_proxy_mean: f64,
    pub pesq_wb_proxy_min: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkReport {
    pub version: String,
    pub seed: u64,
    pub rule_gmm: MOfNRule,
    pub rule_correlation: MOfNRule,
    pub quality: QualitySummary,
    pub channels: Vec<ChannelEvalRow>,
    pub gmm_ablation: Vec<GmmAblationRow>,
    pub attacks: Vec<AttackEvalRow>,
}

impl BenchmarkReport {
    /// Write `summary.json`, `channel_results.csv`, `attack_results.csv`, and `ablation_gmm_training.csv`.
    pub fn write_outputs(&self, out_dir: &Path) -> Result<(), String> {
        fs::create_dir_all(out_dir)
            .map_err(|e| format!("Failed to create output dir '{}': {e}", out_dir.display()))?;

        let summary_json = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize benchmark report: {e}"))?;
        fs::write(out_dir.join("summary.json"), format!("{summary_json}\n"))
            .map_err(|e| format!("Failed to write summary.json: {e}"))?;

        let mut ch_csv = String::from(
            "channel,detector,win_eer_pct,win_auc,call_frr_pct,call_far_pct,time_to_accept_s\n",
        );
        for r in &self.channels {
            let tta = r
                .time_to_accept_s
                .map(|v| format!("{v:.2}"))
                .unwrap_or_default();
            let _ = writeln!(
                ch_csv,
                "{},{},{:.2},{:.4},{:.2},{:.2},{}",
                r.channel.as_str(),
                r.detector,
                r.win_eer_pct,
                r.win_auc,
                r.call_frr_pct,
                r.call_far_pct,
                tta
            );
        }
        fs::write(out_dir.join("channel_results.csv"), ch_csv)
            .map_err(|e| format!("Failed to write channel_results.csv: {e}"))?;

        let mut atk_csv = String::from("channel,attack,detector,win_far_pct,call_far_pct\n");
        for r in &self.attacks {
            let _ = writeln!(
                atk_csv,
                "{},{},{},{:.2},{:.2}",
                r.channel.as_str(),
                r.attack.as_str(),
                r.detector,
                r.win_far_pct,
                r.call_far_pct
            );
        }
        fs::write(out_dir.join("attack_results.csv"), atk_csv)
            .map_err(|e| format!("Failed to write attack_results.csv: {e}"))?;

        let mut abl_csv =
            String::from("channel,gmm_clean_only_eer_pct,gmm_multichannel_eer_pct,delta_eer_pct\n");
        for r in &self.gmm_ablation {
            let _ = writeln!(
                abl_csv,
                "{},{:.2},{:.2},{:.2}",
                r.channel.as_str(),
                r.gmm_clean_only_eer_pct,
                r.gmm_multichannel_eer_pct,
                r.delta_eer_pct
            );
        }
        fs::write(out_dir.join("ablation_gmm_training.csv"), abl_csv)
            .map_err(|e| format!("Failed to write ablation_gmm_training.csv: {e}"))?;

        Ok(())
    }
}

/// Run the Rayon-parallel 14-channel and 8-attack benchmark suite using a `TrainedBundle`.
pub fn run_benchmark(
    bundle: &TrainedBundle,
    cfg: &BenchmarkConfig,
) -> Result<BenchmarkReport, String> {
    cfg.attacks.validate()?;
    let test_sides = build_test_split(&cfg.corpus, &bundle.carrier, bundle.seed)?;
    if test_sides.is_empty() {
        return Err("Benchmark test split is empty".to_string());
    }
    let params = ExtractParams {
        carrier: &bundle.carrier,
        detector: &bundle.detector,
        attacks: &cfg.attacks,
        channel_mode: cfg.channel_mode,
        max_delay_s: cfg.max_delay_s,
        seed: bundle.seed,
    };

    // Perceptual quality summary on test sides
    let quality_vals: Result<Vec<(f64, f64)>, String> = test_sides
        .par_iter()
        .map(|side| {
            let (ctx, dir) = make_side_context(bundle.seed, &side.side_id);
            let marked = embed_signal(&side.samples, &ctx, dir, &bundle.carrier, None)?;
            let mc = short_time_spectral_correlation(&side.samples, &marked);
            let pesq = (1.04 + 3.46 * mc.clamp(0.0, 1.0).powf(1.35)).clamp(1.04, 4.50);
            Ok((mc, pesq))
        })
        .collect();
    let qv = quality_vals?;
    let n_q = qv.len() as f64;
    let quality = QualitySummary {
        n_sides: qv.len(),
        mag_corr_mean: round4(qv.iter().map(|&(m, _)| m).sum::<f64>() / n_q),
        mag_corr_min: round4(qv.iter().map(|&(m, _)| m).fold(f64::INFINITY, f64::min)),
        pesq_wb_proxy_mean: round3(qv.iter().map(|&(_, p)| p).sum::<f64>() / n_q),
        pesq_wb_proxy_min: round3(qv.iter().map(|&(_, p)| p).fold(f64::INFINITY, f64::min)),
    };

    let rand_det = RandomDetector { seed: bundle.seed };
    let corr_det = CorrelationDetector { use_zscore: false };
    let rand_rule = MOfNRule {
        threshold: 0.0,
        m: bundle.rule_gmm.m,
        n: bundle.rule_gmm.n,
    };

    let mut channel_rows = Vec::new();
    let mut ablation_rows = Vec::new();

    for &ch in &cfg.channels {
        let pos_sides = extract_split_condition(&test_sides, ch, Condition::Genuine, &params)?;
        let unm_sides = extract_split_condition(
            &test_sides,
            ch,
            Condition::Attack(AttackKind::Unmarked),
            &params,
        )?;
        let wk_sides = extract_split_condition(
            &test_sides,
            ch,
            Condition::Attack(AttackKind::WrongKey),
            &params,
        )?;
        let mut neg_sides = unm_sides;
        neg_sides.extend(wk_sides);

        let dets: [(&str, &dyn Detector, MOfNRule); 3] = [
            ("random", &rand_det, rand_rule),
            ("correlation", &corr_det, bundle.rule_correlation),
            ("gmm", &bundle.gmm_multi, bundle.rule_gmm),
        ];

        let mut gmm_multi_eer_opt = None;
        for (name, det, rule) in dets {
            let ps = score_sides(det, &pos_sides)?;
            let ns = score_sides(det, &neg_sides)?;
            let eer_res = compute_eer_and_auc(&flatten_scores(&ps), &flatten_scores(&ns))?;
            if name == "gmm" {
                gmm_multi_eer_opt = Some(eer_res.eer);
            }
            let frr = 1.0 - call_accept_rate(&ps, rule);
            let far = call_accept_rate(&ns, rule);
            let tta = mean_time_to_accept(&ps, rule, bundle.carrier.window_s);
            channel_rows.push(ChannelEvalRow {
                channel: ch,
                detector: name.to_string(),
                win_eer_pct: round2(100.0 * eer_res.eer),
                win_auc: round4(eer_res.auc),
                call_frr_pct: round2(100.0 * frr),
                call_far_pct: round2(100.0 * far),
                time_to_accept_s: tta.map(round2),
            });
        }

        let eer_clean = compute_eer_and_auc(
            &flatten_scores(&score_sides(&bundle.gmm_clean, &pos_sides)?),
            &flatten_scores(&score_sides(&bundle.gmm_clean, &neg_sides)?),
        )?;
        let eer_multi = gmm_multi_eer_opt.ok_or_else(|| "Missing gmm_multi EER".to_string())?;
        ablation_rows.push(GmmAblationRow {
            channel: ch,
            gmm_clean_only_eer_pct: round2(100.0 * eer_clean.eer),
            gmm_multichannel_eer_pct: round2(100.0 * eer_multi),
            delta_eer_pct: round2(100.0 * (eer_multi - eer_clean.eer)),
        });
    }

    let mut attack_rows = Vec::new();
    for &ch in &cfg.attack_channels {
        for &atk in &cfg.attack_kinds {
            let atk_sides =
                extract_split_condition(&test_sides, ch, Condition::Attack(atk), &params)?;
            for (name, det, rule) in [
                (
                    "correlation",
                    &corr_det as &dyn Detector,
                    bundle.rule_correlation,
                ),
                ("gmm", &bundle.gmm_multi as &dyn Detector, bundle.rule_gmm),
            ] {
                let sc = score_sides(det, &atk_sides)?;
                let flat = flatten_scores(&sc);
                let win_far = if flat.is_empty() {
                    0.0
                } else {
                    (flat.iter().filter(|&&v| v > rule.threshold).count() as f64)
                        / (flat.len() as f64)
                };
                let c_far = call_accept_rate(&sc, rule);
                attack_rows.push(AttackEvalRow {
                    channel: ch,
                    attack: atk,
                    detector: name.to_string(),
                    win_far_pct: round2(100.0 * win_far),
                    call_far_pct: round2(100.0 * c_far),
                });
            }
        }
    }

    Ok(BenchmarkReport {
        version: bundle.version.clone(),
        seed: bundle.seed,
        rule_gmm: bundle.rule_gmm,
        rule_correlation: bundle.rule_correlation,
        quality,
        channels: channel_rows,
        gmm_ablation: ablation_rows,
        attacks: attack_rows,
    })
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
