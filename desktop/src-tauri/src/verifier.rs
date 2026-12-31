//! Desktop presentation DTOs, `AppState` for the trained Dual-GMM bundle, and
//! call/filter/WAV orchestration delegating all DSP, channels, attacks, feature
//! extraction, and EM training to `phase-auth-core`.

use std::f64::consts::PI;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use phase_auth_core::{
    AnalyticDetector, AttackConfig, AttackKind, CallContext, CarrierConfig, ChannelKind,
    ChannelMode, CorpusSource, DEFAULT_MAX_DELAY_S, DEFAULT_N_X, DEFAULT_N_Y, DEFAULT_SAMPLE_RATE,
    DEFAULT_SECRET_KEY, DEFAULT_SEED, DEFAULT_START_WINDOW, Detector, DetectorConfig, Direction,
    EndpointStatus, KeyedRng, MOfNRule, MutualStatus, STALE_INACTIVE_LIMIT, SlidingPoint,
    TEST_CHANNELS, TrainedBundle, TrainingConfig, apply_channel, blauert_threshold_ms,
    compute_quality_telemetry, embed_signal, extract_signal_features, fit_duration,
    generate_attack, key_fingerprint, mutual_state, parse_wav_base64_mono_16k, sliding_status,
    synthesize_speech, train_and_calibrate, window_filter,
};
use serde::{Deserialize, Serialize};

pub const DEFAULT_THRESHOLD: f64 = 0.9487;
pub const DEFAULT_QUORUM_M: usize = 4;
pub const DEFAULT_QUORUM_N: usize = 5;
pub const DEFAULT_DURATION_S: usize = 12;
pub const DEFAULT_STRENGTH: f64 = 1.0;
pub const MAX_DESKTOP_QUORUM_N: usize = 20;

pub const MIN_TRAIN_SPEAKERS: usize = 4;
pub const MAX_TRAIN_SPEAKERS: usize = 20;
pub const MIN_DEV_SPEAKERS: usize = 2;
pub const MAX_DEV_SPEAKERS: usize = 12;
pub const MIN_K_COMPONENTS: usize = 2;
pub const MAX_K_COMPONENTS: usize = 16;
const TRAIN_SIDES_PER_SPEAKER: usize = 2;
const TRAIN_SIDE_SECONDS: usize = 10;

/// Detector engine selectable by the desktop workbench.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DetectorMode {
    #[default]
    Analytic,
    Gmm,
}

/// Complete threat scenarios exposed in the desktop workbench:
/// genuine mutual auth, all 8 `AttackKind`s from `phase-auth-core`, plus Mid-Call Hijack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CallScenario {
    Clean,
    Unmarked,
    WrongKey,
    Stale1,
    Stale3,
    OtherCall,
    Reflection,
    RandomStrong,
    GriffinLim,
    MidCallHijack,
}

pub const ALL_CALL_SCENARIOS: [CallScenario; 10] = [
    CallScenario::Clean,
    CallScenario::Unmarked,
    CallScenario::WrongKey,
    CallScenario::Stale1,
    CallScenario::Stale3,
    CallScenario::OtherCall,
    CallScenario::Reflection,
    CallScenario::RandomStrong,
    CallScenario::GriffinLim,
    CallScenario::MidCallHijack,
];

impl CallScenario {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Clean => "clean",
            Self::Unmarked => AttackKind::Unmarked.as_str(),
            Self::WrongKey => AttackKind::WrongKey.as_str(),
            Self::Stale1 => AttackKind::Stale1.as_str(),
            Self::Stale3 => AttackKind::Stale3.as_str(),
            Self::OtherCall => AttackKind::OtherCall.as_str(),
            Self::Reflection => AttackKind::Reflection.as_str(),
            Self::RandomStrong => AttackKind::RandomStrong.as_str(),
            Self::GriffinLim => AttackKind::GriffinLim.as_str(),
            Self::MidCallHijack => "mid_call_hijack",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Clean => "Clean — Both Genuine (Mutual Auth)",
            Self::Unmarked => AttackKind::Unmarked.label(),
            Self::WrongKey => AttackKind::WrongKey.label(),
            Self::Stale1 => AttackKind::Stale1.label(),
            Self::Stale3 => AttackKind::Stale3.label(),
            Self::OtherCall => AttackKind::OtherCall.label(),
            Self::Reflection => AttackKind::Reflection.label(),
            Self::RandomStrong => AttackKind::RandomStrong.label(),
            Self::GriffinLim => AttackKind::GriffinLim.label(),
            Self::MidCallHijack => "Mid-Call Hijack (Splice at Midpoint)",
        }
    }

    pub fn as_attack_kind(self) -> Option<AttackKind> {
        match self {
            Self::Unmarked => Some(AttackKind::Unmarked),
            Self::WrongKey => Some(AttackKind::WrongKey),
            Self::Stale1 => Some(AttackKind::Stale1),
            Self::Stale3 => Some(AttackKind::Stale3),
            Self::OtherCall => Some(AttackKind::OtherCall),
            Self::Reflection => Some(AttackKind::Reflection),
            Self::RandomStrong => Some(AttackKind::RandomStrong),
            Self::GriffinLim => Some(AttackKind::GriffinLim),
            Self::Clean | Self::MidCallHijack => None,
        }
    }
}

/// Summary returned by `train_dual_gmm` and cached inside `AppState`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingSummary {
    pub elapsed_ms: u64,
    pub k_components: usize,
    pub present_iters: usize,
    pub absent_iters: usize,
    pub dev_auc: f64,
    pub dev_eer: f64,
    pub call_far: f64,
    pub call_frr: f64,
    pub calibrated_m: usize,
    pub calibrated_n: usize,
    pub calibrated_theta: f64,
    pub train_pos_windows: usize,
    pub train_neg_windows: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelStatusResponse {
    pub trained: bool,
    pub summary: Option<TrainingSummary>,
}

#[derive(Debug, Clone)]
struct TrainedModelSlot {
    bundle: TrainedBundle,
    summary: TrainingSummary,
}

/// Thread-safe Tauri managed state holding the optional trained `TrainedBundle`.
#[derive(Debug, Clone, Default)]
pub struct AppState {
    inner: Arc<Mutex<Option<TrainedModelSlot>>>,
}

impl AppState {
    pub fn model_status(&self) -> Result<ModelStatusResponse, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "Dual-GMM model state lock poisoned".to_string())?;
        match guard.as_ref() {
            Some(slot) => Ok(ModelStatusResponse {
                trained: true,
                summary: Some(slot.summary.clone()),
            }),
            None => Ok(ModelStatusResponse {
                trained: false,
                summary: None,
            }),
        }
    }

    pub fn trained_bundle(&self) -> Result<Option<TrainedBundle>, String> {
        let guard = self
            .inner
            .lock()
            .map_err(|_| "Dual-GMM model state lock poisoned".to_string())?;
        Ok(guard.as_ref().map(|slot| slot.bundle.clone()))
    }

    pub fn set_trained(
        &self,
        bundle: TrainedBundle,
        summary: TrainingSummary,
    ) -> Result<(), String> {
        let mut guard = self
            .inner
            .lock()
            .map_err(|_| "Dual-GMM model state lock poisoned".to_string())?;
        *guard = Some(TrainedModelSlot { bundle, summary });
        Ok(())
    }
}

pub fn validate_train_params(
    train_speakers: usize,
    dev_speakers: usize,
    k_components: usize,
) -> Result<(), String> {
    if !(MIN_TRAIN_SPEAKERS..=MAX_TRAIN_SPEAKERS).contains(&train_speakers) {
        return Err(format!(
            "train_speakers must be between {MIN_TRAIN_SPEAKERS} and {MAX_TRAIN_SPEAKERS}"
        ));
    }
    if !(MIN_DEV_SPEAKERS..=MAX_DEV_SPEAKERS).contains(&dev_speakers) {
        return Err(format!(
            "dev_speakers must be between {MIN_DEV_SPEAKERS} and {MAX_DEV_SPEAKERS}"
        ));
    }
    if !(MIN_K_COMPONENTS..=MAX_K_COMPONENTS).contains(&k_components) {
        return Err(format!(
            "k_components must be between {MIN_K_COMPONENTS} and {MAX_K_COMPONENTS}"
        ));
    }
    Ok(())
}

/// Fit the multi-channel Dual-GMM and calibrate M-of-N thresholds on a speaker-disjoint
/// synthetic multi-speaker corpus, storing the resulting `TrainedBundle` in `AppState`.
pub fn train_dual_gmm_blocking(
    state: &AppState,
    train_speakers: usize,
    dev_speakers: usize,
    k_components: usize,
) -> Result<TrainingSummary, String> {
    validate_train_params(train_speakers, dev_speakers, k_components)?;

    let started = Instant::now();
    let cfg = TrainingConfig {
        seed: DEFAULT_SEED,
        carrier: CarrierConfig::default(),
        detector: DetectorConfig {
            gmm_components: k_components,
            ..DetectorConfig::default()
        },
        attacks: AttackConfig::default(),
        channel_mode: ChannelMode::FastApprox,
        max_delay_s: DEFAULT_MAX_DELAY_S,
        corpus: CorpusSource::Synthetic {
            train_speakers,
            dev_speakers,
            test_speakers: 0,
            sides_per_speaker: TRAIN_SIDES_PER_SPEAKER,
            side_seconds: TRAIN_SIDE_SECONDS,
        },
    };

    let bundle = train_and_calibrate(&cfg)?;
    let elapsed_ms = started.elapsed().as_millis() as u64;

    let summary = TrainingSummary {
        elapsed_ms,
        k_components: bundle.gmm_multi.n_components,
        present_iters: bundle.gmm_multi.gmm_present.n_iter,
        absent_iters: bundle.gmm_multi.gmm_absent.n_iter,
        dev_auc: round4(bundle.dev_metrics.gmm_dev_auc),
        dev_eer: round4(bundle.dev_metrics.gmm_dev_eer),
        call_far: round4(bundle.dev_metrics.gmm_dev_call_far),
        call_frr: round4(bundle.dev_metrics.gmm_dev_call_frr),
        calibrated_m: bundle.rule_gmm.m,
        calibrated_n: bundle.rule_gmm.n,
        calibrated_theta: round4(bundle.rule_gmm.threshold),
        train_pos_windows: bundle.dev_metrics.n_train_pos_windows,
        train_neg_windows: bundle.dev_metrics.n_train_neg_windows,
    };

    state.set_trained(bundle, summary.clone())?;
    Ok(summary)
}

// ---------- Presentation DTOs ----------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopQualityTelemetry {
    pub pesq_wb: f64,
    pub stoi: f64,
    pub channel_snr_db: f64,
    pub max_mag_error: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChoiceItem {
    pub id: String,
    pub label: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DefaultsResponse {
    pub session_key: String,
    pub n_x: u64,
    pub n_y: u64,
    pub start_window: i64,
    pub threshold: f64,
    pub quorum_m: usize,
    pub quorum_n: usize,
    pub duration_s: usize,
    pub strength: f64,
    pub sample_rate: usize,
    pub scenarios: Vec<ChoiceItem>,
    pub channels: Vec<ChoiceItem>,
}

pub fn get_defaults() -> DefaultsResponse {
    let scenarios = ALL_CALL_SCENARIOS
        .into_iter()
        .map(|s| ChoiceItem {
            id: s.as_str().to_string(),
            label: s.label().to_string(),
        })
        .collect();

    let channels = TEST_CHANNELS
        .into_iter()
        .map(|c| ChoiceItem {
            id: c.as_str().to_string(),
            label: c.label().to_string(),
        })
        .collect();

    DefaultsResponse {
        session_key: DEFAULT_SECRET_KEY.to_string(),
        n_x: DEFAULT_N_X,
        n_y: DEFAULT_N_Y,
        start_window: DEFAULT_START_WINDOW,
        threshold: DEFAULT_THRESHOLD,
        quorum_m: DEFAULT_QUORUM_M,
        quorum_n: DEFAULT_QUORUM_N,
        duration_s: DEFAULT_DURATION_S,
        strength: DEFAULT_STRENGTH,
        sample_rate: DEFAULT_SAMPLE_RATE,
        scenarios,
        channels,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationRequest {
    pub session_key: String,
    pub scenario: CallScenario,
    pub channel: ChannelKind,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub quorum_m: Option<usize>,
    #[serde(default)]
    pub quorum_n: Option<usize>,
    pub duration_s: usize,
    pub strength: f64,
    pub n_x: u64,
    pub n_y: u64,
    #[serde(default)]
    pub detector_mode: DetectorMode,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyWavRequest {
    pub wav_base64: String,
    pub file_name: String,
    pub session_key: String,
    pub scenario: CallScenario,
    pub channel: ChannelKind,
    #[serde(default)]
    pub threshold: Option<f64>,
    #[serde(default)]
    pub quorum_m: Option<usize>,
    #[serde(default)]
    pub quorum_n: Option<usize>,
    pub strength: f64,
    pub n_x: u64,
    pub n_y: u64,
    #[serde(default)]
    pub detector_mode: DetectorMode,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterInspectRequest {
    pub session_key: String,
    pub direction: Direction,
    pub n_x: u64,
    pub n_y: u64,
    pub window_index: i64,
    pub strength: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PoleInfo {
    pub freq_hz: f64,
    pub radius: f64,
    pub peak_gd_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResponsePoint {
    pub freq_hz: f64,
    pub magnitude: f64,
    pub phase_rad: f64,
    pub group_delay_ms: f64,
    pub blauert_limit_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FilterInspectResult {
    pub key_fingerprint: String,
    pub direction: String,
    pub window_index: i64,
    pub poles: Vec<PoleInfo>,
    pub max_mag_error: f64,
    pub curve: Vec<ResponsePoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowAuditRow {
    pub second: usize,
    pub window_index: i64,
    pub a_voiced: bool,
    pub b_voiced: bool,
    pub score_b_checks_a: Option<f64>,
    pub score_a_checks_b: Option<f64>,
    pub pass_b_checks_a: Option<bool>,
    pub pass_a_checks_b: Option<bool>,
    pub count_b_checks_a: usize,
    pub seen_b_checks_a: usize,
    pub count_a_checks_b: usize,
    pub seen_a_checks_b: usize,
    pub status_b_checks_a: EndpointStatus,
    pub status_a_checks_b: EndpointStatus,
    pub mutual_status: MutualStatus,
    pub a_poles_hz: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveformPreview {
    pub sample_rate: usize,
    pub start_ms: f64,
    pub duration_ms: f64,
    pub original: Vec<f64>,
    pub marked: Vec<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationResult {
    pub verdict: String,
    pub verified: bool,
    pub headline: String,
    pub subtitle: String,
    pub source_label: String,
    pub scenario_label: String,
    pub channel_label: String,
    pub detector_mode: DetectorMode,
    pub detector_label: String,
    pub key_fingerprint: String,
    pub rule: MOfNRule,
    pub hijack_second: Option<usize>,
    pub hijack_alert_second: Option<usize>,
    pub b_verifies_a_pct: f64,
    pub a_verifies_b_pct: f64,
    pub double_approved_pct: f64,
    pub quality: DesktopQualityTelemetry,
    pub filter_window0: FilterInspectResult,
    pub waveform: WaveformPreview,
    pub windows: Vec<WindowAuditRow>,
}

enum ActiveDetector {
    Analytic,
    Gmm(Box<TrainedBundle>),
}

fn validate_desktop_rule(rule: MOfNRule) -> Result<MOfNRule, String> {
    if !rule.threshold.is_finite() {
        return Err("Threshold must be a finite number".to_string());
    }
    if rule.n == 0 || rule.n > MAX_DESKTOP_QUORUM_N {
        return Err(format!(
            "Window quorum N must be between 1 and {MAX_DESKTOP_QUORUM_N}"
        ));
    }
    if rule.m == 0 || rule.m > rule.n {
        return Err("Quorum M must satisfy 1 <= M <= N".to_string());
    }
    rule.validate()
}

fn resolve_detector_and_rule(
    detector_mode: DetectorMode,
    req_threshold: Option<f64>,
    req_m: Option<usize>,
    req_n: Option<usize>,
    state: &AppState,
) -> Result<(ActiveDetector, MOfNRule, String), String> {
    match detector_mode {
        DetectorMode::Analytic => {
            let rule = validate_desktop_rule(MOfNRule {
                threshold: req_threshold.unwrap_or(DEFAULT_THRESHOLD),
                m: req_m.unwrap_or(DEFAULT_QUORUM_M),
                n: req_n.unwrap_or(DEFAULT_QUORUM_N),
            })?;
            Ok((
                ActiveDetector::Analytic,
                rule,
                "Analytic 12-D (training-free)".to_string(),
            ))
        }
        DetectorMode::Gmm => {
            let bundle = state.trained_bundle()?.ok_or_else(|| {
                "Dual-GMM model is not trained yet. Click 'Train & Calibrate Dual-GMM' first or switch to Analytic mode.".to_string()
            })?;
            let k = bundle.gmm_multi.n_components;
            let rule = validate_desktop_rule(MOfNRule {
                threshold: req_threshold.unwrap_or(bundle.rule_gmm.threshold),
                m: req_m.unwrap_or(bundle.rule_gmm.m),
                n: req_n.unwrap_or(bundle.rule_gmm.n),
            })?;
            Ok((
                ActiveDetector::Gmm(Box::new(bundle)),
                rule,
                format!("Dual-GMM (K={k}, calibrated)"),
            ))
        }
    }
}

/// Inspect the keyed 3-pole all-pass filter response for any window and direction.
pub fn inspect_filter_response(req: &FilterInspectRequest) -> Result<FilterInspectResult, String> {
    if !(0.2..=2.5).contains(&req.strength) || !req.strength.is_finite() {
        return Err("Mark strength must be between 0.2 and 2.5".to_string());
    }
    let carrier_cfg = CarrierConfig::default();
    let ctx = CallContext::from_passphrase(&req.session_key, req.n_x, req.n_y, req.window_index);
    let flt = window_filter(
        &ctx,
        req.direction,
        req.window_index,
        &carrier_cfg,
        Some(req.strength),
    )?;

    let poles = flt
        .freqs_hz
        .iter()
        .zip(&flt.radii)
        .map(|(&f, &r)| PoleInfo {
            freq_hz: round1(f),
            radius: round4(r),
            peak_gd_ms: round3(flt.group_delay_ms(f)),
        })
        .collect();

    let n_pts = 128usize;
    let f_min = 100.0;
    let f_max = 4000.0;
    let mut curve = Vec::with_capacity(n_pts);
    let mut max_mag_error = 0.0_f64;

    for i in 0..n_pts {
        let freq_hz = f_min + (f_max - f_min) * (i as f64) / ((n_pts - 1) as f64);
        let (mag, phase) = flt.frequency_response(freq_hz);
        max_mag_error = max_mag_error.max((mag - 1.0).abs());
        curve.push(ResponsePoint {
            freq_hz: round1(freq_hz),
            magnitude: mag,
            phase_rad: round4(phase),
            group_delay_ms: round3(flt.group_delay_ms(freq_hz)),
            blauert_limit_ms: round3(blauert_threshold_ms(freq_hz, &carrier_cfg) * req.strength),
        });
    }

    Ok(FilterInspectResult {
        key_fingerprint: key_fingerprint(&ctx.key),
        direction: req.direction.label().to_string(),
        window_index: req.window_index,
        poles,
        max_mag_error,
        curve,
    })
}

/// Run a full two-way Phase-Auth call simulation on synthetic voiced formant speech.
pub fn run_call_simulation(
    req: &SimulationRequest,
    state: &AppState,
) -> Result<SimulationResult, String> {
    if !(5..=30).contains(&req.duration_s) {
        return Err("Call duration must be between 5 and 30 seconds".to_string());
    }
    if !(0.2..=2.5).contains(&req.strength) || !req.strength.is_finite() {
        return Err("Mark strength must be between 0.2 and 2.5".to_string());
    }

    let (active_detector, rule, detector_label) = resolve_detector_and_rule(
        req.detector_mode,
        req.threshold,
        req.quorum_m,
        req.quorum_n,
        state,
    )?;

    let xa = synthesize_speech(
        req.duration_s,
        DEFAULT_SAMPLE_RATE,
        132.0,
        "phase-auth|caller-a",
    );
    let xb = synthesize_speech(
        req.duration_s,
        DEFAULT_SAMPLE_RATE,
        194.0,
        "phase-auth|caller-b",
    );

    execute_mutual_pipeline(
        &xa,
        &xb,
        "Synthetic Formant Speech (16 kHz)",
        &req.session_key,
        req.scenario,
        req.channel,
        rule,
        req.strength,
        req.n_x,
        req.n_y,
        req.detector_mode,
        &detector_label,
        &active_detector,
    )
}

/// Run the full Phase-Auth mutual verification pipeline on a user-uploaded WAV file.
/// Preserves all hardened WAV size/format/sample-rate/channel/duration caps and
/// safe high-`quorum_n` clamping (`quorum_n in 18..=20`).
pub fn verify_wav_file(
    req: &VerifyWavRequest,
    state: &AppState,
) -> Result<SimulationResult, String> {
    if !(0.2..=2.5).contains(&req.strength) || !req.strength.is_finite() {
        return Err("Mark strength must be between 0.2 and 2.5".to_string());
    }

    let (active_detector, rule, detector_label) = resolve_detector_and_rule(
        req.detector_mode,
        req.threshold,
        req.quorum_m,
        req.quorum_n,
        state,
    )?;

    let (wav_16k, orig_sr) = parse_wav_base64_mono_16k(&req.wav_base64)?;

    let carrier_cfg = CarrierConfig::default();
    // Ensure at least `max(quorum_n + 3, 8)` seconds and cap at `max(20, min_secs)` so
    // valid quorum_n up to 20 never violates clamp bounds.
    let natural_secs = wav_16k.len() / DEFAULT_SAMPLE_RATE;
    let min_secs = (rule.n + 3).max(8);
    let max_secs = 20usize.max(min_secs);
    let dur_s = natural_secs.clamp(min_secs, max_secs);
    let target_samples = dur_s * DEFAULT_SAMPLE_RATE;

    // Uploaded WAV drives Caller B (the side under verification / attack);
    // Caller A uses a clean reference voiced carrier of matching duration.
    let xb = fit_duration(&wav_16k, target_samples, carrier_cfg.crossfade_samples());
    let xa = synthesize_speech(
        dur_s,
        DEFAULT_SAMPLE_RATE,
        132.0,
        "phase-auth|caller-a-wav-peer",
    );

    let label = format!(
        "WAV: {} ({} Hz -> 16 kHz, {} s)",
        req.file_name, orig_sr, dur_s
    );

    execute_mutual_pipeline(
        &xa,
        &xb,
        &label,
        &req.session_key,
        req.scenario,
        req.channel,
        rule,
        req.strength,
        req.n_x,
        req.n_y,
        req.detector_mode,
        &detector_label,
        &active_detector,
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_mutual_pipeline(
    xa: &[f64],
    xb: &[f64],
    source_label: &str,
    session_key: &str,
    scenario: CallScenario,
    channel: ChannelKind,
    rule: MOfNRule,
    strength: f64,
    n_x: u64,
    n_y: u64,
    detector_mode: DetectorMode,
    detector_label: &str,
    active_detector: &ActiveDetector,
) -> Result<SimulationResult, String> {
    let carrier_cfg = match active_detector {
        ActiveDetector::Analytic => CarrierConfig::default(),
        ActiveDetector::Gmm(bundle) => bundle.carrier.clone(),
    };
    let det_cfg = match active_detector {
        ActiveDetector::Analytic => DetectorConfig::default(),
        ActiveDetector::Gmm(bundle) => bundle.detector.clone(),
    };
    let atk_cfg = AttackConfig::default();

    let ctx = CallContext::from_passphrase(session_key, n_x, n_y, DEFAULT_START_WINDOW);
    let window_samples = carrier_cfg.window_samples();
    let dur_s = xa.len().min(xb.len()) / window_samples;
    if dur_s < rule.n {
        return Err(format!(
            "Audio duration ({dur_s} s) must be at least N={} windows",
            rule.n
        ));
    }

    let hijack_second = if scenario == CallScenario::MidCallHijack {
        Some((dur_s / 2).max(rule.n))
    } else {
        None
    };

    let mut rng_a = KeyedRng::from_tag(&format!(
        "sim|A|{}|{}|{}|{}",
        key_fingerprint(&ctx.key),
        n_x,
        scenario.as_str(),
        channel.as_str()
    ));
    let mut rng_b = KeyedRng::from_tag(&format!(
        "sim|B|{}|{}|{}|{}",
        key_fingerprint(&ctx.key),
        n_y,
        scenario.as_str(),
        channel.as_str()
    ));

    // Caller A always embeds genuine A->B keyed phase pattern
    let tx_a = embed_signal(xa, &ctx, Direction::AToB, &carrier_cfg, Some(strength))?;

    // Caller B transmits according to selected scenario (Clean, A1-A5, or Mid-Call Hijack)
    let tx_b = match scenario {
        CallScenario::Clean => {
            embed_signal(xb, &ctx, Direction::BToA, &carrier_cfg, Some(strength))?
        }
        CallScenario::MidCallHijack => {
            let genuine_b = embed_signal(xb, &ctx, Direction::BToA, &carrier_cfg, Some(strength))?;
            let cut = (hijack_second.unwrap_or(dur_s / 2) * carrier_cfg.fs).min(xb.len());
            let mut out = genuine_b.clone();
            out[cut..].copy_from_slice(&xb[cut..]);
            let xf = carrier_cfg
                .crossfade_samples()
                .min(cut)
                .min(out.len().saturating_sub(cut));
            for i in 0..xf {
                let fade = 0.5 * (1.0 - (PI * (i as f64) / (xf as f64)).cos());
                out[cut + i] = genuine_b[cut + i] * (1.0 - fade) + xb[cut + i] * fade;
            }
            out
        }
        other => {
            let atk = other
                .as_attack_kind()
                .expect("non-clean/hijack scenarios map to AttackKind");
            generate_attack(
                xb,
                &ctx,
                Direction::BToA,
                atk,
                &carrier_cfg,
                &atk_cfg,
                &mut rng_b,
                Some(strength),
            )?
        }
    };

    // Independent channel traversal for both directions
    let rx_at_b = apply_channel(
        &tx_a,
        channel,
        carrier_cfg.fs,
        DEFAULT_MAX_DELAY_S,
        ChannelMode::FastApprox,
        &mut rng_a,
    )?;
    let rx_at_a = apply_channel(
        &tx_b,
        channel,
        carrier_cfg.fs,
        DEFAULT_MAX_DELAY_S,
        ChannelMode::FastApprox,
        &mut rng_b,
    )?;

    // Blind LPC-16 + STFT 12-D feature extraction at both endpoints
    let feats_ab = extract_signal_features(
        &rx_at_b,
        &ctx,
        Direction::AToB,
        &carrier_cfg,
        &det_cfg,
        Some(strength),
    )?;
    let feats_ba = extract_signal_features(
        &rx_at_a,
        &ctx,
        Direction::BToA,
        &carrier_cfg,
        &det_cfg,
        Some(strength),
    )?;

    let score_window = |active: bool, candidates: &[[f64; 12]]| -> Result<Option<f64>, String> {
        if !active || candidates.is_empty() {
            return Ok(None);
        }
        let scores = match active_detector {
            ActiveDetector::Analytic => AnalyticDetector.score_candidates(candidates)?,
            ActiveDetector::Gmm(bundle) => bundle.gmm_multi.score_candidates(candidates)?,
        };
        Ok(Some(scores.into_iter().fold(f64::NEG_INFINITY, f64::max)))
    };

    let n_win = feats_ab.len().min(feats_ba.len());
    let mut act_ab = Vec::with_capacity(n_win);
    let mut act_ba = Vec::with_capacity(n_win);
    let mut sc_ab = Vec::with_capacity(n_win);
    let mut sc_ba = Vec::with_capacity(n_win);

    for i in 0..n_win {
        act_ab.push(feats_ab[i].active);
        act_ba.push(feats_ba[i].active);
        sc_ab.push(score_window(feats_ab[i].active, &feats_ab[i].candidates)?);
        sc_ba.push(score_window(feats_ba[i].active, &feats_ba[i].candidates)?);
    }

    let trace_b_checks_a = sliding_status(&act_ab, &sc_ab, rule, Some(STALE_INACTIVE_LIMIT));
    let trace_a_checks_b = sliding_status(&act_ba, &sc_ba, rule, Some(STALE_INACTIVE_LIMIT));

    let mut windows = Vec::with_capacity(n_win);
    let mut post_warmup = Vec::new();
    let mut hijack_alert_second: Option<usize> = None;

    for sec in 0..n_win {
        let w = ctx.start_window + sec as i64;
        let st_ba = trace_b_checks_a[sec].status;
        let st_ab = trace_a_checks_b[sec].status;
        let m_st = mutual_state(st_ba, st_ab);
        if m_st != MutualStatus::WarmingUp {
            post_warmup.push(m_st);
        }
        if let Some(h_sec) = hijack_second
            && sec >= h_sec
            && hijack_alert_second.is_none()
            && st_ab != EndpointStatus::Verified
        {
            hijack_alert_second = Some(sec + 1);
        }

        let flt_a = window_filter(&ctx, Direction::AToB, w, &carrier_cfg, Some(strength))?;
        windows.push(WindowAuditRow {
            second: sec,
            window_index: w,
            a_voiced: act_ab[sec],
            b_voiced: act_ba[sec],
            score_b_checks_a: trace_b_checks_a[sec].score,
            score_a_checks_b: trace_a_checks_b[sec].score,
            pass_b_checks_a: trace_b_checks_a[sec].window_pass,
            pass_a_checks_b: trace_a_checks_b[sec].window_pass,
            count_b_checks_a: trace_b_checks_a[sec].recent_pass_count,
            seen_b_checks_a: trace_b_checks_a[sec].recent_window_count,
            count_a_checks_b: trace_a_checks_b[sec].recent_pass_count,
            seen_a_checks_b: trace_a_checks_b[sec].recent_window_count,
            status_b_checks_a: st_ba,
            status_a_checks_b: st_ab,
            mutual_status: m_st,
            a_poles_hz: flt_a.freqs_hz.iter().map(|&f| round1(f)).collect(),
        });
    }

    let b_verifies_a_pct = pct_endpoint(&trace_b_checks_a, EndpointStatus::Verified);
    let a_verifies_b_pct = pct_endpoint(&trace_a_checks_b, EndpointStatus::Verified);
    let double_approved_pct = pct_mutual(&post_warmup, MutualStatus::DoubleApproved);

    let final_mutual = windows
        .last()
        .map_or(MutualStatus::WarmingUp, |w| w.mutual_status);
    let verified = final_mutual == MutualStatus::DoubleApproved && double_approved_pct >= 50.0;

    let (verdict, headline, subtitle) = if verified {
        (
            "VERIFIED".to_string(),
            "MUTUAL AUTH VERIFIED — DOUBLE APPROVED".to_string(),
            format!(
                "Both Caller A and Caller B continuously proved possession of session key {}… ({:.1}% post-warmup windows approved under {}/{} quorum, {}).",
                key_fingerprint(&ctx.key),
                double_approved_pct,
                rule.m,
                rule.n,
                detector_label
            ),
        )
    } else if let Some(h_sec) = hijack_second {
        let alert_msg = match hijack_alert_second {
            Some(sec) => format!(
                "alarm raised at second {sec} ({} s after splice)",
                sec - h_sec
            ),
            None => "call dropped out of mutual approval after splice".to_string(),
        };
        (
            "REJECTED".to_string(),
            "HIJACK DETECTED — CALL REJECTED".to_string(),
            format!(
                "Unmarked impersonator spliced onto Caller B at {h_sec} s; {alert_msg} under {}/{} quorum ({}).",
                rule.m, rule.n, detector_label
            ),
        )
    } else {
        (
            "REJECTED".to_string(),
            format!(
                "AUTHENTICATION REJECTED — {}",
                scenario.label().to_uppercase()
            ),
            format!(
                "Machine A verified Caller B on only {:.1}% of active post-warmup windows (threshold θ = {:.4}, quorum {}/{}, {}).",
                a_verifies_b_pct, rule.threshold, rule.m, rule.n, detector_label
            ),
        )
    };

    let filter_window0 = inspect_filter_response(&FilterInspectRequest {
        session_key: session_key.to_string(),
        direction: Direction::AToB,
        n_x,
        n_y,
        window_index: ctx.start_window,
        strength,
    })?;

    let core_q = compute_quality_telemetry(
        xa,
        &tx_a,
        &rx_at_b,
        carrier_cfg.fs,
        filter_window0.max_mag_error,
    );
    let quality = DesktopQualityTelemetry {
        pesq_wb: core_q.pesq_wb_proxy,
        stoi: core_q.mag_corr,
        channel_snr_db: core_q.channel_snr_db,
        max_mag_error: core_q.max_mag_error,
    };

    // 40 ms waveform snippet (from 200 ms to 240 ms) downsampled to 320 points for crisp UI chart
    let preview_start = (carrier_cfg.fs / 5).min(xa.len().saturating_sub(640));
    let preview_len = 640usize.min(xa.len().saturating_sub(preview_start));
    let step = 2usize;
    let orig_preview: Vec<f64> = xa[preview_start..preview_start + preview_len]
        .iter()
        .step_by(step)
        .map(|&v| round4(v))
        .collect();
    let marked_preview: Vec<f64> = tx_a[preview_start..preview_start + preview_len]
        .iter()
        .step_by(step)
        .map(|&v| round4(v))
        .collect();

    Ok(SimulationResult {
        verdict,
        verified,
        headline,
        subtitle,
        source_label: source_label.to_string(),
        scenario_label: scenario.label().to_string(),
        channel_label: channel.label().to_string(),
        detector_mode,
        detector_label: detector_label.to_string(),
        key_fingerprint: key_fingerprint(&ctx.key),
        rule,
        hijack_second,
        hijack_alert_second,
        b_verifies_a_pct,
        a_verifies_b_pct,
        double_approved_pct,
        quality,
        filter_window0,
        waveform: WaveformPreview {
            sample_rate: carrier_cfg.fs,
            start_ms: 200.0,
            duration_ms: (preview_len as f64) * 1000.0 / (carrier_cfg.fs as f64),
            original: orig_preview,
            marked: marked_preview,
        },
        windows,
    })
}

fn pct_endpoint(trace: &[SlidingPoint], target: EndpointStatus) -> f64 {
    let post: Vec<_> = trace
        .iter()
        .filter(|t| t.status != EndpointStatus::WarmingUp)
        .collect();
    if post.is_empty() {
        return 0.0;
    }
    let hits = post.iter().filter(|t| t.status == target).count();
    round1(100.0 * (hits as f64) / (post.len() as f64))
}

fn pct_mutual(states: &[MutualStatus], target: MutualStatus) -> f64 {
    if states.is_empty() {
        return 0.0;
    }
    let hits = states.iter().filter(|&&s| s == target).count();
    round1(100.0 * (hits as f64) / (states.len() as f64))
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
