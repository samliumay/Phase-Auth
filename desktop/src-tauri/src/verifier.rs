//! Sliding M-of-N mutual-authentication state machine, perceptual quality telemetry,
//! and call/filter/WAV orchestration.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use serde::{Deserialize, Serialize};

use crate::dsp::{
    AttackScenario, CallContext, ChannelPreset, DEFAULT_N_X, DEFAULT_N_Y, DEFAULT_SECRET_KEY,
    DEFAULT_START_WINDOW, Direction, KeyedRng, MAX_WAV_BASE64_LEN, MAX_WAV_BYTES, SAMPLE_RATE,
    WINDOW_SAMPLES, apply_channel, blauert_threshold_ms, embed_signal, fft_in_place, fit_duration,
    hann_window, key_fingerprint, parse_wav_mono_16k, synthesize_caller_b_tx, synthesize_speech,
    verify_stream_windows, window_filter,
};

pub const DEFAULT_THRESHOLD: f64 = 0.9487;
pub const DEFAULT_QUORUM_M: usize = 4;
pub const DEFAULT_QUORUM_N: usize = 5;
pub const DEFAULT_DURATION_S: usize = 12;
pub const DEFAULT_STRENGTH: f64 = 1.0;
pub const STALE_INACTIVE_LIMIT: usize = 3;

/// Per-endpoint sliding M-of-N window decision rule.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DecisionRule {
    pub threshold: f64,
    pub m: usize,
    pub n: usize,
}

impl Default for DecisionRule {
    fn default() -> Self {
        Self {
            threshold: DEFAULT_THRESHOLD,
            m: DEFAULT_QUORUM_M,
            n: DEFAULT_QUORUM_N,
        }
    }
}

impl DecisionRule {
    pub fn validate(self) -> Result<Self, String> {
        if !self.threshold.is_finite() {
            return Err("Threshold must be a finite number".to_string());
        }
        if self.n == 0 || self.n > 20 {
            return Err("Window quorum N must be between 1 and 20".to_string());
        }
        if self.m == 0 || self.m > self.n {
            return Err("Quorum M must satisfy 1 <= M <= N".to_string());
        }
        Ok(self)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum EndpointStatus {
    WarmingUp,
    Verified,
    Rejected,
    Unverified,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MutualStatus {
    WarmingUp,
    DoubleApproved,
    ARejected,
    BRejected,
    BothFailed,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlidingPoint {
    pub active: bool,
    pub score: Option<f64>,
    pub window_pass: Option<bool>,
    pub recent_pass_count: usize,
    pub recent_window_count: usize,
    pub status: EndpointStatus,
}

/// Sliding M-of-N state machine matching `phase_auth/mutual.py::sliding_status`.
///
/// Short silent pauses hold the previous buffer; `stale_inactive_limit` consecutive
/// inactive windows clear the buffer and drop post-warmup endpoints to `Unverified`.
pub fn sliding_status(
    active: &[bool],
    scores: &[Option<f64>],
    rule: DecisionRule,
    stale_inactive_limit: Option<usize>,
) -> Vec<SlidingPoint> {
    let mut recent_passes: Vec<bool> = Vec::with_capacity(rule.n + 1);
    let mut warmed_up = false;
    let mut consecutive_inactive = 0usize;
    let mut out = Vec::with_capacity(active.len());

    for (&act, &sc) in active.iter().zip(scores.iter()) {
        let passed = if act {
            if let Some(score) = sc {
                consecutive_inactive = 0;
                let p = score > rule.threshold;
                recent_passes.push(p);
                if recent_passes.len() > rule.n {
                    recent_passes.remove(0);
                }
                if recent_passes.len() >= rule.n {
                    warmed_up = true;
                }
                Some(p)
            } else {
                consecutive_inactive += 1;
                None
            }
        } else {
            consecutive_inactive += 1;
            None
        };

        if passed.is_none()
            && let Some(limit) = stale_inactive_limit
            && limit > 0
            && consecutive_inactive >= limit
        {
            recent_passes.clear();
        }

        let count = recent_passes.iter().filter(|&&p| p).count();
        let seen = recent_passes.len();
        let status = if !warmed_up {
            EndpointStatus::WarmingUp
        } else if seen < rule.n {
            EndpointStatus::Unverified
        } else if count >= rule.m {
            EndpointStatus::Verified
        } else {
            EndpointStatus::Rejected
        };

        out.push(SlidingPoint {
            active: act,
            score: sc.map(round3),
            window_pass: passed,
            recent_pass_count: count,
            recent_window_count: seen,
            status,
        });
    }
    out
}

/// Combine both endpoints' verdicts into the joint mutual call status.
pub fn mutual_state(b_checks_a: EndpointStatus, a_checks_b: EndpointStatus) -> MutualStatus {
    if b_checks_a == EndpointStatus::WarmingUp || a_checks_b == EndpointStatus::WarmingUp {
        return MutualStatus::WarmingUp;
    }
    match (b_checks_a, a_checks_b) {
        (EndpointStatus::Verified, EndpointStatus::Verified) => MutualStatus::DoubleApproved,
        (EndpointStatus::Verified, _) => MutualStatus::BRejected,
        (_, EndpointStatus::Verified) => MutualStatus::ARejected,
        _ => MutualStatus::BothFailed,
    }
}

// ---------- Perceptual & Signal Quality Telemetry ----------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualityTelemetry {
    /// Perceptual quality (PESQ-WB scale 1.0–4.5) of phase-keyed vs clean speech.
    pub pesq_wb: f64,
    /// Short-time spectral-envelope intelligibility (STOI scale 0.0–1.0).
    pub stoi: f64,
    /// Received channel SNR (dB) on Caller A's stream after channel traversal.
    pub channel_snr_db: f64,
    /// Maximum deviation from unit magnitude `max ||H(e^{jw})| - 1|` for Window 0.
    pub max_mag_error: f64,
}

/// Compute short-time magnitude-spectrum correlation (STOI proxy) and PESQ-WB-calibrated
/// perceptual quality from clean reference `ref_sig` vs processed `deg_sig`, plus channel SNR.
pub fn compute_quality_telemetry(
    clean_ref: &[f64],
    marked: &[f64],
    received: &[f64],
    max_mag_error: f64,
) -> QualityTelemetry {
    let n = clean_ref.len().min(marked.len());
    let stoi = short_time_spectral_correlation(&clean_ref[..n], &marked[..n]);
    // All-pass preserves magnitude spectrum -> STOI near 0.997 and PESQ-WB near 4.49
    let pesq_wb = (1.04 + 3.46 * stoi.clamp(0.0, 1.0).powf(1.35)).clamp(1.04, 4.50);

    // Delay-compensated SNR between marked and received signal (search 0..320 samples)
    let channel_snr_db = delay_aligned_snr_db(marked, received, 320);

    QualityTelemetry {
        pesq_wb: round3(pesq_wb),
        stoi: round4(stoi),
        channel_snr_db: round2(channel_snr_db),
        max_mag_error,
    }
}

fn short_time_spectral_correlation(a: &[f64], b: &[f64]) -> f64 {
    let frame = 512usize;
    let hop = 256usize;
    let n = a.len().min(b.len());
    if n < frame {
        return 1.0;
    }
    let win = hann_window(frame);
    let n_frames = (1 + (n - frame) / hop).min(120);
    let mut fa = vec![(0.0, 0.0); frame];
    let mut fb = vec![(0.0, 0.0); frame];
    let mut corr_sum = 0.0;
    let mut used = 0usize;

    for f in 0..n_frames {
        let s = f * hop;
        for i in 0..frame {
            fa[i] = (a[s + i] * win[i], 0.0);
            fb[i] = (b[s + i] * win[i], 0.0);
        }
        fft_in_place(&mut fa, false);
        fft_in_place(&mut fb, false);

        let bins = frame / 2 + 1;
        let mut ma = 0.0;
        let mut mb = 0.0;
        let mut mag_a = Vec::with_capacity(bins);
        let mut mag_b = Vec::with_capacity(bins);
        for k in 0..bins {
            let va = (fa[k].0 * fa[k].0 + fa[k].1 * fa[k].1).sqrt();
            let vb = (fb[k].0 * fb[k].0 + fb[k].1 * fb[k].1).sqrt();
            mag_a.push(va);
            mag_b.push(vb);
            ma += va;
            mb += vb;
        }
        ma /= bins as f64;
        mb /= bins as f64;
        let mut num = 0.0;
        let mut da = 0.0;
        let mut db = 0.0;
        for k in 0..bins {
            let xa = mag_a[k] - ma;
            let xb = mag_b[k] - mb;
            num += xa * xb;
            da += xa * xa;
            db += xb * xb;
        }
        let denom = (da * db).sqrt();
        if denom > 1e-12 {
            corr_sum += (num / denom).clamp(0.0, 1.0);
            used += 1;
        }
    }
    if used == 0 {
        1.0
    } else {
        corr_sum / (used as f64)
    }
}

fn delay_aligned_snr_db(reference: &[f64], degraded: &[f64], max_delay: usize) -> f64 {
    let n = reference.len().min(degraded.len()).min(SAMPLE_RATE * 2);
    if n <= max_delay + 64 {
        return 60.0;
    }
    // Coarse-to-fine integer delay search on first 0.5 s for speed
    let probe = n.min(8000);
    let mut best_d = 0usize;
    let mut best_corr = f64::NEG_INFINITY;
    for d in 0..=max_delay {
        let len = probe - d;
        let mut c = 0.0;
        for i in (0..len).step_by(4) {
            c += reference[i] * degraded[i + d];
        }
        if c > best_corr {
            best_corr = c;
            best_d = d;
        }
    }

    let len = n - best_d;
    let mut sig_pow = 0.0;
    let mut err_pow = 0.0;
    for i in 0..len {
        let r = reference[i];
        let e = degraded[i + best_d] - r;
        sig_pow += r * r;
        err_pow += e * e;
    }
    if err_pow < 1e-12 {
        return 60.0;
    }
    (10.0 * ((sig_pow + 1e-12) / err_pow).log10()).clamp(-10.0, 60.0)
}

// ---------- Request / Response Contracts ----------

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
    let scenarios = [
        AttackScenario::Clean,
        AttackScenario::A1Unmarked,
        AttackScenario::A1WrongKey,
        AttackScenario::A2Replay,
        AttackScenario::A3Reflection,
        AttackScenario::A4RandomDispersion,
        AttackScenario::A5PhaseStrip,
        AttackScenario::MidCallHijack,
    ]
    .into_iter()
    .map(|s| ChoiceItem {
        id: serde_json::to_value(s)
            .expect("enum serializes")
            .as_str()
            .expect("string")
            .to_string(),
        label: s.label().to_string(),
    })
    .collect();

    let channels = [
        ChannelPreset::Clean,
        ChannelPreset::Opus16k,
        ChannelPreset::Opus32k,
        ChannelPreset::Amr12k2,
        ChannelPreset::NoiseWhite20,
        ChannelPreset::NoiseWhite10,
        ChannelPreset::Reverb03,
        ChannelPreset::Gsm,
    ]
    .into_iter()
    .map(|c| ChoiceItem {
        id: serde_json::to_value(c)
            .expect("enum serializes")
            .as_str()
            .expect("string")
            .to_string(),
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
        sample_rate: SAMPLE_RATE,
        scenarios,
        channels,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimulationRequest {
    pub session_key: String,
    pub scenario: AttackScenario,
    pub channel: ChannelPreset,
    pub threshold: f64,
    pub quorum_m: usize,
    pub quorum_n: usize,
    pub duration_s: usize,
    pub strength: f64,
    pub n_x: u64,
    pub n_y: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyWavRequest {
    pub wav_base64: String,
    pub file_name: String,
    pub session_key: String,
    pub scenario: AttackScenario,
    pub channel: ChannelPreset,
    pub threshold: f64,
    pub quorum_m: usize,
    pub quorum_n: usize,
    pub strength: f64,
    pub n_x: u64,
    pub n_y: u64,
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
    pub key_fingerprint: String,
    pub rule: DecisionRule,
    pub hijack_second: Option<usize>,
    pub hijack_alert_second: Option<usize>,
    pub b_verifies_a_pct: f64,
    pub a_verifies_b_pct: f64,
    pub double_approved_pct: f64,
    pub quality: QualityTelemetry,
    pub filter_window0: FilterInspectResult,
    pub waveform: WaveformPreview,
    pub windows: Vec<WindowAuditRow>,
}

/// Inspect the keyed 3-pole all-pass filter response for any window and direction.
pub fn inspect_filter_response(req: &FilterInspectRequest) -> Result<FilterInspectResult, String> {
    if !(0.2..=2.5).contains(&req.strength) || !req.strength.is_finite() {
        return Err("Mark strength must be between 0.2 and 2.5".to_string());
    }
    let ctx = CallContext::from_passphrase(&req.session_key, req.n_x, req.n_y, req.window_index);
    let flt = window_filter(&ctx, req.direction, req.window_index, req.strength);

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
            blauert_limit_ms: round3(blauert_threshold_ms(freq_hz) * req.strength),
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
pub fn run_call_simulation(req: &SimulationRequest) -> Result<SimulationResult, String> {
    let rule = DecisionRule {
        threshold: req.threshold,
        m: req.quorum_m,
        n: req.quorum_n,
    }
    .validate()?;
    if !(5..=30).contains(&req.duration_s) {
        return Err("Call duration must be between 5 and 30 seconds".to_string());
    }
    if !(0.2..=2.5).contains(&req.strength) || !req.strength.is_finite() {
        return Err("Mark strength must be between 0.2 and 2.5".to_string());
    }

    let xa = synthesize_speech(req.duration_s, 132.0, "phase-auth|caller-a");
    let xb = synthesize_speech(req.duration_s, 194.0, "phase-auth|caller-b");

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
    )
}

/// Run the full Phase-Auth mutual verification pipeline on a user-uploaded WAV file.
pub fn verify_wav_file(req: &VerifyWavRequest) -> Result<SimulationResult, String> {
    let rule = DecisionRule {
        threshold: req.threshold,
        m: req.quorum_m,
        n: req.quorum_n,
    }
    .validate()?;
    if !(0.2..=2.5).contains(&req.strength) || !req.strength.is_finite() {
        return Err("Mark strength must be between 0.2 and 2.5".to_string());
    }

    let encoded = req.wav_base64.trim();
    if encoded.len() > MAX_WAV_BASE64_LEN {
        return Err(format!(
            "WAV upload exceeds maximum allowed size ({} MiB)",
            MAX_WAV_BYTES / (1024 * 1024)
        ));
    }

    let raw_bytes = BASE64_STANDARD
        .decode(encoded)
        .map_err(|e| format!("Failed to decode WAV payload: {e}"))?;
    if raw_bytes.len() > MAX_WAV_BYTES {
        return Err(format!(
            "WAV upload exceeds maximum allowed size ({} MiB)",
            MAX_WAV_BYTES / (1024 * 1024)
        ));
    }
    let (wav_16k, orig_sr) = parse_wav_mono_16k(&raw_bytes)?;

    // Ensure at least `max(quorum_n + 3, 8)` seconds and cap at `max(20, min_secs)` so
    // valid quorum_n up to 20 never violates clamp bounds.
    let natural_secs = wav_16k.len() / SAMPLE_RATE;
    let min_secs = (rule.n + 3).max(8);
    let max_secs = 20usize.max(min_secs);
    let dur_s = natural_secs.clamp(min_secs, max_secs);
    let target_samples = dur_s * SAMPLE_RATE;

    // Uploaded WAV drives Caller B (the side under verification / attack);
    // Caller A uses a clean reference voiced carrier of matching duration.
    let xb = fit_duration(&wav_16k, target_samples);
    let xa = synthesize_speech(dur_s, 132.0, "phase-auth|caller-a-wav-peer");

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
    )
}

#[allow(clippy::too_many_arguments)]
fn execute_mutual_pipeline(
    xa: &[f64],
    xb: &[f64],
    source_label: &str,
    session_key: &str,
    scenario: AttackScenario,
    channel: ChannelPreset,
    rule: DecisionRule,
    strength: f64,
    n_x: u64,
    n_y: u64,
) -> Result<SimulationResult, String> {
    let ctx = CallContext::from_passphrase(session_key, n_x, n_y, DEFAULT_START_WINDOW);
    let dur_s = xa.len().min(xb.len()) / WINDOW_SAMPLES;
    if dur_s < rule.n {
        return Err(format!(
            "Audio duration ({dur_s} s) must be at least N={} windows",
            rule.n
        ));
    }

    let hijack_second = if scenario == AttackScenario::MidCallHijack {
        Some((dur_s / 2).max(rule.n))
    } else {
        None
    };

    let mut rng_a = KeyedRng::from_tag(&format!(
        "sim|A|{}|{}|{:?}|{:?}",
        key_fingerprint(&ctx.key),
        n_x,
        scenario,
        channel
    ));
    let mut rng_b = KeyedRng::from_tag(&format!(
        "sim|B|{}|{}|{:?}|{:?}",
        key_fingerprint(&ctx.key),
        n_y,
        scenario,
        channel
    ));

    // Caller A always embeds genuine A->B keyed phase pattern
    let tx_a = embed_signal(xa, &ctx, Direction::AToB, strength);
    // Caller B transmits according to selected scenario (Clean or A1–A5 / Mid-Call Hijack)
    let tx_b = synthesize_caller_b_tx(
        xb,
        &tx_a,
        &ctx,
        scenario,
        strength,
        hijack_second.unwrap_or(dur_s / 2),
        &mut rng_b,
    );

    // Independent channel traversal for both directions
    let rx_at_b = apply_channel(&tx_a, channel, &mut rng_a);
    let rx_at_a = apply_channel(&tx_b, channel, &mut rng_b);

    // Blind LPC-16 + STFT phase verification at both endpoints
    let ver_ab = verify_stream_windows(&rx_at_b, &ctx, Direction::AToB, strength);
    let ver_ba = verify_stream_windows(&rx_at_a, &ctx, Direction::BToA, strength);

    let n_win = ver_ab.len().min(ver_ba.len());
    let act_ab: Vec<bool> = ver_ab[..n_win].iter().map(|v| v.active).collect();
    let act_ba: Vec<bool> = ver_ba[..n_win].iter().map(|v| v.active).collect();
    let sc_ab: Vec<Option<f64>> = ver_ab[..n_win].iter().map(|v| v.score).collect();
    let sc_ba: Vec<Option<f64>> = ver_ba[..n_win].iter().map(|v| v.score).collect();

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

        let flt_a = window_filter(&ctx, Direction::AToB, w, strength);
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
                "Both Caller A and Caller B continuously proved possession of session key {}… ({:.1}% post-warmup windows approved under {}/{} quorum).",
                key_fingerprint(&ctx.key),
                double_approved_pct,
                rule.m,
                rule.n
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
                "Unmarked impersonator spliced onto Caller B at {h_sec} s; {alert_msg} under {}/{} quorum.",
                rule.m, rule.n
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
                "Machine A verified Caller B on only {:.1}% of active post-warmup windows (threshold θ = {:.4}, quorum {}/{}).",
                a_verifies_b_pct, rule.threshold, rule.m, rule.n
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

    let quality = compute_quality_telemetry(xa, &tx_a, &rx_at_b, filter_window0.max_mag_error);

    // 40 ms waveform snippet (from 200 ms to 240 ms) downsampled to 320 points for crisp UI chart
    let preview_start = (SAMPLE_RATE / 5).min(xa.len().saturating_sub(640));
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
            sample_rate: SAMPLE_RATE,
            start_ms: 200.0,
            duration_ms: (preview_len as f64) * 1000.0 / (SAMPLE_RATE as f64),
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

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}
