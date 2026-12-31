//! Two-way mutual authentication state machine, 5 call scenarios, and perceptual telemetry.
//!
//! Matches `phase_auth/src/phase_auth/mutual.py`:
//! - Sliding M-of-N verification state machine with `stale_inactive_limit = Some(3)`
//! - Joint `MutualStatus` (`WarmingUp`, `DoubleApproved`, `ARejected`, `BRejected`, `BothFailed`)
//! - Five mutual scenarios (`both_genuine`, `b_unmarked`, `b_wrong_key`, `reflection`, `mid_call_hijack`)
//! - Perceptual magnitude-spectrum correlation (STOI proxy), PESQ-WB proxy, and delay-aligned SNR

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::attacks::generate_attack;
use crate::channels::{ChannelMode, apply_channel};
use crate::config::{
    AttackConfig, AttackKind, CarrierConfig, ChannelKind, DetectorConfig, MOfNRule,
};
use crate::dsp::{FftPlan, embed_signal, hann_window, window_filter};
use crate::features::extract_signal_features;
use crate::gmm::Detector;
use crate::keys::{CallContext, Direction, KeyedRng};

pub const STALE_INACTIVE_LIMIT: usize = 3;

/// Five two-way mutual call scenarios evaluated in Phase-Auth.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MutualScenario {
    BothGenuine,
    BUnmarked,
    BWrongKey,
    Reflection,
    MidCallHijack,
}

impl MutualScenario {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::BothGenuine => "both_genuine",
            Self::BUnmarked => "b_unmarked",
            Self::BWrongKey => "b_wrong_key",
            Self::Reflection => "reflection",
            Self::MidCallHijack => "mid_call_hijack",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::BothGenuine => "Both Genuine (Mutual Auth)",
            Self::BUnmarked => "B Unmarked / Spoofed Voice",
            Self::BWrongKey => "B Wrong Session Key",
            Self::Reflection => "MITM Reflection (A->B Echoed)",
            Self::MidCallHijack => "Mid-Call Hijack (Unmarked Splice)",
        }
    }
}

/// Per-endpoint sliding M-of-N verification state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum EndpointStatus {
    WarmingUp,
    Verified,
    Rejected,
    Unverified,
}

/// Combined two-way call verification verdict.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum MutualStatus {
    WarmingUp,
    DoubleApproved,
    ARejected,
    BRejected,
    BothFailed,
}

/// Per-window state emitted by `sliding_status`.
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
/// Short inactive pauses preserve the sliding pass buffer. When `stale_inactive_limit`
/// consecutive windows are inactive (default `Some(3)`), the buffer is cleared so
/// silence injection cannot freeze `Verified` indefinitely; post-warmup endpoints
/// drop to `Unverified` until `rule.n` fresh active windows arrive.
pub fn sliding_status(
    active: &[bool],
    scores: &[Option<f64>],
    rule: MOfNRule,
    stale_inactive_limit: Option<usize>,
) -> Vec<SlidingPoint> {
    let mut recent_passes: Vec<bool> = Vec::with_capacity(rule.n + 1);
    let mut warmed_up = false;
    let mut consecutive_inactive = 0usize;
    let mut out = Vec::with_capacity(active.len().min(scores.len()));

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

/// Combine Machine B's verdict on A and Machine A's verdict on B into `MutualStatus`.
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

// ---------- Perceptual & Channel Quality Telemetry ----------

/// Perceptual and signal quality telemetry for marked and received speech.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QualityTelemetry {
    /// Short-time spectral-envelope correlation (STOI proxy in `[0.0, 1.0]`).
    pub mag_corr: f64,
    /// Perceptual quality proxy calibrated to wideband PESQ (`1.04–4.50`).
    pub pesq_wb_proxy: f64,
    /// Delay-aligned channel SNR (dB) between transmitted marked and received audio.
    pub channel_snr_db: f64,
    /// Maximum deviation from unit magnitude `max ||H(e^{jw})| - 1|` on Window 0.
    pub max_mag_error: f64,
}

/// Compute perceptual magnitude correlation, PESQ-WB proxy, and delay-aligned channel SNR.
pub fn compute_quality_telemetry(
    clean_ref: &[f64],
    marked: &[f64],
    received: &[f64],
    fs: usize,
    max_mag_error: f64,
) -> QualityTelemetry {
    let n = clean_ref.len().min(marked.len());
    let mag_corr = short_time_spectral_correlation(&clean_ref[..n], &marked[..n]);
    let pesq_wb_proxy = (1.04 + 3.46 * mag_corr.clamp(0.0, 1.0).powf(1.35)).clamp(1.04, 4.50);
    let max_delay = ((0.025 * (fs as f64)).round() as usize).max(320);
    let channel_snr_db = delay_aligned_snr_db(marked, received, fs, max_delay);

    QualityTelemetry {
        mag_corr: round4(mag_corr),
        pesq_wb_proxy: round3(pesq_wb_proxy),
        channel_snr_db: round2(channel_snr_db),
        max_mag_error,
    }
}

/// Mean per-frame Pearson correlation of STFT magnitude spectra between `a` and `b`.
pub fn short_time_spectral_correlation(a: &[f64], b: &[f64]) -> f64 {
    let frame = 512usize;
    let hop = 256usize;
    let n = a.len().min(b.len());
    if n < frame {
        return 1.0;
    }
    let win = hann_window(frame);
    let plan = FftPlan::new(frame);
    let n_frames = (1 + (n - frame) / hop).min(120);
    let mut fa = vec![(0.0, 0.0); frame];
    let mut fb = vec![(0.0, 0.0); frame];
    let bins = frame / 2 + 1;
    let mut mag_a = vec![0.0; bins];
    let mut mag_b = vec![0.0; bins];

    let mut corr_sum = 0.0;
    let mut used = 0usize;

    for f in 0..n_frames {
        let s = f * hop;
        for i in 0..frame {
            fa[i] = (a[s + i] * win[i], 0.0);
            fb[i] = (b[s + i] * win[i], 0.0);
        }
        plan.process(&mut fa, false);
        plan.process(&mut fb, false);

        let mut ma = 0.0;
        let mut mb = 0.0;
        for k in 0..bins {
            let va = fa[k].0.hypot(fa[k].1);
            let vb = fb[k].0.hypot(fb[k].1);
            mag_a[k] = va;
            mag_b[k] = vb;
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

/// Delay-aligned SNR (dB) searching integer lag `0..=max_delay` samples.
pub fn delay_aligned_snr_db(
    reference: &[f64],
    degraded: &[f64],
    fs: usize,
    max_delay: usize,
) -> f64 {
    let n = reference.len().min(degraded.len()).min(fs * 2);
    if n <= max_delay + 64 {
        return 60.0;
    }
    let probe = n.min(fs / 2);
    let mut best_d = 0usize;
    let mut best_corr = f64::NEG_INFINITY;
    for d in 0..=max_delay {
        let len = probe.saturating_sub(d);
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

// ---------- Mutual Two-Way Call Simulation ----------

/// Per-second trace row of a two-way mutual call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MutualWindowRow {
    pub second: usize,
    pub window_index: i64,
    pub b_checks_a: SlidingPoint,
    pub a_checks_b: SlidingPoint,
    pub mutual_status: MutualStatus,
    pub a_poles_hz: Vec<f64>,
    pub b_poles_hz: Vec<f64>,
}

/// Complete outcome of one simulated two-way mutual Phase-Auth call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MutualCallResult {
    pub scenario: MutualScenario,
    pub channel: ChannelKind,
    pub rule: MOfNRule,
    pub n_windows: usize,
    pub b_verifies_a_pct: f64,
    pub a_verifies_b_pct: f64,
    pub double_approved_pct: f64,
    pub hijack_second: Option<usize>,
    pub pre_hijack_approved_pct: Option<f64>,
    pub post_hijack_rejected_pct: Option<f64>,
    pub verified_before_hijack: Option<bool>,
    pub hijack_detection_delay_s: Option<usize>,
    pub quality: QualityTelemetry,
    pub windows: Vec<MutualWindowRow>,
}

/// Simulate one full two-way call between Caller A (`xa`) and Caller B (`xb`).
#[allow(clippy::too_many_arguments)]
pub fn simulate_mutual_call(
    xa: &[f64],
    xb: &[f64],
    ctx: &CallContext,
    scenario: MutualScenario,
    channel: ChannelKind,
    channel_mode: ChannelMode,
    max_delay_s: f64,
    carrier_cfg: &CarrierConfig,
    det_cfg: &DetectorConfig,
    atk_cfg: &AttackConfig,
    detector: &dyn Detector,
    rule: MOfNRule,
    hijack_second: Option<usize>,
    seed: u64,
) -> Result<MutualCallResult, String> {
    rule.validate()?;
    carrier_cfg.validate()?;
    det_cfg.validate(carrier_cfg.fs)?;

    let mut rng_a = KeyedRng::from_tag(&format!(
        "mutual|{seed}|{}|{}|A",
        channel.as_str(),
        scenario.as_str()
    ));
    let mut rng_b = KeyedRng::from_tag(&format!(
        "mutual|{seed}|{}|{}|B",
        channel.as_str(),
        scenario.as_str()
    ));

    let tx_a = embed_signal(xa, ctx, Direction::AToB, carrier_cfg, None)?;
    let dur_s = xa.len().min(xb.len()) / carrier_cfg.window_samples();
    let eff_hijack = if scenario == MutualScenario::MidCallHijack {
        Some(hijack_second.unwrap_or((dur_s / 2).max(rule.n)))
    } else {
        None
    };

    let tx_b = match scenario {
        MutualScenario::BothGenuine => embed_signal(xb, ctx, Direction::BToA, carrier_cfg, None)?,
        MutualScenario::BUnmarked => xb.to_vec(),
        MutualScenario::BWrongKey => generate_attack(
            xb,
            ctx,
            Direction::BToA,
            AttackKind::WrongKey,
            carrier_cfg,
            atk_cfg,
            &mut rng_b,
            None,
        )?,
        MutualScenario::Reflection => {
            let mut r = tx_a.clone();
            r.resize(xb.len(), 0.0);
            r
        }
        MutualScenario::MidCallHijack => {
            let genuine_b = embed_signal(xb, ctx, Direction::BToA, carrier_cfg, None)?;
            let cut = eff_hijack
                .unwrap_or(dur_s / 2)
                .saturating_mul(carrier_cfg.window_samples())
                .min(xb.len());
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
    };

    let rx_at_b = apply_channel(
        &tx_a,
        channel,
        carrier_cfg.fs,
        max_delay_s,
        channel_mode,
        &mut rng_a,
    )?;
    let rx_at_a = apply_channel(
        &tx_b,
        channel,
        carrier_cfg.fs,
        max_delay_s,
        channel_mode,
        &mut rng_b,
    )?;

    let feats_ab =
        extract_signal_features(&rx_at_b, ctx, Direction::AToB, carrier_cfg, det_cfg, None)?;
    let feats_ba =
        extract_signal_features(&rx_at_a, ctx, Direction::BToA, carrier_cfg, det_cfg, None)?;

    let n_win = feats_ab.len().min(feats_ba.len());
    let mut act_ab = Vec::with_capacity(n_win);
    let mut act_ba = Vec::with_capacity(n_win);
    let mut sc_ab = Vec::with_capacity(n_win);
    let mut sc_ba = Vec::with_capacity(n_win);

    for i in 0..n_win {
        act_ab.push(feats_ab[i].active);
        act_ba.push(feats_ba[i].active);
        sc_ab.push(if feats_ab[i].active {
            Some(detector.score_window(&feats_ab[i].candidates)?)
        } else {
            None
        });
        sc_ba.push(if feats_ba[i].active {
            Some(detector.score_window(&feats_ba[i].candidates)?)
        } else {
            None
        });
    }

    let trace_b_checks_a = sliding_status(&act_ab, &sc_ab, rule, Some(STALE_INACTIVE_LIMIT));
    let trace_a_checks_b = sliding_status(&act_ba, &sc_ba, rule, Some(STALE_INACTIVE_LIMIT));

    let verified_before_hijack = eff_hijack
        .map(|h| h > 0 && h <= n_win && trace_a_checks_b[h - 1].status == EndpointStatus::Verified);

    let mut windows = Vec::with_capacity(n_win);
    let mut post_warmup = Vec::new();
    let mut pre_hijack = Vec::new();
    let mut post_hijack = Vec::new();
    let mut first_hijack_delay: Option<usize> = None;

    for sec in 0..n_win {
        let w = ctx.start_window + sec as i64;
        let st_ba = trace_b_checks_a[sec].status;
        let st_ab = trace_a_checks_b[sec].status;
        let m_st = mutual_state(st_ba, st_ab);

        if m_st != MutualStatus::WarmingUp {
            post_warmup.push(m_st);
        }
        if let Some(h) = eff_hijack {
            if sec < h && m_st != MutualStatus::WarmingUp {
                pre_hijack.push(m_st);
            }
            if sec >= h {
                post_hijack.push(m_st);
                if verified_before_hijack == Some(true)
                    && first_hijack_delay.is_none()
                    && st_ab != EndpointStatus::Verified
                {
                    first_hijack_delay = Some((sec - h) + 1);
                }
            }
        }

        let flt_a = window_filter(ctx, Direction::AToB, w, carrier_cfg, None)?;
        let flt_b = window_filter(ctx, Direction::BToA, w, carrier_cfg, None)?;
        windows.push(MutualWindowRow {
            second: sec,
            window_index: w,
            b_checks_a: trace_b_checks_a[sec].clone(),
            a_checks_b: trace_a_checks_b[sec].clone(),
            mutual_status: m_st,
            a_poles_hz: flt_a.freqs_hz.iter().map(|&f| round1(f)).collect(),
            b_poles_hz: flt_b.freqs_hz.iter().map(|&f| round1(f)).collect(),
        });
    }

    // Window 0 unit-magnitude check
    let flt0 = window_filter(ctx, Direction::AToB, ctx.start_window, carrier_cfg, None)?;
    let mut max_mag_err = 0.0_f64;
    for i in 0..128 {
        let f = 100.0 + (3900.0 * (i as f64)) / 127.0;
        let (mag, _) = flt0.frequency_response(f);
        max_mag_err = max_mag_err.max((mag - 1.0).abs());
    }
    let quality = compute_quality_telemetry(xa, &tx_a, &rx_at_b, carrier_cfg.fs, max_mag_err);

    let b_verifies_a_pct = pct_endpoint(&trace_b_checks_a, EndpointStatus::Verified);
    let a_verifies_b_pct = pct_endpoint(&trace_a_checks_b, EndpointStatus::Verified);
    let double_approved_pct = pct_mutual(&post_warmup, MutualStatus::DoubleApproved);

    let pre_hijack_approved_pct =
        eff_hijack.map(|_| pct_mutual(&pre_hijack, MutualStatus::DoubleApproved));
    let post_hijack_rejected_pct =
        eff_hijack.map(|_| round2(100.0 - pct_mutual(&post_hijack, MutualStatus::DoubleApproved)));

    Ok(MutualCallResult {
        scenario,
        channel,
        rule,
        n_windows: n_win,
        b_verifies_a_pct,
        a_verifies_b_pct,
        double_approved_pct,
        hijack_second: eff_hijack,
        pre_hijack_approved_pct,
        post_hijack_rejected_pct,
        verified_before_hijack,
        hijack_detection_delay_s: first_hijack_delay,
        quality,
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
    round2(100.0 * (hits as f64) / (post.len() as f64))
}

fn pct_mutual(states: &[MutualStatus], target: MutualStatus) -> f64 {
    if states.is_empty() {
        return 0.0;
    }
    let hits = states.iter().filter(|&&s| s == target).count();
    round2(100.0 * (hits as f64) / (states.len() as f64))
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
