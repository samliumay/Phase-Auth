//! Exact 12-D blind LPC-STFT phase feature extraction with public decoy normalization.
//!
//! Matches `phase_auth/src/phase_auth/features.py`:
//! - `[0] gd_corr`: Pearson correlation between 8 ms pulse-aligned residual GD profile and candidate GD
//! - `[1] gd_corr_z`: Decoy z-score of `gd_corr`
//! - `[2] dphase_coh`: Gain in peak-centered STFT unit-phasor coherence after `H^{-1}(z)`
//! - `[3] dphase_coh_z`: Decoy z-score of `dphase_coh`
//! - `[4] dphase_coh_margin`: Margin of `dphase_coh` over max decoy
//! - `[5] dk`: Mean active-frame log-kurtosis gain after `H^{-1}(z)`
//! - `[6] dk_z`: Decoy z-score of `dk`
//! - `[7] dk_margin`: Margin of `dk` over max decoy
//! - `[8] dcrest_z`: Decoy z-score of mean active-frame log-crest-factor gain
//! - `[9] dk_low_z`: Decoy z-score of sub-band `[400, 1200]` Hz log-kurtosis gain
//! - `[10] dk_mid_z`: Decoy z-score of sub-band `[1200, 2200]` Hz log-kurtosis gain
//! - `[11] dk_high_z`: Decoy z-score of sub-band `[2200, 3200]` Hz log-kurtosis gain

use serde::{Deserialize, Serialize};

use crate::config::{CarrierConfig, DetectorConfig};
use crate::dsp::{
    AllPassFilter, FftPlan, SosFilter, active_frame_starts, decoy_filters, hann_window,
    lpc_residual, window_filter,
};
use crate::keys::{CallContext, Direction};

pub const FEATURE_DIM: usize = 12;

pub const FEATURE_NAMES: [&str; FEATURE_DIM] = [
    "gd_corr",
    "gd_corr_z",
    "dphase_coh",
    "dphase_coh_z",
    "dphase_coh_margin",
    "dk",
    "dk_z",
    "dk_margin",
    "dcrest_z",
    "dk_low_z",
    "dk_mid_z",
    "dk_high_z",
];

pub const SUBBANDS_HZ: [(f64, f64); 3] = [(400.0, 1200.0), (1200.0, 2200.0), (2200.0, 3200.0)];

const PULSE_WIN: usize = 128; // 8 ms at 16 kHz (~1 pitch period)
const PULSE_HALF: usize = PULSE_WIN / 2;
const PULSE_FFT: usize = 256;

/// Extracted 12-D candidate phase features for one discrete speech window.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WindowFeatures {
    pub window_index: i64,
    pub voiced_fraction: f64,
    pub active: bool,
    /// Shape `(2 * clock_tolerance + 1, 12)` for offsets `-tol..=+tol` (zeros if inactive).
    pub candidates: Vec<[f64; FEATURE_DIM]>,
}

impl WindowFeatures {
    /// Return the center (`delta = 0`) 12-D feature vector.
    pub fn center_features(&self) -> [f64; FEATURE_DIM] {
        if self.candidates.is_empty() {
            return [0.0; FEATURE_DIM];
        }
        self.candidates[self.candidates.len() / 2]
    }
}

struct ScratchBuffers {
    fft: FftPlan,
    spec: Vec<(f64, f64)>,
    spec_n: Vec<(f64, f64)>,
    e_inv: Vec<f64>,
    sub_buf: Vec<f64>,
    flt_gd: Vec<f64>,
}

impl ScratchBuffers {
    fn new(win_len: usize, n_bins: usize) -> Self {
        Self {
            fft: FftPlan::new(PULSE_FFT),
            spec: vec![(0.0, 0.0); PULSE_FFT],
            spec_n: vec![(0.0, 0.0); PULSE_FFT],
            e_inv: vec![0.0; win_len],
            sub_buf: vec![0.0; win_len],
            flt_gd: vec![0.0; n_bins],
        }
    }
}

struct FilterStats {
    gd_corr: f64,
    dpc: f64,
    dk: f64,
    dc: f64,
    sub_dk: [f64; 3],
}

fn pulse_band_bins(fs: usize, band_low_hz: f64, band_high_hz: f64) -> (Vec<usize>, Vec<f64>) {
    let mut bins = Vec::new();
    let mut freqs = Vec::new();
    let df = (fs as f64) / (PULSE_FFT as f64);
    for k in 0..=(PULSE_FFT / 2) {
        let f = (k as f64) * df;
        if f >= band_low_hz && f <= band_high_hz {
            bins.push(k);
            freqs.push(f);
        }
    }
    (bins, freqs)
}

fn residual_group_delay_profile(
    e: &[f64],
    active_starts: &[usize],
    frame_len: usize,
    band_bins: &[usize],
    win_pulse: &[f64],
    scratch: &mut ScratchBuffers,
) -> Vec<f64> {
    let n_bins = band_bins.len();
    if active_starts.is_empty() || n_bins == 0 {
        return vec![0.0; n_bins];
    }

    let mut num_acc = vec![0.0; n_bins];
    let mut den_acc = vec![0.0; n_bins];
    let mut gd = vec![0.0; n_bins];
    let mut mag2 = vec![0.0; n_bins];
    let k_sm = 32usize;

    for &start in active_starts {
        let frame = &e[start..start + frame_len];
        let mut best_peak = PULSE_HALF;
        let mut best_val = -1.0_f64;
        let mut running: f64 = frame[PULSE_HALF - k_sm / 2..PULSE_HALF + k_sm / 2]
            .iter()
            .map(|&v| v * v)
            .sum();
        for center in PULSE_HALF..(frame_len - PULSE_HALF) {
            if running > best_val {
                best_val = running;
                best_peak = center;
            }
            if center + k_sm / 2 < frame_len {
                let drop = frame[center - k_sm / 2];
                let add = frame[center + k_sm / 2];
                running += add * add - drop * drop;
            }
        }

        scratch.spec.fill((0.0, 0.0));
        scratch.spec_n.fill((0.0, 0.0));
        let seg_off = best_peak - PULSE_HALF;
        for i in 0..PULSE_WIN {
            let v = frame[seg_off + i] * win_pulse[i];
            scratch.spec[i] = (v, 0.0);
            scratch.spec_n[i] = ((i as f64) * v, 0.0);
        }
        scratch.fft.process(&mut scratch.spec, false);
        scratch.fft.process(&mut scratch.spec_n, false);

        let mut m2_sum = 0.0;
        for (j, &bin) in band_bins.iter().enumerate() {
            let (xr, xi) = scratch.spec[bin];
            let (nr, ni) = scratch.spec_n[bin];
            let m2 = xr * xr + xi * xi;
            let raw = (nr * xr + ni * xi) / (m2 + 1e-10);
            gd[j] = raw.clamp(-(PULSE_HALF as f64), (PULSE_WIN + PULSE_HALF) as f64);
            mag2[j] = m2;
            m2_sum += m2;
        }
        let mut gd_weighted = 0.0;
        for j in 0..n_bins {
            gd_weighted += gd[j] * mag2[j];
        }
        let mean_gd = gd_weighted / (m2_sum + 1e-12);

        for j in 0..n_bins {
            num_acc[j] += (gd[j] - mean_gd) * mag2[j];
            den_acc[j] += mag2[j];
        }
    }

    num_acc
        .iter()
        .zip(&den_acc)
        .map(|(&n, &d)| n / (d + 1e-12))
        .collect()
}

fn stft_phase_coherence(
    sig: &[f64],
    active_starts: &[usize],
    frame_len: usize,
    band_bins: &[usize],
    win_pulse: &[f64],
    fft: &FftPlan,
    spec: &mut [(f64, f64)],
) -> f64 {
    if active_starts.is_empty() || band_bins.is_empty() {
        return 0.0;
    }
    let n_b = band_bins.len() as f64;
    let mut total = 0.0;

    for &start in active_starts {
        let frame = &sig[start..start + frame_len];
        let mut best_peak = PULSE_HALF;
        let mut best_abs = -1.0_f64;
        for (idx, &v) in frame[PULSE_HALF..frame_len - PULSE_HALF].iter().enumerate() {
            let a = v.abs();
            if a > best_abs {
                best_abs = a;
                best_peak = PULSE_HALF + idx;
            }
        }

        spec.fill((0.0, 0.0));
        // ifftshift of the 128-sample pulse: right half -> [0..64), left half -> [64..128)
        for i in 0..PULSE_HALF {
            let v_right = frame[best_peak + i] * win_pulse[PULSE_HALF + i];
            let v_left = frame[best_peak - PULSE_HALF + i] * win_pulse[i];
            spec[i] = (v_right, 0.0);
            spec[PULSE_HALF + i] = (v_left, 0.0);
        }
        fft.process(spec, false);

        let mut sum_re = 0.0;
        let mut sum_im = 0.0;
        for &bin in band_bins {
            let (r, im) = spec[bin];
            let mag = r.hypot(im) + 1e-10;
            sum_re += r / mag;
            sum_im += im / mag;
        }
        total += (sum_re / n_b).hypot(sum_im / n_b);
    }

    total / (active_starts.len() as f64)
}

fn frame_log_kurtosis_and_crest(
    sig: &[f64],
    active_starts: &[usize],
    frame_len: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut lk = Vec::with_capacity(active_starts.len());
    let mut lc = Vec::with_capacity(active_starts.len());
    let inv_fl = 1.0 / (frame_len as f64);
    for &start in active_starts {
        let frame = &sig[start..start + frame_len];
        let mut s2 = 0.0;
        let mut s4 = 0.0;
        let mut peak = 0.0_f64;
        for &v in frame {
            let v2 = v * v;
            s2 += v2;
            s4 += v2 * v2;
            peak = peak.max(v.abs());
        }
        let e2 = s2 * inv_fl + 1e-12;
        let e4 = s4 * inv_fl + 1e-24;
        let kurt = e4 / (e2 * e2);
        let crest = (peak + 1e-12) / e2.sqrt();
        lk.push(kurt.ln());
        lc.push(crest.ln());
    }
    (lk, lc)
}

fn mean_log_kurtosis_gain(
    sig: &[f64],
    active_starts: &[usize],
    frame_len: usize,
    base_lk: &[f64],
) -> f64 {
    let inv_fl = 1.0 / (frame_len as f64);
    let mut sum = 0.0;
    for (&start, &b_lk) in active_starts.iter().zip(base_lk) {
        let frame = &sig[start..start + frame_len];
        let mut s2 = 0.0;
        let mut s4 = 0.0;
        for &v in frame {
            let v2 = v * v;
            s2 += v2;
            s4 += v2 * v2;
        }
        let e2 = s2 * inv_fl + 1e-12;
        let e4 = s4 * inv_fl + 1e-24;
        let kurt = e4 / (e2 * e2);
        sum += kurt.ln() - b_lk;
    }
    sum / (active_starts.len() as f64)
}

fn pearson_corr(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let n = a.len() as f64;
    let ma = a.iter().sum::<f64>() / n;
    let mb = b.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut da = 0.0;
    let mut db = 0.0;
    for (&x, &y) in a.iter().zip(b) {
        let dx = x - ma;
        let dy = y - mb;
        num += dx * dy;
        da += dx * dx;
        db += dy * dy;
    }
    let denom = (da * db).sqrt();
    if denom < 1e-12 { 0.0 } else { num / denom }
}

fn zscore_and_margin(target: f64, decoys: &[f64]) -> (f64, f64) {
    let n = decoys.len() as f64;
    let mean = decoys.iter().sum::<f64>() / n;
    let var = decoys.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / n;
    let std = var.sqrt();
    let max_d = decoys.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    ((target - mean) / (std + 1e-6), target - max_d)
}

#[allow(clippy::too_many_arguments)]
fn eval_filter_stats(
    flt: &AllPassFilter,
    e: &[f64],
    active_starts: &[usize],
    frame_len: usize,
    band_bins: &[usize],
    band_freqs: &[f64],
    win_pulse: &[f64],
    gd_profile: &[f64],
    base_pc: f64,
    base_lk: &[f64],
    base_lc: &[f64],
    base_sub_lk: &[Vec<f64>; 3],
    sub_sos: &[SosFilter; 3],
    scratch: &mut ScratchBuffers,
) -> FilterStats {
    for (slot, &f) in scratch.flt_gd.iter_mut().zip(band_freqs) {
        *slot = flt.group_delay_samples(f);
    }
    let gd_corr = pearson_corr(gd_profile, &scratch.flt_gd);

    flt.apply_inverse_into(e, &mut scratch.e_inv);

    let dpc = stft_phase_coherence(
        &scratch.e_inv,
        active_starts,
        frame_len,
        band_bins,
        win_pulse,
        &scratch.fft,
        &mut scratch.spec,
    ) - base_pc;

    let (lk, lc) = frame_log_kurtosis_and_crest(&scratch.e_inv, active_starts, frame_len);
    let n_act = active_starts.len() as f64;
    let dk = lk.iter().zip(base_lk).map(|(&a, &b)| a - b).sum::<f64>() / n_act;
    let dc = lc.iter().zip(base_lc).map(|(&a, &b)| a - b).sum::<f64>() / n_act;

    let mut sub_dk = [0.0; 3];
    for j in 0..3 {
        sub_sos[j].process_into(&scratch.e_inv, &mut scratch.sub_buf);
        sub_dk[j] =
            mean_log_kurtosis_gain(&scratch.sub_buf, active_starts, frame_len, &base_sub_lk[j]);
    }

    FilterStats {
        gd_corr,
        dpc,
        dk,
        dc,
        sub_dk,
    }
}

/// Extract window-by-window 12-D candidate phase features for a received mono speech side.
///
/// Evaluates complete `carrier_cfg.window_samples()` windows (`y.len() / win`). Each active
/// window computes `D` public decoy statistics once and normalizes all clock-tolerance
/// candidates `delta in -tol..=+tol` against the identical decoy baseline.
pub fn extract_signal_features(
    y: &[f64],
    ctx: &CallContext,
    direction: Direction,
    carrier_cfg: &CarrierConfig,
    det_cfg: &DetectorConfig,
    strength_override: Option<f64>,
) -> Result<Vec<WindowFeatures>, String> {
    carrier_cfg.validate()?;
    det_cfg.validate(carrier_cfg.fs)?;

    let fs = carrier_cfg.fs;
    let win = carrier_cfg.window_samples();
    let frame_len = det_cfg.frame_len(fs);
    let hop_len = det_cfg.hop_len(fs);
    if frame_len <= PULSE_WIN {
        return Err(format!(
            "Detector frame_len ({frame_len}) must exceed pulse window ({PULSE_WIN})"
        ));
    }

    let tol = det_cfg.clock_tolerance;
    let n_cands = (2 * tol + 1) as usize;
    let n_windows = y.len() / win;

    let sub_sos: [SosFilter; 3] = [
        SosFilter::butter_bandpass(2, SUBBANDS_HZ[0].0, SUBBANDS_HZ[0].1, fs as f64)?,
        SosFilter::butter_bandpass(2, SUBBANDS_HZ[1].0, SUBBANDS_HZ[1].1, fs as f64)?,
        SosFilter::butter_bandpass(2, SUBBANDS_HZ[2].0, SUBBANDS_HZ[2].1, fs as f64)?,
    ];
    let (band_bins, band_freqs) = pulse_band_bins(fs, det_cfg.band_low_hz, det_cfg.band_high_hz);
    let win_pulse = hann_window(PULSE_WIN);
    let mut scratch = ScratchBuffers::new(win, band_freqs.len());

    let mut results = Vec::with_capacity(n_windows);

    for idx in 0..n_windows {
        let w = ctx.start_window + idx as i64;
        let seg = &y[idx * win..(idx + 1) * win];
        let (mut active_starts, vfrac) =
            active_frame_starts(seg, frame_len, hop_len, det_cfg.active_db);

        if vfrac < det_cfg.min_voiced_fraction || active_starts.len() < 3 {
            results.push(WindowFeatures {
                window_index: w,
                voiced_fraction: vfrac,
                active: false,
                candidates: vec![[0.0; FEATURE_DIM]; n_cands],
            });
            continue;
        }

        let e = lpc_residual(seg, det_cfg.lpc_order, frame_len, hop_len);

        // Optional frame-quality gate matching features.py
        if det_cfg.quality_gate_top_frac < 1.0 && active_starts.len() > 8 {
            let (q_lk, q_lc) = frame_log_kurtosis_and_crest(&e, &active_starts, frame_len);
            let k_keep = ((active_starts.len() as f64) * det_cfg.quality_gate_top_frac)
                .round()
                .max(8.0) as usize;
            let k_keep = k_keep.min(active_starts.len());
            let mut order: Vec<usize> = (0..active_starts.len()).collect();
            order.sort_by(|&a, &b| (q_lk[a] + q_lc[a]).total_cmp(&(q_lk[b] + q_lc[b])));
            let mut keep_idx: Vec<usize> = order[order.len() - k_keep..].to_vec();
            keep_idx.sort_unstable();
            active_starts = keep_idx.into_iter().map(|i| active_starts[i]).collect();
        }

        let gd_profile = residual_group_delay_profile(
            &e,
            &active_starts,
            frame_len,
            &band_bins,
            &win_pulse,
            &mut scratch,
        );
        let base_pc = stft_phase_coherence(
            &e,
            &active_starts,
            frame_len,
            &band_bins,
            &win_pulse,
            &scratch.fft,
            &mut scratch.spec,
        );
        let (base_lk, base_lc) = frame_log_kurtosis_and_crest(&e, &active_starts, frame_len);
        let base_sub_lk: [Vec<f64>; 3] = [
            {
                sub_sos[0].process_into(&e, &mut scratch.sub_buf);
                frame_log_kurtosis_and_crest(&scratch.sub_buf, &active_starts, frame_len).0
            },
            {
                sub_sos[1].process_into(&e, &mut scratch.sub_buf);
                frame_log_kurtosis_and_crest(&scratch.sub_buf, &active_starts, frame_len).0
            },
            {
                sub_sos[2].process_into(&e, &mut scratch.sub_buf);
                frame_log_kurtosis_and_crest(&scratch.sub_buf, &active_starts, frame_len).0
            },
        ];

        // Evaluate window w's D public decoys once and share across -tol..=+tol
        let decoys = decoy_filters(w, det_cfg.decoys, carrier_cfg, strength_override)?;
        let mut d_gd = Vec::with_capacity(decoys.len());
        let mut d_dpc = Vec::with_capacity(decoys.len());
        let mut d_dk = Vec::with_capacity(decoys.len());
        let mut d_dc = Vec::with_capacity(decoys.len());
        let mut d_sub: [Vec<f64>; 3] = [
            Vec::with_capacity(decoys.len()),
            Vec::with_capacity(decoys.len()),
            Vec::with_capacity(decoys.len()),
        ];

        for decoy in &decoys {
            let st = eval_filter_stats(
                decoy,
                &e,
                &active_starts,
                frame_len,
                &band_bins,
                &band_freqs,
                &win_pulse,
                &gd_profile,
                base_pc,
                &base_lk,
                &base_lc,
                &base_sub_lk,
                &sub_sos,
                &mut scratch,
            );
            d_gd.push(st.gd_corr);
            d_dpc.push(st.dpc);
            d_dk.push(st.dk);
            d_dc.push(st.dc);
            for (j, slot) in d_sub.iter_mut().enumerate() {
                slot.push(st.sub_dk[j]);
            }
        }

        let mut cand_rows = Vec::with_capacity(n_cands);
        for delta in -tol..=tol {
            let target = window_filter(ctx, direction, w + delta, carrier_cfg, strength_override)?;
            let st = eval_filter_stats(
                &target,
                &e,
                &active_starts,
                frame_len,
                &band_bins,
                &band_freqs,
                &win_pulse,
                &gd_profile,
                base_pc,
                &base_lk,
                &base_lc,
                &base_sub_lk,
                &sub_sos,
                &mut scratch,
            );

            let (gd_z, _) = zscore_and_margin(st.gd_corr, &d_gd);
            let (dpc_z, dpc_margin) = zscore_and_margin(st.dpc, &d_dpc);
            let (dk_z, dk_margin) = zscore_and_margin(st.dk, &d_dk);
            let (dc_z, _) = zscore_and_margin(st.dc, &d_dc);
            let (sub0_z, _) = zscore_and_margin(st.sub_dk[0], &d_sub[0]);
            let (sub1_z, _) = zscore_and_margin(st.sub_dk[1], &d_sub[1]);
            let (sub2_z, _) = zscore_and_margin(st.sub_dk[2], &d_sub[2]);

            cand_rows.push([
                st.gd_corr, gd_z, st.dpc, dpc_z, dpc_margin, st.dk, dk_z, dk_margin, dc_z, sub0_z,
                sub1_z, sub2_z,
            ]);
        }

        results.push(WindowFeatures {
            window_index: w,
            voiced_fraction: vfrac,
            active: true,
            candidates: cand_rows,
        });
    }

    Ok(results)
}
