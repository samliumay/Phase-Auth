//! Core DSP primitives for Phase-Auth:
//! - Second-order biquad and cascaded SOS filters (including exact 2nd-order Butterworth bandpass
//!   matching `scipy.signal.butter(2, [lo/nyq, hi/nyq], btype='band', output='sos')`)
//! - Blauert-Laws (1978) audibility curve solver and unit-magnitude all-pass cascade
//! - 50 ms causal run-in + 20 ms raised-cosine crossfaded embedding
//! - Precomputed-twiddle radix-2 FFT, Hann windows, Levinson-Durbin LPC-16 whitening, energy VAD
//! - Multi-speaker synthetic glottal-pulse + vocal-tract formant speech generator

use std::f64::consts::PI;

use crate::config::CarrierConfig;
use crate::keys::{CallContext, Direction, KeyedRng, decoy_seed, window_key};

/// Minimal complex number helper for exact Butterworth analog-to-digital pole mapping.
#[derive(Debug, Clone, Copy)]
struct C64 {
    re: f64,
    im: f64,
}

impl C64 {
    const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }

    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }

    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }

    fn scale(self, s: f64) -> Self {
        Self::new(self.re * s, self.im * s)
    }

    fn div(self, o: Self) -> Self {
        let denom = (o.re * o.re + o.im * o.im).max(1e-30);
        Self::new(
            (self.re * o.re + self.im * o.im) / denom,
            (self.im * o.re - self.re * o.im) / denom,
        )
    }

    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    fn sqrt(self) -> Self {
        let r = self.re.hypot(self.im);
        let re = ((r + self.re).max(0.0) * 0.5).sqrt();
        let im_mag = ((r - self.re).max(0.0) * 0.5).sqrt();
        let im = if self.im < 0.0 { -im_mag } else { im_mag };
        Self::new(re, im)
    }
}

/// Second-order causal biquad section:
/// `H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)`.
#[derive(Debug, Clone, Copy)]
pub struct BiquadSection {
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub a1: f64,
    pub a2: f64,
}

impl BiquadSection {
    pub fn allpass(freq_hz: f64, radius: f64, fs: f64) -> Self {
        let theta = 2.0 * PI * freq_hz / fs;
        let a1 = -2.0 * radius * theta.cos();
        let a2 = radius * radius;
        Self {
            b0: a2,
            b1: a1,
            b2: 1.0,
            a1,
            a2,
        }
    }

    pub fn highpass(fc: f64, fs: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * fc / fs;
        let alpha = w0.sin() / (2.0 * q);
        let cos_w0 = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w0) * 0.5) / a0,
            b1: -(1.0 + cos_w0) / a0,
            b2: ((1.0 + cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    pub fn lowpass(fc: f64, fs: f64, q: f64) -> Self {
        let w0 = 2.0 * PI * fc / fs;
        let alpha = w0.sin() / (2.0 * q);
        let cos_w0 = w0.cos();
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w0) * 0.5) / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: ((1.0 - cos_w0) * 0.5) / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    /// Direct Form II Transposed causal filter pass.
    #[inline]
    pub fn process_in_place(&self, buf: &mut [f64]) {
        let mut z1 = 0.0;
        let mut z2 = 0.0;
        let (b0, b1, b2, a1, a2) = (self.b0, self.b1, self.b2, self.a1, self.a2);
        for sample in buf.iter_mut() {
            let x = *sample;
            let y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            *sample = y;
        }
    }

    /// Zero-phase forward-backward filter pass.
    pub fn process_zero_phase(&self, buf: &mut [f64]) {
        self.process_in_place(buf);
        buf.reverse();
        self.process_in_place(buf);
        buf.reverse();
    }

    /// Evaluate complex frequency response `H(e^{j omega})` as `(re, im)`.
    pub fn eval_complex(&self, omega: f64) -> (f64, f64) {
        let c1 = omega.cos();
        let s1 = -omega.sin();
        let c2 = (2.0 * omega).cos();
        let s2 = -(2.0 * omega).sin();

        let num_re = self.b0 + self.b1 * c1 + self.b2 * c2;
        let num_im = self.b1 * s1 + self.b2 * s2;
        let den_re = 1.0 + self.a1 * c1 + self.a2 * c2;
        let den_im = self.a1 * s1 + self.a2 * s2;
        let denom = (den_re * den_re + den_im * den_im).max(1e-24);

        (
            (num_re * den_re + num_im * den_im) / denom,
            (num_im * den_re - num_re * den_im) / denom,
        )
    }
}

/// Cascade of second-order sections (`sosfilt`-equivalent).
#[derive(Debug, Clone)]
pub struct SosFilter {
    pub sections: Vec<BiquadSection>,
}

impl SosFilter {
    pub fn new(sections: Vec<BiquadSection>) -> Self {
        Self { sections }
    }

    /// Design an exact digital Butterworth bandpass filter of prototype order `order`
    /// (total filter order `2 * order`, i.e., `order` biquad SOS sections) via analog
    /// LP-to-BP transform + bilinear transform, matching `scipy.signal.butter(order, [lo/nyq, hi/nyq], btype='band', output='sos')`.
    pub fn butter_bandpass(order: usize, lo_hz: f64, hi_hz: f64, fs: f64) -> Result<Self, String> {
        if order == 0 {
            return Err("Butterworth order must be >= 1".to_string());
        }
        let nyq = 0.5 * fs;
        if !(0.0 < lo_hz && lo_hz < hi_hz && hi_hz < nyq) {
            return Err(format!(
                "Invalid bandpass edges [{lo_hz}, {hi_hz}] for fs={fs} Hz"
            ));
        }

        // Pre-warp edges with fs_analog = 2.0
        let w1 = 2.0 * (PI * lo_hz / fs).tan();
        let w2 = 2.0 * (PI * hi_hz / fs).tan();
        let bw = w2 - w1;
        let w0_sq = w1 * w2;

        // Analog Butterworth lowpass poles: p_k = exp(j * pi * (2k + order + 1) / (2 * order))
        // Take upper-half-plane poles (k = 0 .. order / 2); each generates 2 conjugate BP pairs.
        // If order is odd, the single real pole p = -1 generates 1 BP pair.
        let mut pole_pairs: Vec<(C64, C64)> = Vec::with_capacity(order);
        let half = order / 2;
        for k in 0..half {
            let angle = PI * ((2 * k + order + 1) as f64) / ((2 * order) as f64);
            let p = C64::new(angle.cos(), angle.sin());
            let bp = p.scale(bw);
            let disc = bp.mul(bp).sub(C64::new(4.0 * w0_sq, 0.0)).sqrt();
            let s_plus = bp.add(disc).scale(0.5);
            let s_minus = bp.sub(disc).scale(0.5);
            pole_pairs.push((s_plus, s_plus.conj()));
            pole_pairs.push((s_minus, s_minus.conj()));
        }
        if order % 2 == 1 {
            let bp = C64::new(-bw, 0.0);
            let disc = bp.mul(bp).sub(C64::new(4.0 * w0_sq, 0.0)).sqrt();
            let s_plus = bp.add(disc).scale(0.5);
            let s_minus = bp.sub(disc).scale(0.5);
            pole_pairs.push((s_plus, s_minus));
        }

        // Bilinear map s = 2*(z - 1)/(z + 1) -> z_p = (2 + s)/(2 - s).
        // Each BP pole pair pairs with zeros at z = +1 and z = -1 -> (1 - z^-2),
        // with per-section gain (2 * bw) / Re((2 - s_a) * (2 - s_b)).
        let two = C64::new(2.0, 0.0);
        let mut sections = Vec::with_capacity(pole_pairs.len());
        for (sa, sb) in pole_pairs {
            let za = two.add(sa).div(two.sub(sa));
            let zb = two.add(sb).div(two.sub(sb));
            let a1 = -(za.add(zb)).re;
            let a2 = (za.mul(zb)).re;
            let den_gain = two.sub(sa).mul(two.sub(sb)).re;
            let gain = (2.0 * bw) / den_gain;
            sections.push(BiquadSection {
                b0: gain,
                b1: 0.0,
                b2: -gain,
                a1,
                a2,
            });
        }

        Ok(Self { sections })
    }

    pub fn process_in_place(&self, buf: &mut [f64]) {
        for sec in &self.sections {
            sec.process_in_place(buf);
        }
    }

    pub fn process(&self, x: &[f64]) -> Vec<f64> {
        let mut out = x.to_vec();
        self.process_in_place(&mut out);
        out
    }

    pub fn process_into(&self, x: &[f64], dst: &mut [f64]) {
        debug_assert_eq!(x.len(), dst.len());
        dst.copy_from_slice(x);
        self.process_in_place(dst);
    }

    /// Evaluate magnitude and phase `(mag, phase_rad)` at `freq_hz` for sample rate `fs`.
    pub fn frequency_response(&self, freq_hz: f64, fs: f64) -> (f64, f64) {
        let omega = 2.0 * PI * freq_hz / fs;
        let mut re = 1.0;
        let mut im = 0.0;
        for sec in &self.sections {
            let (sr, si) = sec.eval_complex(omega);
            let nr = re * sr - im * si;
            let ni = re * si + im * sr;
            re = nr;
            im = ni;
        }
        (re.hypot(im), im.atan2(re))
    }
}

/// Cascade of `P` second-order causal all-pass sections with exact unit magnitude response.
#[derive(Debug, Clone)]
pub struct AllPassFilter {
    pub freqs_hz: Vec<f64>,
    pub radii: Vec<f64>,
    pub sections: Vec<BiquadSection>,
    pub fs: f64,
}

impl AllPassFilter {
    pub fn new(freqs_hz: Vec<f64>, radii: Vec<f64>, fs: f64) -> Result<Self, String> {
        if freqs_hz.is_empty() {
            return Err("AllPassFilter requires at least one section".to_string());
        }
        if freqs_hz.len() != radii.len() {
            return Err(format!(
                "AllPassFilter freqs_hz ({}) and radii ({}) length mismatch",
                freqs_hz.len(),
                radii.len()
            ));
        }
        if !fs.is_finite() || fs <= 0.0 {
            return Err(format!("AllPassFilter fs must be positive, got {fs}"));
        }
        let mut sections = Vec::with_capacity(freqs_hz.len());
        for (&f, &r) in freqs_hz.iter().zip(&radii) {
            if !(0.0 < f && f < 0.5 * fs) {
                return Err(format!(
                    "Pole frequency {f} Hz must lie strictly inside (0, {}) Hz",
                    0.5 * fs
                ));
            }
            if !(0.0..1.0).contains(&r) {
                return Err(format!("Pole radius {r} must lie in [0, 1)"));
            }
            sections.push(BiquadSection::allpass(f, r, fs));
        }
        Ok(Self {
            freqs_hz,
            radii,
            sections,
            fs,
        })
    }

    /// Apply causal cascade `H(z)`.
    pub fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut buf = x.to_vec();
        for sec in &self.sections {
            sec.process_in_place(&mut buf);
        }
        buf
    }

    /// Apply exact anti-causal inverse `H^{-1}(z) = H(z^{-1})` via time reversal.
    pub fn apply_inverse(&self, x: &[f64]) -> Vec<f64> {
        let mut buf: Vec<f64> = x.iter().rev().copied().collect();
        for sec in &self.sections {
            sec.process_in_place(&mut buf);
        }
        buf.reverse();
        buf
    }

    /// Apply inverse into a pre-allocated destination slice (zero allocation).
    pub fn apply_inverse_into(&self, x: &[f64], dst: &mut [f64]) {
        debug_assert_eq!(x.len(), dst.len());
        for (slot, &val) in dst.iter_mut().zip(x.iter().rev()) {
            *slot = val;
        }
        for sec in &self.sections {
            sec.process_in_place(dst);
        }
        dst.reverse();
    }

    /// Evaluate `(magnitude, phase_rad)` at `freq_hz`.
    pub fn frequency_response(&self, freq_hz: f64) -> (f64, f64) {
        let omega = 2.0 * PI * freq_hz / self.fs;
        let mut re = 1.0;
        let mut im = 0.0;
        for sec in &self.sections {
            let (sr, si) = sec.eval_complex(omega);
            let next_re = re * sr - im * si;
            let next_im = re * si + im * sr;
            re = next_re;
            im = next_im;
        }
        (re.hypot(im), im.atan2(re))
    }

    /// Exact analytic total cascade group delay in samples at `freq_hz`.
    pub fn group_delay_samples(&self, freq_hz: f64) -> f64 {
        let w = 2.0 * PI * freq_hz / self.fs;
        let mut total = 0.0;
        for (&f, &r) in self.freqs_hz.iter().zip(&self.radii) {
            let th = 2.0 * PI * f / self.fs;
            let r2 = r * r;
            let one_minus_r2 = 1.0 - r2;
            let d1 = (1.0 + r2 - 2.0 * r * (w - th).cos()).max(1e-12);
            let d2 = (1.0 + r2 - 2.0 * r * (w + th).cos()).max(1e-12);
            total += one_minus_r2 / d1 + one_minus_r2 / d2;
        }
        total
    }

    /// Exact analytic total cascade group delay in milliseconds at `freq_hz`.
    pub fn group_delay_ms(&self, freq_hz: f64) -> f64 {
        1000.0 * self.group_delay_samples(freq_hz) / self.fs
    }
}

/// Piecewise-linear log-frequency interpolation of the Blauert-Laws (1978) audibility curve.
pub fn blauert_threshold_ms(freq_hz: f64, cfg: &CarrierConfig) -> f64 {
    let freqs = &cfg.threshold_freqs_hz;
    let vals = &cfg.threshold_ms;
    if freqs.is_empty() || vals.is_empty() {
        return 1.5;
    }
    let lf = freq_hz.max(1.0).ln();
    let first_lf = freqs[0].ln();
    if lf <= first_lf {
        return vals[0];
    }
    let last = freqs.len().min(vals.len()) - 1;
    let last_lf = freqs[last].ln();
    if lf >= last_lf {
        return vals[last];
    }
    for i in 0..last {
        let x0 = freqs[i].ln();
        let x1 = freqs[i + 1].ln();
        if lf >= x0 && lf <= x1 {
            let t = (lf - x0) / (x1 - x0);
            return vals[i] + t * (vals[i + 1] - vals[i]);
        }
    }
    vals[last]
}

fn section_gd_at_pole(theta: f64, r: f64) -> f64 {
    let t1 = (1.0 + r) / (1.0 - r).max(1e-9);
    let denom2 = (1.0 + r * r - 2.0 * r * (2.0 * theta).cos()).max(1e-9);
    let t2 = (1.0 - r * r) / denom2;
    t1 + t2
}

/// Solve pole radius `r` via 40-step bisection to hit `target_ms` peak group delay at `freq_hz`.
pub fn radius_for_group_delay(freq_hz: f64, target_ms: f64, fs: f64, max_r: f64) -> f64 {
    let theta = 2.0 * PI * freq_hz / fs;
    let target_samples = target_ms * fs / 1000.0;
    if target_samples <= section_gd_at_pole(theta, 0.05) {
        return 0.05;
    }
    if target_samples >= section_gd_at_pole(theta, max_r) {
        return max_r;
    }
    let mut lo = 0.05;
    let mut hi = max_r;
    for _ in 0..40 {
        let mid = 0.5 * (lo + hi);
        if section_gd_at_pole(theta, mid) < target_samples {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn draw_spaced_freqs(rng: &mut KeyedRng, cfg: &CarrierConfig) -> Vec<f64> {
    let p = cfg.sections;
    let span = (cfg.f_high_hz - cfg.f_low_hz) - ((p - 1) as f64) * cfg.min_spacing_hz;
    let mut u: Vec<f64> = (0..p).map(|_| rng.uniform(0.0, span)).collect();
    u.sort_by(f64::total_cmp);
    u.into_iter()
        .enumerate()
        .map(|(i, val)| cfg.f_low_hz + val + (i as f64) * cfg.min_spacing_hz)
        .collect()
}

/// Sample a `P`-section Blauert-Laws-capped all-pass filter from `rng`.
pub fn filter_from_rng(
    rng: &mut KeyedRng,
    cfg: &CarrierConfig,
    strength_override: Option<f64>,
) -> Result<AllPassFilter, String> {
    let strength = strength_override.unwrap_or(cfg.strength);
    let fs = cfg.fs as f64;
    let freqs = draw_spaced_freqs(rng, cfg);
    let radii = freqs
        .iter()
        .map(|&f| {
            radius_for_group_delay(
                f,
                blauert_threshold_ms(f, cfg) * strength,
                fs,
                cfg.max_pole_radius,
            )
        })
        .collect();
    AllPassFilter::new(freqs, radii, fs)
}

/// Derive the secret keyed all-pass filter for window `w` and stream `direction`.
pub fn window_filter(
    ctx: &CallContext,
    direction: Direction,
    w: i64,
    cfg: &CarrierConfig,
    strength_override: Option<f64>,
) -> Result<AllPassFilter, String> {
    let wkey = window_key(ctx, direction, w);
    let mut rng = KeyedRng::from_seed(wkey);
    filter_from_rng(&mut rng, cfg, strength_override)
}

/// Derive `n_decoys` deterministic public decoy filters for window `w` (key-independent).
pub fn decoy_filters(
    w: i64,
    n_decoys: usize,
    cfg: &CarrierConfig,
    strength_override: Option<f64>,
) -> Result<Vec<AllPassFilter>, String> {
    let mut rng = KeyedRng::from_seed(decoy_seed(w));
    let mut out = Vec::with_capacity(n_decoys);
    for _ in 0..n_decoys {
        out.push(filter_from_rng(&mut rng, cfg, strength_override)?);
    }
    Ok(out)
}

/// Embed time-varying keyed all-pass phase patterns into mono speech `x`.
/// Uses `cfg.margin_samples()` causal run-in (50 ms) and `cfg.crossfade_samples()`
/// raised-cosine crossfade (20 ms) across `cfg.window_samples()` (1.0 s) windows.
pub fn embed_signal(
    x: &[f64],
    ctx: &CallContext,
    direction: Direction,
    cfg: &CarrierConfig,
    strength_override: Option<f64>,
) -> Result<Vec<f64>, String> {
    cfg.validate()?;
    let n_samples = x.len();
    if n_samples == 0 {
        return Ok(Vec::new());
    }
    let win = cfg.window_samples();
    let xf = cfg.crossfade_samples();
    let margin = cfg.margin_samples();
    let n_windows = n_samples.div_ceil(win);
    let mut out = vec![0.0; n_samples];

    let fade_in: Vec<f64> = (0..xf)
        .map(|i| 0.5 * (1.0 - (PI * (i as f64) / (xf.max(1) as f64)).cos()))
        .collect();
    let fade_out: Vec<f64> = fade_in.iter().map(|&v| 1.0 - v).collect();

    let mut prev_tail: Option<Vec<f64>> = None;
    for idx in 0..n_windows {
        let w = ctx.start_window + idx as i64;
        let flt = window_filter(ctx, direction, w, cfg, strength_override)?;

        let start = idx * win;
        let end = ((idx + 1) * win).min(n_samples);
        let seg_start = start.saturating_sub(margin);
        let seg_end = (end + xf).min(n_samples);

        let filtered = flt.apply(&x[seg_start..seg_end]);
        let lead = start - seg_start;
        let body_len = end - start;
        let body = &filtered[lead..lead + body_len];
        out[start..end].copy_from_slice(body);

        if let Some(ref tail) = prev_tail
            && xf > 0
        {
            let k = xf.min(tail.len()).min(body_len);
            for i in 0..k {
                out[start + i] = tail[i] * fade_out[i] + body[i] * fade_in[i];
            }
        }

        let tail_start = lead + body_len;
        let tail_end = (tail_start + xf).min(filtered.len());
        prev_tail = if tail_end > tail_start {
            Some(filtered[tail_start..tail_end].to_vec())
        } else {
            None
        };
    }
    Ok(out)
}

// ---------- Precomputed Radix-2 FFT & Windowing ----------

/// Symmetric Hann window matching `numpy.hanning(len)`.
pub fn hann_window(len: usize) -> Vec<f64> {
    if len <= 1 {
        return vec![1.0; len];
    }
    let denom = (len - 1) as f64;
    (0..len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f64) / denom).cos()))
        .collect()
}

/// Precomputed bit-reversal and twiddle plan for fast repeated power-of-two FFTs.
#[derive(Debug, Clone)]
pub struct FftPlan {
    n: usize,
    bit_rev: Vec<usize>,
    twiddles_fwd: Vec<(f64, f64)>,
    twiddles_inv: Vec<(f64, f64)>,
}

impl FftPlan {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two(), "FFT size must be a power of two");
        let mut bit_rev = vec![0usize; n];
        let mut j = 0usize;
        for slot in &mut bit_rev {
            *slot = j;
            let mut bit = n >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
        }

        // Store stage twiddles compactly: for stage len = 2, 4, ..., n, half = len/2 entries.
        let mut twiddles_fwd = Vec::with_capacity(n);
        let mut twiddles_inv = Vec::with_capacity(n);
        let mut len = 2usize;
        while len <= n {
            let half = len >> 1;
            let step = 2.0 * PI / (len as f64);
            for k in 0..half {
                let ang = step * (k as f64);
                let (s, c) = ang.sin_cos();
                twiddles_fwd.push((c, -s));
                twiddles_inv.push((c, s));
            }
            len <<= 1;
        }
        Self {
            n,
            bit_rev,
            twiddles_fwd,
            twiddles_inv,
        }
    }

    pub fn process(&self, buf: &mut [(f64, f64)], inverse: bool) {
        debug_assert_eq!(buf.len(), self.n);
        let n = self.n;
        if n <= 1 {
            return;
        }
        for i in 0..n {
            let j = self.bit_rev[i];
            if i < j {
                buf.swap(i, j);
            }
        }
        let twiddles = if inverse {
            &self.twiddles_inv
        } else {
            &self.twiddles_fwd
        };
        let mut tw_offset = 0usize;
        let mut len = 2usize;
        while len <= n {
            let half = len >> 1;
            let stage_tw = &twiddles[tw_offset..tw_offset + half];
            for start in (0..n).step_by(len) {
                for k in 0..half {
                    let u = buf[start + k];
                    let v_raw = buf[start + k + half];
                    let (wr, wi) = stage_tw[k];
                    let vr = wr * v_raw.0 - wi * v_raw.1;
                    let vi = wr * v_raw.1 + wi * v_raw.0;
                    buf[start + k] = (u.0 + vr, u.1 + vi);
                    buf[start + k + half] = (u.0 - vr, u.1 - vi);
                }
            }
            tw_offset += half;
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0 / (n as f64);
            for v in buf.iter_mut() {
                v.0 *= inv_n;
                v.1 *= inv_n;
            }
        }
    }
}

/// One-shot in-place radix-2 Cooley-Tukey FFT (`inverse = true` divides by `N`).
pub fn fft_in_place(buf: &mut [(f64, f64)], inverse: bool) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    if n <= 1 {
        return;
    }

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = sign * 2.0 * PI / (len as f64);
        let wlen = (angle.cos(), angle.sin());
        for start in (0..n).step_by(len) {
            let mut w = (1.0, 0.0);
            for k in 0..half {
                let u = buf[start + k];
                let v_raw = buf[start + k + half];
                let v = (w.0 * v_raw.0 - w.1 * v_raw.1, w.0 * v_raw.1 + w.1 * v_raw.0);
                buf[start + k] = (u.0 + v.0, u.1 + v.1);
                buf[start + k + half] = (u.0 - v.0, u.1 - v.1);
                w = (w.0 * wlen.0 - w.1 * wlen.1, w.0 * wlen.1 + w.1 * wlen.0);
            }
        }
        len <<= 1;
    }

    if inverse {
        let inv_n = 1.0 / (n as f64);
        for val in buf.iter_mut() {
            val.0 *= inv_n;
            val.1 *= inv_n;
        }
    }
}

/// Linear-interpolated quantile matching `numpy.quantile(sorted, q)` (expects sorted non-empty slice).
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    debug_assert!(!sorted.is_empty());
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

// ---------- LPC-16 Whitening & Energy VAD ----------

/// Solve order-`order` Toeplitz Yule-Walker equations via Levinson-Durbin recursion.
/// Returns FIR whitening coefficients `[1.0, a_1, ..., a_order]`.
pub fn levinson_durbin(r: &[f64], order: usize) -> Vec<f64> {
    let mut a = vec![0.0; order + 1];
    a[0] = 1.0;
    if r.len() <= order || r[0] < 1e-12 || !r[0].is_finite() {
        return a;
    }
    let mut err = r[0];
    let mut prev = vec![0.0; order + 1];
    for i in 1..=order {
        let mut acc = r[i];
        for j in 1..i {
            acc += a[j] * r[i - j];
        }
        if err.abs() < 1e-12 || !acc.is_finite() {
            break;
        }
        let k = (-acc / err).clamp(-0.999, 0.999);
        prev[..=i].copy_from_slice(&a[..=i]);
        a[i] = k;
        for j in 1..i {
            a[j] = prev[j] + k * prev[i - j];
        }
        err *= 1.0 - k * k;
    }
    a
}

/// Compute continuous order-`order` LPC excitation residual via 50%-overlap Hann overlap-add.
/// Applies `1e-5 * r[0]` Tikhonov diagonal loading matching `features.py::lpc_residual`.
pub fn lpc_residual(x: &[f64], order: usize, frame_len: usize, hop_len: usize) -> Vec<f64> {
    let n = x.len();
    if n < frame_len || order == 0 || frame_len <= order || hop_len == 0 {
        return x.to_vec();
    }
    let win = hann_window(frame_len);
    let win2: Vec<f64> = win.iter().map(|&w| w * w).collect();
    let n_frames = 1 + (n - frame_len) / hop_len;
    let mut out = vec![0.0; n];
    let mut norm = vec![0.0; n];
    let mut wseg = vec![0.0; frame_len];
    let mut r = vec![0.0; order + 1];

    for f in 0..n_frames {
        let s = f * hop_len;
        let seg = &x[s..s + frame_len];
        for i in 0..frame_len {
            wseg[i] = seg[i] * win[i];
        }
        for lag in 0..=order {
            let mut sum = 0.0;
            let len = frame_len - lag;
            let a = &wseg[..len];
            let b = &wseg[lag..];
            for i in 0..len {
                sum += a[i] * b[i];
            }
            r[lag] = sum;
        }
        if r[0] < 1e-12 || !r.iter().all(|v| v.is_finite()) {
            for i in 0..frame_len {
                out[s + i] += seg[i] * win[i];
                norm[s + i] += win2[i];
            }
            continue;
        }
        r[0] *= 1.0 + 1e-5;
        let a = levinson_durbin(&r, order);

        for i in 0..frame_len {
            let mut res = seg[i];
            let max_k = i.min(order);
            for k in 1..=max_k {
                res += a[k] * seg[i - k];
            }
            out[s + i] += res * win[i];
            norm[s + i] += win2[i];
        }
    }

    for i in 0..n {
        if norm[i] > 1e-8 {
            out[i] /= norm[i];
        }
    }
    out
}

/// Energy VAD: select frame start offsets within `active_db` of the 95th-percentile frame energy.
/// Returns `(active_frame_starts, voiced_fraction)`.
pub fn active_frame_starts(
    x: &[f64],
    frame_len: usize,
    hop_len: usize,
    active_db: f64,
) -> (Vec<usize>, f64) {
    if x.len() < frame_len || frame_len == 0 || hop_len == 0 {
        return (Vec::new(), 0.0);
    }
    let n_frames = 1 + (x.len() - frame_len) / hop_len;
    let inv_fl = 1.0 / (frame_len as f64);
    let mut energies = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let s = f * hop_len;
        let e = x[s..s + frame_len].iter().map(|&v| v * v).sum::<f64>() * inv_fl;
        energies.push(e);
    }
    let mut sorted = energies.clone();
    sorted.sort_by(f64::total_cmp);
    let peak = quantile_sorted(&sorted, 0.95);
    if peak < 1e-10 || !peak.is_finite() {
        return (Vec::new(), 0.0);
    }
    let thresh = peak * 10.0_f64.powf(-active_db / 10.0);
    let starts: Vec<usize> = energies
        .iter()
        .enumerate()
        .filter_map(|(f, &e)| if e >= thresh { Some(f * hop_len) } else { None })
        .collect();
    let vfrac = (starts.len() as f64) / (n_frames as f64);
    (starts, vfrac)
}

// ---------- Synthetic Multi-Speaker Formant Speech Generator ----------

/// Remove DC offset and scale waveform peak to `target`.
pub fn normalize_peak(x: &mut [f64], target: f64) {
    if x.is_empty() {
        return;
    }
    let mean = x.iter().sum::<f64>() / (x.len() as f64);
    for v in x.iter_mut() {
        *v -= mean;
    }
    let peak = x.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    if peak > 1e-9 {
        let scale = target / peak;
        for v in x.iter_mut() {
            *v *= scale;
        }
    }
}

/// Fit an audio clip to `target_samples` by trimming or raised-cosine crossfade looping.
pub fn fit_duration(x: &[f64], target_samples: usize, crossfade_samples: usize) -> Vec<f64> {
    if x.is_empty() || target_samples == 0 {
        return vec![0.0; target_samples];
    }
    if x.len() >= target_samples {
        return x[..target_samples].to_vec();
    }
    let xf = crossfade_samples.min(x.len() / 4);
    let mut out = x.to_vec();
    while out.len() < target_samples {
        if xf > 0 && out.len() >= xf {
            let tail_start = out.len() - xf;
            for i in 0..xf {
                let fade = 0.5 * (1.0 - (PI * (i as f64) / (xf as f64)).cos());
                out[tail_start + i] = out[tail_start + i] * (1.0 - fade) + x[i] * fade;
            }
            out.extend_from_slice(&x[xf..]);
        } else {
            out.extend_from_slice(x);
        }
    }
    out.truncate(target_samples);
    out
}

/// Synthesize realistic voiced formant speech at `fs` Hz using a glottal pulse excitation
/// train passed through 3 time-varying vocal-tract formant resonators.
pub fn synthesize_speech(
    duration_s: usize,
    fs: usize,
    base_f0_hz: f64,
    seed_tag: &str,
) -> Vec<f64> {
    let mut rng = KeyedRng::from_tag(seed_tag);
    synthesize_speech_with_rng(duration_s, fs, base_f0_hz, 1.0, 3.1, &mut rng)
}

/// Synthesize diverse multi-speaker speech parameterized by `(speaker_id, side_idx, seed)`.
/// Varies fundamental pitch (95–245 Hz), vocal-tract formant scaling (0.85–1.20),
/// syllable cadence (2.4–4.6 Hz), and natural inter-word pauses.
pub fn synthesize_speaker_speech(
    duration_s: usize,
    fs: usize,
    speaker_id: usize,
    side_idx: usize,
    seed: u64,
) -> Vec<f64> {
    let mut spk_rng = KeyedRng::from_tag(&format!("speaker-profile|{seed}|{speaker_id}"));
    let base_f0 = spk_rng.uniform(95.0, 245.0);
    let vtl_scale = spk_rng.uniform(0.86, 1.18);
    let syll_rate = spk_rng.uniform(2.4, 4.6);

    let mut utt_rng = KeyedRng::from_tag(&format!("speaker-utt|{seed}|{speaker_id}|{side_idx}"));
    synthesize_speech_with_rng(duration_s, fs, base_f0, vtl_scale, syll_rate, &mut utt_rng)
}

fn synthesize_speech_with_rng(
    duration_s: usize,
    fs: usize,
    base_f0_hz: f64,
    vtl_scale: f64,
    syll_rate_hz: f64,
    rng: &mut KeyedRng,
) -> Vec<f64> {
    let n = duration_s * fs;
    if n == 0 {
        return Vec::new();
    }
    let fs_f = fs as f64;
    let ph1 = rng.uniform(0.0, 2.0 * PI);
    let ph2 = rng.uniform(0.0, 2.0 * PI);
    let ph3 = rng.uniform(0.0, 2.0 * PI);
    let asp_level = rng.uniform(0.008, 0.020);
    let f0_depth = rng.uniform(0.06, 0.14);

    let mut excitation = vec![0.0; n];
    let mut phase = rng.next_f64();
    for (i, slot) in excitation.iter_mut().enumerate() {
        let t = (i as f64) / fs_f;
        let f0 = base_f0_hz
            * (1.0
                + f0_depth * (2.0 * PI * 0.45 * t + ph1).sin()
                + 0.03 * (2.0 * PI * 1.9 * t + ph2).sin());
        let prev_phase = phase;
        phase += f0 / fs_f;
        let mut g = asp_level * rng.next_normal();
        if phase >= 1.0 {
            phase -= 1.0;
            g += 1.0;
        } else if prev_phase < 0.08 {
            g -= 0.18 * (PI * prev_phase / 0.08).sin();
        }
        let syll = 0.30
            + 0.70
                * (0.5 + 0.5 * (2.0 * PI * syll_rate_hz * t + ph3).sin()).powf(0.55)
                * (0.70 + 0.30 * (2.0 * PI * 0.7 * t + ph1).cos());
        *slot = g * syll;
    }

    let update_hop = (fs / 100).max(1); // 10 ms formant trajectory updates
    let mut out = vec![0.0; n];
    let mut y_prev = [(0.0_f64, 0.0_f64); 3];
    let mut coeffs = [(0.0_f64, 0.0_f64, 1.0_f64); 3];
    let pitch_scale = ((base_f0_hz / 145.0).clamp(0.85, 1.25)) * vtl_scale;

    for i in 0..n {
        if i % update_hop == 0 {
            let t = (i as f64) / fs_f;
            let f1 = ((540.0 + 170.0 * (2.0 * PI * 0.65 * t + ph1).sin()) * pitch_scale)
                .clamp(280.0, 950.0);
            let f2 = ((1450.0 + 420.0 * (2.0 * PI * 0.42 * t + ph2).sin()) * pitch_scale.sqrt())
                .clamp(900.0, 2500.0);
            let f3 = ((2550.0 + 260.0 * (2.0 * PI * 0.29 * t + ph3).cos()) * vtl_scale.sqrt())
                .clamp(2000.0, 3600.0);
            let formants = [(f1, 90.0), (f2, 130.0), (f3, 180.0)];
            for (k, &(fk, bw)) in formants.iter().enumerate() {
                let r = (-PI * bw / fs_f).exp();
                let w = 2.0 * PI * fk / fs_f;
                let a1 = -2.0 * r * w.cos();
                let a2 = r * r;
                let gain = (1.0 - r) * (1.0 + r * r - 2.0 * r * w.cos()).sqrt() * 0.65;
                coeffs[k] = (a1, a2, gain.max(0.05));
            }
        }
        let mut s = excitation[i];
        for k in 0..3 {
            let (a1, a2, gain) = coeffs[k];
            let (y1, y2) = y_prev[k];
            let y = gain * s - a1 * y1 - a2 * y2;
            y_prev[k] = (y, y1);
            s = y;
        }
        out[i] = s;
    }

    normalize_peak(&mut out, 0.72);
    out
}
