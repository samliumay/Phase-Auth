//! Pure-Rust Phase-Auth DSP engine:
//! - Canonical HMAC-SHA256 window key schedule (`A->B` / `B->A`, call counters, window index)
//! - Blauert-Laws (1978) group-delay curve solver and 3-section unit-magnitude all-pass cascade
//! - Synthetic glottal-pulse + vocal-tract formant speech carrier and PCM/Float WAV parser
//! - Simulated voice channels (Opus, AMR-NB, GSM, AWGN, synthetic RIR) and A1–A5 attacks
//! - Blind order-16 Levinson-Durbin LPC whitening and 8 ms pulse-aligned STFT phase verifier
//!   normalized against `D = 8` public decoys across `{w-1, w, w+1}` clock tolerance.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

type HmacSha256 = Hmac<Sha256>;

pub const SAMPLE_RATE: usize = 16_000;
pub const WINDOW_SAMPLES: usize = SAMPLE_RATE; // 1.0 s windows
pub const CROSSFADE_SAMPLES: usize = 320; // 20 ms raised-cosine crossfade
pub const MARGIN_SAMPLES: usize = 800; // 50 ms causal filter run-in
pub const NUM_SECTIONS: usize = 3;
pub const F_LOW_HZ: f64 = 400.0;
pub const F_HIGH_HZ: f64 = 3200.0;
pub const MIN_SPACING_HZ: f64 = 350.0;
pub const MAX_POLE_RADIUS: f64 = 0.985;

pub const LPC_ORDER: usize = 16;
pub const FRAME_LEN: usize = 512; // 32 ms at 16 kHz
pub const HOP_LEN: usize = 256; // 16 ms at 16 kHz
pub const BAND_LOW_HZ: f64 = 250.0;
pub const BAND_HIGH_HZ: f64 = 3500.0;
pub const NUM_DECOYS: usize = 8;
pub const CLOCK_TOLERANCE: i64 = 1;
pub const MIN_VOICED_FRACTION: f64 = 0.25;
pub const ACTIVE_DB: f64 = 30.0;

pub const DEFAULT_SECRET_KEY: &str = "phase-auth-shared-secret-2026";
pub const DEFAULT_N_X: u64 = 42;
pub const DEFAULT_N_Y: u64 = 77;
pub const DEFAULT_START_WINDOW: i64 = 1_500_000;

pub const MAX_WAV_BYTES: usize = 16 * 1024 * 1024; // 16 MiB raw WAV cap
pub const MAX_WAV_BASE64_LEN: usize = MAX_WAV_BYTES.div_ceil(3) * 4 + 4;
pub const MIN_WAV_SAMPLE_RATE: u32 = 4_000;
pub const MAX_WAV_SAMPLE_RATE: u32 = 192_000;
pub const MAX_WAV_CHANNELS: usize = 8;
pub const MAX_WAV_DURATION_S: usize = 60;
pub const MAX_RESAMPLED_SAMPLES: usize = MAX_WAV_DURATION_S * SAMPLE_RATE;

const BLAUERT_FREQS_HZ: [f64; 5] = [500.0, 1000.0, 2000.0, 4000.0, 8000.0];
const BLAUERT_MS: [f64; 5] = [3.2, 2.1, 0.9, 1.3, 1.9];

const SUBBANDS_HZ: [(f64, f64); 3] = [(400.0, 1200.0), (1200.0, 2200.0), (2200.0, 3200.0)];

const PULSE_WIN: usize = 128; // 8 ms (~1 pitch period)
const PULSE_HALF: usize = PULSE_WIN / 2;
const PULSE_FFT: usize = 256;

/// Directed audio stream inside a two-way voice call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Direction {
    AToB,
    BToA,
}

impl Direction {
    pub fn as_bytes(self) -> &'static [u8] {
        match self {
            Self::AToB => b"A->B",
            Self::BToA => b"B->A",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::AToB => "A->B",
            Self::BToA => "B->A",
        }
    }
}

/// Simulated channel presets mirroring Phase-Auth's telephony/VoIP evaluation suite.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelPreset {
    Clean,
    Opus16k,
    Opus32k,
    Amr12k2,
    NoiseWhite20,
    NoiseWhite10,
    Reverb03,
    Gsm,
}

impl ChannelPreset {
    pub fn label(self) -> &'static str {
        match self {
            Self::Clean => "Clean (No Codec)",
            Self::Opus16k => "Opus 16 kbps (VoIP)",
            Self::Opus32k => "Opus 32 kbps (HD VoIP)",
            Self::Amr12k2 => "AMR-NB 12.2 kbps (Cellular)",
            Self::NoiseWhite20 => "White Noise (20 dB SNR)",
            Self::NoiseWhite10 => "White Noise (10 dB SNR)",
            Self::Reverb03 => "Room Reverb (RT60 0.3 s)",
            Self::Gsm => "GSM-FR 13 kbps (Legacy 2G)",
        }
    }
}

/// Threat scenarios covering clean mutual auth plus Phase-Auth's A1–A5 attack families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AttackScenario {
    Clean,
    A1Unmarked,
    A1WrongKey,
    A2Replay,
    A3Reflection,
    A4RandomDispersion,
    A5PhaseStrip,
    MidCallHijack,
}

impl AttackScenario {
    pub fn label(self) -> &'static str {
        match self {
            Self::Clean => "Clean — Both Genuine (Mutual Auth)",
            Self::A1Unmarked => "A1 — Unmarked / Spoofed TTS Voice",
            Self::A1WrongKey => "A1 — Wrong Session Key Impersonator",
            Self::A2Replay => "A2 — Stale Window Replay (w - 3)",
            Self::A3Reflection => "A3 — MITM Reflection (A->B Echoed)",
            Self::A4RandomDispersion => "A4 — Unkeyed Strong All-Pass Dispersion",
            Self::A5PhaseStrip => "A5 — Griffin-Lim Phase Strip",
            Self::MidCallHijack => "Mid-Call Hijack (Splice at Midpoint)",
        }
    }
}

/// Shared cryptographic call context held by both endpoints.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CallContext {
    pub key: [u8; 32],
    pub n_x: u64,
    pub n_y: u64,
    pub start_window: i64,
}

impl CallContext {
    pub fn from_passphrase(passphrase: &str, n_x: u64, n_y: u64, start_window: i64) -> Self {
        Self {
            key: derive_secret_key(passphrase),
            n_x,
            n_y,
            start_window,
        }
    }
}

/// Hash a passphrase string with SHA-256 to obtain a 256-bit call secret.
pub fn derive_secret_key(passphrase: &str) -> [u8; 32] {
    let trimmed = passphrase.trim();
    let effective = if trimmed.is_empty() {
        DEFAULT_SECRET_KEY
    } else {
        trimmed
    };
    let digest = Sha256::digest(effective.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// First 16 hex characters of a 32-byte key for UI telemetry.
pub fn key_fingerprint(key: &[u8; 32]) -> String {
    let mut s = String::with_capacity(16);
    for byte in &key[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{byte:02x}");
    }
    s
}

/// Canonical per-window key: `HMAC-SHA256(K, dir | n_x_be64 | n_y_be64 | w_be64)`.
pub fn window_key(ctx: &CallContext, direction: Direction, w: i64) -> [u8; 32] {
    let mut msg = Vec::with_capacity(4 + 1 + 8 + 1 + 8 + 1 + 8);
    msg.extend_from_slice(direction.as_bytes());
    msg.push(b'|');
    msg.extend_from_slice(&ctx.n_x.to_be_bytes());
    msg.push(b'|');
    msg.extend_from_slice(&ctx.n_y.to_be_bytes());
    msg.push(b'|');
    msg.extend_from_slice(&w.to_be_bytes());

    let mut mac = HmacSha256::new_from_slice(&ctx.key).expect("HMAC-SHA256 accepts any key length");
    mac.update(&msg);
    let result = mac.finalize().into_bytes();
    let mut out = [0u8; 32];
    out.copy_from_slice(&result);
    out
}

/// Deterministic Xoshiro256** PRNG seeded from all 256 bits of a SHA-256 / HMAC digest.
#[derive(Debug, Clone)]
pub struct KeyedRng {
    state: [u64; 4],
    spare_normal: Option<f64>,
}

impl KeyedRng {
    pub fn from_seed(seed: [u8; 32]) -> Self {
        let mut state = [0u64; 4];
        for (i, chunk) in seed.as_chunks::<8>().0.iter().enumerate() {
            state[i] = u64::from_be_bytes(*chunk);
        }
        if state.iter().all(|&x| x == 0) {
            state[0] = 0x9E37_79B9_7F4A_7C15;
        }
        Self {
            state,
            spare_normal: None,
        }
    }

    pub fn from_tag(tag: &str) -> Self {
        let digest = Sha256::digest(tag.as_bytes());
        let mut seed = [0u8; 32];
        seed.copy_from_slice(&digest);
        Self::from_seed(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = self.state[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// Uniform float in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    pub fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    pub fn next_usize_inclusive(&mut self, max_inclusive: usize) -> usize {
        if max_inclusive == 0 {
            return 0;
        }
        (self.next_u64() as usize) % (max_inclusive + 1)
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    pub fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }
}

/// Second-order causal biquad section `H(z) = (b0 + b1 z^-1 + b2 z^-2) / (1 + a1 z^-1 + a2 z^-2)`.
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

    /// Direct Form II Transposed filter pass.
    pub fn process_in_place(&self, buf: &mut [f64]) {
        let mut z1 = 0.0;
        let mut z2 = 0.0;
        for sample in buf.iter_mut() {
            let x = *sample;
            let y = self.b0 * x + z1;
            z1 = self.b1 * x - self.a1 * y + z2;
            z2 = self.b2 * x - self.a2 * y;
            *sample = y;
        }
    }

    /// Zero-phase forward-backward filter pass (models linear-phase codec bandlimiting).
    pub fn process_zero_phase(&self, buf: &mut [f64]) {
        self.process_in_place(buf);
        buf.reverse();
        self.process_in_place(buf);
        buf.reverse();
    }

    /// Evaluate complex frequency response `H(e^{jw})` as `(re, im)`.
    pub fn eval_complex(&self, omega: f64) -> (f64, f64) {
        let c1 = omega.cos();
        let s1 = -omega.sin();
        let c2 = (2.0 * omega).cos();
        let s2 = -(2.0 * omega).sin();

        let num_re = self.b0 + self.b1 * c1 + self.b2 * c2;
        let num_im = self.b1 * s1 + self.b2 * s2;
        let den_re = 1.0 + self.a1 * c1 + self.a2 * c2;
        let den_im = self.a1 * s1 + self.a2 * s2;
        let denom = (den_re * den_re + den_im * den_im).max(1e-18);

        (
            (num_re * den_re + num_im * den_im) / denom,
            (num_im * den_re - num_re * den_im) / denom,
        )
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
    pub fn new(freqs_hz: Vec<f64>, radii: Vec<f64>, fs: f64) -> Self {
        debug_assert_eq!(freqs_hz.len(), radii.len());
        let sections = freqs_hz
            .iter()
            .zip(&radii)
            .map(|(&f, &r)| BiquadSection::allpass(f, r, fs))
            .collect();
        Self {
            freqs_hz,
            radii,
            sections,
            fs,
        }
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
        ((re * re + im * im).sqrt(), im.atan2(re))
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
pub fn blauert_threshold_ms(freq_hz: f64) -> f64 {
    let lf = freq_hz.max(1.0).ln();
    let first_lf = BLAUERT_FREQS_HZ[0].ln();
    if lf <= first_lf {
        return BLAUERT_MS[0];
    }
    let last = BLAUERT_FREQS_HZ.len() - 1;
    let last_lf = BLAUERT_FREQS_HZ[last].ln();
    if lf >= last_lf {
        return BLAUERT_MS[last];
    }
    for i in 0..last {
        let x0 = BLAUERT_FREQS_HZ[i].ln();
        let x1 = BLAUERT_FREQS_HZ[i + 1].ln();
        if lf >= x0 && lf <= x1 {
            let t = (lf - x0) / (x1 - x0);
            return BLAUERT_MS[i] + t * (BLAUERT_MS[i + 1] - BLAUERT_MS[i]);
        }
    }
    BLAUERT_MS[last]
}

fn section_gd_at_pole(theta: f64, r: f64) -> f64 {
    let t1 = (1.0 + r) / (1.0 - r).max(1e-9);
    let denom2 = (1.0 + r * r - 2.0 * r * (2.0 * theta).cos()).max(1e-9);
    let t2 = (1.0 - r * r) / denom2;
    t1 + t2
}

/// Solve pole radius `r` via 40-step bisection to hit `target_ms` peak group delay at `freq_hz`.
pub fn radius_for_group_delay(freq_hz: f64, target_ms: f64, fs: f64) -> f64 {
    let theta = 2.0 * PI * freq_hz / fs;
    let target_samples = target_ms * fs / 1000.0;
    if target_samples <= section_gd_at_pole(theta, 0.05) {
        return 0.05;
    }
    if target_samples >= section_gd_at_pole(theta, MAX_POLE_RADIUS) {
        return MAX_POLE_RADIUS;
    }
    let mut lo = 0.05;
    let mut hi = MAX_POLE_RADIUS;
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

fn draw_spaced_freqs(rng: &mut KeyedRng) -> Vec<f64> {
    let span = (F_HIGH_HZ - F_LOW_HZ) - ((NUM_SECTIONS - 1) as f64) * MIN_SPACING_HZ;
    let mut u: Vec<f64> = (0..NUM_SECTIONS).map(|_| rng.uniform(0.0, span)).collect();
    u.sort_by(f64::total_cmp);
    u.into_iter()
        .enumerate()
        .map(|(i, val)| F_LOW_HZ + val + (i as f64) * MIN_SPACING_HZ)
        .collect()
}

fn filter_from_rng(rng: &mut KeyedRng, strength: f64) -> AllPassFilter {
    let fs = SAMPLE_RATE as f64;
    let freqs = draw_spaced_freqs(rng);
    let radii = freqs
        .iter()
        .map(|&f| radius_for_group_delay(f, blauert_threshold_ms(f) * strength, fs))
        .collect();
    AllPassFilter::new(freqs, radii, fs)
}

/// Derive the secret keyed 3-section all-pass filter for window `w` and stream `direction`.
pub fn window_filter(
    ctx: &CallContext,
    direction: Direction,
    w: i64,
    strength: f64,
) -> AllPassFilter {
    let wkey = window_key(ctx, direction, w);
    let mut rng = KeyedRng::from_seed(wkey);
    filter_from_rng(&mut rng, strength)
}

/// Derive `D` deterministic public decoy filters for window `w` (independent of secret key).
pub fn decoy_filters(w: i64, n_decoys: usize, strength: f64) -> Vec<AllPassFilter> {
    let mut hasher = Sha256::new();
    hasher.update(b"phase_auth_decoy|");
    hasher.update(w.to_be_bytes());
    let digest = hasher.finalize();
    let mut seed = [0u8; 32];
    seed.copy_from_slice(&digest);
    let mut rng = KeyedRng::from_seed(seed);
    (0..n_decoys)
        .map(|_| filter_from_rng(&mut rng, strength))
        .collect()
}

/// Embed time-varying keyed all-pass phase patterns into 16 kHz mono speech `x`.
/// Uses 50 ms causal run-in and 20 ms raised-cosine crossfading across 1 s windows.
pub fn embed_signal(x: &[f64], ctx: &CallContext, direction: Direction, strength: f64) -> Vec<f64> {
    let n_samples = x.len();
    if n_samples == 0 {
        return Vec::new();
    }
    let n_windows = n_samples.div_ceil(WINDOW_SAMPLES);
    let mut out = vec![0.0; n_samples];

    let fade_in: Vec<f64> = (0..CROSSFADE_SAMPLES)
        .map(|i| 0.5 * (1.0 - (PI * (i as f64) / (CROSSFADE_SAMPLES as f64)).cos()))
        .collect();
    let fade_out: Vec<f64> = fade_in.iter().map(|&v| 1.0 - v).collect();

    let mut prev_tail: Option<Vec<f64>> = None;
    for idx in 0..n_windows {
        let w = ctx.start_window + idx as i64;
        let flt = window_filter(ctx, direction, w, strength);

        let start = idx * WINDOW_SAMPLES;
        let end = ((idx + 1) * WINDOW_SAMPLES).min(n_samples);
        let seg_start = start.saturating_sub(MARGIN_SAMPLES);
        let seg_end = (end + CROSSFADE_SAMPLES).min(n_samples);

        let filtered = flt.apply(&x[seg_start..seg_end]);
        let lead = start - seg_start;
        let body_len = end - start;
        let body = &filtered[lead..lead + body_len];
        out[start..end].copy_from_slice(body);

        if let Some(ref tail) = prev_tail {
            let k = CROSSFADE_SAMPLES.min(tail.len()).min(body_len);
            for i in 0..k {
                out[start + i] = tail[i] * fade_out[i] + body[i] * fade_in[i];
            }
        }

        let tail_start = lead + body_len;
        let tail_end = (tail_start + CROSSFADE_SAMPLES).min(filtered.len());
        prev_tail = if tail_end > tail_start {
            Some(filtered[tail_start..tail_end].to_vec())
        } else {
            None
        };
    }
    out
}

/// Synthesize realistic voiced speech-like audio at 16 kHz using a glottal pulse excitation
/// train passed through 3 time-varying vocal-tract formant resonators.
///
/// Order-16 LPC cleanly whitens the formant envelope to recover the glottal impulse train,
/// exercising the exact physical principle of Phase-Auth's blind phase verifier.
pub fn synthesize_speech(duration_s: usize, base_f0_hz: f64, seed_tag: &str) -> Vec<f64> {
    let n = duration_s * SAMPLE_RATE;
    let fs = SAMPLE_RATE as f64;
    let mut rng = KeyedRng::from_tag(seed_tag);

    // Step 1: Glottal impulse excitation with pitch intonation + subtle aspiration
    let mut excitation = vec![0.0; n];
    let mut phase = 0.0_f64;
    for (i, slot) in excitation.iter_mut().enumerate() {
        let t = (i as f64) / fs;
        // Intonation contour + natural micro-vibrato
        let f0 = base_f0_hz
            * (1.0 + 0.08 * (2.0 * PI * 0.45 * t).sin() + 0.03 * (2.0 * PI * 1.9 * t).sin());
        let prev_phase = phase;
        phase += f0 / fs;
        let mut g = 0.012 * rng.next_normal();
        if phase >= 1.0 {
            phase -= 1.0;
            // Sharp glottal closure impulse (with slight alternating polarity damping)
            g += 1.0;
        } else if prev_phase < 0.08 {
            // Soft glottal opening tail
            g -= 0.18 * (PI * prev_phase / 0.08).sin();
        }
        // Syllable-level speech envelope (keeps voiced activity around 85–95%)
        let syll = 0.35
            + 0.65
                * (0.5 + 0.5 * (2.0 * PI * 3.1 * t + 0.4).sin()).powf(0.55)
                * (0.72 + 0.28 * (2.0 * PI * 0.7 * t + 1.1).cos());
        *slot = g * syll;
    }

    // Step 2: Time-varying 3-formant vocal-tract all-pole cascade (updated every 10 ms)
    let update_hop = 160;
    let mut out = vec![0.0; n];
    let mut y_prev = [(0.0_f64, 0.0_f64); 3];
    let mut coeffs = [(0.0_f64, 0.0_f64, 1.0_f64); 3];

    let pitch_scale = (base_f0_hz / 145.0).clamp(0.85, 1.25);

    for i in 0..n {
        if i % update_hop == 0 {
            let t = (i as f64) / fs;
            let f1 = (540.0 + 170.0 * (2.0 * PI * 0.65 * t).sin()) * pitch_scale;
            let f2 = (1450.0 + 420.0 * (2.0 * PI * 0.42 * t + 1.2).sin()) * pitch_scale.sqrt();
            let f3 = (2550.0 + 260.0 * (2.0 * PI * 0.29 * t + 2.3).cos()).min(3600.0);
            let formants = [(f1, 90.0), (f2, 130.0), (f3, 180.0)];
            for (k, &(fk, bw)) in formants.iter().enumerate() {
                let r = (-PI * bw / fs).exp();
                let w = 2.0 * PI * fk / fs;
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

fn normalize_peak(x: &mut [f64], target: f64) {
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

/// Parse a RIFF/WAVE file (PCM 8/16/24-bit or IEEE float 32-bit, up to 8 channels),
/// downmix to mono, resample to 16 kHz, remove DC, and normalize amplitude.
pub fn parse_wav_mono_16k(bytes: &[u8]) -> Result<(Vec<f64>, u32), String> {
    if bytes.len() > MAX_WAV_BYTES {
        return Err(format!(
            "WAV file exceeds maximum allowed size ({} MiB)",
            MAX_WAV_BYTES / (1024 * 1024)
        ));
    }
    if bytes.len() < 44 {
        return Err("WAV file is too short (minimum 44 bytes)".to_string());
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("Invalid WAV header: expected RIFF/WAVE".to_string());
    }

    let mut pos = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size =
            u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().expect("4 bytes")) as usize;
        let body_start = pos + 8;
        let body_end = body_start.saturating_add(chunk_size).min(bytes.len());

        if chunk_id == b"fmt " {
            if body_end - body_start < 16 {
                return Err("Truncated WAV fmt chunk".to_string());
            }
            let fmt = &bytes[body_start..body_end];
            audio_format = Some(u16::from_le_bytes([fmt[0], fmt[1]]));
            channels = Some(u16::from_le_bytes([fmt[2], fmt[3]]));
            sample_rate = Some(u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]));
            bits_per_sample = Some(u16::from_le_bytes([fmt[14], fmt[15]]));
        } else if chunk_id == b"data" {
            data_slice = Some(&bytes[body_start..body_end]);
        }

        let padded = chunk_size.saturating_add(chunk_size & 1);
        pos = body_start.saturating_add(padded);
    }

    let fmt = audio_format.ok_or_else(|| "WAV missing fmt chunk".to_string())?;
    let ch = channels.ok_or_else(|| "WAV missing channel count".to_string())? as usize;
    let sr = sample_rate.ok_or_else(|| "WAV missing sample rate".to_string())?;
    let bps = bits_per_sample.ok_or_else(|| "WAV missing bit depth".to_string())?;
    let data = data_slice.ok_or_else(|| "WAV missing data chunk".to_string())?;

    if ch == 0 || ch > MAX_WAV_CHANNELS {
        return Err(format!(
            "Unsupported WAV channel count: {ch} (expected 1..={MAX_WAV_CHANNELS})"
        ));
    }
    if !(MIN_WAV_SAMPLE_RATE..=MAX_WAV_SAMPLE_RATE).contains(&sr) {
        return Err(format!(
            "Unsupported WAV sample rate: {sr} Hz (expected {MIN_WAV_SAMPLE_RATE}..={MAX_WAV_SAMPLE_RATE} Hz)"
        ));
    }

    // Validate encoding before computing frame counts or allocating sample buffers.
    let bytes_per_sample: usize = match (fmt, bps) {
        (1, 8) => 1,
        (1, 16) => 2,
        (1, 24) => 3,
        (3, 32) => 4,
        _ => {
            return Err(format!(
                "Unsupported WAV encoding (format={fmt}, bits={bps}); expected PCM 8/16/24-bit or Float32"
            ));
        }
    };

    let frame_stride = ch
        .checked_mul(bytes_per_sample)
        .ok_or_else(|| "WAV frame stride overflow".to_string())?;
    let n_frames = data.len() / frame_stride;
    if n_frames == 0 {
        return Err("WAV file contains no audio samples".to_string());
    }

    let max_input_frames = MAX_WAV_DURATION_S
        .checked_mul(sr as usize)
        .ok_or_else(|| "WAV duration limit overflow".to_string())?;
    if n_frames > max_input_frames {
        return Err(format!(
            "WAV audio exceeds maximum duration ({MAX_WAV_DURATION_S} s)"
        ));
    }

    let target_len_u64 = (n_frames as u64)
        .checked_mul(SAMPLE_RATE as u64)
        .ok_or_else(|| "WAV resampled length overflow".to_string())?
        / (sr as u64);
    let target_len = usize::try_from(target_len_u64.max(1))
        .map_err(|_| "WAV resampled length exceeds platform limits".to_string())?;
    if target_len > MAX_RESAMPLED_SAMPLES {
        return Err(format!(
            "WAV audio exceeds maximum resampled length ({MAX_WAV_DURATION_S} s)"
        ));
    }

    let mut mono = Vec::with_capacity(n_frames);
    for frame in 0..n_frames {
        let mut acc = 0.0_f64;
        for c in 0..ch {
            let off = frame * frame_stride + c * bytes_per_sample;
            let sample = match (fmt, bps) {
                (1, 8) => ((data[off] as f64) - 128.0) / 128.0,
                (1, 16) => (i16::from_le_bytes([data[off], data[off + 1]]) as f64) / 32768.0,
                (1, 24) => {
                    let raw = (data[off] as i32)
                        | ((data[off + 1] as i32) << 8)
                        | ((data[off + 2] as i8 as i32) << 16);
                    (raw as f64) / 8_388_608.0
                }
                (3, 32) => {
                    let f = f32::from_le_bytes([
                        data[off],
                        data[off + 1],
                        data[off + 2],
                        data[off + 3],
                    ]) as f64;
                    if f.is_finite() { f } else { 0.0 }
                }
                _ => unreachable!("encoding validated before sample loop"),
            };
            acc += sample;
        }
        mono.push(acc / (ch as f64));
    }

    let mut resampled = if sr as usize == SAMPLE_RATE {
        mono
    } else {
        let ratio = (mono.len() as f64) / (target_len as f64);
        let mut out = Vec::with_capacity(target_len);
        for i in 0..target_len {
            let src = (i as f64) * ratio;
            let i0 = (src.floor() as usize).min(mono.len() - 1);
            let i1 = (i0 + 1).min(mono.len() - 1);
            let frac = src - (i0 as f64);
            out.push(mono[i0] * (1.0 - frac) + mono[i1] * frac);
        }
        out
    };

    if resampled.len() < SAMPLE_RATE {
        return Err("WAV audio must be at least 1.0 second long".to_string());
    }

    // Standard 80 Hz telephony high-pass to remove DC / rumble before LPC
    let hp = biquad_highpass(80.0, SAMPLE_RATE as f64, FRAC_1_SQRT_2);
    hp.process_in_place(&mut resampled);
    normalize_peak(&mut resampled, 0.75);
    Ok((resampled, sr))
}

/// Fit an audio clip to `target_samples` by trimming or crossfade-looping.
pub fn fit_duration(x: &[f64], target_samples: usize) -> Vec<f64> {
    if x.is_empty() || target_samples == 0 {
        return vec![0.0; target_samples];
    }
    if x.len() >= target_samples {
        return x[..target_samples].to_vec();
    }
    let xf = CROSSFADE_SAMPLES.min(x.len() / 4);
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

// ---------- Filter helpers for channels ----------

fn biquad_highpass(fc: f64, fs: f64, q: f64) -> BiquadSection {
    let w0 = 2.0 * PI * fc / fs;
    let alpha = w0.sin() / (2.0 * q);
    let cos_w0 = w0.cos();
    let a0 = 1.0 + alpha;
    BiquadSection {
        b0: ((1.0 + cos_w0) * 0.5) / a0,
        b1: -(1.0 + cos_w0) / a0,
        b2: ((1.0 + cos_w0) * 0.5) / a0,
        a1: (-2.0 * cos_w0) / a0,
        a2: (1.0 - alpha) / a0,
    }
}

fn biquad_lowpass(fc: f64, fs: f64, q: f64) -> BiquadSection {
    let w0 = 2.0 * PI * fc / fs;
    let alpha = w0.sin() / (2.0 * q);
    let cos_w0 = w0.cos();
    let a0 = 1.0 + alpha;
    BiquadSection {
        b0: ((1.0 - cos_w0) * 0.5) / a0,
        b1: (1.0 - cos_w0) / a0,
        b2: ((1.0 - cos_w0) * 0.5) / a0,
        a1: (-2.0 * cos_w0) / a0,
        a2: (1.0 - alpha) / a0,
    }
}

fn add_white_noise(x: &[f64], snr_db: f64, rng: &mut KeyedRng) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let sig_pow = (x.iter().map(|&v| v * v).sum::<f64>() / (x.len() as f64)).max(1e-12);
    let noise_std = (sig_pow / 10.0_f64.powf(snr_db / 10.0)).sqrt();
    x.iter()
        .map(|&v| v + noise_std * rng.next_normal())
        .collect()
}

fn add_random_delay(x: &[f64], max_delay_samples: usize, rng: &mut KeyedRng) -> Vec<f64> {
    if max_delay_samples == 0 || x.is_empty() {
        return x.to_vec();
    }
    let d = rng.next_usize_inclusive(max_delay_samples);
    if d == 0 {
        return x.to_vec();
    }
    let mut y = vec![0.0; x.len()];
    if d < x.len() {
        y[d..].copy_from_slice(&x[..x.len() - d]);
    }
    y
}

fn apply_reverb(x: &[f64], rt60_s: f64, rng: &mut KeyedRng) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let fs = SAMPLE_RATE as f64;
    // Compact RIR truncated at 120 ms for fast real-time convolution while preserving RT60 slope
    let ir_len = ((rt60_s * fs) as usize).clamp(256, 2048);
    let mut h = vec![0.0; ir_len];
    for (i, slot) in h.iter_mut().enumerate() {
        let t = (i as f64) / fs;
        let decay = (-6.907755 * t / rt60_s.max(0.05)).exp();
        *slot = rng.next_normal() * decay * 0.08;
    }
    h[0] = 1.0;
    for _ in 0..4 {
        let idx = 80 + rng.next_usize_inclusive(480.min(ir_len - 81));
        let sign = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
        h[idx] += sign * rng.uniform(0.08, 0.2);
    }
    let norm = h.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
    for v in &mut h {
        *v /= norm;
    }

    // FFT overlap-add convolution (O(N log N))
    let block = 2048usize;
    let fft_len = 4096usize;
    let mut h_fft: Vec<(f64, f64)> = vec![(0.0, 0.0); fft_len];
    for (i, &v) in h.iter().enumerate() {
        h_fft[i] = (v, 0.0);
    }
    fft_in_place(&mut h_fft, false);

    let mut out = vec![0.0; x.len() + ir_len];
    let mut buf = vec![(0.0, 0.0); fft_len];
    let mut pos = 0usize;
    while pos < x.len() {
        let chunk_len = block.min(x.len() - pos);
        buf.fill((0.0, 0.0));
        for i in 0..chunk_len {
            buf[i] = (x[pos + i], 0.0);
        }
        fft_in_place(&mut buf, false);
        for (b, &(hr, hi)) in buf.iter_mut().zip(&h_fft) {
            let (br, bi) = *b;
            *b = (br * hr - bi * hi, br * hi + bi * hr);
        }
        fft_in_place(&mut buf, true);
        let write_len = (chunk_len + ir_len).min(out.len() - pos);
        for i in 0..write_len {
            out[pos + i] += buf[i].0;
        }
        pos += block;
    }
    out.truncate(x.len());
    out
}

/// Apply one of Phase-Auth's simulated telephony/VoIP channels plus random 0–20 ms jitter delay.
pub fn apply_channel(x: &[f64], preset: ChannelPreset, rng: &mut KeyedRng) -> Vec<f64> {
    let fs = SAMPLE_RATE as f64;
    let y = match preset {
        ChannelPreset::Clean => return x.to_vec(),
        ChannelPreset::Opus32k => {
            let mut v = x.to_vec();
            biquad_highpass(80.0, fs, FRAC_1_SQRT_2).process_zero_phase(&mut v);
            biquad_lowpass(6800.0, fs, FRAC_1_SQRT_2).process_zero_phase(&mut v);
            add_white_noise(&v, 34.0, rng)
        }
        ChannelPreset::Opus16k => {
            let mut v = x.to_vec();
            biquad_highpass(150.0, fs, FRAC_1_SQRT_2).process_zero_phase(&mut v);
            biquad_lowpass(4800.0, fs, FRAC_1_SQRT_2).process_zero_phase(&mut v);
            add_white_noise(&v, 28.0, rng)
        }
        ChannelPreset::Amr12k2 => {
            let mut v = x.to_vec();
            biquad_highpass(260.0, fs, FRAC_1_SQRT_2).process_zero_phase(&mut v);
            biquad_lowpass(3600.0, fs, FRAC_1_SQRT_2).process_zero_phase(&mut v);
            add_white_noise(&v, 22.0, rng)
        }
        ChannelPreset::NoiseWhite20 => add_white_noise(x, 20.0, rng),
        ChannelPreset::NoiseWhite10 => add_white_noise(x, 10.0, rng),
        ChannelPreset::Reverb03 => apply_reverb(x, 0.3, rng),
        ChannelPreset::Gsm => {
            let mut v = x.to_vec();
            biquad_highpass(280.0, fs, FRAC_1_SQRT_2).process_zero_phase(&mut v);
            biquad_lowpass(3400.0, fs, FRAC_1_SQRT_2).process_zero_phase(&mut v);
            add_white_noise(&v, 18.0, rng)
        }
    };
    let max_delay = (0.02 * fs) as usize; // 20 ms
    add_random_delay(&y, max_delay, rng)
}

/// Apply an A1–A5 attack scenario to Caller B's transmitted waveform.
pub fn synthesize_caller_b_tx(
    xb: &[f64],
    tx_a: &[f64],
    ctx: &CallContext,
    scenario: AttackScenario,
    strength: f64,
    hijack_second: usize,
    rng: &mut KeyedRng,
) -> Vec<f64> {
    match scenario {
        AttackScenario::Clean => embed_signal(xb, ctx, Direction::BToA, strength),
        AttackScenario::A1Unmarked => xb.to_vec(),
        AttackScenario::A1WrongKey => {
            let mut hasher = Sha256::new();
            hasher.update(ctx.key);
            hasher.update(b"|wrong-key-impersonator");
            let digest = hasher.finalize();
            let mut wrong_key = [0u8; 32];
            wrong_key.copy_from_slice(&digest);
            let wrong_ctx = CallContext {
                key: wrong_key,
                ..ctx.clone()
            };
            embed_signal(xb, &wrong_ctx, Direction::BToA, strength)
        }
        AttackScenario::A2Replay => {
            let stale_ctx = CallContext {
                start_window: ctx.start_window - 3,
                ..ctx.clone()
            };
            embed_signal(xb, &stale_ctx, Direction::BToA, strength)
        }
        AttackScenario::A3Reflection => {
            let mut reflected = tx_a.to_vec();
            reflected.resize(xb.len(), 0.0);
            reflected
        }
        AttackScenario::A4RandomDispersion => apply_random_strong_allpass(xb, rng),
        AttackScenario::A5PhaseStrip => {
            let marked = embed_signal(xb, ctx, Direction::BToA, strength);
            griffin_lim_resynth(&marked, 16, rng)
        }
        AttackScenario::MidCallHijack => {
            let genuine = embed_signal(xb, ctx, Direction::BToA, strength);
            let cut = (hijack_second * SAMPLE_RATE).min(xb.len());
            let mut out = genuine.clone();
            out[cut..].copy_from_slice(&xb[cut..]);
            let xf = CROSSFADE_SAMPLES
                .min(cut)
                .min(out.len().saturating_sub(cut));
            for i in 0..xf {
                let fade = 0.5 * (1.0 - (PI * (i as f64) / (xf as f64)).cos());
                out[cut + i] = genuine[cut + i] * (1.0 - fade) + xb[cut + i] * fade;
            }
            out
        }
    }
}

fn apply_random_strong_allpass(x: &[f64], rng: &mut KeyedRng) -> Vec<f64> {
    let n_windows = x.len().div_ceil(WINDOW_SAMPLES);
    let mut out = vec![0.0; x.len()];
    let fs = SAMPLE_RATE as f64;
    for idx in 0..n_windows {
        let start = idx * WINDOW_SAMPLES;
        let end = ((idx + 1) * WINDOW_SAMPLES).min(x.len());
        let freqs: Vec<f64> = (0..6).map(|_| rng.uniform(F_LOW_HZ, F_HIGH_HZ)).collect();
        let radii = vec![0.97; 6];
        let flt = AllPassFilter::new(freqs, radii, fs);
        let seg = flt.apply(&x[start..end]);
        out[start..end].copy_from_slice(&seg);
    }
    out
}

/// Iterative Griffin-Lim STFT phase destruction (discards phase, preserves magnitude).
pub fn griffin_lim_resynth(x: &[f64], n_iter: usize, rng: &mut KeyedRng) -> Vec<f64> {
    let n = x.len();
    if n < FRAME_LEN {
        return x.to_vec();
    }
    let hop = 128usize; // 75% overlap for 512-sample Hann window
    let win = hann_window(FRAME_LEN);
    let n_frames = 1 + (n - FRAME_LEN) / hop;

    let mut mags: Vec<Vec<f64>> = Vec::with_capacity(n_frames);
    let mut spec: Vec<Vec<(f64, f64)>> = Vec::with_capacity(n_frames);
    let mut buf = vec![(0.0, 0.0); FRAME_LEN];

    for f in 0..n_frames {
        let s = f * hop;
        for i in 0..FRAME_LEN {
            buf[i] = (x[s + i] * win[i], 0.0);
        }
        fft_in_place(&mut buf, false);
        let mag: Vec<f64> = buf
            .iter()
            .map(|&(r, im)| (r * r + im * im).sqrt())
            .collect();
        // Random Hermitian-symmetric phase on [-pi, pi]
        let mut init = vec![(0.0, 0.0); FRAME_LEN];
        init[0] = (mag[0], 0.0);
        init[FRAME_LEN / 2] = (mag[FRAME_LEN / 2], 0.0);
        for k in 1..(FRAME_LEN / 2) {
            let ph = rng.uniform(-PI, PI);
            let val = (mag[k] * ph.cos(), mag[k] * ph.sin());
            init[k] = val;
            init[FRAME_LEN - k] = (val.0, -val.1);
        }
        mags.push(mag);
        spec.push(init);
    }

    let mut y = vec![0.0; n];
    let mut norm = vec![0.0; n];

    for _ in 0..n_iter {
        y.fill(0.0);
        norm.fill(0.0);
        for (f, frame_spec) in spec.iter().enumerate() {
            buf.copy_from_slice(frame_spec);
            fft_in_place(&mut buf, true);
            let s = f * hop;
            for i in 0..FRAME_LEN {
                y[s + i] += buf[i].0 * win[i];
                norm[s + i] += win[i] * win[i];
            }
        }
        for i in 0..n {
            if norm[i] > 1e-8 {
                y[i] /= norm[i];
            }
        }
        for f in 0..n_frames {
            let s = f * hop;
            for i in 0..FRAME_LEN {
                buf[i] = (y[s + i] * win[i], 0.0);
            }
            fft_in_place(&mut buf, false);
            for k in 0..FRAME_LEN {
                let (r, im) = buf[k];
                let m_est = (r * r + im * im).sqrt().max(1e-12);
                let target_m = mags[f][k];
                spec[f][k] = (target_m * r / m_est, target_m * im / m_est);
            }
        }
    }

    y.fill(0.0);
    norm.fill(0.0);
    for (f, frame_spec) in spec.iter().enumerate() {
        buf.copy_from_slice(frame_spec);
        fft_in_place(&mut buf, true);
        let s = f * hop;
        for i in 0..FRAME_LEN {
            y[s + i] += buf[i].0 * win[i];
            norm[s + i] += win[i] * win[i];
        }
    }
    for i in 0..n {
        if norm[i] > 1e-8 {
            y[i] /= norm[i];
        }
    }
    y
}

// ---------- Radix-2 Cooley-Tukey FFT ----------

pub fn hann_window(len: usize) -> Vec<f64> {
    if len <= 1 {
        return vec![1.0; len];
    }
    let denom = (len - 1) as f64;
    (0..len)
        .map(|i| 0.5 * (1.0 - (2.0 * PI * (i as f64) / denom).cos()))
        .collect()
}

/// In-place radix-2 Cooley-Tukey FFT (`inverse = true` divides by `N`).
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

// ---------- Blind LPC-16 & STFT Phase Verification ----------

/// Solve order-`p` Toeplitz Yule-Walker equations via Levinson-Durbin recursion.
/// Returns FIR whitening coefficients `[1.0, a_1, ..., a_p]`.
fn levinson_durbin(r: &[f64], order: usize) -> Vec<f64> {
    let mut a = vec![0.0; order + 1];
    a[0] = 1.0;
    if r[0] < 1e-12 || !r[0].is_finite() {
        return a;
    }
    let mut err = r[0];
    let mut prev = vec![0.0; order + 1];
    for i in 1..=order {
        let mut acc = r[i];
        for j in 1..i {
            acc += a[j] * r[i - j];
        }
        if err.abs() < 1e-12 {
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

/// Compute continuous order-16 LPC excitation residual via 50%-overlap Hann overlap-add.
pub fn lpc_residual(x: &[f64], order: usize, frame_len: usize, hop_len: usize) -> Vec<f64> {
    let n = x.len();
    if n < frame_len {
        return x.to_vec();
    }
    let win = hann_window(frame_len);
    let n_frames = 1 + (n - frame_len) / hop_len;
    let mut out = vec![0.0; n];
    let mut norm = vec![0.0; n];
    let mut r = vec![0.0; order + 1];

    for f in 0..n_frames {
        let s = f * hop_len;
        let seg = &x[s..s + frame_len];
        for lag in 0..=order {
            let mut sum = 0.0;
            for i in 0..(frame_len - lag) {
                sum += (seg[i] * win[i]) * (seg[i + lag] * win[i + lag]);
            }
            r[lag] = sum;
        }
        // Tikhonov diagonal loading (1e-5 * r[0]) matching features.py
        r[0] *= 1.0 + 1e-5;
        let a = levinson_durbin(&r, order);

        for i in 0..frame_len {
            let mut res = seg[i];
            let max_k = i.min(order);
            for k in 1..=max_k {
                res += a[k] * seg[i - k];
            }
            out[s + i] += res * win[i];
            norm[s + i] += win[i] * win[i];
        }
    }

    for i in 0..n {
        if norm[i] > 1e-8 {
            out[i] /= norm[i];
        }
    }
    out
}

/// Energy VAD: frames within `ACTIVE_DB` of the 95th-percentile frame energy.
fn active_frame_starts(x: &[f64], frame_len: usize, hop_len: usize) -> (Vec<usize>, f64) {
    if x.len() < frame_len {
        return (Vec::new(), 0.0);
    }
    let n_frames = 1 + (x.len() - frame_len) / hop_len;
    let mut energies = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let s = f * hop_len;
        let e = x[s..s + frame_len].iter().map(|&v| v * v).sum::<f64>() / (frame_len as f64);
        energies.push(e);
    }
    let mut sorted = energies.clone();
    sorted.sort_by(f64::total_cmp);
    let p95_idx = ((0.95 * ((sorted.len() - 1) as f64)).round() as usize).min(sorted.len() - 1);
    let peak = sorted[p95_idx];
    if peak < 1e-10 || !peak.is_finite() {
        return (Vec::new(), 0.0);
    }
    let thresh = peak * 10.0_f64.powf(-ACTIVE_DB / 10.0);
    let starts: Vec<usize> = energies
        .iter()
        .enumerate()
        .filter_map(|(f, &e)| if e >= thresh { Some(f * hop_len) } else { None })
        .collect();
    let vfrac = (starts.len() as f64) / (n_frames as f64);
    (starts, vfrac)
}

fn pulse_band_bins() -> (Vec<usize>, Vec<f64>) {
    let mut bins = Vec::new();
    let mut freqs = Vec::new();
    let df = (SAMPLE_RATE as f64) / (PULSE_FFT as f64);
    for k in 0..=(PULSE_FFT / 2) {
        let f = (k as f64) * df;
        if (BAND_LOW_HZ..=BAND_HIGH_HZ).contains(&f) {
            bins.push(k);
            freqs.push(f);
        }
    }
    (bins, freqs)
}

fn residual_group_delay_profile(
    e: &[f64],
    active_starts: &[usize],
    band_bins: &[usize],
    win_pulse: &[f64],
) -> Vec<f64> {
    let n_bins = band_bins.len();
    if active_starts.is_empty() || n_bins == 0 {
        return vec![0.0; n_bins];
    }

    let mut num_acc = vec![0.0; n_bins];
    let mut den_acc = vec![0.0; n_bins];
    let mut spec = vec![(0.0, 0.0); PULSE_FFT];
    let mut spec_n = vec![(0.0, 0.0); PULSE_FFT];

    for &start in active_starts {
        let frame = &e[start..start + FRAME_LEN];
        // Locate dominant 2 ms-smoothed energy pulse inside [PULSE_HALF .. FRAME_LEN - PULSE_HALF]
        let k_sm = 32usize;
        let mut best_peak = PULSE_HALF;
        let mut best_val = -1.0_f64;
        let mut running = frame[PULSE_HALF - k_sm / 2..PULSE_HALF + k_sm / 2]
            .iter()
            .map(|&v| v * v)
            .sum::<f64>();
        for center in PULSE_HALF..(FRAME_LEN - PULSE_HALF) {
            if running > best_val {
                best_val = running;
                best_peak = center;
            }
            if center + k_sm / 2 < FRAME_LEN {
                let drop = frame[center - k_sm / 2];
                let add = frame[center + k_sm / 2];
                running += add * add - drop * drop;
            }
        }

        spec.fill((0.0, 0.0));
        spec_n.fill((0.0, 0.0));
        for i in 0..PULSE_WIN {
            let v = frame[best_peak - PULSE_HALF + i] * win_pulse[i];
            spec[i] = (v, 0.0);
            spec_n[i] = ((i as f64) * v, 0.0);
        }
        fft_in_place(&mut spec, false);
        fft_in_place(&mut spec_n, false);

        let mut gd = Vec::with_capacity(n_bins);
        let mut mag2 = Vec::with_capacity(n_bins);
        let mut m2_sum = 0.0;
        for &bin in band_bins {
            let (xr, xi) = spec[bin];
            let (nr, ni) = spec_n[bin];
            let m2 = xr * xr + xi * xi;
            let raw = (nr * xr + ni * xi) / (m2 + 1e-10);
            gd.push(raw.clamp(-(PULSE_HALF as f64), (PULSE_WIN + PULSE_HALF) as f64));
            mag2.push(m2);
            m2_sum += m2;
        }
        let mean_gd: f64 =
            gd.iter().zip(&mag2).map(|(&g, &m2)| g * m2).sum::<f64>() / (m2_sum + 1e-12);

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
    band_bins: &[usize],
    win_pulse: &[f64],
) -> f64 {
    if active_starts.is_empty() || band_bins.is_empty() {
        return 0.0;
    }
    let mut spec = vec![(0.0, 0.0); PULSE_FFT];
    let mut total = 0.0;

    for &start in active_starts {
        let frame = &sig[start..start + FRAME_LEN];
        let mut best_peak = PULSE_HALF;
        let mut best_abs = -1.0_f64;
        for (idx, &v) in frame[PULSE_HALF..FRAME_LEN - PULSE_HALF].iter().enumerate() {
            let a = v.abs();
            if a > best_abs {
                best_abs = a;
                best_peak = PULSE_HALF + idx;
            }
        }
        spec.fill((0.0, 0.0));
        // Zero-phase circular shift (ifftshift of 128-sample pulse): second half -> [0..64), first half -> [64..128)
        for i in 0..PULSE_HALF {
            let v_right = frame[best_peak + i] * win_pulse[PULSE_HALF + i];
            let v_left = frame[best_peak - PULSE_HALF + i] * win_pulse[i];
            spec[i] = (v_right, 0.0);
            spec[PULSE_HALF + i] = (v_left, 0.0);
        }
        fft_in_place(&mut spec, false);

        let mut sum_re = 0.0;
        let mut sum_im = 0.0;
        for &bin in band_bins {
            let (r, im) = spec[bin];
            let mag = (r * r + im * im).sqrt() + 1e-10;
            sum_re += r / mag;
            sum_im += im / mag;
        }
        let n_b = band_bins.len() as f64;
        total += ((sum_re / n_b).powi(2) + (sum_im / n_b).powi(2)).sqrt();
    }

    total / (active_starts.len() as f64)
}

fn frame_log_kurtosis_and_crest(sig: &[f64], active_starts: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let mut lk = Vec::with_capacity(active_starts.len());
    let mut lc = Vec::with_capacity(active_starts.len());
    let fl = FRAME_LEN as f64;
    for &start in active_starts {
        let frame = &sig[start..start + FRAME_LEN];
        let mut s2 = 0.0;
        let mut s4 = 0.0;
        let mut peak = 0.0_f64;
        for &v in frame {
            let v2 = v * v;
            s2 += v2;
            s4 += v2 * v2;
            peak = peak.max(v.abs());
        }
        let e2 = s2 / fl + 1e-12;
        let e4 = s4 / fl + 1e-24;
        let kurt = e4 / (e2 * e2);
        let crest = (peak + 1e-12) / e2.sqrt();
        lk.push(kurt.ln());
        lc.push(crest.ln());
    }
    (lk, lc)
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

/// Per-window blind verification result (before sliding M-of-N smoothing).
#[derive(Debug, Clone)]
pub struct WindowVerification {
    pub window_index: i64,
    pub voiced_fraction: f64,
    pub active: bool,
    pub score: Option<f64>,
    pub gd_corr: f64,
    pub phase_coherence_gain: f64,
    pub log_kurtosis_gain: f64,
}

fn subband_filter(sig: &[f64], lo_hz: f64, hi_hz: f64) -> Vec<f64> {
    let fs = SAMPLE_RATE as f64;
    let mut out = sig.to_vec();
    biquad_highpass(lo_hz, fs, FRAC_1_SQRT_2).process_in_place(&mut out);
    biquad_lowpass(hi_hz, fs, FRAC_1_SQRT_2).process_in_place(&mut out);
    out
}

struct FilterStats {
    gd_corr: f64,
    dpc: f64,
    dk: f64,
    dc: f64,
    sub_dk: [f64; 3],
}

/// Blindly verify a received 16 kHz mono stream against `(ctx, expected_direction)`.
/// Extracts order-16 LPC residuals, normalizes against `D = 8` public decoys across
/// broadband and 3 sub-band (`400-1200`, `1200-2200`, `2200-3200` Hz) phase features,
/// and returns the max calibrated authentication score across `{w-1, w, w+1}` for every 1 s window.
pub fn verify_stream_windows(
    y: &[f64],
    ctx: &CallContext,
    expected_direction: Direction,
    strength: f64,
) -> Vec<WindowVerification> {
    let n_windows = y.len() / WINDOW_SAMPLES;
    let (band_bins, band_freqs) = pulse_band_bins();
    let win_pulse = hann_window(PULSE_WIN);
    let mut results = Vec::with_capacity(n_windows);

    for idx in 0..n_windows {
        let w = ctx.start_window + idx as i64;
        let seg = &y[idx * WINDOW_SAMPLES..(idx + 1) * WINDOW_SAMPLES];
        let (active_starts, vfrac) = active_frame_starts(seg, FRAME_LEN, HOP_LEN);

        if vfrac < MIN_VOICED_FRACTION || active_starts.len() < 3 {
            results.push(WindowVerification {
                window_index: w,
                voiced_fraction: vfrac,
                active: false,
                score: None,
                gd_corr: 0.0,
                phase_coherence_gain: 0.0,
                log_kurtosis_gain: 0.0,
            });
            continue;
        }

        let e = lpc_residual(seg, LPC_ORDER, FRAME_LEN, HOP_LEN);
        let gd_profile = residual_group_delay_profile(&e, &active_starts, &band_bins, &win_pulse);
        let base_pc = stft_phase_coherence(&e, &active_starts, &band_bins, &win_pulse);
        let (base_lk, base_lc) = frame_log_kurtosis_and_crest(&e, &active_starts);
        let base_sub_lk: Vec<Vec<f64>> = SUBBANDS_HZ
            .iter()
            .map(|&(lo, hi)| {
                let sb = subband_filter(&e, lo, hi);
                frame_log_kurtosis_and_crest(&sb, &active_starts).0
            })
            .collect();

        let eval_filter = |flt: &AllPassFilter| -> FilterStats {
            let flt_gd: Vec<f64> = band_freqs
                .iter()
                .map(|&f| flt.group_delay_samples(f))
                .collect();
            let gd_corr = pearson_corr(&gd_profile, &flt_gd);
            let e_inv = flt.apply_inverse(&e);
            let dpc =
                stft_phase_coherence(&e_inv, &active_starts, &band_bins, &win_pulse) - base_pc;
            let (lk, lc) = frame_log_kurtosis_and_crest(&e_inv, &active_starts);
            let n_act = active_starts.len() as f64;
            let dk = lk.iter().zip(&base_lk).map(|(&a, &b)| a - b).sum::<f64>() / n_act;
            let dc = lc.iter().zip(&base_lc).map(|(&a, &b)| a - b).sum::<f64>() / n_act;
            let mut sub_dk = [0.0; 3];
            for (j, &(lo, hi)) in SUBBANDS_HZ.iter().enumerate() {
                let sb = subband_filter(&e_inv, lo, hi);
                let (s_lk, _) = frame_log_kurtosis_and_crest(&sb, &active_starts);
                sub_dk[j] = s_lk
                    .iter()
                    .zip(&base_sub_lk[j])
                    .map(|(&a, &b)| a - b)
                    .sum::<f64>()
                    / n_act;
            }
            FilterStats {
                gd_corr,
                dpc,
                dk,
                dc,
                sub_dk,
            }
        };

        // Evaluate window w's D = 8 public decoys once and share across {w-1, w, w+1}
        let decoys = decoy_filters(w, NUM_DECOYS, strength);
        let decoy_stats: Vec<FilterStats> = decoys.iter().map(&eval_filter).collect();
        let d_gd: Vec<f64> = decoy_stats.iter().map(|s| s.gd_corr).collect();
        let d_dpc: Vec<f64> = decoy_stats.iter().map(|s| s.dpc).collect();
        let d_dk: Vec<f64> = decoy_stats.iter().map(|s| s.dk).collect();
        let d_dc: Vec<f64> = decoy_stats.iter().map(|s| s.dc).collect();
        let d_sub: [Vec<f64>; 3] = [
            decoy_stats.iter().map(|s| s.sub_dk[0]).collect(),
            decoy_stats.iter().map(|s| s.sub_dk[1]).collect(),
            decoy_stats.iter().map(|s| s.sub_dk[2]).collect(),
        ];

        let mut best_score = f64::NEG_INFINITY;
        let mut best_stats = FilterStats {
            gd_corr: 0.0,
            dpc: 0.0,
            dk: 0.0,
            dc: 0.0,
            sub_dk: [0.0; 3],
        };

        for delta in -CLOCK_TOLERANCE..=CLOCK_TOLERANCE {
            let target = window_filter(ctx, expected_direction, w + delta, strength);
            let st = eval_filter(&target);

            let (gd_z, _) = zscore_and_margin(st.gd_corr, &d_gd);
            let (dpc_z, dpc_margin) = zscore_and_margin(st.dpc, &d_dpc);
            let (dk_z, dk_margin) = zscore_and_margin(st.dk, &d_dk);
            let (dc_z, _) = zscore_and_margin(st.dc, &d_dc);
            let sub_z_mean = (0..3)
                .map(|j| {
                    zscore_and_margin(st.sub_dk[j], &d_sub[j])
                        .0
                        .clamp(-6.0, 14.0)
                })
                .sum::<f64>()
                / 3.0;

            // Calibrated decoy-normalized LLR-equivalent score (threshold theta = 0.9487):
            // Combines group-delay correlation, phase coherence, broadband + sub-band
            // glottal impulse log-kurtosis/crest re-compression, and decoy-margin gating.
            let score = 0.18 * gd_z.clamp(-6.0, 12.0)
                + 0.30 * dpc_z.clamp(-6.0, 14.0)
                + 0.35 * dk_z.clamp(-6.0, 16.0)
                + 0.18 * dc_z.clamp(-6.0, 12.0)
                + 0.32 * sub_z_mean
                + 2.5 * dpc_margin.clamp(-0.25, 0.35)
                + 1.8 * dk_margin.clamp(-0.4, 0.6)
                - 0.65;

            if score > best_score {
                best_score = score;
                best_stats = st;
            }
        }

        results.push(WindowVerification {
            window_index: w,
            voiced_fraction: vfrac,
            active: true,
            score: Some(best_score),
            gd_corr: best_stats.gd_corr,
            phase_coherence_gain: best_stats.dpc,
            log_kurtosis_gain: best_stats.dk,
        });
    }

    results
}
