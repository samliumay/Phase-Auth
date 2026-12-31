//! Simulated voice transmission channels covering all 7 training channels and 14 test channels.
//!
//! Every non-clean channel appends an independent uniform random jitter delay in
//! `[0, max_delay_s]` seconds (default 20 ms = 320 samples at 16 kHz).
//! Supports fast pure-Rust codec approximations as well as optional real `ffmpeg`
//! round-tripping when requested and installed on the host.

use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::fs::{self, DirBuilder};
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::config::ChannelKind;
use crate::dsp::{BiquadSection, FftPlan, SosFilter};
use crate::keys::KeyedRng;
use crate::wav::{encode_wav_pcm16, parse_wav_raw};

static FFMPEG_OK: OnceLock<bool> = OnceLock::new();
static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Execution backend for codec channels (`opus_*`, `g722`, `amr_*`, `gsm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelMode {
    /// Fast pure-Rust bandlimit + noise-floor approximations (zero external binaries).
    #[default]
    FastApprox,
    /// Use real `ffmpeg` roundtrip if available and supported, otherwise fall back to `FastApprox`.
    FfmpegOrApprox,
    /// Require real `ffmpeg` roundtrip for codec channels (returns `Err` if unavailable).
    FfmpegStrict,
}

/// Check once whether `ffmpeg` is available in `PATH`.
pub fn ffmpeg_available() -> bool {
    *FFMPEG_OK.get_or_init(|| {
        Command::new("ffmpeg")
            .arg("-version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false)
    })
}

fn add_delay(x: &[f64], max_delay_samples: usize, rng: &mut KeyedRng) -> Vec<f64> {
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

fn add_noise(x: &[f64], noise: &[f64], snr_db: f64) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let n = x.len().min(noise.len());
    let sig_pow = x[..n].iter().map(|&v| v * v).sum::<f64>() / (n as f64) + 1e-12;
    let noise_pow = noise[..n].iter().map(|&v| v * v).sum::<f64>() / (n as f64) + 1e-12;
    let scale = (sig_pow / (noise_pow * 10.0_f64.powf(snr_db / 10.0))).sqrt();
    let mut out = Vec::with_capacity(x.len());
    for i in 0..n {
        out.push(x[i] + scale * noise[i]);
    }
    if x.len() > n {
        out.extend_from_slice(&x[n..]);
    }
    out
}

fn add_white_noise(x: &[f64], snr_db: f64, rng: &mut KeyedRng) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let noise: Vec<f64> = (0..x.len()).map(|_| rng.next_normal()).collect();
    add_noise(x, &noise, snr_db)
}

/// Generate 6-talker speech-shaped amplitude-modulated babble noise matching `channels.py`.
fn synthetic_babble(length: usize, fs: usize, rng: &mut KeyedRng) -> Result<Vec<f64>, String> {
    if length == 0 {
        return Ok(Vec::new());
    }
    let fs_f = fs as f64;
    let hi = 3200.0_f64.min(0.45 * fs_f);
    let lo = 200.0_f64.min(hi * 0.5);
    let bp = SosFilter::butter_bandpass(4, lo, hi, fs_f)?;
    let mut babble = vec![0.0; length];
    let mut raw = vec![0.0; length];

    for _ in 0..6 {
        for slot in &mut raw {
            *slot = rng.next_normal();
        }
        bp.process_in_place(&mut raw);
        let mod_freq = rng.uniform(2.5, 6.0);
        let phase = rng.uniform(0.0, 2.0 * PI);
        let omega = 2.0 * PI * mod_freq / fs_f;
        for (i, slot) in babble.iter_mut().enumerate() {
            let env = 0.5 + 0.5 * (omega * (i as f64) + phase).sin();
            *slot += raw[i] * env;
        }
    }
    Ok(babble)
}

/// Synthesize a unit-energy stochastic RIR (direct path + 5 early reflections + exponential tail)
/// and convolve via FFT overlap-add.
fn apply_reverb(x: &[f64], rt60_s: f64, fs: usize, rng: &mut KeyedRng) -> Vec<f64> {
    if x.is_empty() {
        return Vec::new();
    }
    let fs_f = fs as f64;
    let ir_len = ((rt60_s * fs_f) as usize).max(256);
    let mut h = vec![0.0; ir_len];
    let rt_eff = rt60_s.max(0.05);
    for (i, slot) in h.iter_mut().enumerate() {
        let t = (i as f64) / fs_f;
        let decay = (-6.907755 * t / rt_eff).exp();
        *slot = rng.next_normal() * decay * 0.15;
    }
    h[0] = 1.0;

    let lo = (0.005 * fs_f) as usize;
    let hi = ((0.040 * fs_f) as usize).min(ir_len);
    if lo < hi {
        for _ in 0..5 {
            let idx = rng.next_usize_range(lo, hi);
            let sign = if rng.next_f64() < 0.5 { -1.0 } else { 1.0 };
            let t = (idx as f64) / fs_f;
            let decay = (-6.907755 * t / rt_eff).exp();
            h[idx] += sign * rng.uniform(0.1, 0.3) * decay;
        }
    }
    let norm = h.iter().map(|&v| v * v).sum::<f64>().sqrt() + 1e-12;
    for v in &mut h {
        *v /= norm;
    }

    // Exact linear convolution truncated to x.len() via FFT overlap-add
    let block = 2048usize.max(ir_len.next_power_of_two() / 2);
    let fft_len = (block + ir_len).next_power_of_two();
    let plan = FftPlan::new(fft_len);

    let mut h_fft = vec![(0.0, 0.0); fft_len];
    for (i, &v) in h.iter().enumerate() {
        h_fft[i] = (v, 0.0);
    }
    plan.process(&mut h_fft, false);

    let mut out = vec![0.0; x.len()];
    let mut buf = vec![(0.0, 0.0); fft_len];
    let mut pos = 0usize;
    while pos < x.len() {
        let chunk_len = block.min(x.len() - pos);
        buf.fill((0.0, 0.0));
        for i in 0..chunk_len {
            buf[i] = (x[pos + i], 0.0);
        }
        plan.process(&mut buf, false);
        for (b, &(hr, hi_v)) in buf.iter_mut().zip(&h_fft) {
            let (br, bi) = *b;
            *b = (br * hr - bi * hi_v, br * hi_v + bi * hr);
        }
        plan.process(&mut buf, true);
        let write_len = (chunk_len + ir_len - 1).min(x.len() - pos);
        for i in 0..write_len {
            out[pos + i] += buf[i].0;
        }
        pos += block;
    }
    out
}

fn approx_codec(
    x: &[f64],
    fs: usize,
    hp_hz: f64,
    lp_hz: f64,
    snr_db: f64,
    rng: &mut KeyedRng,
) -> Vec<f64> {
    let fs_f = fs as f64;
    let nyq = 0.48 * fs_f;
    let mut v = x.to_vec();
    if hp_hz > 1.0 && hp_hz < nyq {
        BiquadSection::highpass(hp_hz, fs_f, FRAC_1_SQRT_2).process_zero_phase(&mut v);
    }
    if lp_hz > hp_hz && lp_hz < nyq {
        BiquadSection::lowpass(lp_hz, fs_f, FRAC_1_SQRT_2).process_zero_phase(&mut v);
    }
    add_white_noise(&v, snr_db, rng)
}

fn ffmpeg_codec_spec(kind: ChannelKind) -> Option<(&'static [&'static str], &'static str)> {
    match kind {
        ChannelKind::Opus32k => Some((
            &["-c:a", "libopus", "-b:a", "32k", "-application", "voip"],
            "ogg",
        )),
        ChannelKind::Opus16k => Some((
            &["-c:a", "libopus", "-b:a", "16k", "-application", "voip"],
            "ogg",
        )),
        ChannelKind::Opus12k => Some((
            &["-c:a", "libopus", "-b:a", "12k", "-application", "voip"],
            "ogg",
        )),
        ChannelKind::Opus6k => Some((
            &["-c:a", "libopus", "-b:a", "6k", "-application", "voip"],
            "ogg",
        )),
        ChannelKind::G722 => Some((&["-ar", "16000", "-ac", "1", "-c:a", "g722"], "g722")),
        ChannelKind::Amr12k2 => Some((
            &[
                "-ar",
                "8000",
                "-ac",
                "1",
                "-c:a",
                "libopencore_amrnb",
                "-b:a",
                "12.2k",
            ],
            "amr",
        )),
        ChannelKind::Amr4k75 => Some((
            &[
                "-ar",
                "8000",
                "-ac",
                "1",
                "-c:a",
                "libopencore_amrnb",
                "-b:a",
                "4.75k",
            ],
            "amr",
        )),
        ChannelKind::Gsm => Some((
            &["-ar", "8000", "-ac", "1", "-c:a", "libgsm", "-f", "gsm"],
            "gsm",
        )),
        _ => None,
    }
}

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn create_exclusive(prefix: &str) -> Result<Self, String> {
        let base = std::env::temp_dir();
        let pid = std::process::id();
        let mut builder = DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt as _;
            builder.mode(0o700);
        }

        for attempt in 0u64..16 {
            let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let mut hasher = Sha256::new();
            hasher.update(prefix.as_bytes());
            hasher.update(pid.to_be_bytes());
            hasher.update(seq.to_be_bytes());
            hasher.update(nanos.to_be_bytes());
            hasher.update(attempt.to_be_bytes());
            #[cfg(unix)]
            {
                use std::io::Read as _;
                if let Ok(mut f) = fs::File::open("/dev/urandom") {
                    let mut rnd = [0u8; 16];
                    if f.read_exact(&mut rnd).is_ok() {
                        hasher.update(rnd);
                    }
                }
            }
            let digest = hasher.finalize();
            let mut suffix = String::with_capacity(24);
            for b in &digest[..12] {
                use std::fmt::Write as _;
                let _ = write!(&mut suffix, "{b:02x}");
            }
            let path = base.join(format!("{prefix}_{pid}_{suffix}"));
            match builder.create(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(format!("Failed to create exclusive temp dir: {e}")),
            }
        }
        Err("Failed to create exclusive temp dir after 16 attempts".to_string())
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn ffmpeg_roundtrip(
    x: &[f64],
    fs: usize,
    enc_args: &[&str],
    ext: &str,
) -> Result<Vec<f64>, String> {
    if x.is_empty() {
        return Ok(Vec::new());
    }
    let tmp = TempDirGuard::create_exclusive("phase_auth_ff")?;
    let in_wav = tmp.path.join("in.wav");
    let mid_file = tmp.path.join(format!("mid.{ext}"));
    let out_wav = tmp.path.join("out.wav");

    let clipped: Vec<f64> = x.iter().map(|&v| v.clamp(-0.99, 0.99)).collect();
    let wav_bytes = encode_wav_pcm16(&clipped, fs as u32)?;
    fs::write(&in_wav, wav_bytes).map_err(|e| format!("Failed to write temp WAV: {e}"))?;

    let enc = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(&in_wav)
        .args(enc_args)
        .arg(&mid_file)
        .output()
        .map_err(|e| format!("Failed to invoke ffmpeg: {e}"))?;
    if !enc.status.success() {
        return Err(format!(
            "ffmpeg encode failed ({ext}): {}",
            String::from_utf8_lossy(&enc.stderr).trim()
        ));
    }

    let fs_str = fs.to_string();
    let dec = Command::new("ffmpeg")
        .args(["-y", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(&mid_file)
        .args(["-ar", &fs_str, "-ac", "1", "-c:a", "pcm_s16le"])
        .arg(&out_wav)
        .output()
        .map_err(|e| format!("Failed to invoke ffmpeg decode: {e}"))?;
    if !dec.status.success() {
        return Err(format!(
            "ffmpeg decode failed ({ext}): {}",
            String::from_utf8_lossy(&dec.stderr).trim()
        ));
    }

    let decoded_bytes =
        fs::read(&out_wav).map_err(|e| format!("Failed to read decoded WAV: {e}"))?;

    let (y, _) = parse_wav_raw(&decoded_bytes, fs)?;
    if y.len() >= x.len() {
        Ok(y[..x.len()].to_vec())
    } else {
        let mut padded = vec![0.0; x.len()];
        padded[..y.len()].copy_from_slice(&y);
        Ok(padded)
    }
}

fn apply_codec(
    x: &[f64],
    kind: ChannelKind,
    fs: usize,
    mode: ChannelMode,
    rng: &mut KeyedRng,
) -> Result<Vec<f64>, String> {
    if mode != ChannelMode::FastApprox
        && let Some((enc_args, ext)) = ffmpeg_codec_spec(kind)
    {
        if ffmpeg_available() {
            match ffmpeg_roundtrip(x, fs, enc_args, ext) {
                Ok(y) => return Ok(y),
                Err(e) if mode == ChannelMode::FfmpegStrict => return Err(e),
                Err(_) => {} // fall back to pure-Rust approximation
            }
        } else if mode == ChannelMode::FfmpegStrict {
            return Err(
                "ffmpeg is not available on PATH for ChannelMode::FfmpegStrict".to_string(),
            );
        }
    }

    let y = match kind {
        ChannelKind::Opus32k => approx_codec(x, fs, 60.0, 7200.0, 34.0, rng),
        ChannelKind::Opus16k => approx_codec(x, fs, 120.0, 5200.0, 28.0, rng),
        ChannelKind::Opus12k => approx_codec(x, fs, 180.0, 4200.0, 24.0, rng),
        ChannelKind::Opus6k => approx_codec(x, fs, 260.0, 3400.0, 17.0, rng),
        ChannelKind::G722 => approx_codec(x, fs, 70.0, 6900.0, 31.0, rng),
        ChannelKind::Amr12k2 => approx_codec(x, fs, 260.0, 3550.0, 22.0, rng),
        ChannelKind::Amr4k75 => approx_codec(x, fs, 300.0, 3300.0, 14.0, rng),
        ChannelKind::Gsm => approx_codec(x, fs, 280.0, 3400.0, 18.0, rng),
        _ => x.to_vec(),
    };
    Ok(y)
}

/// Apply one of the 14 Phase-Auth channels plus uniform `[0, max_delay_s]` jitter delay.
pub fn apply_channel(
    x: &[f64],
    kind: ChannelKind,
    fs: usize,
    max_delay_s: f64,
    mode: ChannelMode,
    rng: &mut KeyedRng,
) -> Result<Vec<f64>, String> {
    if !max_delay_s.is_finite() || max_delay_s < 0.0 {
        return Err(format!(
            "max_delay_s must be non-negative, got {max_delay_s}"
        ));
    }
    let y = match kind {
        ChannelKind::Clean => return Ok(x.to_vec()),
        ChannelKind::NoiseWhite20 => add_white_noise(x, 20.0, rng),
        ChannelKind::NoiseWhite10 => add_white_noise(x, 10.0, rng),
        ChannelKind::Babble10 => {
            let babble = synthetic_babble(x.len(), fs, rng)?;
            add_noise(x, &babble, 10.0)
        }
        ChannelKind::Reverb03 => apply_reverb(x, 0.3, fs, rng),
        ChannelKind::Reverb06 => apply_reverb(x, 0.6, fs, rng),
        codec if codec.is_codec() => apply_codec(x, codec, fs, mode, rng)?,
        _ => x.to_vec(),
    };

    let max_delay_samples = (max_delay_s * (fs as f64)).round() as usize;
    Ok(add_delay(&y, max_delay_samples, rng))
}
