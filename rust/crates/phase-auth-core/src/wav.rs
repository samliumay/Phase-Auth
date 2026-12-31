//! Hardened pure-Rust RIFF/WAVE parser and PCM-16 encoder.
//!
//! Security properties:
//! - Caps raw WAV bytes at 16 MiB (`MAX_WAV_BYTES`) and base64 strings at `MAX_WAV_BASE64_LEN`
//! - Caps resampled duration at 60 s (`MAX_RESAMPLED_SAMPLES`)
//! - Supports PCM 8/16/24-bit and IEEE Float32, 4 kHz–192 kHz, 1–8 channels
//! - Uses `checked_mul` and `saturating_add` throughout with zero panics on malformed input

use std::f64::consts::FRAC_1_SQRT_2;
use std::fs;
use std::io::Read as _;
use std::path::Path;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;

use crate::config::DEFAULT_SAMPLE_RATE;
use crate::dsp::{BiquadSection, normalize_peak};

pub const MAX_WAV_BYTES: usize = 16 * 1024 * 1024; // 16 MiB raw WAV cap
pub const MAX_WAV_BASE64_LEN: usize = MAX_WAV_BYTES.div_ceil(3) * 4 + 4;
pub const MIN_WAV_SAMPLE_RATE: u32 = 4_000;
pub const MAX_WAV_SAMPLE_RATE: u32 = 192_000;
pub const MAX_WAV_CHANNELS: usize = 8;
pub const MAX_WAV_DURATION_S: usize = 60;
pub const MAX_RESAMPLED_SAMPLES: usize = MAX_WAV_DURATION_S * DEFAULT_SAMPLE_RATE;

/// Parse raw RIFF/WAVE bytes into mono `target_sr` Hz speech, without high-pass/normalization.
pub fn parse_wav_raw(bytes: &[u8], target_sr: usize) -> Result<(Vec<f64>, u32), String> {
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
    if target_sr < (MIN_WAV_SAMPLE_RATE as usize) || target_sr > (MAX_WAV_SAMPLE_RATE as usize) {
        return Err(format!(
            "Invalid target sample rate: {target_sr} Hz (expected {MIN_WAV_SAMPLE_RATE}..={MAX_WAV_SAMPLE_RATE} Hz)"
        ));
    }

    let mut pos = 12usize;
    let mut audio_format: Option<u16> = None;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    while pos.saturating_add(8) <= bytes.len() {
        let chunk_id = &bytes[pos..pos + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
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
        let next_pos = body_start.saturating_add(padded);
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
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

    let max_resampled = MAX_WAV_DURATION_S
        .checked_mul(target_sr)
        .ok_or_else(|| "Target resampled limit overflow".to_string())?;
    let target_len_u64 = (n_frames as u64)
        .checked_mul(target_sr as u64)
        .ok_or_else(|| "WAV resampled length overflow".to_string())?
        / (sr as u64);
    let target_len = usize::try_from(target_len_u64.max(1))
        .map_err(|_| "WAV resampled length exceeds platform limits".to_string())?;
    if target_len > max_resampled {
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
                _ => return Err("Unsupported WAV encoding".to_string()),
            };
            acc += sample;
        }
        mono.push(acc / (ch as f64));
    }

    let resampled = if sr as usize == target_sr {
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

    Ok((resampled, sr))
}

/// Parse a RIFF/WAVE file into 16 kHz mono speech with 80 Hz telephony high-pass and
/// peak normalization (`0.75`). Requires at least 1.0 second of audio.
pub fn parse_wav_mono_16k(bytes: &[u8]) -> Result<(Vec<f64>, u32), String> {
    let (mut resampled, sr) = parse_wav_raw(bytes, DEFAULT_SAMPLE_RATE)?;
    if resampled.len() < DEFAULT_SAMPLE_RATE {
        return Err("WAV audio must be at least 1.0 second long".to_string());
    }
    let hp = BiquadSection::highpass(80.0, DEFAULT_SAMPLE_RATE as f64, FRAC_1_SQRT_2);
    hp.process_in_place(&mut resampled);
    normalize_peak(&mut resampled, 0.75);
    Ok((resampled, sr))
}

/// Decode a base64-encoded WAV payload with pre-decode size enforcement.
pub fn parse_wav_base64_mono_16k(encoded: &str) -> Result<(Vec<f64>, u32), String> {
    let trimmed = encoded.trim();
    if trimmed.len() > MAX_WAV_BASE64_LEN {
        return Err(format!(
            "WAV upload exceeds maximum allowed size ({} MiB)",
            MAX_WAV_BYTES / (1024 * 1024)
        ));
    }
    let raw_bytes = BASE64_STANDARD
        .decode(trimmed)
        .map_err(|e| format!("Failed to decode WAV base64 payload: {e}"))?;
    parse_wav_mono_16k(&raw_bytes)
}

/// Read a WAV file from disk using a bounded `.take(MAX_WAV_BYTES + 1)` reader
/// so FIFOs, special files, and TOCTOU races cannot cause unbounded reads.
pub fn read_wav_mono_16k(path: &Path) -> Result<(Vec<f64>, u32), String> {
    let file = fs::File::open(path)
        .map_err(|e| format!("Failed to open WAV file '{}': {e}", path.display()))?;
    let mut bytes = Vec::new();
    file.take((MAX_WAV_BYTES as u64) + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("Failed to read WAV file '{}': {e}", path.display()))?;
    if bytes.len() > MAX_WAV_BYTES {
        return Err(format!(
            "WAV file '{}' exceeds maximum allowed size ({} MiB)",
            path.display(),
            MAX_WAV_BYTES / (1024 * 1024)
        ));
    }
    parse_wav_mono_16k(&bytes)
}

/// Encode mono `f64` samples in `[-1.0, 1.0]` as a standard 16-bit PCM RIFF/WAVE byte buffer.
pub fn encode_wav_pcm16(samples: &[f64], sample_rate: u32) -> Result<Vec<u8>, String> {
    let data_bytes_usize = samples
        .len()
        .checked_mul(2)
        .ok_or_else(|| "WAV sample count overflow".to_string())?;
    let data_bytes = u32::try_from(data_bytes_usize)
        .map_err(|_| "WAV data chunk exceeds 4 GiB RIFF limit".to_string())?;
    let riff_size = data_bytes
        .checked_add(36)
        .ok_or_else(|| "WAV RIFF size overflow".to_string())?;
    let byte_rate = sample_rate
        .checked_mul(2)
        .ok_or_else(|| "WAV byte rate overflow".to_string())?;

    let mut buf = Vec::with_capacity(44 + data_bytes_usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk length
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&sample_rate.to_le_bytes());
    buf.extend_from_slice(&byte_rate.to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());

    for &s in samples {
        let clamped = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (clamped * 32767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    Ok(buf)
}
