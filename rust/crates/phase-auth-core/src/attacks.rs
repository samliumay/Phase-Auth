//! Adversarial attack generators covering all 8 threat classes across families A1–A5:
//! - A1: `unmarked`, `wrong_key`
//! - A2: `stale_1` (inside `w +- 1` tolerance), `stale_3` (outside tolerance), `other_call`
//! - A3: `reflection` (opposite direction reflected back)
//! - A4: `random_strong` (6-section unkeyed all-pass at `r = 0.97`)
//! - A5: `griffin_lim` (32-iteration STFT magnitude-only phase destruction)

use std::f64::consts::PI;

use crate::config::{AttackConfig, AttackKind, CarrierConfig};
use crate::dsp::{AllPassFilter, FftPlan, embed_signal, hann_window};
use crate::keys::{CallContext, Direction, KeyedRng};

/// Reconstruct mono audio from its STFT magnitude alone via iterative Griffin-Lim.
/// Uses a 32 ms Hann window (512 samples at 16 kHz) with 8 ms hop (75% overlap).
pub fn griffin_lim_resynth(x: &[f64], fs: usize, n_iter: usize, rng: &mut KeyedRng) -> Vec<f64> {
    let n = x.len();
    let frame_len = ((0.032 * (fs as f64)).round() as usize)
        .max(64)
        .next_power_of_two();
    if n < frame_len {
        return x.to_vec();
    }
    let hop = (frame_len / 4).max(1); // 75% overlap
    let win = hann_window(frame_len);
    let win2: Vec<f64> = win.iter().map(|&w| w * w).collect();
    let n_frames = 1 + (n - frame_len) / hop;
    let plan = FftPlan::new(frame_len);

    let mut mags: Vec<Vec<f64>> = Vec::with_capacity(n_frames);
    let mut spec: Vec<Vec<(f64, f64)>> = Vec::with_capacity(n_frames);
    let mut buf = vec![(0.0, 0.0); frame_len];

    for f in 0..n_frames {
        let s = f * hop;
        for i in 0..frame_len {
            buf[i] = (x[s + i] * win[i], 0.0);
        }
        plan.process(&mut buf, false);
        let mag: Vec<f64> = buf.iter().map(|&(r, im)| r.hypot(im)).collect();

        // Random Hermitian-symmetric initial phase on [-pi, pi]
        let mut init = vec![(0.0, 0.0); frame_len];
        init[0] = (mag[0], 0.0);
        init[frame_len / 2] = (mag[frame_len / 2], 0.0);
        for k in 1..(frame_len / 2) {
            let ph = rng.uniform(-PI, PI);
            let (si, co) = ph.sin_cos();
            let val = (mag[k] * co, mag[k] * si);
            init[k] = val;
            init[frame_len - k] = (val.0, -val.1);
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
            plan.process(&mut buf, true);
            let s = f * hop;
            for i in 0..frame_len {
                y[s + i] += buf[i].0 * win[i];
                norm[s + i] += win2[i];
            }
        }
        for i in 0..n {
            if norm[i] > 1e-8 {
                y[i] /= norm[i];
            }
        }
        for f in 0..n_frames {
            let s = f * hop;
            for i in 0..frame_len {
                buf[i] = (y[s + i] * win[i], 0.0);
            }
            plan.process(&mut buf, false);
            for k in 0..frame_len {
                let (r, im) = buf[k];
                let m_est = r.hypot(im).max(1e-12);
                let target_m = mags[f][k];
                spec[f][k] = (target_m * r / m_est, target_m * im / m_est);
            }
        }
    }

    y.fill(0.0);
    norm.fill(0.0);
    for (f, frame_spec) in spec.iter().enumerate() {
        buf.copy_from_slice(frame_spec);
        plan.process(&mut buf, true);
        let s = f * hop;
        for i in 0..frame_len {
            y[s + i] += buf[i].0 * win[i];
            norm[s + i] += win2[i];
        }
    }
    for i in 0..n {
        if norm[i] > 1e-8 {
            y[i] /= norm[i];
        }
    }
    y
}

fn apply_random_strong_allpass(
    x: &[f64],
    carrier_cfg: &CarrierConfig,
    atk_cfg: &AttackConfig,
    rng: &mut KeyedRng,
) -> Result<Vec<f64>, String> {
    let win = carrier_cfg.window_samples();
    let n_windows = x.len().div_ceil(win);
    let mut out = vec![0.0; x.len()];
    let fs = carrier_cfg.fs as f64;

    for idx in 0..n_windows {
        let start = idx * win;
        let end = ((idx + 1) * win).min(x.len());
        let freqs: Vec<f64> = (0..atk_cfg.random_strong_sections)
            .map(|_| rng.uniform(carrier_cfg.f_low_hz, carrier_cfg.f_high_hz))
            .collect();
        let radii = vec![atk_cfg.random_strong_radius; atk_cfg.random_strong_sections];
        let flt = AllPassFilter::new(freqs, radii, fs)?;
        let seg = flt.apply(&x[start..end]);
        out[start..end].copy_from_slice(&seg);
    }
    Ok(out)
}

/// Produce an adversarial waveform to be verified against `(ctx, expected_direction)`.
#[allow(clippy::too_many_arguments)]
pub fn generate_attack(
    x: &[f64],
    ctx: &CallContext,
    expected_direction: Direction,
    kind: AttackKind,
    carrier_cfg: &CarrierConfig,
    atk_cfg: &AttackConfig,
    rng: &mut KeyedRng,
    strength_override: Option<f64>,
) -> Result<Vec<f64>, String> {
    carrier_cfg.validate()?;
    atk_cfg.validate()?;

    match kind {
        AttackKind::Unmarked => Ok(x.to_vec()),
        AttackKind::WrongKey => {
            let mut wrong_key = [0u8; 32];
            rng.fill_bytes(&mut wrong_key);
            while wrong_key == ctx.key {
                rng.fill_bytes(&mut wrong_key);
            }
            let wrong_ctx = CallContext {
                key: wrong_key,
                ..ctx.clone()
            };
            embed_signal(
                x,
                &wrong_ctx,
                expected_direction,
                carrier_cfg,
                strength_override,
            )
        }
        AttackKind::Stale1 => {
            let stale_ctx = CallContext {
                start_window: ctx.start_window - 1,
                ..ctx.clone()
            };
            embed_signal(
                x,
                &stale_ctx,
                expected_direction,
                carrier_cfg,
                strength_override,
            )
        }
        AttackKind::Stale3 => {
            let stale_ctx = CallContext {
                start_window: ctx.start_window - 3,
                ..ctx.clone()
            };
            embed_signal(
                x,
                &stale_ctx,
                expected_direction,
                carrier_cfg,
                strength_override,
            )
        }
        AttackKind::OtherCall => {
            let other_ctx = ctx.next_call();
            embed_signal(
                x,
                &other_ctx,
                expected_direction,
                carrier_cfg,
                strength_override,
            )
        }
        AttackKind::Reflection => embed_signal(
            x,
            ctx,
            expected_direction.opposite(),
            carrier_cfg,
            strength_override,
        ),
        AttackKind::RandomStrong => apply_random_strong_allpass(x, carrier_cfg, atk_cfg, rng),
        AttackKind::GriffinLim => {
            let marked = embed_signal(x, ctx, expected_direction, carrier_cfg, strength_override)?;
            Ok(griffin_lim_resynth(
                &marked,
                carrier_cfg.fs,
                atk_cfg.griffin_lim_iters,
                rng,
            ))
        }
    }
}
