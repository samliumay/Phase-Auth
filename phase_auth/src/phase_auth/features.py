"""Blind LPC-STFT phase feature extraction with public decoy normalization.

Because an all-pass filter leaves the speech magnitude spectrum unchanged, linear
predictive coding (LPC) estimates the same vocal-tract envelope and isolates the
dispersed glottal excitation residual `e[n]`. For each active 1 s window, this
module extracts a 12-dimensional delay- and scale-invariant feature vector across
candidate clock offsets `w - tol .. w + tol`, normalized against `D` deterministic
public decoy filters:

    1. `gd_corr`, `gd_corr_z`: Pearson correlation between the 8 ms pulse-aligned
       residual group-delay profile (250-3500 Hz) and the candidate filter's
       analytic group delay, plus its decoy z-score.
    2. `dphase_coh`, `dphase_coh_z`, `dphase_coh_margin`: Gain in peak-centered
       STFT unit-phasor coherence after applying `H^{-1}(z)`, plus decoy z-score
       and margin over the best decoy.
    3. `dk`, `dk_z`, `dk_margin`, `dcrest_z`: Mean active-frame log-kurtosis and
       log-crest-factor gains after `H^{-1}(z)` re-compresses the glottal pulses.
    4. `dk_low_z`, `dk_mid_z`, `dk_high_z`: Decoy-normalized log-kurtosis gains
       in three 2nd-order Butterworth sub-bands covering `[400, 3200]` Hz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal
from scipy.linalg import solve_toeplitz

from .carrier import AllPassFilter, decoy_filters, window_filter
from .config import CarrierConfig, DetectorConfig
from .keys import CallContext, Direction

FEATURE_NAMES: tuple[str, ...] = (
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
)

# Three sub-bands covering the keyed pole range [400, 3200] Hz
SUBBANDS_HZ: tuple[tuple[float, float], ...] = (
    (400.0, 1200.0),
    (1200.0, 2200.0),
    (2200.0, 3200.0),
)

_PULSE_WIN = 128  # 8 ms at 16 kHz (~1 pitch period, avoids pitch-comb interference)
_PULSE_HALF = _PULSE_WIN // 2
_PULSE_FFT = 256
_WIN_PULSE = np.hanning(_PULSE_WIN)
_REL_PULSE = np.arange(-_PULSE_HALF, _PULSE_HALF)[None, :]
_N_IDX_FFT = np.arange(_PULSE_FFT, dtype=np.float64)[None, :]


@dataclass(frozen=True)
class WindowFeatures:
    """Extracted 12-D candidate phase features for one discrete speech window.

    Attributes:
        window_index: Absolute window index `w` on the shared call clock.
        voiced_fraction: Fraction of analysis frames passing the energy VAD gate in `[0, 1]`.
        active: Whether the window passed `min_voiced_fraction` and has at least 3 active frames.
        candidates: Array of shape `(2 * clock_tolerance + 1, 12)` holding features for
            offsets `-tol .. +tol` (all zeros when `active` is `False`).
    """

    window_index: int
    voiced_fraction: float
    active: bool
    # Shape (2*clock_tol + 1, len(FEATURE_NAMES)) for offsets -tol..+tol
    candidates: np.ndarray


def _frame_indices(n: int, frame_len: int, hop_len: int) -> np.ndarray:
    """Return integer index matrix of shape `(n_frames, frame_len)` for framing."""
    n_frames = 1 + (n - frame_len) // hop_len
    return np.arange(frame_len)[None, :] + hop_len * np.arange(n_frames)[:, None]


def _frame_signal(x: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    """Slice 1-D signal `x` into overlapping frames, zero-padding if shorter than `frame_len`."""
    if len(x) < frame_len:
        x = np.pad(x, (0, frame_len - len(x)))
    return x[_frame_indices(len(x), frame_len, hop_len)]


def lpc_residual(x: np.ndarray, order: int, frame_len: int, hop_len: int) -> np.ndarray:
    """Compute a continuous LPC excitation residual via 50%-overlap Hann overlap-add.

    Solves the Toeplitz Yule-Walker equations per Hann-windowed frame using
    Levinson recursion (`scipy.linalg.solve_toeplitz`) with `1e-5` diagonal
    loading for numerical stability, then applies the FIR whitening filter `A(z)`
    and reconstructs the residual via squared-Hann overlap-add.

    Args:
        x: 1-D speech waveform of shape `(N,)`.
        order: Linear prediction order `p >= 1` (default 16).
        frame_len: Frame length in samples (must exceed `order`).
        hop_len: Hop size in samples (`>= 1`).

    Returns:
        1-D float64 LPC residual of exact shape `(N,)`. Returns a copy of `x` if
        `len(x) < frame_len`.
    """
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order}")
    if frame_len <= order:
        raise ValueError(f"frame_len ({frame_len}) must exceed order ({order})")
    if hop_len < 1:
        raise ValueError(f"hop_len must be >= 1, got {hop_len}")

    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < frame_len:
        return x.copy()

    win = np.hanning(frame_len)
    fidx = _frame_indices(n, frame_len, hop_len)
    frames = x[fidx]
    wframes = frames * win[None, :]

    # Fast FFT-based autocorrelation for all frames at once
    nfft = 1 << int(np.ceil(np.log2(2 * frame_len - 1)))
    spec = np.fft.rfft(wframes, n=nfft, axis=1)
    acorr = np.fft.irfft(spec.real * spec.real + spec.imag * spec.imag, n=nfft, axis=1)[:, : order + 1]

    out = np.zeros(n, dtype=np.float64)
    norm = np.zeros(n, dtype=np.float64)
    win2 = win * win

    for i in range(len(frames)):
        s = i * hop_len
        seg = frames[i]
        r = acorr[i]
        if r[0] < 1e-12 or not np.all(np.isfinite(r)):
            res = seg
        else:
            # Tikhonov-regularized Yule-Walker: (R + 1e-5 * r[0] * I) a = -r_{1..p}
            # prevents ill-conditioning on low-energy or near-sinusoidal frames.
            r0 = r.copy()
            r0[0] *= 1.0 + 1e-5
            try:
                a_tail = solve_toeplitz(r0[:order], -r0[1 : order + 1])
                a = np.concatenate(([1.0], a_tail))
                res = signal.lfilter(a, [1.0], seg)
            except np.linalg.LinAlgError:
                res = seg
        out[s : s + frame_len] += res * win
        norm[s : s + frame_len] += win2

    mask = norm > 1e-8
    out[mask] /= norm[mask]
    return out


def active_frame_mask(x: np.ndarray, frame_len: int, hop_len: int, active_db: float) -> np.ndarray:
    """Identify active speech frames within `active_db` of the 95th-percentile frame energy.

    Args:
        x: 1-D audio segment.
        frame_len: Frame length in samples.
        hop_len: Hop size in samples.
        active_db: Dynamic range threshold in dB below the 95th-percentile frame energy.

    Returns:
        Boolean array of shape `(n_frames,)`. All `False` if peak frame energy `< 1e-10`.
    """
    frames = _frame_signal(x, frame_len, hop_len)
    energies = np.mean(frames * frames, axis=1)
    peak = float(np.percentile(energies, 95))
    if peak < 1e-10 or not np.isfinite(peak):
        return np.zeros(len(energies), dtype=bool)
    thresh = peak * (10.0 ** (-active_db / 10.0))
    return energies >= thresh


def residual_group_delay_profile(
    e: np.ndarray,
    active_fidx: np.ndarray,
    fs: int,
    frame_len: int,
    band_low_hz: float,
    band_high_hz: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the single-pulse STFT group-delay profile (samples) across active frames.

    Isolates an 8 ms (`_PULSE_WIN = 128` samples at 16 kHz) Hann-windowed slice
    around each active frame's dominant 2 ms-smoothed energy pulse, avoiding
    pitch-comb zeros that corrupt 32 ms group-delay estimates. Evaluates exact
    DFT group delay `Re(X_r * conj(X)) / (|X|^2 + 1e-10)`, subtracts each frame's
    magnitude-weighted mean group delay (canceling pulse position and constant
    channel delay), and pools across frames with `|X|^2` weights.

    Args:
        e: 1-D LPC residual waveform of length `win`.
        active_fidx: Integer index matrix of shape `(F_active, frame_len)`.
        fs: Sample rate in Hz.
        frame_len: Analysis frame length in samples (must exceed `_PULSE_WIN`).
        band_low_hz: Lower frequency limit in Hz.
        band_high_hz: Upper frequency limit in Hz.

    Returns:
        Tuple `(band_freqs, profile)` where `band_freqs` holds the selected FFT
        bin frequencies in Hz and `profile` holds the pooled group delay in samples.
    """
    if frame_len <= _PULSE_WIN:
        raise ValueError(f"frame_len ({frame_len}) must exceed pulse window ({_PULSE_WIN})")
    frames = e[active_fidx]
    freqs = np.fft.rfftfreq(_PULSE_FFT, d=1.0 / fs)
    band = (freqs >= band_low_hz) & (freqs <= band_high_hz)
    band_freqs = freqs[band]
    if len(frames) == 0 or len(band_freqs) == 0:
        return band_freqs, np.zeros_like(band_freqs)

    sq = frames * frames
    csum = np.pad(np.cumsum(sq, axis=1), ((0, 0), (1, 0)))
    k_sm = 32
    env = (csum[:, k_sm:] - csum[:, :-k_sm]) / float(k_sm)
    # env[:, j] averages sq[:, j : j + k_sm], centered at j + k_sm // 2
    j_lo = _PULSE_HALF - k_sm // 2
    j_hi = frame_len - _PULSE_HALF - k_sm // 2
    peaks = _PULSE_HALF + np.argmax(env[:, j_lo:j_hi], axis=1)

    segs = frames[np.arange(len(frames))[:, None], peaks[:, None] + _REL_PULSE] * _WIN_PULSE[None, :]
    pad = np.zeros((len(frames), _PULSE_FFT), dtype=np.float64)
    pad[:, :_PULSE_WIN] = segs

    # Exact DFT group-delay identity (no phase unwrapping):
    #   tau(w) = -d/dw arg X(w) = Re{ X_n(w) * conj(X(w)) } / |X(w)|^2,
    # where X_n(w) = DFT{ n * x[n] }. Subtracting each frame's magnitude-weighted
    # mean cancels pulse offset and constant channel delay.
    spec = np.fft.rfft(pad, axis=1)[:, band]
    spec_r = np.fft.rfft(pad * _N_IDX_FFT, axis=1)[:, band]

    mag2 = spec.real * spec.real + spec.imag * spec.imag
    num = spec_r.real * spec.real + spec_r.imag * spec.imag
    gd = np.clip(num / (mag2 + 1e-10), -_PULSE_HALF, _PULSE_WIN + _PULSE_HALF)

    frame_w = mag2 / (np.sum(mag2, axis=1, keepdims=True) + 1e-12)
    gd_centered = gd - np.sum(gd * frame_w, axis=1, keepdims=True)
    profile = np.sum(gd_centered * mag2, axis=0) / (np.sum(mag2, axis=0) + 1e-12)
    return band_freqs, profile


def _stft_phase_coherence(
    sig: np.ndarray,
    active_fidx: np.ndarray,
    frame_len: int,
    band_mask: np.ndarray,
) -> float:
    """Compute mean unit-magnitude STFT phase coherence around each active frame's peak pulse.

    Centers an 8 ms Hann slice on the maximum-amplitude sample in each active
    frame, rotates the peak to sample 0 via `ifftshift`, takes a 256-point `rfft`
    (zero-padded on the right, which further penalizes dispersed pre-ringing energy
    relative to a sharp re-compressed impulse at sample 0), and averages the
    resultant length `|mean_k(X[k] / |X[k]|)|` over in-band bins and active frames.

    Args:
        sig: 1-D residual (or inverse-filtered residual) waveform.
        active_fidx: Integer index matrix of shape `(F_active, frame_len)`.
        frame_len: Analysis frame length in samples (must exceed `_PULSE_WIN`).
        band_mask: Boolean frequency-bin mask of length `_PULSE_FFT // 2 + 1`.

    Returns:
        Scalar phase coherence in `[0, 1]`.
    """
    if frame_len <= _PULSE_WIN:
        raise ValueError(f"frame_len ({frame_len}) must exceed pulse window ({_PULSE_WIN})")
    frames = sig[active_fidx]
    if len(frames) == 0 or not np.any(band_mask):
        return 0.0
    peaks = _PULSE_HALF + np.argmax(np.abs(frames[:, _PULSE_HALF : frame_len - _PULSE_HALF]), axis=1)
    segs = frames[np.arange(len(frames))[:, None], peaks[:, None] + _REL_PULSE] * _WIN_PULSE[None, :]
    # Circularly rotate the centered pulse peak from n = N/2 to n = 0 (zero-phase
    # alignment) so an un-dispersed impulse has zero linear phase slope across bins,
    # maximizing the unit-phasor resultant length |mean_k(X[k] / |X[k]|)|.
    segs_z = np.fft.ifftshift(segs, axes=1)
    spec = np.fft.rfft(segs_z, n=_PULSE_FFT, axis=1)[:, band_mask]
    phasors = spec / (np.abs(spec) + 1e-10)
    return float(np.mean(np.abs(np.mean(phasors, axis=1))))


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Compute scale- and offset-invariant Pearson correlation between 1-D arrays."""
    if len(a) == 0 or len(b) == 0:
        return 0.0
    a0 = a - np.mean(a)
    b0 = b - np.mean(b)
    denom = float(np.sqrt(np.dot(a0, a0) * np.dot(b0, b0)))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a0, b0) / denom)


def _frame_log_kurtosis_and_crest(sig: np.ndarray, active_fidx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame log-kurtosis and log-crest-factor (scale-invariant sharpness metrics)."""
    frames = sig[active_fidx]
    sq = frames * frames
    e2 = np.mean(sq, axis=1) + 1e-12
    e4 = np.mean(sq * sq, axis=1) + 1e-24
    kurt = e4 / (e2 * e2)
    peak = np.max(np.abs(frames), axis=1) + 1e-12
    crest = peak / np.sqrt(e2)
    return np.log(kurt), np.log(crest)


def _subband_sos_bank(fs: int) -> list[np.ndarray]:
    """Build 2nd-order Butterworth bandpass SOS filters for `SUBBANDS_HZ`."""
    nyq = 0.5 * fs
    return [signal.butter(2, [lo / nyq, hi / nyq], btype="band", output="sos") for lo, hi in SUBBANDS_HZ]


def _eval_filter_stats(
    e: np.ndarray,
    active_fidx: np.ndarray,
    frame_len: int,
    band_freqs: np.ndarray,
    band_mask: np.ndarray,
    gd_profile: np.ndarray,
    base_pc: float,
    base_lk: np.ndarray,
    base_lc: np.ndarray,
    base_sub_lk: list[np.ndarray],
    sub_sos: list[np.ndarray],
    flt: AllPassFilter,
) -> tuple[float, float, float, float, list[float]]:
    """Compute raw `(gd_corr, dpc, dk, dcrest, [sub_dk...])` for one candidate or decoy filter."""
    gd_c = _pearson_corr(gd_profile, flt.group_delay_samples(band_freqs))
    e_inv = flt.apply_inverse(e)
    dpc = _stft_phase_coherence(e_inv, active_fidx, frame_len, band_mask) - base_pc
    lk, lc = _frame_log_kurtosis_and_crest(e_inv, active_fidx)
    dk = float(np.mean(lk - base_lk))
    dc = float(np.mean(lc - base_lc))
    sub_dks = []
    for sos, b_lk in zip(sub_sos, base_sub_lk, strict=True):
        sb = signal.sosfilt(sos, e_inv)
        s_lk, _ = _frame_log_kurtosis_and_crest(sb, active_fidx)
        sub_dks.append(float(np.mean(s_lk - b_lk)))
    return gd_c, dpc, dk, dc, sub_dks


def _zscore_and_margin(target: float, decoy_vals: np.ndarray) -> tuple[float, float]:
    """Normalize a raw target statistic against decoy statistics as `(z_score, max_margin)`."""
    if len(decoy_vals) == 0:
        raise ValueError("decoy_vals must be non-empty")
    mean = float(np.mean(decoy_vals))
    std = float(np.std(decoy_vals))
    return (target - mean) / (std + 1e-6), target - float(np.max(decoy_vals))


def extract_signal_features(
    y: np.ndarray,
    ctx: CallContext,
    direction: Direction,
    carrier_cfg: CarrierConfig,
    det_cfg: DetectorConfig,
    strength: float | None = None,
    quality_gate_top_frac: float | None = None,
) -> list[WindowFeatures]:
    """Extract window-by-window 12-D candidate phase features for a received speech side.

    Processes complete `carrier_cfg.window`-sample windows (`n_windows = len(y) // win`;
    any trailing partial window shorter than `window_s` is ignored). The `D` public
    decoys for window `w` are evaluated once per window and shared across the
    clock-tolerance offsets `w - tol .. w + tol`, keeping all offsets on an
    identical decoy baseline.

    Args:
        y: Received mono speech waveform of shape `(N,)`.
        ctx: Expected shared call context.
        direction: Expected stream direction (`A_TO_B` or `B_TO_A`).
        carrier_cfg: Carrier configuration matching the transmitter.
        det_cfg: Detector feature-extraction configuration.
        strength: Optional embedding strength multiplier override.
        quality_gate_top_frac: Optional override for `det_cfg.quality_gate_top_frac`
            in `(0, 1]` (fraction of sharpest active frames to retain per window
            when more than 8 active frames exist; `1.0` disables gating).

    Returns:
        List of `len(y) // carrier_cfg.window` `WindowFeatures` objects.

    Raises:
        ValueError: If `y` is not 1-D, `frame_len <= _PULSE_WIN`, or
            `quality_gate_top_frac` is outside `(0, 1]`.
    """
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError(f"extract_signal_features expects a 1-D mono signal, got shape {y.shape}")
    q_frac = det_cfg.quality_gate_top_frac if quality_gate_top_frac is None else quality_gate_top_frac
    if not (0.0 < q_frac <= 1.0):
        raise ValueError(f"quality_gate_top_frac must be in (0, 1], got {q_frac}")
    fs = carrier_cfg.fs
    win = carrier_cfg.window
    frame_len = int(round(det_cfg.frame_s * fs))
    hop_len = int(round(det_cfg.hop_s * fs))
    if frame_len <= _PULSE_WIN:
        raise ValueError(f"Detector frame_len ({frame_len}) must exceed pulse window ({_PULSE_WIN})")
    tol = det_cfg.clock_tolerance
    offsets = range(-tol, tol + 1)
    n_windows = len(y) // win
    sub_sos = _subband_sos_bank(fs)
    freqs_all = np.fft.rfftfreq(_PULSE_FFT, d=1.0 / fs)
    band_mask = (freqs_all >= det_cfg.band_low_hz) & (freqs_all <= det_cfg.band_high_hz)
    all_fidx = _frame_indices(win, frame_len, hop_len)

    results: list[WindowFeatures] = []
    for idx in range(n_windows):
        w = ctx.start_window + idx
        seg = y[idx * win : (idx + 1) * win]
        amask = active_frame_mask(seg, frame_len, hop_len, det_cfg.active_db)
        vfrac = float(np.mean(amask)) if len(amask) > 0 else 0.0
        if vfrac < det_cfg.min_voiced_fraction or int(np.sum(amask)) < 3:
            results.append(
                WindowFeatures(
                    window_index=w,
                    voiced_fraction=vfrac,
                    active=False,
                    candidates=np.zeros((2 * tol + 1, len(FEATURE_NAMES)), dtype=np.float64),
                )
            )
            continue

        active_fidx = all_fidx[amask]
        e = lpc_residual(seg, det_cfg.lpc_order, frame_len, hop_len)
        if 0.0 < q_frac < 1.0 and len(active_fidx) > 8:
            # Optional frame-quality gate: retain the sharpest glottal-pulse frames
            # (highest residual log-kurtosis + log-crest) to suppress diffuse noise/reverb tails.
            q_lk, q_lc = _frame_log_kurtosis_and_crest(e, active_fidx)
            k_keep = max(8, int(round(len(active_fidx) * q_frac)))
            keep_idx = np.sort(np.argsort(q_lk + q_lc)[-k_keep:])
            active_fidx = active_fidx[keep_idx]
        band_freqs, gd_profile = residual_group_delay_profile(
            e, active_fidx, fs, frame_len, det_cfg.band_low_hz, det_cfg.band_high_hz
        )
        base_pc = _stft_phase_coherence(e, active_fidx, frame_len, band_mask)
        base_lk, base_lc = _frame_log_kurtosis_and_crest(e, active_fidx)
        base_sub_lk = [
            _frame_log_kurtosis_and_crest(signal.sosfilt(sos, e), active_fidx)[0] for sos in sub_sos
        ]

        # Evaluate window w's D public decoys once and share across w-tol..w+tol
        decoys = decoy_filters(w, det_cfg.decoys, carrier_cfg, strength=strength)
        d_stats = [
            _eval_filter_stats(
                e,
                active_fidx,
                frame_len,
                band_freqs,
                band_mask,
                gd_profile,
                base_pc,
                base_lk,
                base_lc,
                base_sub_lk,
                sub_sos,
                d,
            )
            for d in decoys
        ]
        d_gd = np.array([s[0] for s in d_stats], dtype=np.float64)
        d_dpc = np.array([s[1] for s in d_stats], dtype=np.float64)
        d_dk = np.array([s[2] for s in d_stats], dtype=np.float64)
        d_dc = np.array([s[3] for s in d_stats], dtype=np.float64)
        d_sub = [np.array([s[4][j] for s in d_stats], dtype=np.float64) for j in range(len(SUBBANDS_HZ))]

        cand_rows = []
        for delta in offsets:
            target = window_filter(ctx, direction, w + delta, carrier_cfg, strength=strength)
            t_gd, t_dpc, t_dk, t_dc, t_sub = _eval_filter_stats(
                e,
                active_fidx,
                frame_len,
                band_freqs,
                band_mask,
                gd_profile,
                base_pc,
                base_lk,
                base_lc,
                base_sub_lk,
                sub_sos,
                target,
            )
            gd_z, _ = _zscore_and_margin(t_gd, d_gd)
            dpc_z, dpc_margin = _zscore_and_margin(t_dpc, d_dpc)
            dk_z, dk_margin = _zscore_and_margin(t_dk, d_dk)
            dc_z, _ = _zscore_and_margin(t_dc, d_dc)
            sub_zs = [_zscore_and_margin(t_sub[j], d_sub[j])[0] for j in range(len(SUBBANDS_HZ))]
            cand_rows.append(
                np.array(
                    [
                        t_gd,
                        gd_z,
                        t_dpc,
                        dpc_z,
                        dpc_margin,
                        t_dk,
                        dk_z,
                        dk_margin,
                        dc_z,
                        sub_zs[0],
                        sub_zs[1],
                        sub_zs[2],
                    ],
                    dtype=np.float64,
                )
            )

        results.append(
            WindowFeatures(
                window_index=w,
                voiced_fraction=vfrac,
                active=True,
                candidates=np.vstack(cand_rows),
            )
        )
    return results
