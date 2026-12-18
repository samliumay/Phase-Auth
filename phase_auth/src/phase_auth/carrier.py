"""Keyed all-pass phase carrier: filter design, group-delay caps, and cross-faded embedding.

Each 1 s window embeds a secret cascade of `P` second-order causal all-pass
sections:

    H(z) = prod_{i=1..P} (r_i^2 - 2 r_i cos(theta_i) z^-1 + z^-2)
                        / (1     - 2 r_i cos(theta_i) z^-1 + r_i^2 z^-2)

Because the numerator is the reciprocal polynomial of the denominator,
`|H(e^{j omega})| == 1` identically at every frequency: the spectral magnitude
envelope of speech is preserved while local group delay is shaped according to
the Blauert-Laws (1978) audibility curve.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy import signal

from .config import CarrierConfig
from .keys import CallContext, Direction, keyed_rng, window_key


@dataclass(frozen=True)
class AllPassFilter:
    """Cascade of second-order causal all-pass sections with unit magnitude response.

    Attributes:
        freqs_hz: Pole center frequencies in Hz, length `P`.
        radii: Pole radii in `[0, 1)`, length `P`.
        sos: Second-order-section matrix of shape `(P, 6)` in SciPy `sosfilt` format.
        fs: Sample rate in Hz.
    """

    freqs_hz: tuple[float, ...]
    radii: tuple[float, ...]
    sos: np.ndarray  # shape (P, 6)
    fs: int

    def apply(self, x: np.ndarray) -> np.ndarray:
        """Apply the causal all-pass cascade `H(z)` to a 1-D waveform.

        Args:
            x: Input 1-D audio array of shape `(N,)`.

        Returns:
            Filtered 1-D array of shape `(N,)` with unchanged magnitude spectrum.
        """
        return signal.sosfilt(self.sos, x)

    def apply_inverse(self, x: np.ndarray) -> np.ndarray:
        """Apply the exact inverse `H^{-1}(z) = H(z^{-1})` via time-reversed filtering.

        For a unit-magnitude all-pass cascade, reversing the input, applying the
        causal filter `H(z)`, and reversing the output yields the anti-causal exact
        inverse (up to boundary transients).

        Args:
            x: Input 1-D audio or residual array of shape `(N,)`.

        Returns:
            Inverse-filtered 1-D array of shape `(N,)`.
        """
        return signal.sosfilt(self.sos, x[::-1])[::-1]

    def group_delay_samples(self, freqs_hz: np.ndarray) -> np.ndarray:
        """Evaluate total cascade group delay in samples at `freqs_hz`.

        Args:
            freqs_hz: 1-D array of frequencies in Hz.

        Returns:
            Total group delay in samples, matching the shape of `freqs_hz`.
        """
        w = 2.0 * np.pi * np.asarray(freqs_hz, dtype=np.float64) / self.fs
        total = np.zeros_like(w, dtype=np.float64)
        for sec in self.sos:
            _, gd = signal.group_delay((sec[:3], sec[3:]), w=w)
            total += gd
        return total

    def group_delay_ms(self, freqs_hz: np.ndarray) -> np.ndarray:
        """Evaluate total cascade group delay in milliseconds at `freqs_hz`.

        Args:
            freqs_hz: 1-D array of frequencies in Hz.

        Returns:
            Total group delay in milliseconds, matching the shape of `freqs_hz`.
        """
        return 1000.0 * self.group_delay_samples(freqs_hz) / self.fs


def threshold_ms_at(freq_hz: float, cfg: CarrierConfig) -> float:
    """Interpolate the Blauert-Laws peak group-delay audibility threshold in ms.

    Uses piecewise-linear interpolation in log-frequency space (`ln(f)`), clamped
    to endpoint values outside `[min(threshold_freqs_hz), max(threshold_freqs_hz)]`.

    Args:
        freq_hz: Query frequency in Hz.
        cfg: Carrier configuration holding the Blauert-Laws anchor knots.

    Returns:
        Target peak group-delay threshold in milliseconds.
    """
    log_f = np.log(np.asarray(cfg.threshold_freqs_hz, dtype=np.float64))
    vals = np.asarray(cfg.threshold_ms, dtype=np.float64)
    return float(np.interp(np.log(max(freq_hz, 1.0)), log_f, vals))


def _section_gd_at_pole(theta: float, r: float) -> float:
    """Compute exact group delay (samples) of one 2nd-order all-pass section at `w = theta`.

    Evaluates the analytic sum of the two conjugate first-order pole/zero pairs:
        gd(w) = (1 - r^2) / (1 + r^2 - 2r cos(w - theta))
              + (1 - r^2) / (1 + r^2 - 2r cos(w + theta))
    at `w = theta`.

    Args:
        theta: Digital pole angle `2 * pi * f / fs` in radians.
        r: Pole radius in `[0, 1)`.

    Returns:
        Exact group delay in samples at `w = theta`.
    """
    t1 = (1.0 + r) / max(1.0 - r, 1e-9)  # at w = theta, (1-r^2)/(1-r)^2 = (1+r)/(1-r)
    denom2 = 1.0 + r * r - 2.0 * r * np.cos(2.0 * theta)
    t2 = (1.0 - r * r) / max(denom2, 1e-9)
    return float(t1 + t2)


def radius_for_group_delay(freq_hz: float, target_ms: float, fs: int, max_r: float = 0.985) -> float:
    """Solve for pole radius `r` so a 2nd-order all-pass hits `target_ms` at `freq_hz`.

    Uses 40 steps of bisection on `[0.05, max_r]` (monotone increasing in `r` for
    pole frequencies well inside `(0, fs/2)`), achieving `< 1e-12` radius tolerance.

    Args:
        freq_hz: Pole center frequency in Hz.
        target_ms: Desired per-section peak group delay in milliseconds.
        fs: Sample rate in Hz.
        max_r: Stability upper bound on pole radius (default `0.985`).

    Returns:
        Pole radius `r` clamped to `[0.05, max_r]`.
    """
    theta = 2.0 * np.pi * freq_hz / fs
    target_samples = target_ms * fs / 1000.0
    if target_samples <= _section_gd_at_pole(theta, 0.05):
        return 0.05
    if target_samples >= _section_gd_at_pole(theta, max_r):
        return max_r
    lo, hi = 0.05, max_r
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _section_gd_at_pole(theta, mid) < target_samples:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def make_allpass(
    freqs_hz: list[float] | tuple[float, ...], radii: list[float] | tuple[float, ...], fs: int
) -> AllPassFilter:
    """Construct a causal second-order-section all-pass cascade from poles.

    Args:
        freqs_hz: Sequence of `P >= 1` pole frequencies in `(0, fs / 2)` Hz.
        radii: Sequence of `P` pole radii in `[0, 1)`.
        fs: Sample rate in Hz.

    Returns:
        An `AllPassFilter` with `sos` of shape `(P, 6)`.

    Raises:
        ValueError: If sequences are empty, mismatched in length, or violate
            stability (`0 <= r < 1`) or Nyquist (`0 < f < fs / 2`) bounds.
    """
    if len(freqs_hz) == 0:
        raise ValueError("freqs_hz and radii must contain at least one section")
    if len(freqs_hz) != len(radii):
        raise ValueError(f"freqs_hz ({len(freqs_hz)}) and radii ({len(radii)}) must match in length")
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}")

    sos_rows = []
    for f, r in zip(freqs_hz, radii, strict=True):
        f_val = float(f)
        r_val = float(r)
        if not (0.0 < f_val < 0.5 * fs):
            raise ValueError(f"Pole frequency {f_val} Hz must lie strictly inside (0, {0.5 * fs}) Hz")
        if not (0.0 <= r_val < 1.0):
            raise ValueError(f"Pole radius {r_val} must lie in [0, 1) for causal stability")
        th = 2.0 * np.pi * f_val / fs
        a1 = -2.0 * r_val * np.cos(th)
        a2 = r_val * r_val
        sos_rows.append([a2, a1, 1.0, 1.0, a1, a2])
    return AllPassFilter(
        freqs_hz=tuple(float(f) for f in freqs_hz),
        radii=tuple(float(r) for r in radii),
        sos=np.asarray(sos_rows, dtype=np.float64),
        fs=fs,
    )


def _draw_spaced_freqs(rng: np.random.Generator, cfg: CarrierConfig) -> list[float]:
    """Draw `P` sorted pole frequencies in `[f_low_hz, f_high_hz]` with minimum spacing.

    Uses shifted order statistics of uniform draws on `[0, span]`, which samples
    the constrained simplex uniformly in O(P log P) time without rejection loops.

    Args:
        rng: Pseudorandom generator (keyed or public decoy).
        cfg: Carrier configuration defining `sections`, `f_low_hz`, `f_high_hz`,
            and `min_spacing_hz`.

    Returns:
        Sorted list of `P` pole frequencies in Hz.

    Raises:
        ValueError: If `[f_low_hz, f_high_hz]` cannot accommodate `sections` poles
            at `min_spacing_hz` separation.
    """
    p = cfg.sections
    span = (cfg.f_high_hz - cfg.f_low_hz) - (p - 1) * cfg.min_spacing_hz
    if span <= 0:
        raise ValueError("Frequency range too narrow for sections * min_spacing_hz")
    # Order statistics of uniform draws on [0, span], shifted by i * min_spacing_hz:
    # exact uniform distribution over the constrained simplex, never loops.
    u = np.sort(rng.uniform(0.0, span, size=p))
    return [float(cfg.f_low_hz + u[i] + i * cfg.min_spacing_hz) for i in range(p)]


def filter_from_rng(
    rng: np.random.Generator, cfg: CarrierConfig, strength: float | None = None
) -> AllPassFilter:
    """Sample a `P`-section all-pass filter from `rng` under the Blauert-Laws cap.

    Each section's radius is solved individually to hit
    `threshold_ms_at(f_i, cfg) * strength` at its own pole frequency `f_i`.

    Args:
        rng: Pseudorandom generator.
        cfg: Carrier configuration.
        strength: Optional multiplier overriding `cfg.strength`.

    Returns:
        Constructed `AllPassFilter`.
    """
    s = cfg.strength if strength is None else strength
    freqs = _draw_spaced_freqs(rng, cfg)
    radii = [radius_for_group_delay(f, threshold_ms_at(f, cfg) * s, cfg.fs) for f in freqs]
    return make_allpass(freqs, radii, cfg.fs)


def window_filter(
    ctx: CallContext,
    direction: Direction,
    w: int,
    cfg: CarrierConfig,
    strength: float | None = None,
) -> AllPassFilter:
    """Derive the secret keyed all-pass filter for window `w` and stream `direction`.

    Args:
        ctx: Shared call context.
        direction: Stream direction (`A_TO_B` or `B_TO_A`).
        w: Absolute time-window index.
        cfg: Carrier configuration.
        strength: Optional embedding strength override.

    Returns:
        Keyed `AllPassFilter` for window `w`.
    """
    rng = keyed_rng(window_key(ctx, direction, w))
    return filter_from_rng(rng, cfg, strength=strength)


def decoy_filters(
    w: int,
    n_decoys: int,
    cfg: CarrierConfig,
    strength: float | None = None,
) -> list[AllPassFilter]:
    """Generate deterministic public decoy filters for window `w` (no secret key).

    Seeded via `SHA-256(b"phase_auth_decoy|" + w_int64_be)` so both verifier and
    any public auditor derive the identical decoy baseline for score normalization.

    Args:
        w: Absolute time-window index.
        n_decoys: Number of public decoy filters to generate (`>= 0`).
        cfg: Carrier configuration.
        strength: Optional embedding strength override.

    Returns:
        List of `n_decoys` public `AllPassFilter` instances.
    """
    if n_decoys < 0:
        raise ValueError(f"n_decoys must be non-negative, got {n_decoys}")
    seed_bytes = hashlib.sha256(b"phase_auth_decoy|" + int(w).to_bytes(8, "big", signed=True)).digest()
    rng = np.random.default_rng(int.from_bytes(seed_bytes, "big"))
    return [filter_from_rng(rng, cfg, strength=strength) for _ in range(n_decoys)]


def embed_signal(
    x: np.ndarray,
    ctx: CallContext,
    direction: Direction,
    cfg: CarrierConfig,
    strength: float | None = None,
) -> np.ndarray:
    """Embed a time-varying keyed all-pass phase pattern into 1-D speech `x`.

    Splits `x` into consecutive `cfg.window`-sample windows (processing any final
    partial window as well), warms up each window's causal filter over `cfg.margin`
    preceding samples, and blends adjacent windows over `cfg.crossfade` samples
    with a raised-cosine taper to prevent boundary clicks.

    Args:
        x: Mono input waveform of shape `(N,)`.
        ctx: Shared call context providing the secret key, counters, and `start_window`.
        direction: Stream direction (`A_TO_B` or `B_TO_A`).
        cfg: Carrier configuration.
        strength: Optional embedding strength override.

    Returns:
        Marked mono float64 waveform of exact shape `(N,)`.

    Raises:
        ValueError: If `x` is not 1-D.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"embed_signal expects a 1-D mono signal, got shape {x.shape}")
    n_samples = len(x)
    win = cfg.window
    xf = cfg.crossfade
    margin = cfg.margin
    n_windows = (n_samples + win - 1) // win

    out = np.zeros(n_samples, dtype=np.float64)
    fade_in = 0.5 * (1.0 - np.cos(np.pi * np.arange(xf) / max(xf, 1)))
    fade_out = 1.0 - fade_in

    prev_tail: np.ndarray | None = None
    for idx in range(n_windows):
        w = ctx.start_window + idx
        flt = window_filter(ctx, direction, w, cfg, strength=strength)

        start = idx * win
        end = min((idx + 1) * win, n_samples)
        seg_start = max(0, start - margin)
        seg_end = min(n_samples, end + xf)

        filtered = flt.apply(x[seg_start:seg_end])
        lead = start - seg_start
        body = filtered[lead : lead + (end - start)]
        out[start:end] = body

        if prev_tail is not None and xf > 0:
            k = min(xf, len(prev_tail), end - start)
            out[start : start + k] = prev_tail[:k] * fade_out[:k] + body[:k] * fade_in[:k]

        tail_start = lead + (end - start)
        tail_end = min(len(filtered), tail_start + xf)
        prev_tail = filtered[tail_start:tail_end] if tail_end > tail_start else None

    return out
