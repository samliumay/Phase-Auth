"""Adversarial attack generators covering threat families A1 through A5.

Generates waveforms that an attacker transmits into a receiver expecting
`(ctx, expected_direction)`:
    - A1 (`unmarked`, `wrong_key`): Unmarked voice or voice marked with a random wrong key.
    - A2 (`stale_1`, `stale_3`, `other_call`): Intra-call replay (1 s or 3 s stale) and
      cross-call replay with different call counters.
    - A3 (`reflection`): Victim's own opposite-direction marked speech reflected back.
    - A4 (`random_strong`): Strong unkeyed random all-pass phase dispersion to test
      whether decoy normalization blocks score inflation.
    - A5 (`griffin_lim`): Phase destruction via iterative Griffin-Lim STFT resynthesis.
"""

from __future__ import annotations

import enum
from dataclasses import replace

import numpy as np
from scipy import signal

from .carrier import embed_signal, make_allpass
from .config import AttackConfig, CarrierConfig
from .keys import CallContext, Direction


class AttackKind(enum.Enum):
    """Supported attack classes evaluated against Phase-Auth."""

    UNMARKED = "unmarked"  # A1: unmarked own or cloned voice
    WRONG_KEY = "wrong_key"  # A1: attacker marks with a wrong secret key
    STALE_1 = "stale_1"  # A2: replay of 1 window ago (note: within w+-1 clock tolerance!)
    STALE_3 = "stale_3"  # A2: replay of 3 windows ago (outside clock tolerance)
    OTHER_CALL = "other_call"  # A2: replay from another call (different call counters)
    REFLECTION = "reflection"  # A3: opposite direction's marked speech reflected back
    RANDOM_STRONG = "random_strong"  # A4: strong random all-pass phase pattern
    GRIFFIN_LIM = "griffin_lim"  # A5: phase destruction via Griffin-Lim resynthesis


def griffin_lim_resynth(x: np.ndarray, fs: int, n_iter: int = 32, seed: int = 0) -> np.ndarray:
    """Reconstruct mono audio from its STFT magnitude alone via Griffin-Lim.

    Discards the original phase (replacing it with uniform random phase on
    `[-pi, pi]`) and runs `n_iter` alternating STFT/iSTFT projections using a
    32 ms Hann window with 8 ms hop (75% overlap).

    Args:
        x: Input 1-D waveform of length `N`.
        fs: Sample rate in Hz.
        n_iter: Number of Griffin-Lim phase-update iterations (`>= 0`).
        seed: Seed for initial random STFT phase.

    Returns:
        Resynthesized 1-D float64 waveform of exact length `N`.
    """
    x = np.asarray(x, dtype=np.float64)
    if len(x) == 0:
        return np.zeros(0, dtype=np.float64)
    if n_iter < 0:
        raise ValueError(f"n_iter must be non-negative, got {n_iter}")
    nperseg = int(round(0.032 * fs))
    noverlap = nperseg - int(round(0.008 * fs))
    _, _, z = signal.stft(x, fs=fs, nperseg=nperseg, noverlap=noverlap, window="hann")
    mag = np.abs(z)
    rng = np.random.default_rng(seed)
    phase = np.exp(1j * rng.uniform(-np.pi, np.pi, size=mag.shape))
    spec = mag * phase
    for _ in range(n_iter):
        _, x_est = signal.istft(spec, fs=fs, nperseg=nperseg, noverlap=noverlap, window="hann")
        _, _, z_est = signal.stft(x_est, fs=fs, nperseg=nperseg, noverlap=noverlap, window="hann")
        spec = mag * np.exp(1j * np.angle(z_est))
    _, y = signal.istft(spec, fs=fs, nperseg=nperseg, noverlap=noverlap, window="hann")
    if len(y) >= len(x):
        return y[: len(x)]
    out = np.zeros(len(x), dtype=np.float64)
    out[: len(y)] = y
    return out


def _apply_random_strong_allpass(
    x: np.ndarray, cfg: CarrierConfig, atk_cfg: AttackConfig, rng: np.random.Generator
) -> np.ndarray:
    """Apply a strong unkeyed random all-pass filter per window without crossfading.

    Draws `atk_cfg.random_strong_sections` independent pole frequencies uniformly
    in `[cfg.f_low_hz, cfg.f_high_hz]` at fixed radius `atk_cfg.random_strong_radius`
    to stress-test decoy normalization against arbitrary phase dispersion.
    """
    win = cfg.window
    n_windows = (len(x) + win - 1) // win
    out = np.zeros_like(x, dtype=np.float64)
    for idx in range(n_windows):
        start = idx * win
        end = min((idx + 1) * win, len(x))
        freqs = rng.uniform(cfg.f_low_hz, cfg.f_high_hz, size=atk_cfg.random_strong_sections)
        radii = np.full(atk_cfg.random_strong_sections, atk_cfg.random_strong_radius)
        flt = make_allpass(freqs.tolist(), radii.tolist(), cfg.fs)
        out[start:end] = flt.apply(x[start:end])
    return out


def generate_attack(
    x: np.ndarray,
    ctx: CallContext,
    expected_direction: Direction,
    kind: AttackKind | str,
    carrier_cfg: CarrierConfig,
    atk_cfg: AttackConfig,
    rng: np.random.Generator,
    strength: float | None = None,
) -> np.ndarray:
    """Produce an attacker waveform to be verified against `(ctx, expected_direction)`.

    Note:
        - `STALE_1` shifts `start_window` by `-1`, which intentionally falls inside
          the receiver's `w +/- 1` clock-tolerance search window.
        - `OTHER_CALL` advances counters via `ctx.next_call()`; under HMAC-SHA256,
          any distinct counter pair produces an independent key stream while
          avoiding unsigned counter underflow.

    Args:
        x: Clean mono speech waveform of shape `(N,)`.
        ctx: Target call context expected by the verifier.
        expected_direction: Stream direction expected by the verifier.
        kind: Attack enum or string identifier (see `AttackKind`).
        carrier_cfg: Carrier configuration used for keyed/random embedding.
        atk_cfg: Attack hyperparameters.
        rng: Random generator for wrong keys, random poles, and Griffin-Lim phase.
        strength: Optional embedding strength multiplier override.

    Returns:
        Attack mono float64 waveform of shape `(N,)`.

    Raises:
        ValueError: If `x` is not 1-D.
    """
    atk = AttackKind(kind) if isinstance(kind, str) else kind
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"generate_attack expects a 1-D mono signal, got shape {x.shape}")

    match atk:
        case AttackKind.UNMARKED:
            return x.copy()
        case AttackKind.WRONG_KEY:
            wrong_key = rng.bytes(32)
            while wrong_key == ctx.key:
                wrong_key = rng.bytes(32)
            wrong_ctx = replace(ctx, key=wrong_key)
            return embed_signal(x, wrong_ctx, expected_direction, carrier_cfg, strength=strength)
        case AttackKind.STALE_1:
            stale_ctx = replace(ctx, start_window=ctx.start_window - 1)
            return embed_signal(x, stale_ctx, expected_direction, carrier_cfg, strength=strength)
        case AttackKind.STALE_3:
            stale_ctx = replace(ctx, start_window=ctx.start_window - 3)
            return embed_signal(x, stale_ctx, expected_direction, carrier_cfg, strength=strength)
        case AttackKind.OTHER_CALL:
            old_ctx = ctx.next_call()
            return embed_signal(x, old_ctx, expected_direction, carrier_cfg, strength=strength)
        case AttackKind.REFLECTION:
            return embed_signal(x, ctx, expected_direction.opposite(), carrier_cfg, strength=strength)
        case AttackKind.RANDOM_STRONG:
            return _apply_random_strong_allpass(x, carrier_cfg, atk_cfg, rng)
        case AttackKind.GRIFFIN_LIM:
            marked = embed_signal(x, ctx, expected_direction, carrier_cfg, strength=strength)
            return griffin_lim_resynth(
                marked,
                fs=carrier_cfg.fs,
                n_iter=atk_cfg.griffin_lim_iters,
                seed=int(rng.integers(0, 2**31)),
            )
