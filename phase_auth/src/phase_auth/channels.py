"""Simulated voice channels: telephony/VoIP codecs (`ffmpeg`), noise, reverberation, and jitter.

Every non-clean channel appends an independent uniform random delay in
`[0, max_delay_s]` seconds so that delay-invariance of the blind phase verifier
is exercised continuously across all channel conditions.
"""

from __future__ import annotations

import enum
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal


class ChannelKind(enum.Enum):
    """Supported simulated transmission channels (14 total)."""

    CLEAN = "clean"
    NOISE_WHITE_20 = "noise_white_20"
    NOISE_WHITE_10 = "noise_white_10"
    BABBLE_10 = "babble_10"
    REVERB_03 = "reverb_03"
    REVERB_06 = "reverb_06"
    OPUS_32K = "opus_32k"
    OPUS_16K = "opus_16k"
    OPUS_12K = "opus_12k"
    OPUS_6K = "opus_6k"
    G722 = "g722"
    AMR_12K2 = "amr_12k2"
    AMR_4K75 = "amr_4k75"
    GSM = "gsm"


def _add_delay(x: np.ndarray, max_delay_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Shift `x` right by a random integer delay in `[0, max_delay_samples]`, keeping length."""
    if max_delay_samples <= 0 or len(x) == 0:
        return x
    d = int(rng.integers(0, max_delay_samples + 1))
    if d == 0:
        return x
    if d >= len(x):
        return np.zeros_like(x)
    y = np.zeros_like(x)
    y[d:] = x[:-d]
    return y


def _add_noise(x: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    """Mix `noise` into `x` at the target broadband SNR in dB."""
    if len(x) == 0:
        return x.copy()
    sig_pow = float(np.mean(x * x)) + 1e-12
    noise_pow = float(np.mean(noise * noise)) + 1e-12
    scale = np.sqrt(sig_pow / (noise_pow * (10.0 ** (snr_db / 10.0))))
    return x + scale * noise


def _synthetic_babble(length: int, fs: int, rng: np.random.Generator) -> np.ndarray:
    """Generate 6-talker speech-shaped amplitude-modulated babble noise.

    Args:
        length: Number of output samples.
        fs: Sample rate in Hz.
        rng: Random generator.

    Returns:
        1-D float64 noise waveform of length `length`.
    """
    if length == 0:
        return np.zeros(0, dtype=np.float64)
    # Sum 6 independent speech-shaped bandpass-modulated noise streams
    b, a = signal.butter(4, [200.0 / (fs / 2), 3200.0 / (fs / 2)], btype="band")
    t = np.arange(length, dtype=np.float64) / fs
    babble = np.zeros(length, dtype=np.float64)
    for _ in range(6):
        raw = signal.lfilter(b, a, rng.standard_normal(length))
        mod_freq = rng.uniform(2.5, 6.0)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        env = 0.5 + 0.5 * np.sin(2.0 * np.pi * mod_freq * t + phase)
        babble += raw * env
    return babble


def _synthetic_rir(rt60_s: float, fs: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize a unit-energy stochastic room impulse response (RIR).

    Models a direct path at sample 0, 5 random early reflections between 5 ms
    and 40 ms, and an exponentially decaying diffuse tail reaching -60 dB at `rt60_s`.

    Args:
        rt60_s: Reverberation time (RT60) in seconds.
        fs: Sample rate in Hz.
        rng: Random generator.

    Returns:
        Unit-L2-norm 1-D impulse response array.
    """
    n = max(int(rt60_s * fs), 256)
    t = np.arange(n, dtype=np.float64) / fs
    decay = np.exp(-6.907755 * t / max(rt60_s, 0.05))  # -60 dB at rt60
    h = rng.standard_normal(n) * decay * 0.15
    h[0] = 1.0
    # Add a few early reflections (5-40 ms)
    lo = int(0.005 * fs)
    hi = min(int(0.040 * fs), n)
    if lo < hi:
        for _ in range(5):
            idx = int(rng.integers(lo, hi))
            h[idx] += rng.choice([-1.0, 1.0]) * rng.uniform(0.1, 0.3) * decay[idx]
    h /= np.sqrt(np.sum(h * h)) + 1e-12
    return h


def _ffmpeg_roundtrip(x: np.ndarray, fs: int, enc_args: list[str], ext: str) -> np.ndarray:
    """Encode and decode mono audio `x` through `ffmpeg` via temporary PCM-16 WAV files.

    Args:
        x: Input 1-D waveform of length `N`.
        fs: Input and output sample rate in Hz.
        enc_args: Codec-specific `ffmpeg` encoding flags.
        ext: Container/bitstream extension (for example, `"ogg"`, `"amr"`, `"gsm"`).

    Returns:
        Decoded mono float64 waveform truncated or zero-padded to exact length `N`.

    Raises:
        RuntimeError: If `ffmpeg` encoding/decoding fails or returns an unexpected rate.
    """
    if len(x) == 0:
        return np.zeros(0, dtype=np.float64)
    x_clip = np.clip(x, -0.99, 0.99)
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        in_wav = td / "in.wav"
        encoded = td / f"mid.{ext}"
        out_wav = td / "out.wav"
        sf.write(in_wav, x_clip, fs, subtype="PCM_16")

        c1 = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(in_wav),
            *enc_args,
            str(encoded),
        ]
        r1 = subprocess.run(c1, capture_output=True, text=True, check=False)
        if r1.returncode != 0:
            raise RuntimeError(f"ffmpeg encode failed ({' '.join(enc_args)}): {r1.stderr.strip()}")

        c2 = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(encoded),
            "-ar",
            str(fs),
            "-ac",
            "1",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ]
        r2 = subprocess.run(c2, capture_output=True, text=True, check=False)
        if r2.returncode != 0:
            raise RuntimeError(f"ffmpeg decode failed ({ext}): {r2.stderr.strip()}")

        y, y_sr = sf.read(out_wav, dtype="float64")
        if y_sr != fs:
            raise RuntimeError(f"Unexpected decoded sample rate {y_sr} != {fs}")
        if y.ndim > 1:
            y = y.mean(axis=1)

    if len(y) >= len(x):
        return y[: len(x)]
    out = np.zeros(len(x), dtype=np.float64)
    out[: len(y)] = y
    return out


def apply_channel(
    x: np.ndarray,
    kind: ChannelKind | str,
    fs: int,
    rng: np.random.Generator,
    max_delay_s: float = 0.02,
) -> np.ndarray:
    """Pass mono speech `x` through a simulated channel and optional random delay.

    Args:
        x: Input 1-D waveform of shape `(N,)`.
        kind: Channel enum or string identifier (see `ChannelKind`).
        fs: Sample rate in Hz.
        rng: Random generator for noise, RIR, and jitter delay.
        max_delay_s: Upper bound of uniform random delay in seconds for non-clean
            channels (default `0.02` s = 20 ms).

    Returns:
        Channel-degraded 1-D float64 waveform of exact shape `(N,)`.

    Raises:
        ValueError: If `x` is not 1-D or `max_delay_s` is negative.
    """
    ch = ChannelKind(kind) if isinstance(kind, str) else kind
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"apply_channel expects a 1-D mono signal, got shape {x.shape}")
    if max_delay_s < 0.0:
        raise ValueError(f"max_delay_s must be non-negative, got {max_delay_s}")

    match ch:
        case ChannelKind.CLEAN:
            return x.copy()
        case ChannelKind.NOISE_WHITE_20:
            y = _add_noise(x, rng.standard_normal(len(x)), 20.0)
        case ChannelKind.NOISE_WHITE_10:
            y = _add_noise(x, rng.standard_normal(len(x)), 10.0)
        case ChannelKind.BABBLE_10:
            y = _add_noise(x, _synthetic_babble(len(x), fs, rng), 10.0)
        case ChannelKind.REVERB_03:
            h = _synthetic_rir(0.3, fs, rng)
            y = signal.fftconvolve(x, h, mode="full")[: len(x)]
        case ChannelKind.REVERB_06:
            h = _synthetic_rir(0.6, fs, rng)
            y = signal.fftconvolve(x, h, mode="full")[: len(x)]
        case ChannelKind.OPUS_32K:
            y = _ffmpeg_roundtrip(x, fs, ["-c:a", "libopus", "-b:a", "32k", "-application", "voip"], "ogg")
        case ChannelKind.OPUS_16K:
            y = _ffmpeg_roundtrip(x, fs, ["-c:a", "libopus", "-b:a", "16k", "-application", "voip"], "ogg")
        case ChannelKind.OPUS_12K:
            y = _ffmpeg_roundtrip(x, fs, ["-c:a", "libopus", "-b:a", "12k", "-application", "voip"], "ogg")
        case ChannelKind.OPUS_6K:
            y = _ffmpeg_roundtrip(x, fs, ["-c:a", "libopus", "-b:a", "6k", "-application", "voip"], "ogg")
        case ChannelKind.G722:
            y = _ffmpeg_roundtrip(x, fs, ["-ar", "16000", "-ac", "1", "-c:a", "g722"], "g722")
        case ChannelKind.AMR_12K2:
            y = _ffmpeg_roundtrip(
                x, fs, ["-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb", "-b:a", "12.2k"], "amr"
            )
        case ChannelKind.AMR_4K75:
            y = _ffmpeg_roundtrip(
                x, fs, ["-ar", "8000", "-ac", "1", "-c:a", "libopencore_amrnb", "-b:a", "4.75k"], "amr"
            )
        case ChannelKind.GSM:
            y = _ffmpeg_roundtrip(x, fs, ["-ar", "8000", "-ac", "1", "-c:a", "libgsm", "-f", "gsm"], "gsm")

    max_delay_samples = int(round(max_delay_s * fs))
    return _add_delay(y, max_delay_samples, rng)
