"""Configuration loader for Phase-Auth.

Parses the single experiment TOML file (`config.toml`) into frozen, typed
dataclasses covering audio sampling, dataset splits, keyed all-pass carrier
parameters, blind detector settings, simulated channels, attacks, and ablations.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CarrierConfig:
    """Parameters for the keyed second-order all-pass phase carrier.

    Attributes:
        fs: Audio sample rate in Hz (default 16000).
        window_s: Duration of each keyed authentication window in seconds.
        crossfade_s: Raised-cosine crossfade duration between adjacent windows in seconds.
        margin_s: Causal filter run-in margin prepended before each window in seconds.
        sections: Number of cascaded second-order all-pass sections per window (P).
        f_low_hz: Lower bound of the keyed pole frequency range in Hz.
        f_high_hz: Upper bound of the keyed pole frequency range in Hz.
        min_spacing_hz: Minimum spacing between adjacent pole frequencies in Hz.
        strength: Scalar multiplier applied to the Blauert-Laws group-delay cap.
        threshold_freqs_hz: Anchor frequencies (Hz) for the Blauert-Laws curve.
        threshold_ms: Peak group-delay audibility limits (ms) at `threshold_freqs_hz`.
    """

    fs: int
    window_s: float
    crossfade_s: float
    margin_s: float
    sections: int
    f_low_hz: float
    f_high_hz: float
    min_spacing_hz: float
    strength: float
    threshold_freqs_hz: tuple[float, ...]
    threshold_ms: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.fs <= 0:
            raise ValueError(f"fs must be positive, got {self.fs}")
        if self.window_s <= 0:
            raise ValueError(f"window_s must be positive, got {self.window_s}")
        if self.crossfade_s < 0 or self.margin_s < 0:
            raise ValueError("crossfade_s and margin_s must be non-negative")
        if self.sections < 1:
            raise ValueError(f"sections must be >= 1, got {self.sections}")
        if len(self.threshold_freqs_hz) == 0 or len(self.threshold_freqs_hz) != len(self.threshold_ms):
            raise ValueError("threshold_freqs_hz and threshold_ms must have the same non-zero length")

    @property
    def window(self) -> int:
        """Window length in samples."""
        return int(round(self.window_s * self.fs))

    @property
    def crossfade(self) -> int:
        """Crossfade length in samples."""
        return int(round(self.crossfade_s * self.fs))

    @property
    def margin(self) -> int:
        """Causal run-in margin length in samples."""
        return int(round(self.margin_s * self.fs))


@dataclass(frozen=True)
class DetectorConfig:
    """Parameters for blind LPC-STFT feature extraction, GMM scoring, and M-of-N gating.

    Attributes:
        lpc_order: Order of per-frame linear predictive analysis (default 16).
        frame_s: Analysis frame length in seconds (default 0.032 s = 32 ms).
        hop_s: Analysis frame hop in seconds (default 0.016 s = 16 ms).
        band_low_hz: Lower frequency limit (Hz) for group-delay and phase-coherence features.
        band_high_hz: Upper frequency limit (Hz) for group-delay and phase-coherence features.
        decoys: Number of public decoy filters evaluated per window for normalization (D).
        clock_tolerance: Half-width of the integer window search range [w - tol, w + tol].
        min_voiced_fraction: Minimum fraction of active frames required to score a window.
        active_db: Dynamic range below the 95th-percentile frame energy (dB) counted as speech.
        gmm_components: Number of diagonal-covariance mixture components per class GMM.
        target_far: Target sliding call-level FAR used to tune (M, threshold) on dev.
        n_windows: Sliding buffer length N for the M-of-N verification rule.
    """

    lpc_order: int
    frame_s: float
    hop_s: float
    band_low_hz: float
    band_high_hz: float
    decoys: int
    clock_tolerance: int
    min_voiced_fraction: float
    active_db: float
    gmm_components: int
    target_far: float
    n_windows: int

    def __post_init__(self) -> None:
        if self.lpc_order < 1:
            raise ValueError(f"lpc_order must be >= 1, got {self.lpc_order}")
        if self.frame_s <= 0 or self.hop_s <= 0:
            raise ValueError("frame_s and hop_s must be positive")
        if self.decoys < 1:
            raise ValueError(f"decoys must be >= 1, got {self.decoys}")
        if self.clock_tolerance < 0:
            raise ValueError(f"clock_tolerance must be >= 0, got {self.clock_tolerance}")
        if self.n_windows < 1:
            raise ValueError(f"n_windows must be >= 1, got {self.n_windows}")


@dataclass(frozen=True)
class DataConfig:
    """Dataset paths and speaker-disjoint split parameters.

    Attributes:
        corpus_dir: Path to LibriSpeech root containing `dev-clean` and `test-clean`.
        manifest_dir: Output directory for `train.jsonl`, `dev.jsonl`, and `test.jsonl`.
        side_seconds: Fixed length of each concatenated call side in seconds.
        sides_per_speaker: Maximum number of call sides packed per speaker.
        train_speakers: Number of speakers drawn from `dev-clean` for training.
        dev_speakers: Number of disjoint speakers drawn from `dev-clean` for validation.
    """

    corpus_dir: Path
    manifest_dir: Path
    side_seconds: float
    sides_per_speaker: int
    train_speakers: int
    dev_speakers: int


@dataclass(frozen=True)
class AttackConfig:
    """Configuration for attack generation and GMM absent-class training.

    Attributes:
        names: Ordered attack identifiers evaluated in the security suite.
        gmm_absent_class: Attack types pooled to train the absent-class GMM.
        random_strong_sections: Number of random all-pass sections used in `random_strong`.
        random_strong_radius: Fixed pole radius used in `random_strong`.
        griffin_lim_iters: Number of phase-reconstruction iterations for `griffin_lim`.
    """

    names: tuple[str, ...]
    gmm_absent_class: tuple[str, ...]
    random_strong_sections: int
    random_strong_radius: float
    griffin_lim_iters: int


@dataclass(frozen=True)
class Config:
    """Top-level frozen configuration bundle for an entire Phase-Auth run.

    Attributes:
        path: Resolved filesystem path of the loaded `config.toml`.
        seed: Global master seed controlling splits, contexts, channels, and GMMs.
        dataset_version: Dataset/cache tag (for example, `"v0.1"`).
        workers: Maximum worker processes for parallel feature extraction.
        fs: Audio sample rate in Hz.
        data: Dataset and manifest settings.
        carrier: Keyed all-pass carrier settings.
        detector: Feature extraction and detector settings.
        channels: Ordered channel names evaluated in the main channel sweep.
        max_delay_s: Maximum uniform random channel delay in seconds on non-clean paths.
        attacks: Attack suite configuration.
        ablation_strengths: Embedding strength multipliers evaluated in the quality ablation.
        ablation_channels: Channels evaluated across `ablation_strengths`.
    """

    path: Path
    seed: int
    dataset_version: str
    workers: int
    fs: int
    data: DataConfig
    carrier: CarrierConfig
    detector: DetectorConfig
    channels: tuple[str, ...]
    max_delay_s: float
    attacks: AttackConfig
    ablation_strengths: tuple[float, ...]
    ablation_channels: tuple[str, ...]

    @property
    def code_dir(self) -> Path:
        """Package root folder where `config.toml` resides."""
        return self.path.parent

    @property
    def project_dir(self) -> Path:
        """Repository root (two levels above the package directory)."""
        return self.path.parent.parent.parent

    @property
    def cache_dir(self) -> Path:
        """Directory used to store compressed feature caches and fitted GMM pickles."""
        return self.code_dir / "cache"


def load_config(path: str | Path | None = None) -> Config:
    """Load and validate a Phase-Auth `config.toml` file.

    Args:
        path: Optional path to a TOML config file. Defaults to `config.toml`
            at the root of the `phase_auth` package directory.

    Returns:
        A frozen `Config` instance with relative dataset paths resolved against
        the directory containing `config.toml`.
    """
    p = Path(path) if path else Path(__file__).resolve().parents[2] / "config.toml"
    p = p.resolve()
    raw = tomllib.loads(p.read_text())
    base = p.parent
    fs = int(raw["audio"]["fs"])
    d, c, det, a = raw["data"], raw["carrier"], raw["detector"], raw["attacks"]
    return Config(
        path=p,
        seed=int(raw["run"]["seed"]),
        dataset_version=str(raw["run"]["dataset_version"]),
        workers=int(raw["run"]["workers"]),
        fs=fs,
        data=DataConfig(
            corpus_dir=(base / d["corpus_dir"]).resolve(),
            manifest_dir=(base / d["manifest_dir"]).resolve(),
            side_seconds=float(d["side_seconds"]),
            sides_per_speaker=int(d["sides_per_speaker"]),
            train_speakers=int(d["train_speakers"]),
            dev_speakers=int(d["dev_speakers"]),
        ),
        carrier=CarrierConfig(
            fs=fs,
            window_s=float(c["window_s"]),
            crossfade_s=float(c["crossfade_s"]),
            margin_s=float(c["margin_s"]),
            sections=int(c["sections"]),
            f_low_hz=float(c["f_low_hz"]),
            f_high_hz=float(c["f_high_hz"]),
            min_spacing_hz=float(c["min_spacing_hz"]),
            strength=float(c["strength"]),
            threshold_freqs_hz=tuple(float(v) for v in c["threshold_freqs_hz"]),
            threshold_ms=tuple(float(v) for v in c["threshold_ms"]),
        ),
        detector=DetectorConfig(
            lpc_order=int(det["lpc_order"]),
            frame_s=float(det["frame_s"]),
            hop_s=float(det["hop_s"]),
            band_low_hz=float(det["band_low_hz"]),
            band_high_hz=float(det["band_high_hz"]),
            decoys=int(det["decoys"]),
            clock_tolerance=int(det["clock_tolerance"]),
            min_voiced_fraction=float(det["min_voiced_fraction"]),
            active_db=float(det["active_db"]),
            gmm_components=int(det["gmm_components"]),
            target_far=float(det["target_far"]),
            n_windows=int(det["n_windows"]),
        ),
        channels=tuple(raw["channels"]["names"]),
        max_delay_s=float(raw["channels"]["max_delay_s"]),
        attacks=AttackConfig(
            names=tuple(a["names"]),
            gmm_absent_class=tuple(a["gmm_absent_class"]),
            random_strong_sections=int(a["random_strong_sections"]),
            random_strong_radius=float(a["random_strong_radius"]),
            griffin_lim_iters=int(a["griffin_lim_iters"]),
        ),
        ablation_strengths=tuple(float(v) for v in raw["ablation"]["strengths"]),
        ablation_channels=tuple(raw["ablation"]["channels"]),
    )
