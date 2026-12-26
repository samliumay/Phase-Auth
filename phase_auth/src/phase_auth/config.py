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
    """Parameters for the keyed cascaded second-order all-pass phase carrier."""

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
        if not (0.0 < self.f_low_hz < self.f_high_hz < 0.5 * self.fs):
            raise ValueError(
                f"Expected 0 < f_low_hz < f_high_hz < fs/2 ({0.5 * self.fs}), "
                f"got [{self.f_low_hz}, {self.f_high_hz}]"
            )
        if self.min_spacing_hz < 0:
            raise ValueError(f"min_spacing_hz must be non-negative, got {self.min_spacing_hz}")
        if (self.sections - 1) * self.min_spacing_hz >= (self.f_high_hz - self.f_low_hz):
            raise ValueError("Pole range [f_low_hz, f_high_hz] cannot fit sections with min_spacing_hz")
        if self.strength <= 0:
            raise ValueError(f"strength must be positive, got {self.strength}")
        if len(self.threshold_freqs_hz) == 0 or len(self.threshold_freqs_hz) != len(self.threshold_ms):
            raise ValueError("threshold_freqs_hz and threshold_ms must have the same non-zero length")
        if any(f <= 0 for f in self.threshold_freqs_hz) or any(t <= 0 for t in self.threshold_ms):
            raise ValueError("threshold_freqs_hz and threshold_ms must contain only positive values")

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

    `quality_gate_top_frac` (in `(0, 1]`, default `1.0`) optionally restricts feature
    extraction to the sharpest fraction of active frames ranked by residual
    log-kurtosis + log-crest factor to suppress diffuse noise or reverb tails.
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
    quality_gate_top_frac: float = 1.0

    def __post_init__(self) -> None:
        if self.lpc_order < 1:
            raise ValueError(f"lpc_order must be >= 1, got {self.lpc_order}")
        if self.frame_s <= 0 or self.hop_s <= 0:
            raise ValueError("frame_s and hop_s must be positive")
        if self.hop_s > self.frame_s:
            raise ValueError(f"hop_s ({self.hop_s}) must be <= frame_s ({self.frame_s})")
        if not (0.0 <= self.band_low_hz < self.band_high_hz):
            raise ValueError(
                f"Expected 0 <= band_low_hz < band_high_hz, got [{self.band_low_hz}, {self.band_high_hz}]"
            )
        if self.decoys < 1:
            raise ValueError(f"decoys must be >= 1, got {self.decoys}")
        if self.clock_tolerance < 0:
            raise ValueError(f"clock_tolerance must be >= 0, got {self.clock_tolerance}")
        if not (0.0 <= self.min_voiced_fraction <= 1.0):
            raise ValueError(f"min_voiced_fraction must be in [0, 1], got {self.min_voiced_fraction}")
        if self.active_db <= 0:
            raise ValueError(f"active_db must be positive, got {self.active_db}")
        if self.gmm_components < 1:
            raise ValueError(f"gmm_components must be >= 1, got {self.gmm_components}")
        if not (0.0 <= self.target_far <= 1.0):
            raise ValueError(f"target_far must be in [0, 1], got {self.target_far}")
        if self.n_windows < 1:
            raise ValueError(f"n_windows must be >= 1, got {self.n_windows}")
        if not (0.0 < self.quality_gate_top_frac <= 1.0):
            raise ValueError(f"quality_gate_top_frac must be in (0, 1], got {self.quality_gate_top_frac}")


@dataclass(frozen=True)
class DataConfig:
    """Dataset paths and speaker-disjoint LibriSpeech split parameters."""

    corpus_dir: Path
    manifest_dir: Path
    side_seconds: float
    sides_per_speaker: int
    train_speakers: int
    dev_speakers: int

    def __post_init__(self) -> None:
        if self.side_seconds <= 0:
            raise ValueError(f"side_seconds must be positive, got {self.side_seconds}")
        if self.sides_per_speaker < 1 or self.train_speakers < 1 or self.dev_speakers < 1:
            raise ValueError("sides_per_speaker, train_speakers, and dev_speakers must be >= 1")


@dataclass(frozen=True)
class AttackConfig:
    """Configuration for attack generation and GMM absent-class training."""

    names: tuple[str, ...]
    gmm_absent_class: tuple[str, ...]
    random_strong_sections: int
    random_strong_radius: float
    griffin_lim_iters: int

    def __post_init__(self) -> None:
        if self.random_strong_sections < 1:
            raise ValueError(f"random_strong_sections must be >= 1, got {self.random_strong_sections}")
        if not (0.0 < self.random_strong_radius < 1.0):
            raise ValueError(f"random_strong_radius must be in (0, 1), got {self.random_strong_radius}")
        if self.griffin_lim_iters < 1:
            raise ValueError(f"griffin_lim_iters must be >= 1, got {self.griffin_lim_iters}")


@dataclass(frozen=True)
class Config:
    """Top-level frozen configuration bundle for a Phase-Auth evaluation run."""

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

    def __post_init__(self) -> None:
        if self.fs <= 0:
            raise ValueError(f"fs must be positive, got {self.fs}")
        if self.workers < 1:
            raise ValueError(f"workers must be >= 1, got {self.workers}")
        if self.max_delay_s < 0:
            raise ValueError(f"max_delay_s must be non-negative, got {self.max_delay_s}")
        if self.carrier.fs != self.fs:
            raise ValueError(f"carrier.fs ({self.carrier.fs}) must match fs ({self.fs})")
        if self.detector.band_high_hz > 0.5 * self.fs:
            raise ValueError(
                f"detector.band_high_hz ({self.detector.band_high_hz}) exceeds Nyquist ({0.5 * self.fs})"
            )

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
            quality_gate_top_frac=float(det.get("quality_gate_top_frac", 1.0)),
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
