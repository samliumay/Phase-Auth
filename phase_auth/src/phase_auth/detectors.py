"""Window-level phase-pattern detectors: random sanity check, correlation baseline, and dual-GMM.

All detectors implement `score_candidates(candidates)` over feature tensors of
shape `(..., 12)` and `score_window(candidates)` which takes the maximum score
across the clock-tolerance candidate offsets `w - tol .. w + tol`.
"""

from __future__ import annotations

import enum
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES

GD_CORR_IDX = FEATURE_NAMES.index("gd_corr")
GD_CORR_Z_IDX = FEATURE_NAMES.index("gd_corr_z")


class DetectorKind(enum.Enum):
    """Identifiers for the three evaluated detectors."""

    RANDOM = "random"
    CORRELATION = "correlation"
    GMM = "gmm"


class BaseDetector:
    """Abstract interface for Phase-Auth window-level detectors."""

    kind: DetectorKind

    def score_candidates(self, candidates: np.ndarray) -> np.ndarray:
        """Score an array of feature vectors of shape `(..., D)` and return shape `(...)`."""
        raise NotImplementedError

    def score_window(self, candidates: np.ndarray) -> float:
        """Score one window with clock tolerance: maximum across offsets `w - tol .. w + tol`.

        Args:
            candidates: Candidate feature matrix of shape `(2 * tol + 1, D)`.

        Returns:
            Scalar window authentication score (higher means more likely present).

        Raises:
            ValueError: If `candidates` contains zero candidate rows.
        """
        scores = self.score_candidates(candidates)
        if scores.size == 0:
            raise ValueError("candidates must contain at least one candidate row")
        return float(np.max(scores))


@dataclass
class RandomDetector(BaseDetector):
    """Deterministic random baseline (sanity check: EER should stay near 50%).

    Hashes the input array magnitude with `seed` to generate reproducible
    standard-normal scores independent of class labels.
    """

    seed: int = 0
    kind: DetectorKind = DetectorKind.RANDOM

    def score_candidates(self, candidates: np.ndarray) -> np.ndarray:
        """Return deterministic standard-normal scores of shape `candidates.shape[:-1]`."""
        # Deterministic hash of candidate content so results are reproducible
        flat = np.asarray(candidates, dtype=np.float64)
        out_shape = flat.shape[:-1]
        n = int(np.prod(out_shape)) if out_shape else 1
        total = float(np.sum(np.abs(flat)))
        h = int(total * 1e6) & 0xFFFFFFFF if np.isfinite(total) else 0
        rng = np.random.default_rng(self.seed ^ h)
        vals = rng.standard_normal(n)
        return vals.reshape(out_shape)


@dataclass
class CorrelationDetector(BaseDetector):
    """Single-feature baseline using STFT group-delay correlation (`gd_corr` or `gd_corr_z`)."""

    use_zscore: bool = False
    kind: DetectorKind = DetectorKind.CORRELATION

    def score_candidates(self, candidates: np.ndarray) -> np.ndarray:
        """Extract `gd_corr` (or `gd_corr_z` if `use_zscore=True`) from feature vectors."""
        idx = GD_CORR_Z_IDX if self.use_zscore else GD_CORR_IDX
        return np.asarray(candidates[..., idx], dtype=np.float64)


class GmmDetector(BaseDetector):
    """Proposed dual-GMM log-likelihood-ratio detector over the 12-D phase features.

    Standardizes features using a shared `StandardScaler` fitted on pooled
    present + absent training vectors, fits two diagonal-covariance Gaussian
    mixture models (`gmm_present` and `gmm_absent`), and outputs the per-candidate
    log-likelihood ratio:

        LLR(x) = log p(x | M_present) - log p(x | M_absent)
    """

    kind: DetectorKind = DetectorKind.GMM

    def __init__(self, n_components: int = 8, seed: int = 0) -> None:
        """Initialize an unfitted dual-GMM detector.

        Args:
            n_components: Number of Gaussian mixture components per class (`>= 1`).
            seed: Random seed (`gmm_present` uses `seed`, `gmm_absent` uses `seed + 1`).
        """
        if n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}")
        self.n_components = n_components
        self.seed = seed
        self.scaler = StandardScaler()
        self.gmm_present = GaussianMixture(
            n_components=n_components,
            covariance_type="diag",
            reg_covar=1e-4,
            max_iter=300,
            random_state=seed,
        )
        self.gmm_absent = GaussianMixture(
            n_components=n_components,
            covariance_type="diag",
            reg_covar=1e-4,
            max_iter=300,
            random_state=seed + 1,
        )
        self._fitted = False

    def fit(self, x_present: np.ndarray, x_absent: np.ndarray) -> GmmDetector:
        """Fit the feature scaler and both class GMMs.

        Args:
            x_present: Training feature matrix of shape `(N_pos, D)` for genuine windows.
            x_absent: Training feature matrix of shape `(N_neg, D)` for absent-class windows.

        Returns:
            `self` (for fluent chaining).

        Raises:
            ValueError: If inputs are not 2-D, have mismatched feature widths, contain
                non-finite values, or have fewer rows than `n_components`.
        """
        x_present = np.asarray(x_present, dtype=np.float64)
        x_absent = np.asarray(x_absent, dtype=np.float64)
        if x_present.ndim != 2 or x_absent.ndim != 2:
            raise ValueError(
                f"x_present and x_absent must be 2-D arrays, got {x_present.shape} and {x_absent.shape}"
            )
        if x_present.shape[1] != x_absent.shape[1]:
            raise ValueError(
                f"Feature dimension mismatch: {x_present.shape[1]} != {x_absent.shape[1]}"
            )
        if len(x_present) < self.n_components or len(x_absent) < self.n_components:
            raise ValueError("Not enough training windows to fit the GMM components")
        if not (np.all(np.isfinite(x_present)) and np.all(np.isfinite(x_absent))):
            raise ValueError("Training features must be finite")
        both = np.vstack([x_present, x_absent])
        self.scaler.fit(both)
        self.gmm_present.fit(self.scaler.transform(x_present))
        self.gmm_absent.fit(self.scaler.transform(x_absent))
        self._fitted = True
        return self

    def score_candidates(self, candidates: np.ndarray) -> np.ndarray:
        """Compute log-likelihood ratios for candidate feature tensors of shape `(..., D)`.

        Args:
            candidates: Feature tensor of shape `(..., D)`.

        Returns:
            Float64 LLR array of shape `(...)`.

        Raises:
            RuntimeError: If called before `fit()`.
        """
        if not self._fitted:
            raise RuntimeError("GmmDetector must be fitted before scoring")
        arr = np.asarray(candidates, dtype=np.float64)
        orig_shape = arr.shape[:-1]
        flat = arr.reshape(-1, arr.shape[-1])
        if flat.shape[0] == 0:
            return np.empty(orig_shape, dtype=np.float64)
        scaled = self.scaler.transform(flat)
        llr = self.gmm_present.score_samples(scaled) - self.gmm_absent.score_samples(scaled)
        return llr.reshape(orig_shape)

    def save(self, path: Path) -> None:
        """Serialize the fitted detector to `path` via pickle."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(self, f)

    @classmethod
    def load(cls, path: Path) -> GmmDetector:
        """Load a previously serialized `GmmDetector` from `path`."""
        with path.open("rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected GmmDetector in {path}, got {type(obj)}")
        return obj
