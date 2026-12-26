"""Evaluation metrics: ROC EER/AUC, sliding M-of-N call decision rules, TTA, PESQ-WB, and STOI."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pesq import pesq as pesq_score
from pystoi import stoi as stoi_score


@dataclass(frozen=True)
class EerResult:
    """ROC summary holding Equal Error Rate, interpolated EER threshold, and ROC-AUC.

    Attributes:
        eer: Equal error rate in `[0, 1]` where linearly interpolated `FAR == FRR`.
        threshold: Interpolated score threshold at the EER operating point.
        auc: Exact trapezoidal area under the ROC curve in `[0, 1]`.
    """

    eer: float
    threshold: float
    auc: float


@dataclass(frozen=True)
class DecisionRule:
    """Sliding M-of-N call-level authentication rule.

    A peer is accepted at each step once `n` active windows have been observed
    and at least `m` of the most recent `n` active windows strictly exceed `threshold`.

    Attributes:
        threshold: Per-window score cutoff.
        m: Minimum passing windows required inside the sliding buffer (`1 <= m <= n`).
        n: Sliding buffer size in active windows (`n >= 1`).
    """

    threshold: float
    m: int
    n: int

    def __post_init__(self) -> None:
        if self.n < 1:
            raise ValueError(f"DecisionRule.n must be >= 1, got {self.n}")
        if not (1 <= self.m <= self.n):
            raise ValueError(f"DecisionRule.m must satisfy 1 <= m <= n ({self.n}), got {self.m}")


def compute_eer_and_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> EerResult:
    """Compute exact ROC-based EER (linear interpolation at `FAR == FRR`) and AUC.

    Args:
        pos_scores: 1-D scores for genuine (pattern-present) windows.
        neg_scores: 1-D scores for imposter/unmarked (pattern-absent) windows.

    Returns:
        `EerResult(eer, threshold, auc)`.

    Raises:
        ValueError: If either score array is empty or contains non-finite values.
    """
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if len(pos) == 0 or len(neg) == 0:
        raise ValueError("pos_scores and neg_scores must both be non-empty")
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(neg))):
        raise ValueError("pos_scores and neg_scores must contain only finite values")

    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos), dtype=np.int8), np.zeros(len(neg), dtype=np.int8)])

    # Sort descending by score
    order = np.argsort(-scores, kind="mergesort")
    s_sorted = scores[order]
    y_sorted = labels[order]

    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)

    # Keep only the last index for each distinct score value
    distinct = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s_sorted) - 1]
    tp = np.r_[0, tp[distinct]]
    fp = np.r_[0, fp[distinct]]
    thresholds = np.r_[s_sorted[0] + 1.0, s_sorted[distinct]]

    tpr = tp / float(len(pos))
    fpr = fp / float(len(neg))
    fnr = 1.0 - tpr

    auc = float(np.trapezoid(tpr, fpr))

    # Find crossing where fpr - fnr changes sign from <= 0 to >= 0
    diff = fpr - fnr
    idx = int(np.argmin(np.abs(diff)))
    if diff[idx] == 0.0:
        eer = float(fpr[idx])
        thresh = float(thresholds[idx])
    else:
        # Locate bracket
        cross = np.nonzero(diff >= 0.0)[0]
        if len(cross) == 0 or cross[0] == 0:
            eer = float(0.5 * (fpr[idx] + fnr[idx]))
            thresh = float(thresholds[idx])
        else:
            # Linear crossing along segment [i, j] where diff = FPR - FNR changes sign:
            # solve FPR_i + alpha*(FPR_j - FPR_i) == FNR_i + alpha*(FNR_j - FNR_i).
            j = int(cross[0])
            i = j - 1
            denom = (fpr[j] - fpr[i]) - (fnr[j] - fnr[i])
            alpha = 0.0 if abs(denom) < 1e-12 else (fnr[i] - fpr[i]) / denom
            alpha = float(np.clip(alpha, 0.0, 1.0))
            eer = float(fpr[i] + alpha * (fpr[j] - fpr[i]))
            thresh = float(thresholds[i] + alpha * (thresholds[j] - thresholds[i]))

    return EerResult(eer=eer, threshold=thresh, auc=auc)


def m_of_n_accept_trace(scores: np.ndarray, rule: DecisionRule) -> np.ndarray:
    """Evaluate the sliding M-of-N decision rule over a sequence of active-window scores.

    Args:
        scores: 1-D array of active-window scores of length `W`.
        rule: `DecisionRule(threshold, m, n)`.

    Returns:
        Boolean array of length `max(W - rule.n + 1, 0)` where entry `k` is `True`
        iff at least `rule.m` windows in `scores[k : k + rule.n]` strictly exceed
        `rule.threshold`.
    """
    s = np.asarray(scores, dtype=np.float64)
    if len(s) < rule.n:
        return np.zeros(0, dtype=bool)
    passed = (s > rule.threshold).astype(np.int32)
    kernel = np.ones(rule.n, dtype=np.int32)
    counts = np.convolve(passed, kernel, mode="valid")
    return counts >= rule.m


def call_accept_rate(side_scores: list[np.ndarray], rule: DecisionRule) -> float:
    """Compute steady-state fraction of sliding N-window blocks that accept across all sides.

    Args:
        side_scores: List of per-side active-window score arrays.
        rule: Sliding M-of-N decision rule.

    Returns:
        Fraction of post-warmup sliding decisions that accept in `[0, 1]`
        (returns `0.0` if no side has at least `rule.n` active windows).
    """
    traces = [m_of_n_accept_trace(s, rule) for s in side_scores]
    non_empty = [t for t in traces if len(t) > 0]
    if not non_empty:
        return 0.0
    all_dec = np.concatenate(non_empty)
    return float(np.mean(all_dec))


def mean_time_to_accept(side_scores: list[np.ndarray], rule: DecisionRule, window_s: float) -> float | None:
    """Compute mean active-speech time (seconds) until the first accepted N-window block.

    Because `side_scores` contains active windows only, a first hit at trace index
    `h` corresponds to `h + rule.n` completed active windows (`(h + rule.n) * window_s`
    seconds of active speech; minimum possible value is `rule.n * window_s`).

    Args:
        side_scores: List of per-side active-window score arrays on genuine sides.
        rule: Sliding M-of-N decision rule.
        window_s: Duration of each window in seconds.

    Returns:
        Mean time to first acceptance across sides that ever accept, or `None` if
        no side achieves acceptance.
    """
    times: list[float] = []
    for s in side_scores:
        tr = m_of_n_accept_trace(s, rule)
        hits = np.nonzero(tr)[0]
        if len(hits) > 0:
            # First hit at index h means windows [h .. h+N-1] completed -> (h + N) * window_s
            times.append(float((hits[0] + rule.n) * window_s))
    if not times:
        return None
    return float(np.mean(times))


def fit_m_of_n_rule(
    dev_pos_sides: list[np.ndarray],
    dev_neg_sides: list[np.ndarray],
    n_windows: int,
    target_far: float,
) -> DecisionRule:
    """Tune `(M, threshold)` on dev sides to meet `target_far` with minimal call FRR.

    Searches majority values `M in [max(2, ceil(N / 2)), N]` and candidate thresholds
    drawn from negative/positive score quantiles plus the EER threshold. Falls back
    to the minimum-FAR pair if `target_far` cannot be satisfied.

    Args:
        dev_pos_sides: List of per-side active-window score arrays for genuine dev sides.
        dev_neg_sides: List of per-side active-window score arrays for absent dev sides.
        n_windows: Sliding window count `N >= 1`.
        target_far: Target maximum sliding call-level FAR in `[0, 1]`.

    Returns:
        Selected `DecisionRule`.

    Raises:
        ValueError: If `dev_pos_sides` or `dev_neg_sides` has no scores, or parameters
            are out of range.
    """
    if n_windows < 1:
        raise ValueError(f"n_windows must be >= 1, got {n_windows}")
    if not (0.0 <= target_far <= 1.0):
        raise ValueError(f"target_far must be in [0, 1], got {target_far}")
    non_empty_pos = [s for s in dev_pos_sides if len(s) > 0]
    non_empty_neg = [s for s in dev_neg_sides if len(s) > 0]
    if not non_empty_pos or not non_empty_neg:
        raise ValueError("dev_pos_sides and dev_neg_sides must each contain at least one score")

    all_pos = np.concatenate(non_empty_pos)
    all_neg = np.concatenate(non_empty_neg)
    eer_res = compute_eer_and_auc(all_pos, all_neg)

    # Candidate thresholds from quantiles of negative scores plus the EER threshold
    cand_thresh = np.unique(
        np.concatenate(
            [
                [eer_res.threshold],
                np.quantile(all_neg, np.linspace(0.5, 0.99, 25)),
                np.quantile(all_pos, np.linspace(0.05, 0.5, 10)),
            ]
        )
    )

    best_rule: DecisionRule | None = None
    best_frr = 2.0
    best_far = 2.0

    for m in range(max(2, (n_windows + 1) // 2), n_windows + 1):
        for th in cand_thresh:
            rule = DecisionRule(threshold=float(th), m=m, n=n_windows)
            far = call_accept_rate(dev_neg_sides, rule)
            frr = 1.0 - call_accept_rate(dev_pos_sides, rule)
            if far <= target_far:
                if frr < best_frr - 1e-9 or (abs(frr - best_frr) < 1e-9 and far < best_far):
                    best_frr = frr
                    best_far = far
                    best_rule = rule

    if best_rule is not None:
        return best_rule

    # Fallback: smallest FAR if target_far could not be met
    fallback = DecisionRule(threshold=eer_res.threshold, m=n_windows, n=n_windows)
    min_far = call_accept_rate(dev_neg_sides, fallback)
    for m in range(max(2, (n_windows + 1) // 2), n_windows + 1):
        for th in cand_thresh:
            rule = DecisionRule(threshold=float(th), m=m, n=n_windows)
            far = call_accept_rate(dev_neg_sides, rule)
            if far < min_far:
                min_far = far
                fallback = rule
    return fallback


def audio_quality(ref: np.ndarray, deg: np.ndarray, fs: int) -> tuple[float, float]:
    """Measure wideband PESQ (`[-0.5, 4.64]`) and STOI (`[0, 1]`) of `deg` vs `ref`.

    Args:
        ref: Clean reference mono waveform.
        deg: Marked or degraded mono waveform.
        fs: Sample rate in Hz (16000 for PESQ-WB).

    Returns:
        Tuple `(pesq_wb, stoi)`.

    Raises:
        ValueError: If either waveform is empty.
    """
    n = min(len(ref), len(deg))
    if n == 0:
        raise ValueError("ref and deg must be non-empty waveforms")
    r = np.asarray(ref[:n], dtype=np.float32)
    d = np.asarray(deg[:n], dtype=np.float32)
    p = float(pesq_score(fs, r, d, "wb"))
    s = float(stoi_score(r, d, fs, extended=False))
    return p, s
