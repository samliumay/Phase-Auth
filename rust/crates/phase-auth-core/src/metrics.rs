//! Evaluation metrics: exact ROC EER/AUC, sliding M-of-N call decision rules, and TTA.
//!
//! Matches `phase_auth/src/phase_auth/metrics.py` faithfully:
//! - Exact trapezoidal ROC-AUC and linearly interpolated `FPR - FNR == 0` EER/threshold
//! - Sliding M-of-N rule calibration over the exact `<= 36`-point candidate grid
//!   (`[eer_threshold] + 25 neg quantiles [0.50..0.99] + 10 pos quantiles [0.05..0.50]`)
//!   with strict `score > threshold` and min-FAR fallback.

use serde::{Deserialize, Serialize};

use crate::config::MOfNRule;
use crate::dsp::quantile_sorted;

/// ROC summary holding Equal Error Rate, interpolated EER threshold, and exact ROC-AUC.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct EerResult {
    pub eer: f64,
    pub threshold: f64,
    pub auc: f64,
}

/// Compute exact ROC-based EER (linear interpolation at `FAR == FRR`) and trapezoidal AUC.
pub fn compute_eer_and_auc(pos_scores: &[f64], neg_scores: &[f64]) -> Result<EerResult, String> {
    if pos_scores.is_empty() || neg_scores.is_empty() {
        return Err("pos_scores and neg_scores must both be non-empty".to_string());
    }
    if !pos_scores.iter().all(|v| v.is_finite()) || !neg_scores.iter().all(|v| v.is_finite()) {
        return Err("pos_scores and neg_scores must contain only finite values".to_string());
    }

    let n_pos = pos_scores.len();
    let n_neg = neg_scores.len();
    let total = n_pos + n_neg;

    let mut pairs: Vec<(f64, u8)> = Vec::with_capacity(total);
    for &s in pos_scores {
        pairs.push((s, 1));
    }
    for &s in neg_scores {
        pairs.push((s, 0));
    }
    // Stable descending sort by score (matching numpy mergesort on -scores)
    pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut tp = Vec::with_capacity(total + 1);
    let mut fp = Vec::with_capacity(total + 1);
    let mut thresholds = Vec::with_capacity(total + 1);

    tp.push(0usize);
    fp.push(0usize);
    thresholds.push(pairs[0].0 + 1.0);

    let mut cum_tp = 0usize;
    let mut cum_fp = 0usize;
    for i in 0..total {
        if pairs[i].1 == 1 {
            cum_tp += 1;
        } else {
            cum_fp += 1;
        }
        let is_last_of_group = i + 1 == total || pairs[i].0 != pairs[i + 1].0;
        if is_last_of_group {
            tp.push(cum_tp);
            fp.push(cum_fp);
            thresholds.push(pairs[i].0);
        }
    }

    let n_pts = tp.len();
    let mut tpr = Vec::with_capacity(n_pts);
    let mut fpr = Vec::with_capacity(n_pts);
    let mut fnr = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let t = (tp[i] as f64) / (n_pos as f64);
        let f = (fp[i] as f64) / (n_neg as f64);
        tpr.push(t);
        fpr.push(f);
        fnr.push(1.0 - t);
    }

    // Exact trapezoidal ROC-AUC
    let mut auc = 0.0;
    for i in 1..n_pts {
        auc += 0.5 * (tpr[i] + tpr[i - 1]) * (fpr[i] - fpr[i - 1]);
    }

    // Find crossing where diff = fpr - fnr changes sign from <= 0 to >= 0
    let mut min_abs_idx = 0usize;
    let mut min_abs = (fpr[0] - fnr[0]).abs();
    let mut first_nonneg: Option<usize> = None;
    for i in 0..n_pts {
        let d = fpr[i] - fnr[i];
        if d.abs() < min_abs {
            min_abs = d.abs();
            min_abs_idx = i;
        }
        if first_nonneg.is_none() && d >= 0.0 {
            first_nonneg = Some(i);
        }
    }

    let (eer, thresh) = if (fpr[min_abs_idx] - fnr[min_abs_idx]) == 0.0 {
        (fpr[min_abs_idx], thresholds[min_abs_idx])
    } else if let Some(j) = first_nonneg
        && j > 0
    {
        let i = j - 1;
        let denom = (fpr[j] - fpr[i]) - (fnr[j] - fnr[i]);
        let alpha = if denom.abs() < 1e-12 {
            0.0
        } else {
            ((fnr[i] - fpr[i]) / denom).clamp(0.0, 1.0)
        };
        (
            fpr[i] + alpha * (fpr[j] - fpr[i]),
            thresholds[i] + alpha * (thresholds[j] - thresholds[i]),
        )
    } else {
        (
            0.5 * (fpr[min_abs_idx] + fnr[min_abs_idx]),
            thresholds[min_abs_idx],
        )
    };

    Ok(EerResult {
        eer,
        threshold: thresh,
        auc,
    })
}

/// Evaluate the sliding M-of-N decision rule over a sequence of active-window scores.
/// Strict inequality: window passes iff `score > rule.threshold`.
pub fn m_of_n_accept_trace(scores: &[f64], rule: MOfNRule) -> Vec<bool> {
    if rule.n == 0 || scores.len() < rule.n {
        return Vec::new();
    }
    let out_len = scores.len() - rule.n + 1;
    let mut out = Vec::with_capacity(out_len);
    let mut pass_count = 0usize;
    for &s in scores.iter().take(rule.n) {
        if s > rule.threshold {
            pass_count += 1;
        }
    }
    out.push(pass_count >= rule.m);
    for i in rule.n..scores.len() {
        if scores[i] > rule.threshold {
            pass_count += 1;
        }
        if scores[i - rule.n] > rule.threshold {
            pass_count -= 1;
        }
        out.push(pass_count >= rule.m);
    }
    out
}

/// Steady-state fraction of sliding N-window blocks that accept across all sides.
pub fn call_accept_rate(side_scores: &[Vec<f64>], rule: MOfNRule) -> f64 {
    let mut accepted = 0usize;
    let mut total = 0usize;
    for s in side_scores {
        let trace = m_of_n_accept_trace(s, rule);
        total += trace.len();
        accepted += trace.iter().filter(|&&b| b).count();
    }
    if total == 0 {
        0.0
    } else {
        (accepted as f64) / (total as f64)
    }
}

/// Mean active-speech time (seconds) until the first accepted N-window block.
pub fn mean_time_to_accept(side_scores: &[Vec<f64>], rule: MOfNRule, window_s: f64) -> Option<f64> {
    let mut sum = 0.0;
    let mut count = 0usize;
    for s in side_scores {
        let trace = m_of_n_accept_trace(s, rule);
        if let Some(first_hit) = trace.iter().position(|&b| b) {
            sum += ((first_hit + rule.n) as f64) * window_s;
            count += 1;
        }
    }
    if count == 0 {
        None
    } else {
        Some(sum / (count as f64))
    }
}

/// Calibrate `(M, threshold)` on dev sides to meet `target_far` with minimal call FRR.
///
/// Exact match to `phase_auth/metrics.py::fit_m_of_n_rule`:
/// - Searches `M in max(2, ceil(N / 2))..=N` (for `N = 5`, `M in {3, 4, 5}`)
/// - Builds exact `<= 36`-point candidate threshold grid:
///   `[eer_threshold] + 25 quantiles(neg, [0.50..0.99]) + 10 quantiles(pos, [0.05..0.50])`
/// - Uses strict `score > theta`
/// - Falls back to minimum-FAR rule starting from `(eer_threshold, N, N)` if `target_far` cannot be met.
pub fn fit_m_of_n_rule(
    dev_pos_sides: &[Vec<f64>],
    dev_neg_sides: &[Vec<f64>],
    n_windows: usize,
    target_far: f64,
) -> Result<MOfNRule, String> {
    if n_windows == 0 {
        return Err("n_windows must be >= 1".to_string());
    }
    if !(0.0..=1.0).contains(&target_far) {
        return Err(format!("target_far must be in [0, 1], got {target_far}"));
    }

    let mut all_pos: Vec<f64> = dev_pos_sides
        .iter()
        .flat_map(|s| s.iter().copied())
        .collect();
    let mut all_neg: Vec<f64> = dev_neg_sides
        .iter()
        .flat_map(|s| s.iter().copied())
        .collect();
    if all_pos.is_empty() || all_neg.is_empty() {
        return Err(
            "dev_pos_sides and dev_neg_sides must each contain at least one score".to_string(),
        );
    }

    let eer_res = compute_eer_and_auc(&all_pos, &all_neg)?;

    all_pos.sort_by(f64::total_cmp);
    all_neg.sort_by(f64::total_cmp);

    let mut cand_thresh = Vec::with_capacity(36);
    cand_thresh.push(eer_res.threshold);
    for i in 0..25 {
        let q = 0.5 + (0.99 - 0.5) * (i as f64) / 24.0;
        cand_thresh.push(quantile_sorted(&all_neg, q));
    }
    for i in 0..10 {
        let q = 0.05 + (0.5 - 0.05) * (i as f64) / 9.0;
        cand_thresh.push(quantile_sorted(&all_pos, q));
    }
    cand_thresh.sort_by(f64::total_cmp);
    cand_thresh.dedup();

    let m_lo = 2usize.max(n_windows.div_ceil(2)).min(n_windows);
    let mut best_rule: Option<MOfNRule> = None;
    let mut best_frr = 2.0_f64;
    let mut best_far = 2.0_f64;

    for m in m_lo..=n_windows {
        for &th in &cand_thresh {
            let rule = MOfNRule {
                threshold: th,
                m,
                n: n_windows,
            };
            let far = call_accept_rate(dev_neg_sides, rule);
            let frr = 1.0 - call_accept_rate(dev_pos_sides, rule);
            if far <= target_far
                && (frr < best_frr - 1e-9 || ((frr - best_frr).abs() < 1e-9 && far < best_far))
            {
                best_frr = frr;
                best_far = far;
                best_rule = Some(rule);
            }
        }
    }

    if let Some(rule) = best_rule {
        return Ok(rule);
    }

    // Fallback: smallest FAR if target_far could not be met
    let mut fallback = MOfNRule {
        threshold: eer_res.threshold,
        m: n_windows,
        n: n_windows,
    };
    let mut min_far = call_accept_rate(dev_neg_sides, fallback);
    for m in m_lo..=n_windows {
        for &th in &cand_thresh {
            let rule = MOfNRule {
                threshold: th,
                m,
                n: n_windows,
            };
            let far = call_accept_rate(dev_neg_sides, rule);
            if far < min_far {
                min_far = far;
                fallback = rule;
            }
        }
    }
    Ok(fallback)
}
