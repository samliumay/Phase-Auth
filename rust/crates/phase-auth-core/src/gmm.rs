//! Pure-Rust Dual-GMM EM detector, shared population `StandardScaler`, and baselines
//! (`CorrelationDetector`, `RandomDetector`, `AnalyticDetector`).
//!
//! Matches `phase_auth/src/phase_auth/detectors.py`:
//! - Population `StandardScaler` (`ddof = 0`, `scale = 1.0` when variance is zero)
//! - Two diagonal-covariance Gaussian Mixture Models (`gmm_present`, `gmm_absent`)
//!   with `K = 8` default, `reg_covar = 1e-4`, `max_iter = 300`, `tol = 1e-3`,
//!   deterministic k-means++ initialization using `seed` and `seed + 1`
//! - Numerically stable `logsumexp` LLR scoring:
//!   `LLR(x) = log p(x | M_present) - log p(x | M_absent)`

use std::f64::consts::PI;
use std::fs;
use std::path::Path;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use crate::features::FEATURE_DIM;
use crate::keys::KeyedRng;

pub const DEFAULT_GMM_REG_COVAR: f64 = 1e-4;
pub const DEFAULT_GMM_MAX_ITER: usize = 300;
pub const DEFAULT_GMM_TOL: f64 = 1e-3;

const KMEANS_MAX_ITER: usize = 25;

/// Unified trait for window-level Phase-Auth detectors operating on 12-D feature vectors.
pub trait Detector: Send + Sync {
    /// Score a slice of candidate 12-D feature vectors (one per clock-tolerance offset).
    fn score_candidates(&self, candidates: &[[f64; FEATURE_DIM]]) -> Result<Vec<f64>, String>;

    /// Score one window with clock tolerance: maximum across `w - tol ..= w + tol`.
    fn score_window(&self, candidates: &[[f64; FEATURE_DIM]]) -> Result<f64, String> {
        if candidates.is_empty() {
            return Err("candidates must contain at least one candidate row".to_string());
        }
        let scores = self.score_candidates(candidates)?;
        Ok(scores.into_iter().fold(f64::NEG_INFINITY, f64::max))
    }
}

/// Population z-score scaler (`ddof = 0`, `scale = 1.0` when std == 0), matching scikit-learn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StandardScaler {
    pub mean: [f64; FEATURE_DIM],
    pub scale: [f64; FEATURE_DIM],
}

impl StandardScaler {
    pub fn fit(data: &[[f64; FEATURE_DIM]]) -> Result<Self, String> {
        if data.is_empty() {
            return Err("StandardScaler::fit requires at least one sample".to_string());
        }
        let n = data.len() as f64;
        let mut mean = [0.0; FEATURE_DIM];
        for row in data {
            for (d, &v) in row.iter().enumerate() {
                if !v.is_finite() {
                    return Err("StandardScaler::fit received non-finite feature value".to_string());
                }
                mean[d] += v;
            }
        }
        for m in &mut mean {
            *m /= n;
        }
        let mut var = [0.0; FEATURE_DIM];
        for row in data {
            for d in 0..FEATURE_DIM {
                let diff = row[d] - mean[d];
                var[d] += diff * diff;
            }
        }
        let mut scale = [1.0; FEATURE_DIM];
        for d in 0..FEATURE_DIM {
            let std = (var[d] / n).sqrt();
            scale[d] = if std == 0.0 || !std.is_finite() {
                1.0
            } else {
                std
            };
        }
        Ok(Self { mean, scale })
    }

    #[inline]
    pub fn transform_one(&self, x: &[f64; FEATURE_DIM]) -> [f64; FEATURE_DIM] {
        let mut out = [0.0; FEATURE_DIM];
        for d in 0..FEATURE_DIM {
            out[d] = (x[d] - self.mean[d]) / self.scale[d];
        }
        out
    }

    pub fn transform_batch(&self, data: &[[f64; FEATURE_DIM]]) -> Vec<[f64; FEATURE_DIM]> {
        data.iter().map(|row| self.transform_one(row)).collect()
    }
}

/// Precomputed per-component constants for fast, allocation-free diagonal Gaussian scoring.
#[derive(Debug, Clone)]
struct GmmEvalCache {
    /// `ln(w_c) - 0.5 * (D * ln(2*pi) + sum_d ln(cov_cd))`
    log_const: Vec<f64>,
    /// `1.0 / cov_cd`
    inv_covs: Vec<[f64; FEATURE_DIM]>,
}

impl GmmEvalCache {
    fn build(weights: &[f64], covariances: &[[f64; FEATURE_DIM]]) -> Self {
        let k = weights.len().min(covariances.len());
        let d_log_2pi = (FEATURE_DIM as f64) * (2.0 * PI).ln();
        let mut log_const = Vec::with_capacity(k);
        let mut inv_covs = Vec::with_capacity(k);
        for c in 0..k {
            let mut log_det = 0.0;
            let mut inv = [0.0; FEATURE_DIM];
            for d in 0..FEATURE_DIM {
                let v = covariances[c][d].max(1e-12);
                log_det += v.ln();
                inv[d] = 1.0 / v;
            }
            log_const.push(weights[c].max(1e-300).ln() - 0.5 * (d_log_2pi + log_det));
            inv_covs.push(inv);
        }
        Self {
            log_const,
            inv_covs,
        }
    }
}

/// Diagonal-covariance Gaussian Mixture Model trained via Expectation-Maximization.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiagonalGmm {
    pub n_components: usize,
    pub reg_covar: f64,
    pub weights: Vec<f64>,
    pub means: Vec<[f64; FEATURE_DIM]>,
    pub covariances: Vec<[f64; FEATURE_DIM]>,
    pub converged: bool,
    pub n_iter: usize,
    pub lower_bound: f64,
    #[serde(skip)]
    eval_cache: OnceLock<GmmEvalCache>,
}

impl PartialEq for DiagonalGmm {
    fn eq(&self, other: &Self) -> bool {
        self.n_components == other.n_components
            && self.reg_covar == other.reg_covar
            && self.weights == other.weights
            && self.means == other.means
            && self.covariances == other.covariances
            && self.converged == other.converged
            && self.n_iter == other.n_iter
            && self.lower_bound == other.lower_bound
    }
}

impl DiagonalGmm {
    /// Fit a diagonal-covariance GMM with deterministic k-means++ initialization and EM.
    pub fn fit(
        data: &[[f64; FEATURE_DIM]],
        n_components: usize,
        reg_covar: f64,
        max_iter: usize,
        tol: f64,
        seed: u64,
    ) -> Result<Self, String> {
        if n_components == 0 {
            return Err("n_components must be >= 1".to_string());
        }
        if data.len() < n_components {
            return Err(format!(
                "Not enough training samples ({}) to fit {n_components} GMM components",
                data.len()
            ));
        }
        if !reg_covar.is_finite() || reg_covar <= 0.0 {
            return Err(format!("reg_covar must be positive, got {reg_covar}"));
        }
        if max_iter == 0 {
            return Err("max_iter must be >= 1".to_string());
        }
        for row in data {
            if !row.iter().all(|v| v.is_finite()) {
                return Err("DiagonalGmm::fit requires all finite features".to_string());
            }
        }

        let n = data.len();
        let k = n_components;
        let mut rng = KeyedRng::from_u64(seed);

        // Step 1: Deterministic k-means++ initialization + Lloyd refinement
        let labels = kmeans_pp_init(data, k, &mut rng);

        // Step 2: Initial M-step from k-means assignments
        let mut resp = vec![0.0; n * k];
        for (i, &lbl) in labels.iter().enumerate() {
            resp[i * k + lbl] = 1.0;
        }
        let mut weights = vec![0.0; k];
        let mut means = vec![[0.0; FEATURE_DIM]; k];
        let mut covariances = vec![[reg_covar; FEATURE_DIM]; k];
        m_step(
            data,
            &resp,
            k,
            reg_covar,
            &mut weights,
            &mut means,
            &mut covariances,
        );

        // Step 3: EM iterations
        let mut prev_lower_bound = f64::NEG_INFINITY;
        let mut lower_bound = f64::NEG_INFINITY;
        let mut converged = false;
        let mut n_iter = 0usize;

        let mut log_weights = vec![0.0; k];
        let mut log_norm_const = vec![0.0; k];
        let mut inv_covs = vec![[0.0; FEATURE_DIM]; k];
        let mut comp_ll = vec![0.0; k];

        for iter in 1..=max_iter {
            n_iter = iter;
            prepare_eval_caches(
                &weights,
                &covariances,
                &mut log_weights,
                &mut log_norm_const,
                &mut inv_covs,
            );

            // E-step
            let mut total_ll = 0.0;
            for (i, x) in data.iter().enumerate() {
                let mut max_ll = f64::NEG_INFINITY;
                for c in 0..k {
                    let q = quad_form(x, &means[c], &inv_covs[c]);
                    let ll = if q.is_finite() {
                        log_weights[c] + log_norm_const[c] - 0.5 * q
                    } else {
                        f64::NEG_INFINITY
                    };
                    comp_ll[c] = ll;
                    if ll > max_ll {
                        max_ll = ll;
                    }
                }

                let row_off = i * k;
                if !max_ll.is_finite() {
                    let uniform = 1.0 / (k as f64);
                    for c in 0..k {
                        resp[row_off + c] = uniform;
                    }
                    total_ll += -1e30;
                    continue;
                }

                let mut sum_exp = 0.0;
                for &ll in &comp_ll {
                    sum_exp += (ll - max_ll).exp();
                }
                let lse = if sum_exp > 0.0 && sum_exp.is_finite() {
                    max_ll + sum_exp.ln()
                } else {
                    max_ll
                };
                total_ll += lse;

                for c in 0..k {
                    let r = (comp_ll[c] - lse).exp();
                    resp[row_off + c] = if r.is_finite() { r } else { 0.0 };
                }
            }

            lower_bound = total_ll / (n as f64);
            if lower_bound.is_finite()
                && prev_lower_bound.is_finite()
                && (lower_bound - prev_lower_bound).abs() < tol
            {
                converged = true;
                break;
            }
            prev_lower_bound = lower_bound;

            // M-step
            m_step(
                data,
                &resp,
                k,
                reg_covar,
                &mut weights,
                &mut means,
                &mut covariances,
            );
        }

        let eval_cache = OnceLock::new();
        let _ = eval_cache.set(GmmEvalCache::build(&weights, &covariances));
        Ok(Self {
            n_components: k,
            reg_covar,
            weights,
            means,
            covariances,
            converged,
            n_iter,
            lower_bound,
            eval_cache,
        })
    }

    #[inline]
    fn cache(&self) -> &GmmEvalCache {
        self.eval_cache
            .get_or_init(|| GmmEvalCache::build(&self.weights, &self.covariances))
    }

    /// Evaluate `log p(x | GMM)` via precomputed per-component constants and stable `logsumexp`.
    #[inline]
    pub fn score_sample(&self, x: &[f64; FEATURE_DIM]) -> f64 {
        if !x.iter().all(|v| v.is_finite()) {
            return f64::NEG_INFINITY;
        }
        let cache = self.cache();
        let k = self
            .n_components
            .min(self.means.len())
            .min(cache.log_const.len())
            .min(cache.inv_covs.len());
        if k == 0 {
            return f64::NEG_INFINITY;
        }

        let mut max_ll = f64::NEG_INFINITY;
        let mut vals = [f64::NEG_INFINITY; 32];

        if k <= vals.len() {
            for (c, slot) in vals.iter_mut().enumerate().take(k) {
                let q = quad_form(x, &self.means[c], &cache.inv_covs[c]);
                let ll = if q.is_finite() {
                    cache.log_const[c] - 0.5 * q
                } else {
                    f64::NEG_INFINITY
                };
                *slot = ll;
                if ll > max_ll {
                    max_ll = ll;
                }
            }
            if !max_ll.is_finite() {
                return f64::NEG_INFINITY;
            }
            let mut sum = 0.0;
            for &ll in &vals[..k] {
                sum += (ll - max_ll).exp();
            }
            if sum > 0.0 && sum.is_finite() {
                max_ll + sum.ln()
            } else {
                max_ll
            }
        } else {
            let mut heap_vals = Vec::with_capacity(k);
            for c in 0..k {
                let q = quad_form(x, &self.means[c], &cache.inv_covs[c]);
                let ll = if q.is_finite() {
                    cache.log_const[c] - 0.5 * q
                } else {
                    f64::NEG_INFINITY
                };
                heap_vals.push(ll);
                if ll > max_ll {
                    max_ll = ll;
                }
            }
            if !max_ll.is_finite() {
                return f64::NEG_INFINITY;
            }
            let sum: f64 = heap_vals.iter().map(|&ll| (ll - max_ll).exp()).sum();
            if sum > 0.0 && sum.is_finite() {
                max_ll + sum.ln()
            } else {
                max_ll
            }
        }
    }

    pub fn validate(&self, name: &str) -> Result<(), String> {
        if self.n_components == 0
            || self.n_components != self.weights.len()
            || self.n_components != self.means.len()
            || self.n_components != self.covariances.len()
        {
            return Err(format!("{name} has inconsistent component dimensions"));
        }
        if !self.reg_covar.is_finite() || self.reg_covar <= 0.0 {
            return Err(format!("{name}.reg_covar must be finite and positive"));
        }
        let mut w_sum = 0.0;
        for (c, &w) in self.weights.iter().enumerate() {
            if !w.is_finite() || w < 0.0 {
                return Err(format!("{name}.weights[{c}] must be finite and >= 0.0"));
            }
            w_sum += w;
        }
        if !w_sum.is_finite() || w_sum <= 0.0 {
            return Err(format!("{name}.weights must sum to a positive value"));
        }
        for (c, mean) in self.means.iter().enumerate() {
            if !mean.iter().all(|v| v.is_finite()) {
                return Err(format!("{name}.means[{c}] contains non-finite value"));
            }
        }
        for (c, cov) in self.covariances.iter().enumerate() {
            if !cov.iter().all(|v| v.is_finite() && *v > 0.0) {
                return Err(format!(
                    "{name}.covariances[{c}] must contain only finite positive values"
                ));
            }
        }
        Ok(())
    }
}

#[inline]
fn quad_form(
    x: &[f64; FEATURE_DIM],
    mean: &[f64; FEATURE_DIM],
    inv_cov: &[f64; FEATURE_DIM],
) -> f64 {
    let mut acc = 0.0;
    for d in 0..FEATURE_DIM {
        let diff = x[d] - mean[d];
        acc += diff * diff * inv_cov[d];
    }
    acc
}

fn prepare_eval_caches(
    weights: &[f64],
    covariances: &[[f64; FEATURE_DIM]],
    log_weights: &mut [f64],
    log_norm_const: &mut [f64],
    inv_covs: &mut [[f64; FEATURE_DIM]],
) {
    let d_log_2pi = (FEATURE_DIM as f64) * (2.0 * PI).ln();
    for c in 0..weights.len() {
        log_weights[c] = weights[c].max(1e-300).ln();
        let mut log_det = 0.0;
        for d in 0..FEATURE_DIM {
            let v = covariances[c][d].max(1e-12);
            log_det += v.ln();
            inv_covs[c][d] = 1.0 / v;
        }
        log_norm_const[c] = -0.5 * (d_log_2pi + log_det);
    }
}

fn m_step(
    data: &[[f64; FEATURE_DIM]],
    resp: &[f64],
    k: usize,
    reg_covar: f64,
    weights: &mut [f64],
    means: &mut [[f64; FEATURE_DIM]],
    covariances: &mut [[f64; FEATURE_DIM]],
) {
    let eps = 10.0 * f64::EPSILON;
    let mut nk = vec![eps; k];
    for c in 0..k {
        means[c] = [0.0; FEATURE_DIM];
        covariances[c] = [0.0; FEATURE_DIM];
    }

    for (i, x) in data.iter().enumerate() {
        let row_off = i * k;
        for c in 0..k {
            let r = resp[row_off + c];
            nk[c] += r;
            for d in 0..FEATURE_DIM {
                means[c][d] += r * x[d];
            }
        }
    }

    let total_nk: f64 = nk.iter().sum();
    for c in 0..k {
        weights[c] = nk[c] / total_nk;
        let inv_nk = 1.0 / nk[c];
        for m in &mut means[c] {
            *m *= inv_nk;
        }
    }

    for (i, x) in data.iter().enumerate() {
        let row_off = i * k;
        for c in 0..k {
            let r = resp[row_off + c];
            for d in 0..FEATURE_DIM {
                let diff = x[d] - means[c][d];
                covariances[c][d] += r * diff * diff;
            }
        }
    }

    for c in 0..k {
        let inv_nk = 1.0 / nk[c];
        for cov in &mut covariances[c] {
            *cov = *cov * inv_nk + reg_covar;
        }
    }
}

#[inline]
fn sq_dist(a: &[f64; FEATURE_DIM], b: &[f64; FEATURE_DIM]) -> f64 {
    let mut s = 0.0;
    for d in 0..FEATURE_DIM {
        let diff = a[d] - b[d];
        s += diff * diff;
    }
    s
}

fn kmeans_pp_init(data: &[[f64; FEATURE_DIM]], k: usize, rng: &mut KeyedRng) -> Vec<usize> {
    let n = data.len();
    let mut centroids = Vec::with_capacity(k);
    let first = rng.next_usize_range(0, n);
    centroids.push(data[first]);

    let mut min_dist_sq = vec![f64::INFINITY; n];
    for c in 1..k {
        let last = &centroids[c - 1];
        let mut total = 0.0;
        for i in 0..n {
            let d = sq_dist(&data[i], last);
            if d < min_dist_sq[i] {
                min_dist_sq[i] = d;
            }
            total += min_dist_sq[i];
        }
        let chosen = if total <= 1e-18 || !total.is_finite() {
            c % n
        } else {
            let target = rng.next_f64() * total;
            let mut acc = 0.0;
            let mut idx = n - 1;
            for (i, &w) in min_dist_sq.iter().enumerate() {
                acc += w;
                if acc >= target {
                    idx = i;
                    break;
                }
            }
            idx
        };
        centroids.push(data[chosen]);
    }

    // Refine with Lloyd's algorithm
    let mut labels = vec![0usize; n];
    let mut counts = vec![0usize; k];
    let mut sums = vec![[0.0; FEATURE_DIM]; k];

    for _ in 0..KMEANS_MAX_ITER {
        let mut changed = false;
        counts.fill(0);
        sums.fill([0.0; FEATURE_DIM]);
        for (i, x) in data.iter().enumerate() {
            let mut best_c = 0usize;
            let mut best_d = f64::INFINITY;
            for (c, cen) in centroids.iter().enumerate() {
                let d = sq_dist(x, cen);
                if d < best_d {
                    best_d = d;
                    best_c = c;
                }
            }
            if labels[i] != best_c {
                labels[i] = best_c;
                changed = true;
            }
            counts[best_c] += 1;
            for d in 0..FEATURE_DIM {
                sums[best_c][d] += x[d];
            }
        }
        for c in 0..k {
            if counts[c] > 0 {
                let inv = 1.0 / (counts[c] as f64);
                for d in 0..FEATURE_DIM {
                    centroids[c][d] = sums[c][d] * inv;
                }
            }
        }
        if !changed {
            break;
        }
    }

    labels
}

/// Proposed Dual-GMM log-likelihood-ratio detector over 12-D blind LPC-STFT features.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GmmDetector {
    pub n_components: usize,
    pub seed: u64,
    pub reg_covar: f64,
    pub max_iter: usize,
    pub tol: f64,
    pub scaler: StandardScaler,
    pub gmm_present: DiagonalGmm,
    pub gmm_absent: DiagonalGmm,
}

impl GmmDetector {
    /// Fit shared `StandardScaler` on pooled `(x_present, x_absent)` and fit both
    /// diagonal-covariance class GMMs (`seed` for present, `seed + 1` for absent).
    pub fn fit(
        x_present: &[[f64; FEATURE_DIM]],
        x_absent: &[[f64; FEATURE_DIM]],
        n_components: usize,
        seed: u64,
    ) -> Result<Self, String> {
        Self::fit_with_options(
            x_present,
            x_absent,
            n_components,
            seed,
            DEFAULT_GMM_REG_COVAR,
            DEFAULT_GMM_MAX_ITER,
            DEFAULT_GMM_TOL,
        )
    }

    pub fn fit_with_options(
        x_present: &[[f64; FEATURE_DIM]],
        x_absent: &[[f64; FEATURE_DIM]],
        n_components: usize,
        seed: u64,
        reg_covar: f64,
        max_iter: usize,
        tol: f64,
    ) -> Result<Self, String> {
        if n_components == 0 {
            return Err("n_components must be >= 1".to_string());
        }
        if x_present.len() < n_components || x_absent.len() < n_components {
            return Err(format!(
                "Not enough training windows (present={}, absent={}) for K={n_components}",
                x_present.len(),
                x_absent.len()
            ));
        }

        let mut pooled = Vec::with_capacity(x_present.len() + x_absent.len());
        pooled.extend_from_slice(x_present);
        pooled.extend_from_slice(x_absent);

        let scaler = StandardScaler::fit(&pooled)?;
        let pos_scaled = scaler.transform_batch(x_present);
        let neg_scaled = scaler.transform_batch(x_absent);

        let gmm_present =
            DiagonalGmm::fit(&pos_scaled, n_components, reg_covar, max_iter, tol, seed)?;
        let gmm_absent = DiagonalGmm::fit(
            &neg_scaled,
            n_components,
            reg_covar,
            max_iter,
            tol,
            seed.wrapping_add(1),
        )?;

        Ok(Self {
            n_components,
            seed,
            reg_covar,
            max_iter,
            tol,
            scaler,
            gmm_present,
            gmm_absent,
        })
    }

    /// Score a single 12-D feature vector as `LLR(x) = log p(x|present) - log p(x|absent)`.
    /// Guards against overflow/underflow so extreme feature values never produce `NaN`.
    #[inline]
    pub fn score_one(&self, feat: &[f64; FEATURE_DIM]) -> f64 {
        if !feat.iter().all(|v| v.is_finite()) {
            return 0.0;
        }
        let scaled = self.scaler.transform_one(feat);
        if !scaled.iter().all(|v| v.is_finite()) {
            return 0.0;
        }
        let lp = self.gmm_present.score_sample(&scaled);
        let la = self.gmm_absent.score_sample(&scaled);
        if lp.is_finite() && la.is_finite() {
            lp - la
        } else if lp == la {
            0.0
        } else if lp > la {
            1e6
        } else {
            -1e6
        }
    }

    pub fn to_json_string(&self) -> Result<String, String> {
        serde_json::to_string_pretty(self)
            .map_err(|e| format!("Failed to serialize GmmDetector to JSON: {e}"))
    }

    pub fn from_json_str(json: &str) -> Result<Self, String> {
        let det: Self = serde_json::from_str(json)
            .map_err(|e| format!("Failed to deserialize GmmDetector from JSON: {e}"))?;
        det.validate()?;
        Ok(det)
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create directory '{}': {e}", parent.display()))?;
        }
        let body = self.to_json_string()?;
        fs::write(path, body)
            .map_err(|e| format!("Failed to write GmmDetector JSON '{}': {e}", path.display()))
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let body = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read GmmDetector JSON '{}': {e}", path.display()))?;
        Self::from_json_str(&body)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.n_components == 0 {
            return Err("GmmDetector.n_components must be >= 1".to_string());
        }
        if !self.reg_covar.is_finite() || self.reg_covar <= 0.0 {
            return Err("GmmDetector.reg_covar must be finite and positive".to_string());
        }
        if self.max_iter == 0 {
            return Err("GmmDetector.max_iter must be >= 1".to_string());
        }
        if !self.tol.is_finite() || self.tol < 0.0 {
            return Err("GmmDetector.tol must be finite and non-negative".to_string());
        }
        if !self.scaler.mean.iter().all(|v| v.is_finite()) {
            return Err("GmmDetector.scaler.mean must contain only finite values".to_string());
        }
        if !self.scaler.scale.iter().all(|v| v.is_finite() && *v > 0.0) {
            return Err(
                "GmmDetector.scaler.scale must contain only finite positive values".to_string(),
            );
        }
        self.gmm_present.validate("gmm_present")?;
        self.gmm_absent.validate("gmm_absent")?;
        if self.gmm_present.n_components != self.n_components
            || self.gmm_absent.n_components != self.n_components
        {
            return Err("GmmDetector.n_components does not match class GMMs".to_string());
        }
        // Warm evaluation caches eagerly after validation.
        let _ = self.gmm_present.cache();
        let _ = self.gmm_absent.cache();
        Ok(())
    }
}

impl Detector for GmmDetector {
    fn score_candidates(&self, candidates: &[[f64; FEATURE_DIM]]) -> Result<Vec<f64>, String> {
        Ok(candidates.iter().map(|c| self.score_one(c)).collect())
    }
}

/// Single-feature baseline using STFT group-delay correlation (`feat[0]` or `feat[1]`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct CorrelationDetector {
    pub use_zscore: bool,
}

impl Detector for CorrelationDetector {
    fn score_candidates(&self, candidates: &[[f64; FEATURE_DIM]]) -> Result<Vec<f64>, String> {
        let idx = if self.use_zscore { 1 } else { 0 };
        Ok(candidates.iter().map(|c| c[idx]).collect())
    }
}

/// Deterministic random baseline (sanity check: EER stays near 50%).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct RandomDetector {
    pub seed: u64,
}

impl Detector for RandomDetector {
    fn score_candidates(&self, candidates: &[[f64; FEATURE_DIM]]) -> Result<Vec<f64>, String> {
        let total: f64 = candidates
            .iter()
            .flat_map(|row| row.iter())
            .map(|v| v.abs())
            .sum();
        let h = if total.is_finite() {
            ((total * 1e6) as u64) & 0xFFFF_FFFF
        } else {
            0
        };
        let mut rng = KeyedRng::from_u64(self.seed ^ h);
        Ok((0..candidates.len()).map(|_| rng.next_normal()).collect())
    }
}

/// Calibrated training-free analytic decoy-normalized detector operating on the 12-D feature vector.
/// Matches the hand-calibrated scoring formula used in the desktop workbench when no GMM is loaded.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct AnalyticDetector;

impl AnalyticDetector {
    #[inline]
    pub fn score_one(f: &[f64; FEATURE_DIM]) -> f64 {
        let gd_z = f[1].clamp(-6.0, 12.0);
        let dpc_z = f[3].clamp(-6.0, 14.0);
        let dpc_margin = f[4].clamp(-0.25, 0.35);
        let dk_z = f[6].clamp(-6.0, 16.0);
        let dk_margin = f[7].clamp(-0.4, 0.6);
        let dc_z = f[8].clamp(-6.0, 12.0);
        let sub_z_mean =
            (f[9].clamp(-6.0, 14.0) + f[10].clamp(-6.0, 14.0) + f[11].clamp(-6.0, 14.0)) / 3.0;

        0.18 * gd_z
            + 0.30 * dpc_z
            + 0.35 * dk_z
            + 0.18 * dc_z
            + 0.32 * sub_z_mean
            + 2.5 * dpc_margin
            + 1.8 * dk_margin
            - 0.65
    }
}

impl Detector for AnalyticDetector {
    fn score_candidates(&self, candidates: &[[f64; FEATURE_DIM]]) -> Result<Vec<f64>, String> {
        Ok(candidates.iter().map(Self::score_one).collect())
    }
}
