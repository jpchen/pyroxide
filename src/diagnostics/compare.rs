//! Model comparison from pointwise log-likelihoods: WAIC and PSIS-LOO.
//!
//! Both take the `chains x draws x n` array of one observed site from
//! [`log_likelihood`](crate::model::log_likelihood) and estimate the expected
//! log pointwise predictive density (elpd) on the log scale, where higher is
//! better. The conventions (variances with `ddof = 0`, the relative
//! efficiency correction, the tail size) follow ArviZ.

use super::effective_sample_size;
use crate::ad::logsumexp;
use crate::infer::Array;

/// An estimate of the expected log pointwise predictive density.
#[derive(Clone, Debug)]
pub struct Elpd {
    /// Estimated elpd, summed over observations (log scale; higher is better).
    pub elpd: f64,
    /// Standard error of `elpd`.
    pub se: f64,
    /// Effective number of parameters.
    pub p: f64,
    /// Per-observation contributions to `elpd`.
    pub pointwise: Vec<f64>,
    /// Per-observation Pareto shape estimates (PSIS-LOO only; empty for
    /// WAIC). Values above 0.7 mean the estimate for that observation is
    /// unreliable.
    pub pareto_k: Vec<f64>,
}

impl Elpd {
    /// Number of observations whose Pareto `k` exceeds `threshold`
    /// (conventionally 0.7).
    pub fn num_bad_k(&self, threshold: f64) -> usize {
        self.pareto_k.iter().filter(|k| **k > threshold).count()
    }

    fn from_pointwise(pointwise: Vec<f64>, lppd: f64, pareto_k: Vec<f64>) -> Elpd {
        let n = pointwise.len() as f64;
        let elpd: f64 = pointwise.iter().sum();
        let mean = elpd / n;
        let var = pointwise.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
        Elpd {
            elpd,
            se: (n * var).sqrt(),
            p: lppd - elpd,
            pointwise,
            pareto_k,
        }
    }
}

/// `elpd(a) - elpd(b)` and the standard error of the difference, computed
/// from the paired pointwise values. Both estimates must be over the same
/// observations.
pub fn elpd_diff(a: &Elpd, b: &Elpd) -> (f64, f64) {
    assert_eq!(
        a.pointwise.len(),
        b.pointwise.len(),
        "elpd_diff: the two models have different numbers of observations"
    );
    let n = a.pointwise.len() as f64;
    let d: Vec<f64> = a.pointwise.iter().zip(&b.pointwise).map(|(x, y)| x - y).collect();
    let sum: f64 = d.iter().sum();
    let mean = sum / n;
    let var = d.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    (sum, (n * var).sqrt())
}

fn log_mean_exp(x: &[f64]) -> f64 {
    logsumexp(x) - (x.len() as f64).ln()
}

/// Widely applicable information criterion (Watanabe 2010), on the elpd scale:
/// `elpd_waic = sum_i [log mean_s p(y_i | theta_s) - var_s log p(y_i | theta_s)]`.
pub fn waic(log_lik: &Array) -> Elpd {
    let mut lppd = 0.0;
    let pointwise = (0..log_lik.len)
        .map(|i| {
            let x = log_lik.column(i);
            let l = log_mean_exp(&x);
            let m = x.iter().sum::<f64>() / x.len() as f64;
            let v = x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / x.len() as f64;
            lppd += l;
            l - v
        })
        .collect();
    Elpd::from_pointwise(pointwise, lppd, Vec::new())
}

/// Leave-one-out cross-validation by Pareto-smoothed importance sampling
/// (Vehtari, Gelman & Gabry 2017; Vehtari et al. 2024).
///
/// Check [`Elpd::pareto_k`]: observations with `k > 0.7` are too influential
/// for importance sampling and should be refit without them.
pub fn loo(log_lik: &Array) -> Elpd {
    let s = log_lik.chains * log_lik.draws;
    // relative efficiency of the draws, from the ESS of the likelihoods
    let reff = if log_lik.chains == 1 {
        1.0
    } else {
        let total: f64 = (0..log_lik.len)
            .map(|i| {
                let chains: Vec<Vec<f64>> = log_lik
                    .column_per_chain(i)
                    .into_iter()
                    .map(|c| c.into_iter().map(f64::exp).collect())
                    .collect();
                let ess = effective_sample_size(&chains, true);
                if ess.is_finite() {
                    ess
                } else {
                    s as f64
                }
            })
            .sum();
        total / log_lik.len as f64 / s as f64
    };
    let mut lppd = 0.0;
    let mut pareto_k = Vec::with_capacity(log_lik.len);
    let pointwise = (0..log_lik.len)
        .map(|i| {
            let ll = log_lik.column(i);
            lppd += log_mean_exp(&ll);
            let mut lw: Vec<f64> = ll.iter().map(|v| -v).collect();
            pareto_k.push(psis_log_weights(&mut lw, reff));
            for (w, l) in lw.iter_mut().zip(&ll) {
                *w += l;
            }
            logsumexp(&lw)
        })
        .collect();
    Elpd::from_pointwise(pointwise, lppd, pareto_k)
}

/// Pareto-smooth unnormalized log importance weights in place and normalize
/// them (`logsumexp == 0`). Returns the Pareto shape estimate `k`
/// (`inf` when the tail is too short to fit).
pub fn psis_log_weights(x: &mut [f64], reff: f64) -> f64 {
    let n = x.len();
    let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    x.iter_mut().for_each(|v| *v -= max);
    let tail = (n as f64 / 5.0).min(3.0 * (n as f64 / reff).sqrt()).ceil() as usize;
    let mut k = f64::INFINITY;
    if tail + 1 <= n {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|a, b| x[*a].total_cmp(&x[*b]));
        let cutoff = x[order[n - tail - 1]].max(f64::MIN_POSITIVE.ln());
        let exp_cutoff = cutoff.exp();
        // indices of the tail, in increasing order of weight
        let tail_idx: Vec<usize> = order.iter().copied().filter(|i| x[*i] > cutoff).collect();
        let m = tail_idx.len();
        if m > 4 {
            let excess: Vec<f64> = tail_idx.iter().map(|i| x[*i].exp() - exp_cutoff).collect();
            let (kk, sigma) = gpd_fit(&excess);
            k = kk;
            if k >= 1.0 / 3.0 {
                for (j, i) in tail_idx.iter().enumerate() {
                    let p = (j as f64 + 0.5) / m as f64;
                    x[*i] = (gpd_quantile(p, k, sigma) + exp_cutoff).ln();
                }
            }
            x.iter_mut().for_each(|v| *v = v.min(0.0));
        }
    }
    let norm = logsumexp(x);
    x.iter_mut().for_each(|v| *v -= norm);
    k
}

/// Fit a generalized Pareto distribution to sorted exceedances (Zhang &
/// Stephens 2009, with the weakly informative prior on `k` of Vehtari et al.).
/// Returns `(k, sigma)`.
fn gpd_fit(sorted: &[f64]) -> (f64, f64) {
    const PRIOR_BS: f64 = 3.0;
    const PRIOR_K: f64 = 10.0;
    let n = sorted.len();
    let nf = n as f64;
    let m = 30 + (nf.sqrt() as usize);
    let quartile = sorted[((nf / 4.0 + 0.5) as usize).max(1) - 1];
    let last = sorted[n - 1];
    let b: Vec<f64> = (1..=m)
        .map(|j| (1.0 - (m as f64 / (j as f64 - 0.5)).sqrt()) / (PRIOR_BS * quartile) + 1.0 / last)
        .collect();
    let mean_log1p = |b: f64| sorted.iter().map(|v| (-b * v).ln_1p()).sum::<f64>() / nf;
    let len_scale: Vec<f64> = b
        .iter()
        .map(|bj| {
            let kj = mean_log1p(*bj);
            nf * ((-(bj / kj)).ln() - kj - 1.0)
        })
        .collect();
    let mut w: Vec<f64> = len_scale
        .iter()
        .map(|l| 1.0 / len_scale.iter().map(|o| (o - l).exp()).sum::<f64>())
        .collect();
    for v in w.iter_mut() {
        if *v < 10.0 * f64::EPSILON {
            *v = 0.0;
        }
    }
    let total: f64 = w.iter().sum();
    let b_post: f64 = b.iter().zip(&w).map(|(b, w)| b * w / total).sum();
    let k = mean_log1p(b_post);
    let sigma = -k / b_post;
    ((nf * k + PRIOR_K * 0.5) / (nf + PRIOR_K), sigma)
}

fn gpd_quantile(p: f64, k: f64, sigma: f64) -> f64 {
    if k.abs() < 1e-12 {
        -sigma * (-p).ln_1p()
    } else {
        sigma * (-k * (-p).ln_1p()).exp_m1() / k
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{Rng, SeedableRng};

    #[test]
    fn gpd_fit_recovers_shape() {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(1);
        for &(k, sigma) in &[(0.2, 1.0), (0.6, 2.0)] {
            let mut x: Vec<f64> = (0..20_000)
                .map(|_| gpd_quantile(rng.random::<f64>(), k, sigma))
                .collect();
            x.sort_by(f64::total_cmp);
            let (kh, sh) = gpd_fit(&x);
            assert!((kh - k).abs() < 0.03, "k {kh} vs {k}");
            assert!((sh - sigma).abs() < 0.05 * sigma, "sigma {sh} vs {sigma}");
        }
    }

    /// Normal mean with known variance: the LOO predictive density of each
    /// point is available in closed form.
    #[test]
    fn loo_and_waic_match_exact_leave_one_out() {
        let mut rng = rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(7);
        let n = 30;
        let y: Vec<f64> = (0..n)
            .map(|_| rng.sample::<f64, _>(rand_distr::StandardNormal) + 0.5)
            .collect();
        // flat prior: mu | y ~ N(ybar, 1/n)
        let ybar = y.iter().sum::<f64>() / n as f64;
        let (chains, draws) = (4, 2500);
        let mut ll = Array::new(chains, draws, n);
        for c in 0..chains {
            for d in 0..draws {
                let mu = ybar + rng.sample::<f64, _>(rand_distr::StandardNormal) / (n as f64).sqrt();
                let row: Vec<f64> = y
                    .iter()
                    .map(|v| -0.5 * (v - mu) * (v - mu) - 0.5 * (2.0 * std::f64::consts::PI).ln())
                    .collect();
                ll.set_draw(c, d, &row);
            }
        }
        // exact: y_i | y_-i ~ N(mean_-i, 1 + 1/(n-1))
        let exact: f64 = y
            .iter()
            .map(|v| {
                let m = (ybar * n as f64 - v) / (n as f64 - 1.0);
                let var = 1.0 + 1.0 / (n as f64 - 1.0);
                -0.5 * (v - m) * (v - m) / var - 0.5 * (2.0 * std::f64::consts::PI * var).ln()
            })
            .sum();
        let l = loo(&ll);
        let w = waic(&ll);
        assert!((l.elpd - exact).abs() < 0.05, "loo {} vs exact {exact}", l.elpd);
        assert!((w.elpd - exact).abs() < 0.05, "waic {} vs exact {exact}", w.elpd);
        // exact effective number of parameters: lppd - elpd_loo
        let var = 1.0 + 1.0 / n as f64;
        let lppd: f64 = y
            .iter()
            .map(|v| -0.5 * (v - ybar) * (v - ybar) / var - 0.5 * (2.0 * std::f64::consts::PI * var).ln())
            .sum();
        let p = lppd - exact;
        assert!(
            (l.p - p).abs() < 0.05 && (w.p - p).abs() < 0.05,
            "p {} {} vs {p}",
            l.p,
            w.p
        );
        assert_eq!(l.num_bad_k(0.7), 0);
        assert!(l.se > 0.0);
        let (diff, se) = elpd_diff(&l, &w);
        assert!(diff.abs() < 0.05 && se < 0.05);
    }
}
