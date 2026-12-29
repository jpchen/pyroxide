//! Sample Adaptive MCMC (Zhu, 2019): a gradient-free sampler that keeps a
//! population of points and proposes from the Gaussian fitted to them.
//!
//! Each iteration draws one proposal from `N(mean, cov)` of the current
//! population, then chooses which of the `N + 1` points (the population plus
//! the proposal) to discard, with probabilities that leave the product of
//! the target over the population invariant. One potential evaluation per
//! iteration and no gradients, so iterations are very cheap, but the sampler
//! needs a long warmup (tens of thousands of iterations) and works best when
//! the posterior is close to Gaussian.
//!
//! Port of `numpyro.infer.SA`. As there, each iteration reports one randomly
//! chosen member of the population.

use rand::Rng;
use rand_distr::StandardNormal;

use super::mcmc::{ChainRng, Kernel};
use super::potential::Potential;
use crate::ad::logsumexp;
use crate::dist::LN_2PI;
use crate::linalg;

const MAX_DELTA_ENERGY: f64 = 1000.0;

/// Sample Adaptive MCMC kernel.
pub struct SA<P: Potential> {
    potential: P,
    /// Population size (default `2 * dim`).
    pub adapt_state_size: Option<usize>,
    /// Fit a full covariance to the population instead of a diagonal one
    /// (default `true`).
    pub dense_mass: bool,
}

impl<P: Potential> SA<P> {
    /// SA with the NumPyro defaults: population `2 * dim`, dense covariance.
    pub fn new(potential: P) -> Self {
        SA {
            potential,
            adapt_state_size: None,
            dense_mass: true,
        }
    }
    /// Population size (must be at least 2; default `2 * dim`).
    pub fn adapt_state_size(mut self, n: usize) -> Self {
        assert!(n > 1, "adapt_state_size should be greater than 1");
        self.adapt_state_size = Some(n);
        self
    }
    /// Fit a full (`true`, default) or diagonal covariance to the population.
    pub fn dense_mass(mut self, b: bool) -> Self {
        self.dense_mass = b;
        self
    }

    fn energy(&self, z: &[f64]) -> f64 {
        let pe = self.potential.value(z);
        if pe.is_nan() {
            f64::INFINITY
        } else {
            pe
        }
    }

    /// Refit `loc` and `scale` to the population; a failed Cholesky keeps the
    /// previous scale.
    fn fit(&self, st: &mut SaState) {
        let (n, d) = (st.pes.len(), st.loc.len());
        st.loc.fill(0.0);
        for row in st.zs.chunks_exact(d) {
            for (m, v) in st.loc.iter_mut().zip(row) {
                *m += v / n as f64;
            }
        }
        if self.dense_mass {
            let mut cov = vec![0.0; d * d];
            for row in st.zs.chunks_exact(d) {
                for i in 0..d {
                    let di = row[i] - st.loc[i];
                    for j in 0..=i {
                        cov[i * d + j] += di * (row[j] - st.loc[j]) / n as f64;
                    }
                }
            }
            for i in 0..d {
                for j in 0..i {
                    cov[j * d + i] = cov[i * d + j];
                }
            }
            if let Some(l) = linalg::cholesky(&cov, d) {
                st.scale = l;
            }
        } else {
            for k in 0..d {
                let var = st
                    .zs
                    .chunks_exact(d)
                    .map(|r| (r[k] - st.loc[k]) * (r[k] - st.loc[k]))
                    .sum::<f64>()
                    / n as f64;
                st.scale[k] = var.sqrt();
            }
        }
    }
}

/// `log N(x | loc, scale)` for a diagonal (`scale.len() == d`) or Cholesky
/// (`d * d`) scale. `tmp` and `sol` are scratch of length `d`.
fn normal_log_prob(x: &[f64], loc: &[f64], scale: &[f64], tmp: &mut [f64], sol: &mut [f64]) -> f64 {
    let d = x.len();
    let mut lp = -0.5 * d as f64 * LN_2PI;
    if scale.len() == d {
        for k in 0..d {
            let r = (x[k] - loc[k]) / scale[k];
            lp += -0.5 * r * r - scale[k].ln();
        }
    } else {
        for k in 0..d {
            tmp[k] = x[k] - loc[k];
            lp -= scale[k * d + k].ln();
        }
        linalg::solve_lower(scale, d, tmp, sol);
        lp -= 0.5 * sol.iter().map(|v| v * v).sum::<f64>();
    }
    lp
}

/// Per-chain state of [`SA`].
#[derive(Clone, Debug)]
pub struct SaState {
    /// Iteration counter (warmup and sampling combined).
    pub i: usize,
    /// Number of warmup iterations this chain runs.
    pub num_warmup: usize,
    /// The reported point: a random member of the population.
    pub z: Vec<f64>,
    /// Potential energy at `z`.
    pub potential_energy: f64,
    /// Probability that the last proposal entered the population.
    pub accept_prob: f64,
    /// Running mean of `accept_prob` over the current phase.
    pub mean_accept_prob: f64,
    /// Whether the last proposal's energy was far above the current one.
    pub diverging: bool,
    /// The population, row-major `N x dim`.
    pub zs: Vec<f64>,
    /// Potential energies of the population.
    pub pes: Vec<f64>,
    loc: Vec<f64>,
    scale: Vec<f64>,
}

impl<P: Potential> Kernel for SA<P> {
    type State = SaState;

    fn potential(&self) -> &dyn Potential {
        &self.potential
    }

    fn init(&self, z: Vec<f64>, num_warmup: usize, rng: &mut ChainRng) -> SaState {
        let d = z.len();
        let n = self.adapt_state_size.unwrap_or(2 * d).max(2);
        let zs: Vec<f64> = (0..n * d)
            .map(|i| z[i % d] + rng.sample::<f64, _>(StandardNormal))
            .collect();
        let pes: Vec<f64> = zs.chunks_exact(d).map(|r| self.energy(r)).collect();
        // identity scale until the population gives a valid covariance
        let scale = if self.dense_mass {
            let mut eye = vec![0.0; d * d];
            (0..d).for_each(|k| eye[k * d + k] = 1.0);
            eye
        } else {
            vec![1.0; d]
        };
        let mut st = SaState {
            i: 0,
            num_warmup,
            z: vec![0.0; d],
            potential_energy: 0.0,
            accept_prob: 0.0,
            mean_accept_prob: 0.0,
            diverging: false,
            zs,
            pes,
            loc: vec![0.0; d],
            scale,
        };
        self.fit(&mut st);
        let k = rng.random_range(0..n);
        st.z.copy_from_slice(&st.zs[k * d..(k + 1) * d]);
        st.potential_energy = st.pes[k];
        st
    }

    fn step(&self, st: &mut SaState, rng: &mut ChainRng) {
        let (n, d) = (st.pes.len(), st.z.len());
        let w = 1.0 / n as f64;
        self.fit(st);
        let dense = st.scale.len() != d;

        // proposal from the Gaussian fitted to the population
        let eps: Vec<f64> = (0..d).map(|_| rng.sample(StandardNormal)).collect();
        let mut z = vec![0.0; d];
        if dense {
            linalg::tril_matvec(&st.scale, d, &eps, &mut z);
        } else {
            (0..d).for_each(|k| z[k] = st.scale[k] * eps[k]);
        }
        (0..d).for_each(|k| z[k] += st.loc[k]);
        let pe = self.energy(&z);
        let diverging = pe - st.potential_energy > MAX_DELTA_ENERGY;

        // log weight of discarding each point: its density under the Gaussian
        // fitted to the other N points, over its target density
        let (mut tmp, mut sol, mut x) = (vec![0.0; d], vec![0.0; d], vec![0.0; d]);
        let mut loc_j = vec![0.0; d];
        let mut scale_j = vec![0.0; st.scale.len()];
        // population with the proposal added: cov + w (z - loc)(z - loc)^T
        let mut grown = st.scale.clone();
        let grown_ok = if dense {
            (0..d).for_each(|k| x[k] = z[k] - st.loc[k]);
            linalg::cholesky_update(&mut grown, d, &mut x, w)
        } else {
            true
        };
        let mut log_w = Vec::with_capacity(n + 1);
        for j in 0..n {
            let zj = &st.zs[j * d..(j + 1) * d];
            (0..d).for_each(|k| loc_j[k] = st.loc[k] + w * (z[k] - zj[k]));
            let ok = if dense {
                scale_j.copy_from_slice(&grown);
                (0..d).for_each(|k| x[k] = zj[k] - st.loc[k]);
                let mut ok = grown_ok && linalg::cholesky_update(&mut scale_j, d, &mut x, -w);
                (0..d).for_each(|k| x[k] = z[k] - zj[k]);
                ok = ok && linalg::cholesky_update(&mut scale_j, d, &mut x, -w * w);
                ok
            } else {
                for k in 0..d {
                    let var = st.scale[k] * st.scale[k] + w * (z[k] - st.loc[k]).powi(2)
                        - w * (zj[k] - st.loc[k]).powi(2)
                        - w * w * (z[k] - zj[k]).powi(2);
                    scale_j[k] = var.sqrt();
                }
                true
            };
            let lw = if ok {
                normal_log_prob(zj, &loc_j, &scale_j, &mut tmp, &mut sol) + st.pes[j]
            } else {
                f64::NEG_INFINITY
            };
            log_w.push(if lw.is_finite() { lw } else { f64::NEG_INFINITY });
        }
        let lw = normal_log_prob(&z, &st.loc, &st.scale, &mut tmp, &mut sol) + pe;
        log_w.push(if lw.is_finite() { lw } else { f64::NEG_INFINITY });

        let total = logsumexp(&log_w);
        let j = if total.is_finite() {
            crate::model::sample_log_weights(&log_w, rng)
        } else {
            n // nothing has finite weight: discard the proposal
        };
        if j < n {
            // drop point j, append the proposal
            st.zs.drain(j * d..(j + 1) * d);
            st.zs.extend_from_slice(&z);
            st.pes.remove(j);
            st.pes.push(pe);
        }
        let accept_prob = if total.is_finite() {
            1.0 - (log_w[n] - total).exp()
        } else {
            0.0
        };
        let warmup = st.i < st.num_warmup;
        st.i += 1;
        let count = if warmup { st.i } else { st.i - st.num_warmup };
        st.mean_accept_prob += (accept_prob - st.mean_accept_prob) / count as f64;
        st.accept_prob = accept_prob;
        st.diverging = diverging;
        let k = rng.random_range(0..n);
        st.z.copy_from_slice(&st.zs[k * d..(k + 1) * d]);
        st.potential_energy = st.pes[k];
    }

    fn position(st: &SaState) -> &[f64] {
        &st.z
    }

    fn stat_names(&self) -> &'static [&'static str] {
        &["accept_prob", "mean_accept_prob", "diverging", "potential_energy"]
    }

    fn stats(&self, st: &SaState, out: &mut [f64]) {
        out[0] = st.accept_prob;
        out[1] = st.mean_accept_prob;
        out[2] = if st.diverging { 1.0 } else { 0.0 };
        out[3] = st.potential_energy;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::{FnPotential, MCMC};
    use crate::Var;

    #[test]
    fn samples_a_correlated_gaussian() {
        // x ~ N(1, 1), y | x ~ N(2 + 1.5 x, 0.5): mean (1, 3.5), sd (1, 1.58), corr 0.949
        let pot = FnPotential::new(2, |z: &[Var]| {
            let a = z[0] - 1.0;
            let b = (z[1] - 2.0 - z[0] * 1.5) / 0.5;
            a * a * 0.5 + b * b * 0.5
        });
        for dense in [true, false] {
            let kernel = SA::new(&pot).dense_mass(dense).adapt_state_size(8);
            let s = MCMC::new(kernel, 20_000, 60_000)
                .num_chains(4)
                .thinning(10)
                .run(1);
            let z = s.get("z");
            let (m, sd, cov) = (z.mean(), z.std(), z.covariance());
            assert!(
                (m[0] - 1.0).abs() < 0.08 && (m[1] - 3.5).abs() < 0.12,
                "{m:?} (dense {dense})"
            );
            assert!((sd[0] - 1.0).abs() < 0.08, "{sd:?} (dense {dense})");
            assert!((sd[1] - 1.581).abs() < 0.12, "{sd:?} (dense {dense})");
            let corr = cov[1] / (sd[0] * sd[1]);
            assert!((corr - 0.949).abs() < 0.03, "corr {corr} (dense {dense})");
            let ap = s.extra("accept_prob").scalar_mean();
            assert!(ap > 0.05 && ap < 1.0, "accept {ap}");
        }
    }
}
