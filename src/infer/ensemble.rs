//! Gradient-free ensemble samplers: affine-invariant ensemble sampling (AIES,
//! Goodman & Weare 2010 / `emcee`) and ensemble slice sampling (ESS,
//! Karamanis & Beutler 2020 / `zeus`). Ports of `numpyro.infer.AIES` / `ESS`.
//!
//! An ensemble of `n` walkers (even, ideally `>= 2 * dim`) is split in two
//! halves; each half is updated using the other half as the "complementary
//! ensemble", which keeps the update a valid Markov chain on the joint
//! ensemble. The `MCMC` driver reports every walker as a chain.
//!
//! Only `Potential::value` is used, so these work for densities without
//! gradients.

use rand::Rng;
use rand_distr::StandardNormal;

use super::mcmc::{ChainRng, Kernel};
use super::potential::Potential;

/// Shared ensemble state: walker positions (row-major `n x d`) and cached log
/// densities.
#[derive(Clone, Debug)]
pub struct EnsembleState {
    /// Iteration counter (warmup and sampling combined).
    pub i: usize,
    /// Number of warmup iterations this chain runs.
    pub num_warmup: usize,
    /// Number of walkers.
    pub n: usize,
    /// Dimension of each walker.
    pub dim: usize,
    /// Walker positions, row-major `n x dim`, unconstrained.
    pub z: Vec<f64>,
    /// Log density at each walker.
    pub log_density: Vec<f64>,
    /// Fraction of walkers that moved in the last iteration.
    pub accept_prob: f64,
    /// Running mean of `accept_prob` over the current phase (warmup or sampling).
    pub mean_accept_prob: f64,
    /// ESS: adaptive scale factor `mu`.
    pub mu: f64,
    n_expansions: usize,
    n_contractions: usize,
    perm: Vec<usize>,
    proposal: Vec<f64>,
}

impl EnsembleState {
    fn walker(&self, w: usize) -> &[f64] {
        &self.z[w * self.dim..(w + 1) * self.dim]
    }
}

fn init_ensemble_state<P: Potential>(p: &P, zs: Vec<Vec<f64>>, num_warmup: usize, mu: f64) -> EnsembleState {
    let n = zs.len();
    assert!(
        n >= 4 && n.is_multiple_of(2),
        "ensemble samplers need an even number of walkers >= 4 (got {n})"
    );
    let dim = zs[0].len();
    let mut z = Vec::with_capacity(n * dim);
    for w in &zs {
        z.extend_from_slice(w);
    }
    let mut log_density = vec![0.0; n];
    p.value_batch(&z, &mut log_density);
    log_density.iter_mut().for_each(|v| *v = -*v);
    EnsembleState {
        i: 0,
        num_warmup,
        n,
        dim,
        z,
        log_density,
        accept_prob: 0.0,
        mean_accept_prob: 0.0,
        mu,
        n_expansions: 0,
        n_contractions: 0,
        perm: (0..n).collect(),
        proposal: vec![0.0; n.div_ceil(2) * dim],
    }
}

/// Pick two distinct indices from `0..n`.
fn two_distinct(rng: &mut ChainRng, n: usize) -> (usize, usize) {
    let a = rng.random_range(0..n);
    let mut b = rng.random_range(0..n - 1);
    if b >= a {
        b += 1;
    }
    (a, b)
}

// -------------------------------------------------------------------- AIES ---

/// Proposal move for [`AIES`].
#[derive(Clone, Copy, Debug)]
pub enum AiesMove {
    /// Differential evolution (Nelson et al. 2013): `x + γ (x_j - x_k)` with
    /// `γ ~ N(g0, g0 σ)`, `g0 = 2.38 / sqrt(2 d)` by default. numpyro's default.
    DE {
        /// Relative spread of `γ` around `g0`.
        sigma: f64,
        /// Mean of `γ`; `None` for `2.38 / sqrt(2 d)`.
        g0: Option<f64>,
    },
    /// Goodman & Weare stretch move with scale `a`.
    Stretch {
        /// Stretch scale `a > 1` (`emcee` uses `2`).
        a: f64,
    },
}

/// Affine-invariant ensemble sampler.
pub struct AIES<P: Potential> {
    potential: P,
    /// Proposal move (default differential evolution, as in NumPyro).
    pub move_: AiesMove,
    /// Randomly permute walkers before splitting into halves each iteration.
    pub randomize_split: bool,
}

impl<P: Potential> AIES<P> {
    /// AIES with the differential-evolution move (`sigma = 1e-5`, default `g0`)
    /// and a fixed split of the walkers.
    pub fn new(potential: P) -> Self {
        AIES {
            potential,
            move_: AiesMove::DE {
                sigma: 1e-5,
                g0: None,
            },
            randomize_split: false,
        }
    }
    /// Use the Goodman & Weare stretch move with scale `a` (`emcee` uses `2`).
    pub fn stretch_move(mut self, a: f64) -> Self {
        self.move_ = AiesMove::Stretch { a };
        self
    }
    /// Use the differential-evolution move with spread `sigma` and mean `g0`
    /// (`None` for `2.38 / sqrt(2 d)`).
    pub fn de_move(mut self, sigma: f64, g0: Option<f64>) -> Self {
        self.move_ = AiesMove::DE { sigma, g0 };
        self
    }
    /// Randomly permute walkers before splitting into halves each iteration
    /// (default `false`).
    pub fn randomize_split(mut self, b: bool) -> Self {
        self.randomize_split = b;
        self
    }

    /// Update the `active` half using the `inactive` half. Returns the number of
    /// accepted proposals.
    fn update_half(
        &self,
        st: &mut EnsembleState,
        active: &[usize],
        inactive: &[usize],
        rng: &mut ChainRng,
    ) -> usize {
        let d = st.dim;
        let m = active.len();
        // Proposals depend only on the other half, so the whole half can be
        // proposed first and evaluated in one call.
        let mut log_factor = vec![0.0; m];
        let mut log_u = vec![0.0; m];
        for (slot, &w) in active.iter().enumerate() {
            let proposal = &mut st.proposal[slot * d..(slot + 1) * d];
            match self.move_ {
                AiesMove::DE { sigma, g0 } => {
                    let g = g0.unwrap_or(2.38 / (2.0 * d as f64).sqrt());
                    let gamma: f64 = g + g * sigma * rng.sample::<f64, _>(StandardNormal);
                    let (j, k) = two_distinct(rng, inactive.len());
                    let (xj, xk) = (inactive[j], inactive[k]);
                    for i in 0..d {
                        proposal[i] = st.z[w * d + i] + gamma * (st.z[xj * d + i] - st.z[xk * d + i]);
                    }
                }
                AiesMove::Stretch { a } => {
                    let u: f64 = rng.random();
                    let zz = ((a - 1.0) * u + 1.0).powi(2) / a;
                    let r = inactive[rng.random_range(0..inactive.len())];
                    for i in 0..d {
                        let xr = st.z[r * d + i];
                        proposal[i] = xr - (xr - st.z[w * d + i]) * zz;
                    }
                    log_factor[slot] = (d as f64 - 1.0) * zz.ln();
                }
            }
            log_u[slot] = rng.random::<f64>().ln();
        }
        let mut u_new = vec![0.0; m];
        self.potential.value_batch(&st.proposal[..m * d], &mut u_new);
        let mut accepted = 0;
        for (slot, &w) in active.iter().enumerate() {
            let lp_new = -u_new[slot];
            let log_accept = log_factor[slot] + lp_new - st.log_density[w];
            if log_accept.is_finite() && log_u[slot] < log_accept {
                st.z[w * d..(w + 1) * d].copy_from_slice(&st.proposal[slot * d..(slot + 1) * d]);
                st.log_density[w] = lp_new;
                accepted += 1;
            }
        }
        accepted
    }
}

fn split_halves(st: &mut EnsembleState, randomize: bool, rng: &mut ChainRng) {
    if randomize {
        // Fisher–Yates
        for i in (1..st.n).rev() {
            let j = rng.random_range(0..=i);
            st.perm.swap(i, j);
        }
    }
}

impl<P: Potential> Kernel for AIES<P> {
    type State = EnsembleState;

    fn potential(&self) -> &dyn Potential {
        &self.potential
    }

    fn is_ensemble(&self) -> bool {
        true
    }

    fn init(&self, _z: Vec<f64>, _num_warmup: usize, _rng: &mut ChainRng) -> EnsembleState {
        panic!("AIES is an ensemble sampler; use MCMC (which calls init_ensemble)")
    }

    fn init_ensemble(&self, zs: Vec<Vec<f64>>, num_warmup: usize, _rng: &mut ChainRng) -> EnsembleState {
        init_ensemble_state(&self.potential, zs, num_warmup, 1.0)
    }

    fn step(&self, st: &mut EnsembleState, rng: &mut ChainRng) {
        split_halves(st, self.randomize_split, rng);
        let half = st.n / 2;
        let (first, second): (Vec<usize>, Vec<usize>) = (st.perm[..half].to_vec(), st.perm[half..].to_vec());
        let mut accepted = self.update_half(st, &first, &second, rng);
        accepted += self.update_half(st, &second, &first, rng);
        let accept_prob = accepted as f64 / st.n as f64;
        let warmup = st.i < st.num_warmup;
        st.i += 1;
        let n = if warmup { st.i } else { st.i - st.num_warmup };
        st.mean_accept_prob += (accept_prob - st.mean_accept_prob) / n as f64;
        st.accept_prob = accept_prob;
    }

    fn position(st: &EnsembleState) -> &[f64] {
        st.walker(0)
    }

    fn position_of(st: &EnsembleState, w: usize) -> &[f64] {
        st.walker(w)
    }

    fn stat_names(&self) -> &'static [&'static str] {
        &["accept_prob", "mean_accept_prob"]
    }

    fn stats(&self, st: &EnsembleState, out: &mut [f64]) {
        out[0] = st.accept_prob;
        out[1] = st.mean_accept_prob;
    }
}

// --------------------------------------------------------------------- ESS ---

/// Ensemble slice sampler with the differential move.
pub struct ESS<P: Potential> {
    potential: P,
    /// Randomly permute walkers before splitting into halves each iteration.
    pub randomize_split: bool,
    /// Maximum stepping-out / shrinking iterations per walker.
    pub max_iter: usize,
    /// Initial scale factor `mu` of the slice width.
    pub init_mu: f64,
    /// Adapt `mu` during warmup from the expansion/contraction counts.
    pub tune_mu: bool,
}

impl<P: Potential> ESS<P> {
    /// ESS with the differential move, randomized splits, `mu = 1` tuned
    /// during warmup.
    pub fn new(potential: P) -> Self {
        ESS {
            potential,
            randomize_split: true,
            max_iter: 10_000,
            init_mu: 1.0,
            tune_mu: true,
        }
    }
    /// Randomly permute walkers before splitting into halves each iteration
    /// (default `true`).
    pub fn randomize_split(mut self, b: bool) -> Self {
        self.randomize_split = b;
        self
    }
    /// Initial scale factor `mu` of the slice width (default `1`).
    pub fn init_mu(mut self, mu: f64) -> Self {
        self.init_mu = mu;
        self
    }
    /// Adapt `mu` during warmup (default `true`).
    pub fn tune_mu(mut self, b: bool) -> Self {
        self.tune_mu = b;
        self
    }

    fn update_half(&self, st: &mut EnsembleState, active: &[usize], inactive: &[usize], rng: &mut ChainRng) {
        let d = st.dim;
        let m = active.len();
        // All walkers of the half step out and shrink in lockstep: each round
        // evaluates one point for every walker that is still searching.
        let mut direction = vec![0.0; m * d];
        let mut log_height = vec![0.0; m];
        let mut left = vec![0.0; m];
        let mut right = vec![0.0; m];
        for (slot, &w) in active.iter().enumerate() {
            // differential move: direction = 2 mu (x_j - x_k), j != k in the other half
            let (j, k) = two_distinct(rng, inactive.len());
            let (xj, xk) = (inactive[j], inactive[k]);
            for i in 0..d {
                direction[slot * d + i] = 2.0 * st.mu * (st.z[xj * d + i] - st.z[xk * d + i]);
            }
            let e: f64 = rng.sample(rand_distr::Exp1);
            log_height[slot] = st.log_density[w] - e;
            left[slot] = -rng.random::<f64>();
            right[slot] = left[slot] + 1.0;
        }
        let mut values = vec![0.0; m];
        // Evaluate the walkers in `slots` at offsets `t` along their slices;
        // row `r` of the proposal buffer belongs to `slots[r]`.
        let mut evaluate = |st: &mut EnsembleState, slots: &[usize], t: &dyn Fn(usize) -> f64| {
            for (row, &slot) in slots.iter().enumerate() {
                let w = active[slot];
                for i in 0..d {
                    st.proposal[row * d + i] = st.z[w * d + i] + t(slot) * direction[slot * d + i];
                }
            }
            let n = slots.len();
            self.potential
                .value_batch(&st.proposal[..n * d], &mut values[..n]);
            values[..n].iter().map(|u| -u).collect::<Vec<f64>>()
        };
        for (edge, step) in [(&mut left, -1.0), (&mut right, 1.0)] {
            let mut searching: Vec<usize> = (0..m).collect();
            let mut iter = 0;
            while iter < self.max_iter && !searching.is_empty() {
                let lp = evaluate(st, &searching, &|slot| edge[slot]);
                let mut row = 0;
                searching.retain(|&slot| {
                    let outside = lp[row] > log_height[slot];
                    row += 1;
                    if outside {
                        edge[slot] += step;
                    }
                    outside
                });
                st.n_expansions += searching.len();
                iter += 1;
            }
        }
        let mut searching: Vec<usize> = (0..m).collect();
        let mut t = vec![0.0; m];
        let mut iter = 0;
        while !searching.is_empty() {
            for &slot in &searching {
                t[slot] = left[slot] + (right[slot] - left[slot]) * rng.random::<f64>();
            }
            let lp = evaluate(st, &searching, &|slot| t[slot]);
            let mut row = 0;
            let (proposal, z, log_density) = (&st.proposal, &mut st.z, &mut st.log_density);
            searching.retain(|&slot| {
                let (r, w) = (row, active[slot]);
                row += 1;
                if lp[r] >= log_height[slot] || iter >= self.max_iter {
                    z[w * d..(w + 1) * d].copy_from_slice(&proposal[r * d..(r + 1) * d]);
                    log_density[w] = lp[r];
                    return false;
                }
                if t[slot] < 0.0 {
                    left[slot] = t[slot];
                } else {
                    right[slot] = t[slot];
                }
                true
            });
            st.n_contractions += searching.len();
            iter += 1;
        }
    }
}

impl<P: Potential> Kernel for ESS<P> {
    type State = EnsembleState;

    fn potential(&self) -> &dyn Potential {
        &self.potential
    }

    fn is_ensemble(&self) -> bool {
        true
    }

    fn init(&self, _z: Vec<f64>, _num_warmup: usize, _rng: &mut ChainRng) -> EnsembleState {
        panic!("ESS is an ensemble sampler; use MCMC (which calls init_ensemble)")
    }

    fn init_ensemble(&self, zs: Vec<Vec<f64>>, num_warmup: usize, _rng: &mut ChainRng) -> EnsembleState {
        init_ensemble_state(&self.potential, zs, num_warmup, self.init_mu)
    }

    fn step(&self, st: &mut EnsembleState, rng: &mut ChainRng) {
        split_halves(st, self.randomize_split, rng);
        let half = st.n / 2;
        let (first, second): (Vec<usize>, Vec<usize>) = (st.perm[..half].to_vec(), st.perm[half..].to_vec());
        st.n_expansions = 0;
        st.n_contractions = 0;
        self.update_half(st, &first, &second, rng);
        self.update_half(st, &second, &first, rng);
        let warmup = st.i < st.num_warmup;
        if self.tune_mu && warmup {
            // zeus tuning rule: mu <- mu * 2 n_exp / (n_exp + n_con)
            let ne = st.n_expansions.max(1) as f64;
            let nc = st.n_contractions as f64;
            st.mu *= 2.0 * ne / (ne + nc);
        }
        st.i += 1;
        // slice sampling always accepts
        st.accept_prob = 1.0;
        st.mean_accept_prob = 1.0;
    }

    fn position(st: &EnsembleState) -> &[f64] {
        st.walker(0)
    }

    fn position_of(st: &EnsembleState, w: usize) -> &[f64] {
        st.walker(w)
    }

    fn stat_names(&self) -> &'static [&'static str] {
        &["mu", "n_expansions", "n_contractions"]
    }

    fn stats(&self, st: &EnsembleState, out: &mut [f64]) {
        out[0] = st.mu;
        out[1] = st.n_expansions as f64;
        out[2] = st.n_contractions as f64;
    }
}
