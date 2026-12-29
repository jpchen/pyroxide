//! Mixed discrete/continuous sampling: Gibbs updates alternated with HMC or
//! NUTS on the remaining continuous sites.
//!
//! [`ModelPotential`](super::ModelPotential) sums discrete sites out, which is
//! exact but costs the product of their cardinalities. The kernels here keep
//! such sites in the chain state instead:
//!
//! * [`DiscreteHmcGibbs`] resamples discrete sites one element at a time from
//!   their full conditionals, then takes an HMC/NUTS step (numpyro's
//!   `DiscreteHMCGibbs`).
//! * [`MixedHmc`] interleaves discrete updates with the leapfrog trajectory
//!   and accepts or rejects the whole move (numpyro's `MixedHMC`; Zhou 2020).
//! * [`HmcGibbs`] updates any chosen sites with a user-supplied function that
//!   samples from their conditional, and the rest with HMC/NUTS (numpyro's
//!   `HMCGibbs`).

use std::cell::RefCell;
use std::collections::HashMap;

use rand::{Rng, RngCore};

use super::adapt::{AdaptConfig, WarmupAdapter};
use super::hmc::{Algo, HmcConfig, HmcKernel, HmcState};
use super::mcmc::{ChainRng, Kernel};
use super::potential::{rng_from_state, Potential};
use crate::ad::{self, Var};
use crate::model::{sample_log_weights, LogDensity, Model, Postprocess, SiteLayout};

thread_local! {
    /// Discrete values the current chain conditions on. A chain runs on one
    /// thread and sets this before every use, so chains do not interfere.
    static ASSIGNMENT: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

thread_local! {
    /// Full unconstrained vector of the chain on this thread; [`HmcGibbs`]
    /// moves only some of its coordinates with HMC.
    static FULL: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

fn set_assignment(d: &[f64]) {
    ASSIGNMENT.with(|a| {
        let mut a = a.borrow_mut();
        a.clear();
        a.extend_from_slice(d);
    });
}

fn set_full(z: &[f64]) {
    FULL.with(|a| {
        let mut a = a.borrow_mut();
        a.clear();
        a.extend_from_slice(z);
    });
}

/// Minus the log joint density at `(z, discrete)` and its gradient in `z`.
fn energy_and_grad<M: Model>(
    model: &M,
    layout: &SiteLayout,
    z: &[f64],
    discrete: &[f64],
    grad: &mut [f64],
) -> f64 {
    ad::reset();
    let zv = Var::leaves(z);
    let lp = LogDensity::eval_with(model, &zv, discrete, layout);
    ad::gradient_into(lp, &zv, grad);
    for g in grad.iter_mut() {
        *g = -*g;
    }
    -lp.value()
}

/// The potential of a model over the sites HMC moves, with the remaining
/// sites fixed at the values of the chain currently running on this thread.
/// Only meaningful inside the kernels of this module.
pub struct ConditionedPotential<'m, M: Model> {
    model: &'m M,
    layout: SiteLayout,
    /// Coordinates of the unconstrained vector that HMC moves (`None`: all).
    free: Option<Vec<usize>>,
}

impl<'m, M: Model> ConditionedPotential<'m, M> {
    /// The full unconstrained vector with the free coordinates set to `z`.
    fn full(&self, free: &[usize], z: &[f64]) -> Vec<f64> {
        FULL.with(|f| {
            let mut full = f.borrow().clone();
            for (i, v) in free.iter().zip(z) {
                full[*i] = *v;
            }
            full
        })
    }
}

impl<'m, M: Model> Potential for ConditionedPotential<'m, M> {
    fn dim(&self) -> usize {
        match &self.free {
            Some(f) => f.len(),
            None => self.layout.dim,
        }
    }
    fn value(&self, z: &[f64]) -> f64 {
        ASSIGNMENT.with(|d| match &self.free {
            None => -LogDensity::eval_with(self.model, z, &d.borrow(), &self.layout),
            Some(free) => -LogDensity::eval_with(self.model, &self.full(free, z), &d.borrow(), &self.layout),
        })
    }
    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        ASSIGNMENT.with(|d| match &self.free {
            None => energy_and_grad(self.model, &self.layout, z, &d.borrow(), grad),
            Some(free) => {
                let full = self.full(free, z);
                let mut g = vec![0.0; full.len()];
                let pe = energy_and_grad(self.model, &self.layout, &full, &d.borrow(), &mut g);
                for (o, i) in grad.iter_mut().zip(free) {
                    *o = g[*i];
                }
                pe
            }
        })
    }
}

/// The joint state `[continuous (unconstrained), discrete values]` as a
/// potential; used by the MCMC driver to initialize and postprocess.
struct JointPotential<'m, M: Model> {
    model: &'m M,
    layout: SiteLayout,
    elements: Vec<(i64, usize)>,
}

/// Initial points are drawn uniformly on `(-2, 2)` per coordinate; this maps
/// such a coordinate to a uniformly distributed category.
fn decode(u: f64, lo: i64, k: usize) -> f64 {
    let j = (((u + 2.0) / 4.0) * k as f64).floor().clamp(0.0, (k - 1) as f64);
    (lo + j as i64) as f64
}

fn encode(v: f64, lo: i64, k: usize) -> f64 {
    -2.0 + 4.0 * (v - lo as f64 + 0.5) / k as f64
}

impl<'m, M: Model> JointPotential<'m, M> {
    fn decode(&self, tail: &[f64]) -> Vec<f64> {
        tail.iter()
            .zip(&self.elements)
            .map(|(u, (lo, k))| decode(*u, *lo, *k))
            .collect()
    }
}

impl<'m, M: Model> Potential for JointPotential<'m, M> {
    fn dim(&self) -> usize {
        self.layout.dim + self.layout.discrete_dim
    }
    /// Called on initial points, whose discrete coordinates are still encoded.
    fn value(&self, x: &[f64]) -> f64 {
        let (z, tail) = x.split_at(self.layout.dim);
        -LogDensity::eval_with(self.model, z, &self.decode(tail), &self.layout)
    }
    fn value_and_grad(&self, x: &[f64], grad: &mut [f64]) -> f64 {
        let (z, tail) = x.split_at(self.layout.dim);
        let d = self.decode(tail);
        grad.fill(0.0);
        energy_and_grad(self.model, &self.layout, z, &d, &mut grad[..z.len()])
    }
    fn postprocess(&self, x: &[f64]) -> Vec<(String, Vec<f64>)> {
        if !self.layout.has_marginalized {
            let (z, d) = x.split_at(self.layout.dim);
            return Postprocess::run_with(self.model, z, d, &self.layout);
        }
        self.postprocess_rng(x, &mut rng_from_state(x))
    }
    fn postprocess_rng(&self, x: &[f64], rng: &mut dyn RngCore) -> Vec<(String, Vec<f64>)> {
        let (z, d) = x.split_at(self.layout.dim);
        let mut h = Postprocess::new(z, &self.layout).with_discrete(d).with_rng(rng);
        self.model.run(&mut h);
        h.values
    }
    fn unconstrain(&self, values: &HashMap<String, Vec<f64>>, default: &[f64]) -> Vec<f64> {
        let (z, tail) = default.split_at(self.layout.dim);
        let mut x = self.layout.unconstrain(values, z);
        x.extend_from_slice(tail);
        for s in &self.layout.discrete {
            if let Some(v) = values.get(&s.name) {
                assert_eq!(v.len(), s.len, "site '{}' has the wrong length", s.name);
                for (o, v) in x[self.layout.dim + s.offset..].iter_mut().zip(v) {
                    *o = encode(*v, s.lo, s.cardinality);
                }
            }
        }
        x
    }
}

/// Gibbs updates for discrete latent sites within HMC or NUTS.
///
/// Each iteration resamples discrete elements from their full conditionals
/// (enumerating one element's values with everything else fixed), then takes
/// one HMC/NUTS transition on the continuous sites given the discrete values.
/// Discrete sites must have finite support.
///
/// ```no_run
/// use pyroxide::prelude::*;
///
/// struct Outliers { y: Vec<f64> }
///
/// impl Model for Outliers {
///     fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
///         let mu = h.sample("mu", Normal::new(0.0, 10.0));
///         let bad = h.sample_vec("bad", Bernoulli::new(0.1).expand(self.y.len()));
///         let scale: Vec<f64> = bad.iter().map(|b| if b.value() == 1.0 { 10.0 } else { 1.0 }).collect();
///         h.observe("y", Normal::new(mu, &scale), &self.y);
///     }
/// }
///
/// let model = Outliers { y: vec![0.1, -0.4, 0.3, 8.0] };
/// let samples = MCMC::new(DiscreteHmcGibbs::nuts(&model), 500, 1000).run(0);
/// samples.print_summary();
/// ```
pub struct DiscreteHmcGibbs<'m, M: Model> {
    inner: HmcKernel<ConditionedPotential<'m, M>>,
    joint: JointPotential<'m, M>,
    modified: bool,
    num_updates: usize,
}

impl<'m, M: Model> DiscreteHmcGibbs<'m, M> {
    /// Gibbs within NUTS with numpyro's defaults.
    pub fn nuts(model: &'m M) -> Self {
        Self::with_config(model, HmcConfig::default())
    }

    /// Gibbs within fixed-length HMC.
    pub fn hmc(model: &'m M) -> Self {
        let cfg = HmcConfig {
            algo: Algo::Hmc,
            ..HmcConfig::default()
        };
        Self::with_config(model, cfg)
    }

    /// Gibbs within the HMC/NUTS kernel described by `cfg`.
    pub fn with_config(model: &'m M, cfg: HmcConfig) -> Self {
        let layout = SiteLayout::discover(model);
        assert!(
            layout.discrete_dim > 0,
            "DiscreteHmcGibbs: the model has no discrete latent sites; use HmcKernel"
        );
        let elements = layout.discrete_elements();
        DiscreteHmcGibbs {
            inner: HmcKernel::with_config(
                ConditionedPotential {
                    model,
                    layout: layout.clone(),
                    free: None,
                },
                cfg,
            ),
            num_updates: layout.discrete_dim,
            joint: JointPotential {
                model,
                layout,
                elements,
            },
            modified: false,
        }
    }

    /// Adjust the inner HMC/NUTS kernel, e.g.
    /// `.configure(|k| k.target_accept_prob(0.9))`.
    pub fn configure(
        mut self,
        f: impl FnOnce(HmcKernel<ConditionedPotential<'m, M>>) -> HmcKernel<ConditionedPotential<'m, M>>,
    ) -> Self {
        self.inner = f(self.inner);
        self
    }

    /// Use modified (Metropolized) Gibbs updates (Liu, 1996): propose a value
    /// different from the current one and accept with a Metropolis ratio.
    /// Default `false`.
    pub fn modified(mut self, b: bool) -> Self {
        self.modified = b;
        self
    }

    /// Number of single-element discrete updates per iteration (default: the
    /// number of discrete elements).
    pub fn num_discrete_updates(mut self, n: usize) -> Self {
        self.num_updates = n;
        self
    }

    /// Resample one randomly chosen discrete element; returns whether it changed.
    fn update_one(&self, z: &[f64], d: &mut [f64], w: &mut Vec<f64>, rng: &mut ChainRng) -> bool {
        let e = rng.random_range(0..d.len());
        let (lo, k) = self.joint.elements[e];
        let current = d[e];
        let cur = (current as i64 - lo) as usize;
        w.clear();
        for j in 0..k {
            d[e] = (lo + j as i64) as f64;
            w.push(LogDensity::eval_with(self.joint.model, z, d, &self.joint.layout));
        }
        let new = if self.modified && k > 1 {
            // propose from the conditional restricted to other values, accept
            // with probability min(1, (1 - p_cur) / (1 - p_new))
            let m = w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let p: Vec<f64> = w.iter().map(|l| (l - m).exp()).collect();
            let total: f64 = p.iter().sum();
            let lw_cur = w[cur];
            w[cur] = f64::NEG_INFINITY;
            let prop = sample_log_weights(w, rng);
            w[cur] = lw_cur;
            let ratio = (total - p[cur]) / (total - p[prop]);
            if rng.random::<f64>() < ratio {
                prop
            } else {
                cur
            }
        } else {
            sample_log_weights(w, rng)
        };
        d[e] = (lo + new as i64) as f64;
        new != cur
    }
}

/// Per-chain state of [`DiscreteHmcGibbs`].
#[derive(Clone, Debug)]
pub struct DiscreteGibbsState {
    /// State of the inner HMC/NUTS kernel (continuous sites).
    pub hmc: HmcState,
    /// Current discrete values, in layout order.
    pub discrete: Vec<f64>,
    joint: Vec<f64>,
    weights: Vec<f64>,
}

impl<'m, M: Model> Kernel for DiscreteHmcGibbs<'m, M> {
    type State = DiscreteGibbsState;

    fn potential(&self) -> &dyn Potential {
        &self.joint
    }

    fn init(&self, x: Vec<f64>, num_warmup: usize, rng: &mut ChainRng) -> DiscreteGibbsState {
        let dim = self.joint.layout.dim;
        let discrete = self.joint.decode(&x[dim..]);
        set_assignment(&discrete);
        let hmc = self.inner.init(x[..dim].to_vec(), num_warmup, rng);
        let mut joint = x;
        joint[dim..].copy_from_slice(&discrete);
        DiscreteGibbsState {
            hmc,
            discrete,
            joint,
            weights: Vec::new(),
        }
    }

    fn step(&self, st: &mut DiscreteGibbsState, rng: &mut ChainRng) {
        let mut changed = false;
        for _ in 0..self.num_updates {
            changed |= self.update_one(&st.hmc.z, &mut st.discrete, &mut st.weights, rng);
        }
        set_assignment(&st.discrete);
        if changed {
            // the conditional density of the continuous sites has changed
            st.hmc.potential_energy = self
                .inner
                .potential_ref()
                .value_and_grad(&st.hmc.z, &mut st.hmc.z_grad);
        }
        self.inner.step(&mut st.hmc, rng);
        let dim = st.hmc.z.len();
        st.joint[..dim].copy_from_slice(&st.hmc.z);
        st.joint[dim..].copy_from_slice(&st.discrete);
    }

    fn position(st: &DiscreteGibbsState) -> &[f64] {
        &st.joint
    }

    fn stat_names(&self) -> &'static [&'static str] {
        self.inner.stat_names()
    }

    fn stats(&self, st: &DiscreteGibbsState, out: &mut [f64]) {
        self.inner.stats(&st.hmc, out)
    }
}

// ----------------------------------------------------------------- MixedHmc ---

/// Mixed HMC (Zhou, 2020): discrete updates embedded in the HMC trajectory.
///
/// One iteration integrates a trajectory of fixed total length in
/// `num_discrete_updates` segments. After each segment one discrete element
/// is proposed a new value, which it takes if its own "kinetic energy" (an
/// exponential draw) can pay for the change in potential. The whole move is
/// then accepted or rejected with a Metropolis step, so continuous and
/// discrete sites move together instead of alternating as in
/// [`DiscreteHmcGibbs`]. This helps when the two are strongly coupled.
///
/// Port of numpyro's `MixedHMC`. Only fixed-length HMC is supported, as there.
///
/// ```no_run
/// use pyroxide::prelude::*;
/// use pyroxide::infer::MixedHmc;
///
/// struct Modes;
///
/// impl Model for Modes {
///     fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
///         let c = h.sample("c", Categorical::new(&[0.15, 0.3, 0.3, 0.25][..]));
///         let loc = [-2.0, 0.0, 2.0, 4.0][c.value() as usize];
///         h.sample("x", Normal::new(loc, 0.5));
///     }
/// }
///
/// let kernel = MixedHmc::new(&Modes).trajectory_length(1.2).num_discrete_updates(20);
/// let samples = MCMC::new(kernel, 1000, 10_000).run(0);
/// ```
pub struct MixedHmc<'m, M: Model> {
    joint: JointPotential<'m, M>,
    /// Total trajectory length per iteration (default `2 pi`).
    pub trajectory_length: f64,
    /// Initial step size (default `1`), adapted during warmup.
    pub step_size: f64,
    /// Step-size and mass-matrix adaptation settings.
    pub adapt: AdaptConfig,
    num_updates: usize,
    random_walk: bool,
    modified: bool,
}

impl<'m, M: Model> MixedHmc<'m, M> {
    /// Mixed HMC with numpyro's defaults: Gibbs proposals, one discrete
    /// update per discrete element, trajectory length `2 pi`.
    pub fn new(model: &'m M) -> Self {
        let layout = SiteLayout::discover(model);
        assert!(
            layout.discrete_dim > 0,
            "MixedHmc: the model has no discrete latent sites; use HmcKernel"
        );
        let elements = layout.discrete_elements();
        MixedHmc {
            num_updates: layout.discrete_dim,
            joint: JointPotential {
                model,
                layout,
                elements,
            },
            trajectory_length: 2.0 * std::f64::consts::PI,
            step_size: 1.0,
            adapt: AdaptConfig::default(),
            random_walk: false,
            modified: false,
        }
    }
    /// Total trajectory length per iteration.
    pub fn trajectory_length(mut self, t: f64) -> Self {
        self.trajectory_length = t;
        self
    }
    /// Initial step size.
    pub fn step_size(mut self, s: f64) -> Self {
        self.step_size = s;
        self
    }
    /// Target acceptance probability for step-size adaptation.
    pub fn target_accept_prob(mut self, p: f64) -> Self {
        self.adapt.target_accept_prob = p;
        self
    }
    /// Number of discrete updates per iteration (default: the number of
    /// discrete elements).
    pub fn num_discrete_updates(mut self, n: usize) -> Self {
        assert!(n >= 1, "num_discrete_updates must be at least 1");
        self.num_updates = n;
        self
    }
    /// Propose discrete values uniformly instead of from the full
    /// conditional (default `false`). Cheaper per update: one density
    /// evaluation instead of one per value.
    pub fn random_walk(mut self, b: bool) -> Self {
        self.random_walk = b;
        self
    }
    /// Always propose a value different from the current one (Liu, 1996).
    /// Default `false`.
    pub fn modified(mut self, b: bool) -> Self {
        self.modified = b;
        self
    }

    fn energy(&self, z: &[f64], d: &[f64]) -> f64 {
        let pe = -LogDensity::eval_with(self.joint.model, z, d, &self.joint.layout);
        if pe.is_nan() {
            f64::INFINITY
        } else {
            pe
        }
    }

    /// Propose a value for element `e`. Leaves the proposal in `d[e]` and
    /// returns `(potential energy there, log acceptance ratio)`.
    fn propose(
        &self,
        e: usize,
        z: &[f64],
        d: &mut [f64],
        pe: f64,
        w: &mut Vec<f64>,
        rng: &mut ChainRng,
    ) -> (f64, f64) {
        let (lo, k) = self.joint.elements[e];
        let cur = (d[e] as i64 - lo) as usize;
        let value = |j: usize| (lo + j as i64) as f64;
        if k == 1 {
            return (pe, 0.0);
        }
        if self.random_walk {
            let j = if self.modified {
                let j = rng.random_range(0..k - 1);
                j + (j >= cur) as usize
            } else {
                rng.random_range(0..k)
            };
            d[e] = value(j);
            let pe_new = if j == cur { pe } else { self.energy(z, d) };
            return (pe_new, pe - pe_new);
        }
        // log weight of every value relative to the current one
        w.clear();
        for j in 0..k {
            w.push(if j == cur {
                0.0
            } else {
                d[e] = value(j);
                let lw = pe - self.energy(z, d);
                if lw.is_finite() {
                    lw
                } else {
                    f64::NEG_INFINITY
                }
            });
        }
        if !self.modified {
            let j = sample_log_weights(w, rng);
            d[e] = value(j);
            return (pe - w[j], 0.0);
        }
        w[cur] = f64::NEG_INFINITY;
        let others = ad::logsumexp(w);
        if others == f64::NEG_INFINITY {
            d[e] = value(cur);
            return (pe, f64::NEG_INFINITY);
        }
        let j = sample_log_weights(w, rng);
        d[e] = value(j);
        // sum of the other weights over the same sum seen from the proposal
        (pe - w[j], others - (others.exp() - w[j].exp_m1()).ln())
    }
}

/// Per-chain state of [`MixedHmc`].
#[derive(Clone, Debug)]
pub struct MixedHmcState {
    /// Iteration counter (warmup and sampling combined).
    pub i: usize,
    /// Number of warmup iterations this chain runs.
    pub num_warmup: usize,
    /// Current unconstrained continuous position.
    pub z: Vec<f64>,
    /// Gradient of the potential at `z` given the discrete values.
    pub z_grad: Vec<f64>,
    /// Potential energy at the current state.
    pub potential_energy: f64,
    /// Current discrete values, in layout order.
    pub discrete: Vec<f64>,
    /// Leapfrog steps taken by the last iteration.
    pub num_steps: u64,
    /// Acceptance probability of the last iteration.
    pub accept_prob: f64,
    /// Running mean of `accept_prob` over the current phase.
    pub mean_accept_prob: f64,
    /// Warmup adaptation state (step size and mass matrix).
    pub adapt: WarmupAdapter,
    joint: Vec<f64>,
}

impl<'m, M: Model> Kernel for MixedHmc<'m, M> {
    type State = MixedHmcState;

    fn potential(&self) -> &dyn Potential {
        &self.joint
    }

    fn init(&self, x: Vec<f64>, num_warmup: usize, _rng: &mut ChainRng) -> MixedHmcState {
        let dim = self.joint.layout.dim;
        let discrete = self.joint.decode(&x[dim..]);
        let z = x[..dim].to_vec();
        let mut z_grad = vec![0.0; dim];
        let pe = energy_and_grad(self.joint.model, &self.joint.layout, &z, &discrete, &mut z_grad);
        let mut joint = x;
        joint[dim..].copy_from_slice(&discrete);
        MixedHmcState {
            i: 0,
            num_warmup,
            z,
            z_grad,
            potential_energy: pe,
            discrete,
            num_steps: 0,
            accept_prob: 0.0,
            mean_accept_prob: 0.0,
            adapt: WarmupAdapter::new(num_warmup, dim, self.step_size, None, self.adapt.clone(), None),
            joint,
        }
    }

    fn step(&self, st: &mut MixedHmcState, rng: &mut ChainRng) {
        let (model, layout) = (self.joint.model, &self.joint.layout);
        let dim = st.z.len();
        let n = st.discrete.len();
        let mass = &st.adapt.mass;
        let step_size = st.adapt.step_size;

        // each discrete element gets a kinetic energy and a clock
        let mut ke: Vec<f64> = (0..n).map(|_| -(1.0 - rng.random::<f64>()).ln()).collect();
        let mut arrival: Vec<f64> = (0..n).map(|_| rng.random::<f64>()).collect();
        let mut sorted = arrival.clone();
        sorted.sort_by(f64::total_cmp);
        let total_time = ((self.num_updates - 1) / n) as f64 + sorted[(self.num_updates - 1) % n];
        let time_unit = self.trajectory_length / total_time;

        let mut r = vec![0.0; dim];
        mass.sample_momentum(rng, &mut r);
        let energy_old = mass.kinetic(&r) + st.potential_energy;
        let (mut z, mut grad, mut d) = (st.z.clone(), st.z_grad.clone(), st.discrete.clone());
        let mut pe = st.potential_energy;
        let mut v = vec![0.0; dim];
        let mut weights = Vec::new();
        let mut delta_pe_sum = 0.0;
        let mut num_steps = 0u64;
        for _ in 0..self.num_updates {
            let e = (0..n).min_by(|a, b| arrival[*a].total_cmp(&arrival[*b])).unwrap();
            let length = arrival[e] * time_unit;
            let elapsed = arrival[e];
            arrival.iter_mut().for_each(|t| *t -= elapsed);
            arrival[e] = 1.0;

            // continuous sites: leapfrog for this segment
            if dim > 0 && length > 0.0 {
                let steps = (length / step_size).ceil().max(1.0) as usize;
                let eps = length / steps as f64;
                for _ in 0..steps {
                    for (r, g) in r.iter_mut().zip(&grad) {
                        *r -= 0.5 * eps * g;
                    }
                    mass.velocity(&r, &mut v);
                    for (z, v) in z.iter_mut().zip(&v) {
                        *z += eps * v;
                    }
                    pe = energy_and_grad(model, layout, &z, &d, &mut grad);
                    for (r, g) in r.iter_mut().zip(&grad) {
                        *r -= 0.5 * eps * g;
                    }
                }
                num_steps += steps as u64;
            }
            if !pe.is_finite() {
                break;
            }

            // discrete element `e`: move if its kinetic energy allows
            let before = d[e];
            let (pe_new, log_ratio) = self.propose(e, &z, &mut d, pe, &mut weights, rng);
            if ke[e] + log_ratio > 0.0 && d[e] != before {
                ke[e] += log_ratio;
                delta_pe_sum += pe_new - pe;
                pe = energy_and_grad(model, layout, &z, &d, &mut grad);
            } else {
                if ke[e] + log_ratio > 0.0 {
                    ke[e] += log_ratio;
                }
                d[e] = before;
            }
        }
        let mut delta = mass.kinetic(&r) + pe - energy_old - delta_pe_sum;
        if delta.is_nan() {
            delta = f64::INFINITY;
        }
        let accept_prob = (-delta).exp().min(1.0);
        if rng.random::<f64>() < accept_prob {
            st.z = z;
            st.z_grad = grad;
            st.discrete = d;
            st.potential_energy = pe;
        }
        let warmup = st.i < st.num_warmup;
        if warmup {
            st.adapt.update(st.i, accept_prob, &st.z, None);
        }
        st.i += 1;
        let count = if warmup { st.i } else { st.i - st.num_warmup };
        st.mean_accept_prob += (accept_prob - st.mean_accept_prob) / count as f64;
        st.accept_prob = accept_prob;
        st.num_steps = num_steps;
        st.joint[..dim].copy_from_slice(&st.z);
        st.joint[dim..].copy_from_slice(&st.discrete);
    }

    fn position(st: &MixedHmcState) -> &[f64] {
        &st.joint
    }

    fn stat_names(&self) -> &'static [&'static str] {
        &[
            "accept_prob",
            "step_size",
            "num_steps",
            "potential_energy",
            "mean_accept_prob",
        ]
    }

    fn stats(&self, st: &MixedHmcState, out: &mut [f64]) {
        out[0] = st.accept_prob;
        out[1] = st.adapt.step_size;
        out[2] = st.num_steps as f64;
        out[3] = st.potential_energy;
        out[4] = st.mean_accept_prob;
    }
}

// ----------------------------------------------------------------- HmcGibbs ---

/// Named constrained values of a group of sites.
pub type SiteValues = HashMap<String, Vec<f64>>;

/// HMC or NUTS on some sites, a user-supplied Gibbs step on the others.
///
/// `gibbs_fn(rng, gibbs_sites, hmc_sites)` receives the current (constrained)
/// values of both groups and returns new values for the Gibbs sites, which
/// must be a draw from their conditional distribution given the HMC sites and
/// the data. The kernel is only correct if it is. Use this when a block of
/// the model has a closed-form conditional (a conjugate update), or to drive
/// discrete sites with your own sampler. Discrete latent sites must all be
/// Gibbs sites.
///
/// Counterpart of numpyro's `HMCGibbs`.
///
/// ```no_run
/// use pyroxide::prelude::*;
/// use pyroxide::infer::HmcGibbs;
/// use rand::Rng;
/// use rand_distr::StandardNormal;
///
/// // x ~ N(0, 1), y ~ N(0, 1), observed 0 ~ N(x + y, 1)
/// struct Sum;
///
/// impl Model for Sum {
///     fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
///         let x = h.sample("x", Normal::new(0.0, 1.0));
///         let y = h.sample("y", Normal::new(0.0, 1.0));
///         h.observe("obs", Normal::new(x + y, 1.0), &[0.0]);
///     }
/// }
///
/// // x | y ~ N(-y / 2, 1 / 2)
/// let kernel = HmcGibbs::nuts(&Sum, &["x"], |rng, _gibbs, hmc| {
///     let e: f64 = rng.sample(StandardNormal);
///     [("x".to_string(), vec![-0.5 * hmc["y"][0] + e * 0.5f64.sqrt()])].into()
/// });
/// let samples = MCMC::new(kernel, 500, 1000).run(0);
/// ```
pub struct HmcGibbs<'m, M: Model, F> {
    inner: HmcKernel<ConditionedPotential<'m, M>>,
    joint: JointPotential<'m, M>,
    gibbs_sites: Vec<String>,
    gibbs_fn: F,
    free: Vec<usize>,
}

impl<'m, M, F> HmcGibbs<'m, M, F>
where
    M: Model,
    F: Fn(&mut ChainRng, &SiteValues, &SiteValues) -> SiteValues + Sync,
{
    /// Gibbs within NUTS with numpyro's defaults.
    pub fn nuts(model: &'m M, gibbs_sites: &[&str], gibbs_fn: F) -> Self {
        Self::with_config(model, gibbs_sites, gibbs_fn, HmcConfig::default())
    }

    /// Gibbs within fixed-length HMC.
    pub fn hmc(model: &'m M, gibbs_sites: &[&str], gibbs_fn: F) -> Self {
        let cfg = HmcConfig {
            algo: Algo::Hmc,
            ..HmcConfig::default()
        };
        Self::with_config(model, gibbs_sites, gibbs_fn, cfg)
    }

    /// Gibbs within the HMC/NUTS kernel described by `cfg`.
    pub fn with_config(model: &'m M, gibbs_sites: &[&str], gibbs_fn: F, cfg: HmcConfig) -> Self {
        let layout = SiteLayout::discover(model);
        for name in gibbs_sites {
            assert!(
                layout.site(name).is_some() || layout.discrete.iter().any(|s| s.name == *name),
                "HmcGibbs: the model has no latent site '{name}'"
            );
        }
        for s in &layout.discrete {
            assert!(
                gibbs_sites.contains(&s.name.as_str()),
                "HmcGibbs: discrete site '{}' must be a Gibbs site",
                s.name
            );
        }
        let free: Vec<usize> = layout
            .sites
            .iter()
            .filter(|s| !gibbs_sites.contains(&s.name.as_str()))
            .flat_map(|s| s.offset..s.offset + s.unconstrained_len)
            .collect();
        assert!(
            !free.is_empty(),
            "HmcGibbs: every continuous site is a Gibbs site, nothing is left for HMC"
        );
        let elements = layout.discrete_elements();
        HmcGibbs {
            inner: HmcKernel::with_config(
                ConditionedPotential {
                    model,
                    layout: layout.clone(),
                    free: Some(free.clone()),
                },
                cfg,
            ),
            joint: JointPotential {
                model,
                layout,
                elements,
            },
            gibbs_sites: gibbs_sites.iter().map(|s| s.to_string()).collect(),
            gibbs_fn,
            free,
        }
    }

    /// Adjust the inner HMC/NUTS kernel, e.g.
    /// `.configure(|k| k.target_accept_prob(0.9))`.
    pub fn configure(
        mut self,
        f: impl FnOnce(HmcKernel<ConditionedPotential<'m, M>>) -> HmcKernel<ConditionedPotential<'m, M>>,
    ) -> Self {
        self.inner = f(self.inner);
        self
    }
}

/// Per-chain state of [`HmcGibbs`].
#[derive(Clone, Debug)]
pub struct HmcGibbsState {
    /// State of the inner HMC/NUTS kernel (the sites HMC moves).
    pub hmc: HmcState,
    /// Current discrete values, in layout order.
    pub discrete: Vec<f64>,
    joint: Vec<f64>,
}

impl<'m, M, F> Kernel for HmcGibbs<'m, M, F>
where
    M: Model,
    F: Fn(&mut ChainRng, &SiteValues, &SiteValues) -> SiteValues + Sync,
{
    type State = HmcGibbsState;

    fn potential(&self) -> &dyn Potential {
        &self.joint
    }

    fn init(&self, x: Vec<f64>, num_warmup: usize, rng: &mut ChainRng) -> HmcGibbsState {
        let dim = self.joint.layout.dim;
        let discrete = self.joint.decode(&x[dim..]);
        set_assignment(&discrete);
        set_full(&x[..dim]);
        let z: Vec<f64> = self.free.iter().map(|i| x[*i]).collect();
        let hmc = self.inner.init(z, num_warmup, rng);
        let mut joint = x;
        joint[dim..].copy_from_slice(&discrete);
        HmcGibbsState { hmc, discrete, joint }
    }

    fn step(&self, st: &mut HmcGibbsState, rng: &mut ChainRng) {
        let layout = &self.joint.layout;
        let dim = layout.dim;
        // current constrained values, split into the two groups
        let (mut gibbs, mut hmc) = (SiteValues::new(), SiteValues::new());
        for (name, v) in layout.constrain(&st.joint[..dim]) {
            if self.gibbs_sites.contains(&name) {
                gibbs.insert(name, v);
            } else {
                hmc.insert(name, v);
            }
        }
        for s in &layout.discrete {
            gibbs.insert(s.name.clone(), st.discrete[s.offset..s.offset + s.len].to_vec());
        }
        let new = (self.gibbs_fn)(rng, &gibbs, &hmc);
        for name in new.keys() {
            assert!(
                self.gibbs_sites.contains(name),
                "HmcGibbs: gibbs_fn returned '{name}', which is not a Gibbs site"
            );
        }
        let full = layout.unconstrain(&new, &st.joint[..dim]);
        st.joint[..dim].copy_from_slice(&full);
        for s in &layout.discrete {
            if let Some(v) = new.get(&s.name) {
                assert_eq!(v.len(), s.len, "site '{}' has the wrong length", s.name);
                st.discrete[s.offset..s.offset + s.len].copy_from_slice(v);
            }
        }
        set_assignment(&st.discrete);
        set_full(&full);
        // the conditional density of the HMC sites has changed
        st.hmc.potential_energy = self
            .inner
            .potential_ref()
            .value_and_grad(&st.hmc.z, &mut st.hmc.z_grad);
        self.inner.step(&mut st.hmc, rng);
        for (i, v) in self.free.iter().zip(&st.hmc.z) {
            st.joint[*i] = *v;
        }
        st.joint[dim..].copy_from_slice(&st.discrete);
    }

    fn position(st: &HmcGibbsState) -> &[f64] {
        &st.joint
    }

    fn stat_names(&self) -> &'static [&'static str] {
        self.inner.stat_names()
    }

    fn stats(&self, st: &HmcGibbsState, out: &mut [f64]) {
        self.inner.stats(&st.hmc, out)
    }
}
