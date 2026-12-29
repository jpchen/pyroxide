//! Mixed discrete/continuous sampling: Gibbs updates for discrete latent
//! sites alternated with HMC or NUTS on the continuous ones.
//!
//! [`ModelPotential`](super::ModelPotential) sums discrete sites out, which is
//! exact but costs the product of their cardinalities. [`DiscreteHmcGibbs`]
//! instead keeps the discrete values in the chain state and resamples them one
//! element at a time from their full conditionals, so its cost per iteration
//! is linear in the number of discrete elements. It is the counterpart of
//! numpyro's `DiscreteHMCGibbs`.

use std::cell::RefCell;
use std::collections::HashMap;

use rand::{Rng, RngCore};

use super::hmc::{HmcConfig, HmcKernel, HmcState};
use super::mcmc::{ChainRng, Kernel};
use super::potential::{rng_from_state, Potential};
use crate::ad::{self, Var};
use crate::model::{sample_log_weights, LogDensity, Model, Postprocess, SiteLayout};

thread_local! {
    /// Discrete values the current chain conditions on. A chain runs on one
    /// thread and sets this before every use, so chains do not interfere.
    static ASSIGNMENT: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

fn set_assignment(d: &[f64]) {
    ASSIGNMENT.with(|a| {
        let mut a = a.borrow_mut();
        a.clear();
        a.extend_from_slice(d);
    });
}

/// The potential of a model over its continuous sites, with the discrete
/// sites fixed at the values of the chain currently running on this thread.
/// Only meaningful inside [`DiscreteHmcGibbs`].
pub struct ConditionedPotential<'m, M: Model> {
    model: &'m M,
    layout: SiteLayout,
}

impl<'m, M: Model> Potential for ConditionedPotential<'m, M> {
    fn dim(&self) -> usize {
        self.layout.dim
    }
    fn value(&self, z: &[f64]) -> f64 {
        ASSIGNMENT.with(|d| -LogDensity::eval_with(self.model, z, &d.borrow(), &self.layout))
    }
    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        ASSIGNMENT.with(|d| {
            ad::reset();
            let zv = Var::leaves(z);
            let lp = LogDensity::eval_with(self.model, &zv, &d.borrow(), &self.layout);
            ad::gradient_into(lp, &zv, grad);
            for g in grad.iter_mut() {
                *g = -*g;
            }
            -lp.value()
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
        ad::reset();
        let zv = Var::leaves(z);
        let lp = LogDensity::eval_with(self.model, &zv, &d, &self.layout);
        grad.fill(0.0);
        ad::gradient_into(lp, &zv, &mut grad[..z.len()]);
        for g in grad.iter_mut() {
            *g = -*g;
        }
        -lp.value()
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
        let layout = SiteLayout::discover(model);
        let cfg = HmcKernel::hmc(ConditionedPotential { model, layout }).cfg;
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
