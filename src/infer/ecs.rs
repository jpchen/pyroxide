//! HMC with energy-conserving subsampling (HMCECS; Dang, Quiroz, Kohn, Tran &
//! Villani 2019) for models whose likelihood is a sum over many data items.
//!
//! The model declares its per-datum terms with
//! [`Handler::plate_factor`]. Each
//! iteration of [`HmcEcs`] holds a subsample of `m` item indices, estimates
//! the full log-likelihood from those items only, and alternates two moves:
//! a Metropolis update of a block of the indices, and an HMC/NUTS transition
//! of the parameters under the estimated density. A gradient then costs `m`
//! item evaluations instead of `n`.
//!
//! With the plain estimator `(n / m) * sum` the variance is large and the
//! chain targets a perturbed posterior that can be far from the true one.
//! The Taylor control variate ([`HmcEcs::taylor_proxy`]) expands every item's
//! log-likelihood to first or second order around a reference point (a MAP or
//! posterior-mean estimate) and estimates only the remainder, which is what
//! makes the method accurate. The target is still an approximation of the
//! posterior, with error that shrinks as the control variate improves.
//!
//! Counterpart of numpyro's `HMCECS` with `taylor_proxy`.

use std::cell::RefCell;
use std::collections::HashMap;

use rand::Rng;

use super::hmc::{HmcConfig, HmcKernel, HmcState};
use super::mcmc::{ChainRng, Kernel};
use super::potential::{ModelPotential, Potential};
use crate::ad::{self, NodeBuilder, Real, Var};
use crate::dist::{Distribution, Support};
use crate::model::{Handler, LogDensity, Model, SiteLayout};

/// Runs a model like [`LogDensity`], except that the terms of its
/// `plate_factor` site are evaluated only at `items` and returned in `terms`
/// instead of being added to the density.
struct Subsampled<'a, R: Real> {
    inner: LogDensity<'a, R>,
    items: &'a [usize],
    terms: Vec<R>,
    plate: Option<(String, usize)>,
}

impl<'a, R: Real> Subsampled<'a, R> {
    fn new(z: &'a [R], layout: &'a SiteLayout, items: &'a [usize]) -> Self {
        Subsampled {
            inner: LogDensity::new(z, layout),
            items,
            terms: Vec::with_capacity(items.len()),
            plate: None,
        }
    }
}

impl<'a, R: Real> Handler<R> for Subsampled<'a, R> {
    fn sample_vec<D: Distribution<R>>(&mut self, name: &str, dist: D) -> Vec<R> {
        self.inner.sample_vec(name, dist)
    }
    fn observe<D: Distribution<R>>(&mut self, name: &str, dist: D, value: &[f64]) {
        self.inner.observe(name, dist, value)
    }
    fn factor(&mut self, name: &str, log_factor: R) {
        self.inner.factor(name, log_factor)
    }
    fn deterministic(&mut self, name: &str, value: &[R]) {
        self.inner.deterministic(name, value)
    }
    fn param(&mut self, name: &str, init: &[f64], support: Support) -> Vec<R> {
        self.inner.param(name, init, support)
    }
    fn push_scale(&mut self, scale: f64) {
        self.inner.push_scale(scale)
    }
    fn pop_scale(&mut self) {
        self.inner.pop_scale()
    }
    fn sample_given(&mut self, name: &str, value: Vec<R>, log_prob: R) -> Vec<R> {
        self.inner.sample_given(name, value, log_prob)
    }
    fn plate_factor<F: FnMut(usize) -> R>(&mut self, name: &str, n: usize, mut log_factor: F) {
        assert!(
            self.plate.is_none(),
            "HmcEcs supports one plate_factor site per model (found a second one, '{name}')"
        );
        self.plate = Some((name.to_string(), n));
        self.terms.extend(self.items.iter().map(|i| log_factor(*i)));
    }
}

/// Taylor expansion of the item log-likelihoods around a reference point.
struct TaylorProxy {
    degree: usize,
    z_ref: Vec<f64>,
    /// Sum over all items of the value, gradient and (degree 2) Hessian at `z_ref`.
    sum_ll: f64,
    sum_grad: Vec<f64>,
    sum_hess: Vec<f64>,
}

/// The subsample a chain currently holds, with the Taylor coefficients of its
/// items when a proxy is in use.
#[derive(Clone, Debug, Default)]
pub struct Subsample {
    /// Item indices (drawn with replacement).
    pub items: Vec<usize>,
    ll: Vec<f64>,
    grad: Vec<f64>,
    hess: Vec<f64>,
}

thread_local! {
    /// Subsample of the chain running on this thread; swapped in for the
    /// duration of each kernel call.
    static CURRENT: RefCell<Subsample> = RefCell::new(Subsample::default());
}

/// The estimated potential of a model given the current subsample. Only
/// meaningful inside [`HmcEcs`].
pub struct EcsPotential<'m, M: Model> {
    model: &'m M,
    layout: SiteLayout,
    n: usize,
    proxy: Option<TaylorProxy>,
}

impl<'m, M: Model> EcsPotential<'m, M> {
    /// Log-likelihood terms of `items` at `z` and the log density of
    /// everything else.
    fn terms<R: Real>(&self, z: &[R], items: &[usize]) -> (R, Vec<R>) {
        let mut h = Subsampled::new(z, &self.layout, items);
        self.model.run(&mut h);
        (h.inner.log_prob, h.terms)
    }

    /// Value and gradient of the summed log-likelihood of `items`.
    fn items_grad(&self, z: &[f64], items: &[usize], grad: &mut [f64]) -> f64 {
        ad::reset();
        let zv = Var::leaves(z);
        let total: Var = self.terms(&zv, items).1.into_iter().sum();
        ad::gradient_into(total, &zv, grad);
        total.value()
    }

    /// Hessian of the summed log-likelihood of `items` at `z`, by central
    /// differences of the gradient. Linear in the function, so the Hessians
    /// of single items add up to the Hessian of their sum.
    fn items_hess(&self, z: &[f64], items: &[usize]) -> Vec<f64> {
        let d = z.len();
        let mut h = vec![0.0; d * d];
        let (mut up, mut down, mut x) = (vec![0.0; d], vec![0.0; d], z.to_vec());
        for k in 0..d {
            let step = 1e-4 * (1.0 + z[k].abs());
            x[k] = z[k] + step;
            self.items_grad(&x, items, &mut up);
            x[k] = z[k] - step;
            self.items_grad(&x, items, &mut down);
            x[k] = z[k];
            for j in 0..d {
                h[j * d + k] = (up[j] - down[j]) / (2.0 * step);
            }
        }
        for j in 0..d {
            for k in 0..j {
                let avg = 0.5 * (h[j * d + k] + h[k * d + j]);
                h[j * d + k] = avg;
                h[k * d + j] = avg;
            }
        }
        h
    }

    /// Fill the Taylor coefficients of positions `range` of `sub`.
    fn refresh(&self, sub: &mut Subsample, range: std::ops::Range<usize>) {
        let Some(proxy) = &self.proxy else { return };
        let d = self.layout.dim;
        let m = sub.items.len();
        sub.ll.resize(m, 0.0);
        sub.grad.resize(m * d, 0.0);
        if proxy.degree == 2 {
            sub.hess.resize(m * d * d, 0.0);
        }
        for j in range {
            let item = [sub.items[j]];
            sub.ll[j] = self.items_grad(&proxy.z_ref, &item, &mut sub.grad[j * d..(j + 1) * d]);
            if proxy.degree == 2 {
                let h = self.items_hess(&proxy.z_ref, &item);
                sub.hess[j * d * d..(j + 1) * d * d].copy_from_slice(&h);
            }
        }
    }

    /// The estimated log joint density at `z` given the subsample.
    fn estimate<R: Real>(&self, z: &[R], sub: &Subsample) -> R {
        let (rest, terms) = self.terms(z, &sub.items);
        let (n, m) = (self.n as f64, sub.items.len() as f64);
        let Some(proxy) = &self.proxy else {
            return rest + terms.into_iter().sum::<R>() * (n / m);
        };
        // difference estimator with a variance correction (numpyro's
        // "perturbed" method), as one node over the item terms and z
        let d = z.len();
        let delta: Vec<f64> = z.iter().zip(&proxy.z_ref).map(|(a, b)| a.value() - b).collect();
        let quad = |g: &[f64], h: &[f64], out: &mut [f64]| -> f64 {
            // value and gradient in delta of g.delta + delta.H.delta / 2
            let mut v = 0.0;
            for k in 0..d {
                let hk: f64 = if h.is_empty() {
                    0.0
                } else {
                    (0..d).map(|l| h[k * d + l] * delta[l]).sum()
                };
                out[k] = g[k] + hk;
                v += (g[k] + 0.5 * hk) * delta[k];
            }
            v
        };
        let mut dz = vec![0.0; d];
        let proxy_all = proxy.sum_ll + quad(&proxy.sum_grad, &proxy.sum_hess, &mut dz);
        let mut item_grads = vec![0.0; terms.len() * d];
        let diffs: Vec<f64> = terms
            .iter()
            .enumerate()
            .map(|(j, t)| {
                let h = if proxy.degree == 2 {
                    &sub.hess[j * d * d..(j + 1) * d * d]
                } else {
                    &[][..]
                };
                let p = sub.ll[j]
                    + quad(
                        &sub.grad[j * d..(j + 1) * d],
                        h,
                        &mut item_grads[j * d..(j + 1) * d],
                    );
                t.value() - p
            })
            .collect();
        let mean = diffs.iter().sum::<f64>() / m;
        let var = diffs.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / m;
        let value = proxy_all + n * mean - 0.5 * n * n / m * var;
        let mut b = R::begin_node(terms.len() + d);
        for (j, t) in terms.iter().enumerate() {
            let w = n / m - n * n / (m * m) * (diffs[j] - mean);
            b.add(*t, w);
            for k in 0..d {
                dz[k] -= w * item_grads[j * d + k];
            }
        }
        for k in 0..d {
            b.add(z[k], dz[k]);
        }
        rest + b.finish(value)
    }
}

impl<'m, M: Model> Potential for EcsPotential<'m, M> {
    fn dim(&self) -> usize {
        self.layout.dim
    }
    fn value(&self, z: &[f64]) -> f64 {
        CURRENT.with(|s| -self.estimate(z, &s.borrow()))
    }
    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        CURRENT.with(|s| {
            ad::reset();
            let zv = Var::leaves(z);
            let lp = self.estimate(&zv, &s.borrow());
            ad::gradient_into(lp, &zv, grad);
            grad.iter_mut().for_each(|g| *g = -*g);
            -lp.value()
        })
    }
}

/// HMC or NUTS with energy-conserving subsampling.
///
/// ```no_run
/// use pyroxide::prelude::*;
/// use pyroxide::infer::HmcEcs;
///
/// struct Tall { y: Vec<f64> }
///
/// impl Model for Tall {
///     fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
///         let mu = h.sample("mu", Normal::new(0.0, 1.0));
///         h.plate_factor("y", self.y.len(), |i| {
///             Normal::new(mu, 1.0).log_prob_data(&self.y[i..i + 1])
///         });
///     }
/// }
///
/// let model = Tall { y: vec![1.0; 10_000] };
/// let reference = [("mu".to_string(), vec![1.0])].into();
/// let kernel = HmcEcs::nuts(&model, 100).num_blocks(10).taylor_proxy(&reference, 2);
/// let samples = MCMC::new(kernel, 500, 1000).run(0);
/// ```
pub struct HmcEcs<'m, M: Model> {
    inner: HmcKernel<EcsPotential<'m, M>>,
    full: ModelPotential<'m, M>,
    subsample_size: usize,
    num_blocks: usize,
}

impl<'m, M: Model> HmcEcs<'m, M> {
    /// Subsampling within NUTS, holding `subsample_size` items.
    pub fn nuts(model: &'m M, subsample_size: usize) -> Self {
        Self::with_config(model, subsample_size, HmcConfig::default())
    }

    /// Subsampling within fixed-length HMC.
    pub fn hmc(model: &'m M, subsample_size: usize) -> Self {
        let cfg = HmcConfig {
            algo: super::hmc::Algo::Hmc,
            ..HmcConfig::default()
        };
        Self::with_config(model, subsample_size, cfg)
    }

    /// Subsampling within the HMC/NUTS kernel described by `cfg`.
    pub fn with_config(model: &'m M, subsample_size: usize, cfg: HmcConfig) -> Self {
        let full = ModelPotential::new(model);
        let layout = full.layout.clone();
        assert_eq!(
            layout.discrete_dim, 0,
            "HmcEcs does not support discrete latent sites"
        );
        // find the plate_factor site and its size
        let zeros = vec![0.0; layout.dim];
        let mut probe = Subsampled::new(&zeros, &layout, &[]);
        model.run(&mut probe);
        let (name, n) = probe
            .plate
            .expect("HmcEcs: the model has no plate_factor site to subsample");
        assert!(
            subsample_size >= 1 && subsample_size <= n,
            "HmcEcs: subsample_size must be between 1 and the size of '{name}' ({n})"
        );
        HmcEcs {
            inner: HmcKernel::with_config(
                EcsPotential {
                    model,
                    layout,
                    n,
                    proxy: None,
                },
                cfg,
            ),
            full,
            subsample_size,
            num_blocks: 1,
        }
    }

    /// Split the subsample into `n` blocks and propose new indices for one
    /// block per iteration (default `1`). More blocks make index proposals
    /// easier to accept (Tran et al., 2017).
    pub fn num_blocks(mut self, n: usize) -> Self {
        assert!(
            n >= 1 && n <= self.subsample_size,
            "num_blocks must be between 1 and subsample_size"
        );
        self.num_blocks = n;
        self
    }

    /// Use a Taylor control variate of `degree` 1 or 2 around `reference`
    /// (constrained values of the latent sites; sites left out sit at zero in
    /// unconstrained space). The reference should be close to the posterior
    /// mode, e.g. a MAP estimate from [`SVI`](crate::infer::SVI) with
    /// [`AutoDelta`](crate::infer::AutoDelta). Costs one pass over the data
    /// here (`2 dim + 1` passes for degree 2).
    pub fn taylor_proxy(mut self, reference: &HashMap<String, Vec<f64>>, degree: usize) -> Self {
        assert!(
            degree == 1 || degree == 2,
            "the Taylor proxy is defined for degree 1 and 2"
        );
        let (z_ref, sum_ll, sum_grad, sum_hess) = {
            let p = self.inner.potential_ref();
            let d = p.layout.dim;
            let z_ref = p.layout.unconstrain(reference, &vec![0.0; d]);
            let all: Vec<usize> = (0..p.n).collect();
            let mut sum_grad = vec![0.0; d];
            let sum_ll = p.items_grad(&z_ref, &all, &mut sum_grad);
            let sum_hess = if degree == 2 {
                p.items_hess(&z_ref, &all)
            } else {
                Vec::new()
            };
            (z_ref, sum_ll, sum_grad, sum_hess)
        };
        assert!(
            sum_ll.is_finite(),
            "HmcEcs: the log-likelihood is not finite at the reference point"
        );
        let cfg = self.inner.cfg.clone();
        let old = self.inner.potential_ref();
        self.inner = HmcKernel::with_config(
            EcsPotential {
                model: old.model,
                layout: old.layout.clone(),
                n: old.n,
                proxy: Some(TaylorProxy {
                    degree,
                    z_ref,
                    sum_ll,
                    sum_grad,
                    sum_hess,
                }),
            },
            cfg,
        );
        self
    }

    /// Adjust the inner HMC/NUTS kernel, e.g.
    /// `.configure(|k| k.target_accept_prob(0.9))`.
    pub fn configure(
        mut self,
        f: impl FnOnce(HmcKernel<EcsPotential<'m, M>>) -> HmcKernel<EcsPotential<'m, M>>,
    ) -> Self {
        self.inner = f(self.inner);
        self
    }

    /// Positions of block `b` in the subsample.
    fn block(&self, b: usize) -> std::ops::Range<usize> {
        let size = (self.subsample_size - 1) / self.num_blocks + 1;
        (b * size).min(self.subsample_size)..((b + 1) * size).min(self.subsample_size)
    }
}

/// Run `f` with `sub` installed as this thread's current subsample.
fn with_subsample<T>(sub: &mut Subsample, f: impl FnOnce() -> T) -> T {
    CURRENT.with(|c| std::mem::swap(&mut *c.borrow_mut(), sub));
    let out = f();
    CURRENT.with(|c| std::mem::swap(&mut *c.borrow_mut(), sub));
    out
}

/// Per-chain state of [`HmcEcs`].
#[derive(Clone, Debug)]
pub struct HmcEcsState {
    /// State of the inner HMC/NUTS kernel.
    pub hmc: HmcState,
    /// The subsample this chain holds.
    pub subsample: Subsample,
    /// Acceptance probability of the last subsample update.
    pub subsample_accept_prob: f64,
}

impl<'m, M: Model> Kernel for HmcEcs<'m, M> {
    type State = HmcEcsState;

    fn potential(&self) -> &dyn Potential {
        &self.full
    }

    fn init(&self, z: Vec<f64>, num_warmup: usize, rng: &mut ChainRng) -> HmcEcsState {
        let p = self.inner.potential_ref();
        let mut subsample = Subsample {
            items: (0..self.subsample_size)
                .map(|_| rng.random_range(0..p.n))
                .collect(),
            ..Subsample::default()
        };
        p.refresh(&mut subsample, 0..self.subsample_size);
        let hmc = with_subsample(&mut subsample, || self.inner.init(z, num_warmup, rng));
        HmcEcsState {
            hmc,
            subsample,
            subsample_accept_prob: 0.0,
        }
    }

    fn step(&self, st: &mut HmcEcsState, rng: &mut ChainRng) {
        let p = self.inner.potential_ref();
        // propose new items for one block of the subsample
        let block = self.block(rng.random_range(0..self.num_blocks));
        let mut proposal = st.subsample.clone();
        for j in block.clone() {
            proposal.items[j] = rng.random_range(0..p.n);
        }
        p.refresh(&mut proposal, block);
        let mut grad = vec![0.0; st.hmc.z.len()];
        let pe_new = with_subsample(&mut proposal, || p.value_and_grad(&st.hmc.z, &mut grad));
        let accept_prob = if pe_new.is_nan() {
            0.0
        } else {
            (st.hmc.potential_energy - pe_new).exp().min(1.0)
        };
        if rng.random::<f64>() < accept_prob {
            st.subsample = proposal;
            st.hmc.potential_energy = pe_new;
            st.hmc.z_grad = grad;
        }
        st.subsample_accept_prob = accept_prob;
        // move the parameters under the estimated density
        let hmc = &mut st.hmc;
        with_subsample(&mut st.subsample, || self.inner.step(hmc, rng));
    }

    fn position(st: &HmcEcsState) -> &[f64] {
        &st.hmc.z
    }

    fn stat_names(&self) -> &'static [&'static str] {
        &[
            "accept_prob",
            "step_size",
            "num_steps",
            "diverging",
            "energy",
            "potential_energy",
            "mean_accept_prob",
            "subsample_accept_prob",
        ]
    }

    fn stats(&self, st: &HmcEcsState, out: &mut [f64]) {
        self.inner.stats(&st.hmc, &mut out[..7]);
        out[7] = st.subsample_accept_prob;
    }
}
