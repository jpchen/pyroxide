//! The interface between models and inference: a potential energy function.
//!
//! Inference algorithms only ever see a [`Potential`]: a differentiable
//! function `U(z) = -log p(z)` on unconstrained `R^d`. [`ModelPotential`] turns
//! any [`Model`] into one; [`FnPotential`] wraps a closure for algorithm tests
//! and for users who already have a log density.

use std::collections::HashMap;

use rand::{RngCore, SeedableRng};

use crate::ad::{self, Var};
use crate::model::{sample_log_weights, LogDensity, Model, Postprocess, SiteLayout};

/// Largest number of joint discrete assignments [`ModelPotential`] will sum over.
pub const MAX_ENUMERATION: usize = 1 << 16;

/// A generator seeded from the bits of `z`, for postprocessing without a
/// caller-supplied generator.
pub(crate) fn rng_from_state(z: &[f64]) -> rand_xoshiro::Xoshiro256PlusPlus {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    for v in z {
        h = (h ^ v.to_bits())
            .wrapping_mul(0x0000_0100_0000_01B3)
            .rotate_left(23);
    }
    rand_xoshiro::Xoshiro256PlusPlus::seed_from_u64(h)
}

/// A differentiable potential energy `U(z) = -log p(z)` on unconstrained space.
pub trait Potential: Send + Sync {
    /// Dimension of the unconstrained parameter vector.
    fn dim(&self) -> usize;

    /// Potential energy at `z` (may be `+inf` or `NaN` for invalid states).
    fn value(&self, z: &[f64]) -> f64;

    /// Potential energy and its gradient at `z`.
    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64;

    /// Potential energies of several states, stored row by row in `z`. The
    /// default evaluates them one at a time; potentials that run on a
    /// parallel device should override it.
    fn value_batch(&self, z: &[f64], values: &mut [f64]) {
        let d = self.dim();
        for (i, v) in values.iter_mut().enumerate() {
            *v = self.value(&z[i * d..(i + 1) * d]);
        }
    }

    /// Potential energies and gradients of several states, stored row by row.
    fn value_and_grad_batch(&self, z: &[f64], values: &mut [f64], grads: &mut [f64]) {
        let d = self.dim();
        for (i, v) in values.iter_mut().enumerate() {
            let row = i * d..(i + 1) * d;
            *v = self.value_and_grad(&z[row.clone()], &mut grads[row]);
        }
    }

    /// Whether chains must run concurrently, each on its own thread, because
    /// the potential gathers their requests (see [`Batched`](super::Batched)).
    fn coordinates_chains(&self) -> bool {
        false
    }

    /// Called by the driver on a chain's thread before it uses the potential.
    fn chain_started(&self, _chain: usize) {}

    /// Called by the driver on the same thread when the chain is done.
    fn chain_finished(&self, _chain: usize) {}

    /// Map an unconstrained state to named, constrained values. The default
    /// exposes the raw vector under the single name `"z"`.
    fn postprocess(&self, z: &[f64]) -> Vec<(String, Vec<f64>)> {
        vec![("z".to_string(), z.to_vec())]
    }

    /// Like [`postprocess`](Self::postprocess), with a random number
    /// generator for potentials whose postprocessing is stochastic (models
    /// with marginalized discrete sites, whose values are drawn here).
    fn postprocess_rng(&self, z: &[f64], _rng: &mut dyn RngCore) -> Vec<(String, Vec<f64>)> {
        self.postprocess(z)
    }

    /// Map named constrained values to an unconstrained vector, using
    /// `default` for anything not specified. The default implementation only
    /// understands the name `"z"`.
    fn unconstrain(&self, values: &HashMap<String, Vec<f64>>, default: &[f64]) -> Vec<f64> {
        match values.get("z") {
            Some(z) => z.clone(),
            None => default.to_vec(),
        }
    }
}

impl<P: Potential + ?Sized> Potential for &P {
    fn dim(&self) -> usize {
        (**self).dim()
    }
    fn value(&self, z: &[f64]) -> f64 {
        (**self).value(z)
    }
    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        (**self).value_and_grad(z, grad)
    }
    fn value_batch(&self, z: &[f64], values: &mut [f64]) {
        (**self).value_batch(z, values)
    }
    fn value_and_grad_batch(&self, z: &[f64], values: &mut [f64], grads: &mut [f64]) {
        (**self).value_and_grad_batch(z, values, grads)
    }
    fn coordinates_chains(&self) -> bool {
        (**self).coordinates_chains()
    }
    fn chain_started(&self, chain: usize) {
        (**self).chain_started(chain)
    }
    fn chain_finished(&self, chain: usize) {
        (**self).chain_finished(chain)
    }
    fn postprocess(&self, z: &[f64]) -> Vec<(String, Vec<f64>)> {
        (**self).postprocess(z)
    }
    fn postprocess_rng(&self, z: &[f64], rng: &mut dyn RngCore) -> Vec<(String, Vec<f64>)> {
        (**self).postprocess_rng(z, rng)
    }
    fn unconstrain(&self, values: &HashMap<String, Vec<f64>>, default: &[f64]) -> Vec<f64> {
        (**self).unconstrain(values, default)
    }
}

impl<P: Potential + ?Sized> Potential for std::sync::Arc<P> {
    fn dim(&self) -> usize {
        (**self).dim()
    }
    fn value(&self, z: &[f64]) -> f64 {
        (**self).value(z)
    }
    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        (**self).value_and_grad(z, grad)
    }
    fn value_batch(&self, z: &[f64], values: &mut [f64]) {
        (**self).value_batch(z, values)
    }
    fn value_and_grad_batch(&self, z: &[f64], values: &mut [f64], grads: &mut [f64]) {
        (**self).value_and_grad_batch(z, values, grads)
    }
    fn coordinates_chains(&self) -> bool {
        (**self).coordinates_chains()
    }
    fn chain_started(&self, chain: usize) {
        (**self).chain_started(chain)
    }
    fn chain_finished(&self, chain: usize) {
        (**self).chain_finished(chain)
    }
    fn postprocess(&self, z: &[f64]) -> Vec<(String, Vec<f64>)> {
        (**self).postprocess(z)
    }
    fn postprocess_rng(&self, z: &[f64], rng: &mut dyn RngCore) -> Vec<(String, Vec<f64>)> {
        (**self).postprocess_rng(z, rng)
    }
    fn unconstrain(&self, values: &HashMap<String, Vec<f64>>, default: &[f64]) -> Vec<f64> {
        (**self).unconstrain(values, default)
    }
}

/// The potential energy of a [`Model`]: minus its log joint density in
/// unconstrained space (including the log-Jacobian of the constraining
/// transforms).
///
/// Discrete latent sites are summed out exactly: the model is run once per
/// joint assignment of their values and the results are combined with a
/// log-sum-exp, so any kernel sees a density over the continuous sites only
/// (numpyro's sequential enumeration). Because every assignment is a separate
/// execution, discrete values may drive the model's control flow. The cost is
/// the product of the sites' cardinalities, capped at [`MAX_ENUMERATION`];
/// for many conditionally independent discrete variables use
/// [`Handler::marginalize`](crate::model::Handler::marginalize), and for many
/// dependent ones [`DiscreteHmcGibbs`](crate::infer::DiscreteHmcGibbs).
/// Posterior draws of the discrete sites are produced during postprocessing.
pub struct ModelPotential<'m, M: Model> {
    /// The model whose log joint density this potential negates.
    pub model: &'m M,
    /// Unconstrained layout of the model's latent sites.
    pub layout: SiteLayout,
    assignments: usize,
}

impl<'m, M: Model> ModelPotential<'m, M> {
    /// Build a potential for `model`, discovering its site layout.
    pub fn new(model: &'m M) -> Self {
        let layout = SiteLayout::discover(model);
        let assignments = match layout.num_assignments() {
            Some(n) if n <= MAX_ENUMERATION => n,
            _ => panic!(
                "the discrete latent sites of this model have more than {MAX_ENUMERATION} joint assignments; \
                 use Handler::marginalize for conditionally independent variables or the DiscreteHmcGibbs kernel"
            ),
        };
        ModelPotential {
            model,
            layout,
            assignments,
        }
    }

    /// Log joint density (with Jacobian) at unconstrained `z`, with discrete
    /// latent sites summed out.
    pub fn log_density(&self, z: &[f64]) -> f64 {
        if self.layout.discrete_dim == 0 {
            return LogDensity::eval(self.model, z, &self.layout);
        }
        ad::logsumexp(&self.assignment_log_densities(z))
    }

    /// Log joint density of every discrete assignment at `z`.
    fn assignment_log_densities<R: crate::ad::Real>(&self, z: &[R]) -> Vec<R> {
        let mut d = vec![0.0; self.layout.discrete_dim];
        (0..self.assignments)
            .map(|a| {
                self.layout.assignment(a, &mut d);
                LogDensity::eval_with(self.model, z, &d, &self.layout)
            })
            .collect()
    }
}

impl<'m, M: Model> Potential for ModelPotential<'m, M> {
    fn dim(&self) -> usize {
        self.layout.dim
    }

    fn value(&self, z: &[f64]) -> f64 {
        -self.log_density(z)
    }

    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        ad::reset();
        let zv = Var::leaves(z);
        let lp = if self.layout.discrete_dim == 0 {
            LogDensity::eval(self.model, &zv, &self.layout)
        } else {
            ad::logsumexp(&self.assignment_log_densities(&zv))
        };
        ad::gradient_into(lp, &zv, grad);
        for g in grad.iter_mut() {
            *g = -*g;
        }
        -lp.value()
    }

    /// For models with discrete or marginalized sites the discrete values are
    /// drawn with a generator seeded from `z`, so the result is a
    /// deterministic function of the state.
    fn postprocess(&self, z: &[f64]) -> Vec<(String, Vec<f64>)> {
        if self.layout.discrete_dim == 0 && !self.layout.has_marginalized {
            return Postprocess::run(self.model, z, &self.layout);
        }
        self.postprocess_rng(z, &mut rng_from_state(z))
    }

    fn postprocess_rng(&self, z: &[f64], rng: &mut dyn RngCore) -> Vec<(String, Vec<f64>)> {
        let mut d = vec![0.0; self.layout.discrete_dim];
        if self.layout.discrete_dim > 0 {
            let a = sample_log_weights(&self.assignment_log_densities(z), rng);
            self.layout.assignment(a, &mut d);
        }
        let mut h = Postprocess::new(z, &self.layout).with_discrete(&d).with_rng(rng);
        self.model.run(&mut h);
        h.values
    }

    fn unconstrain(&self, values: &HashMap<String, Vec<f64>>, default: &[f64]) -> Vec<f64> {
        self.layout.unconstrain(values, default)
    }
}

/// A potential defined directly by a closure over [`Var`]s.
///
/// ```
/// use pyroxide::infer::{FnPotential, Potential};
/// use pyroxide::ad::{Real, Var};
/// // standard normal in 3 dimensions
/// let p = FnPotential::new(3, |z: &[Var]| z.iter().map(|x| *x * *x * 0.5).sum::<Var>());
/// let mut g = vec![0.0; 3];
/// let u = p.value_and_grad(&[1.0, 2.0, 3.0], &mut g);
/// assert!((u - 7.0).abs() < 1e-12);
/// assert_eq!(g, vec![1.0, 2.0, 3.0]);
/// ```
pub struct FnPotential<F> {
    dim: usize,
    f: F,
}

impl<F: Fn(&[Var]) -> Var + Send + Sync> FnPotential<F> {
    /// A potential on `R^dim` with `U(z) = f(z)`. `f` must return the potential
    /// (negative log density), not the log density.
    pub fn new(dim: usize, f: F) -> Self {
        FnPotential { dim, f }
    }
}

impl<F: Fn(&[Var]) -> Var + Send + Sync> Potential for FnPotential<F> {
    fn dim(&self) -> usize {
        self.dim
    }
    fn value(&self, z: &[f64]) -> f64 {
        ad::reset();
        let zv = Var::leaves(z);
        (self.f)(&zv).value()
    }
    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        ad::reset();
        let zv = Var::leaves(z);
        let u = (self.f)(&zv);
        ad::gradient_into(u, &zv, grad);
        u.value()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist::*;
    use crate::model::Handler;
    use crate::Real;

    struct Simple;
    impl Model for Simple {
        fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
            let s = h.sample("s", HalfNormal::new(1.0));
            h.observe("x", Normal::new(0.0, s).expand(3), &[0.5, -1.0, 2.0]);
        }
    }

    #[test]
    fn model_potential_grad_matches_fd() {
        let p = ModelPotential::new(&Simple);
        assert_eq!(p.dim(), 1);
        let z = [0.3];
        let mut g = [0.0];
        let u = p.value_and_grad(&z, &mut g);
        assert!((u - p.value(&z)).abs() < 1e-12);
        let fd = ad::finite_diff(|z| p.value(z), &z, 1e-6);
        assert!((g[0] - fd[0]).abs() < 1e-6);
        let post = p.postprocess(&z);
        assert_eq!(post[0].0, "s");
        assert!((post[0].1[0] - 0.3f64.exp()).abs() < 1e-12);
        let mut vals = HashMap::new();
        vals.insert("s".to_string(), vec![2.0]);
        let z = p.unconstrain(&vals, &[0.0]);
        assert!((z[0] - 2.0f64.ln()).abs() < 1e-12);
    }
}
