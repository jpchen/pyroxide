//! Generalized linear model likelihoods with the linear predictor fused in.
//!
//! `Bernoulli::logits(&matvec_const(x, n, d, &beta))` records one tape node per
//! row for the linear predictor and one more for the likelihood. The families
//! here take the design matrix directly and record **one node for the whole
//! regression**: the value and the partials `Xᵀ r` (with `r` the per-row score)
//! are accumulated in a single pass over the data, so the tape holds `d + 1`
//! parents no matter how many rows there are. This is the same idea as Stan's
//! `bernoulli_logit_glm`, `poisson_log_glm` and `normal_id_glm`.
//!
//! These are likelihoods: they can be observed and sampled from, not used as
//! latent sites.
//!
//! ```
//! use pyroxide::prelude::*;
//!
//! struct LogReg { x: Vec<f64>, y: Vec<f64>, d: usize }
//! impl Model for LogReg {
//!     fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
//!         let alpha = h.sample("alpha", Normal::new(0.0, 1.0));
//!         let beta = h.sample_vec("beta", Normal::new(0.0, 1.0).expand(self.d));
//!         h.observe("y", BernoulliLogitGlm::new(&self.x, self.d, alpha, &beta), &self.y);
//!     }
//! }
//! let m = LogReg { x: vec![1.0, 0.5, -1.0, 2.0, 0.3, -0.7], y: vec![1.0, 0.0, 1.0], d: 2 };
//! let samples = MCMC::new(HmcKernel::nuts(ModelPotential::new(&m)), 200, 200).run(0);
//! assert_eq!(samples.get("beta").len, 2);
//! ```

use std::cell::RefCell;

use rand::{Rng, RngCore};
use rand_distr::Distribution as _;

use super::{pointwise, Distribution, Support, Value};
use crate::ad::{sigmoid_f64, softplus_sigmoid_f64, NodeBuilder, Real};
use crate::special::ln_gamma;

thread_local! {
    /// Scratch for the linear predictor and the accumulated `Xᵀ r`, reused
    /// between gradient evaluations.
    static SCRATCH: RefCell<(Vec<f64>, Vec<f64>, Vec<f64>)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

/// The shared part of every GLM: the design matrix and its coefficients.
#[derive(Clone, Copy, Debug)]
struct Linear<'a, R> {
    x: &'a [f64],
    n: usize,
    d: usize,
    alpha: R,
    beta: &'a [R],
}

impl<'a, R: Real> Linear<'a, R> {
    fn new(x: &'a [f64], d: usize, alpha: R, beta: &'a [R]) -> Self {
        assert_eq!(
            beta.len(),
            d,
            "GLM: expected {d} coefficients, got {}",
            beta.len()
        );
        assert!(
            d > 0 && x.len().is_multiple_of(d),
            "GLM: design matrix length is not a multiple of d"
        );
        Linear {
            x,
            n: x.len() / d,
            d,
            alpha,
            beta,
        }
    }

    /// Linear predictor `alpha + X beta` as plain floats.
    fn eta_into(&self, bv: &mut Vec<f64>, eta: &mut Vec<f64>) {
        bv.clear();
        bv.extend(self.beta.iter().map(|b| b.value()));
        let a = self.alpha.value();
        eta.clear();
        eta.extend(self.x.chunks_exact(self.d).map(|row| {
            let mut e = a;
            for (xj, bj) in row.iter().zip(bv.iter()) {
                e += xj * bj;
            }
            e
        }));
    }

    /// Evaluate a GLM: `row(eta_i, i)` returns the log density of row `i` and
    /// its derivative with respect to `eta_i`. Returns the node builder (so
    /// callers can attach further parents), the total and `sum_i score_i`.
    fn eval(&self, mut row: impl FnMut(f64, usize) -> (f64, f64)) -> (R::Node, f64) {
        SCRATCH.with(|s| {
            let (bv, eta, g) = &mut *s.borrow_mut();
            self.eta_into(bv, eta);
            let mut total = 0.0;
            let mut b = R::begin_node(self.d + 2);
            if R::DIFFERENTIABLE {
                g.clear();
                g.resize(self.d, 0.0);
                let mut g_alpha = 0.0;
                for (i, xr) in self.x.chunks_exact(self.d).enumerate() {
                    let (lp, r) = row(eta[i], i);
                    total += lp;
                    g_alpha += r;
                    for (gj, xj) in g.iter_mut().zip(xr) {
                        *gj += r * xj;
                    }
                }
                b.add(self.alpha, g_alpha);
                for (bj, gj) in self.beta.iter().zip(g.iter()) {
                    b.add(*bj, *gj);
                }
            } else {
                for (i, e) in eta.iter().enumerate() {
                    total += row(*e, i).0;
                }
            }
            (b, total)
        })
    }

    fn eta_vec(&self) -> Vec<f64> {
        let (mut bv, mut eta) = (Vec::new(), Vec::new());
        self.eta_into(&mut bv, &mut eta);
        eta
    }
}

fn data<'v, R: Real>(x: &Value<'v, R>, family: &str) -> &'v [f64] {
    match x {
        Value::Data(v) => v,
        Value::Latent(_) => panic!("{family} is a likelihood: it can be observed, not used as a latent site"),
    }
}

// ------------------------------------------------------- BernoulliLogitGlm ---

/// Logistic regression likelihood: `y_i ~ Bernoulli(logit = alpha + x_i · beta)`.
///
/// `x` is the row-major `n × d` design matrix. One tape node for the whole
/// regression.
#[derive(Clone, Copy, Debug)]
pub struct BernoulliLogitGlm<'a, R>(Linear<'a, R>);

impl<'a, R: Real> BernoulliLogitGlm<'a, R> {
    /// Logistic regression of `x.len() / d` rows on `d` covariates with
    /// intercept `alpha` and coefficients `beta`.
    pub fn new(x: &'a [f64], d: usize, alpha: R, beta: &'a [R]) -> Self {
        BernoulliLogitGlm(Linear::new(x, d, alpha, beta))
    }
}

impl<'a, R: Real> Distribution<R> for BernoulliLogitGlm<'a, R> {
    fn len(&self) -> usize {
        self.0.n
    }
    fn support(&self) -> Support {
        Support::Boolean
    }
    fn log_prob_value(&self, x: Value<'_, R>) -> R {
        let y = data(&x, "BernoulliLogitGlm");
        let rec = pointwise::recording::<R>();
        let (b, total) = self.0.eval(|eta, i| {
            let yi = y[i];
            if yi != 0.0 && yi != 1.0 {
                return (f64::NEG_INFINITY, 0.0);
            }
            let (sp, sg) = softplus_sigmoid_f64(eta);
            if rec {
                pointwise::push(yi * eta - sp);
            }
            (yi * eta - sp, yi - sg)
        });
        b.finish(total)
    }
    fn sample(&self, rng: &mut dyn RngCore, out: &mut [f64]) {
        for (o, e) in out.iter_mut().zip(self.0.eta_vec()) {
            let u: f64 = rng.random();
            *o = if u < sigmoid_f64(e) { 1.0 } else { 0.0 };
        }
    }
}

// ----------------------------------------------------------- PoissonLogGlm ---

/// Poisson regression likelihood: `y_i ~ Poisson(exp(alpha + x_i · beta))`.
///
/// `x` is the row-major `n × d` design matrix. One tape node for the whole
/// regression.
#[derive(Clone, Copy, Debug)]
pub struct PoissonLogGlm<'a, R>(Linear<'a, R>);

impl<'a, R: Real> PoissonLogGlm<'a, R> {
    /// Poisson regression of `x.len() / d` rows on `d` covariates with
    /// intercept `alpha` and coefficients `beta`.
    pub fn new(x: &'a [f64], d: usize, alpha: R, beta: &'a [R]) -> Self {
        PoissonLogGlm(Linear::new(x, d, alpha, beta))
    }
}

impl<'a, R: Real> Distribution<R> for PoissonLogGlm<'a, R> {
    fn len(&self) -> usize {
        self.0.n
    }
    fn support(&self) -> Support {
        Support::NonNegativeInteger
    }
    fn log_prob_value(&self, x: Value<'_, R>) -> R {
        let y = data(&x, "PoissonLogGlm");
        let rec = pointwise::recording::<R>();
        let (b, total) = self.0.eval(|eta, i| {
            let yi = y[i];
            if yi < 0.0 {
                return (f64::NEG_INFINITY, 0.0);
            }
            let rate = eta.exp();
            let lp = yi * eta - rate - ln_gamma(yi + 1.0);
            if rec {
                pointwise::push(lp);
            }
            (lp, yi - rate)
        });
        b.finish(total)
    }
    fn sample(&self, rng: &mut dyn RngCore, out: &mut [f64]) {
        for (o, e) in out.iter_mut().zip(self.0.eta_vec()) {
            let d = rand_distr::Poisson::new(e.exp()).expect("PoissonLogGlm: invalid rate");
            *o = d.sample(rng);
        }
    }
}

// ------------------------------------------------------------- NormalIdGlm ---

/// Linear regression likelihood: `y_i ~ Normal(alpha + x_i · beta, sigma)`.
///
/// `x` is the row-major `n × d` design matrix and `sigma` a shared scale. One
/// tape node for the whole regression.
#[derive(Clone, Copy, Debug)]
pub struct NormalIdGlm<'a, R> {
    lin: Linear<'a, R>,
    sigma: R,
}

impl<'a, R: Real> NormalIdGlm<'a, R> {
    /// Linear regression of `x.len() / d` rows on `d` covariates with
    /// intercept `alpha`, coefficients `beta` and noise scale `sigma`.
    pub fn new(x: &'a [f64], d: usize, alpha: R, beta: &'a [R], sigma: R) -> Self {
        NormalIdGlm {
            lin: Linear::new(x, d, alpha, beta),
            sigma,
        }
    }
}

impl<'a, R: Real> Distribution<R> for NormalIdGlm<'a, R> {
    fn len(&self) -> usize {
        self.lin.n
    }
    fn support(&self) -> Support {
        Support::Real
    }
    fn log_prob_value(&self, x: Value<'_, R>) -> R {
        let y = data(&x, "NormalIdGlm");
        let s = self.sigma.value();
        let inv_var = 1.0 / (s * s);
        let mut ss = 0.0; // sum of squared residuals
        let rec = pointwise::recording::<R>();
        let (mut b, quad) = self.lin.eval(|eta, i| {
            let r = y[i] - eta;
            ss += r * r;
            if rec {
                pointwise::push(-0.5 * r * r * inv_var - s.ln() - 0.5 * (2.0 * std::f64::consts::PI).ln());
            }
            (-0.5 * r * r * inv_var, r * inv_var)
        });
        let n = self.lin.n as f64;
        // d/d sigma of  -n log sigma - ss / (2 sigma^2)
        b.add(self.sigma, -n / s + ss / (s * s * s));
        b.finish(quad - n * s.ln() - 0.5 * n * (2.0 * std::f64::consts::PI).ln())
    }
    fn sample(&self, rng: &mut dyn RngCore, out: &mut [f64]) {
        let s = self.sigma.value();
        for (o, e) in out.iter_mut().zip(self.lin.eta_vec()) {
            let z: f64 = rand_distr::StandardNormal.sample(rng);
            *o = e + s * z;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ad::{self, finite_diff, matvec_const, Var};
    use crate::dist::{Bernoulli, Normal, Poisson};

    fn design() -> (Vec<f64>, usize, usize) {
        let (n, d) = (7, 3);
        let x: Vec<f64> = (0..n * d).map(|i| ((i * 37 % 11) as f64 - 5.0) / 4.0).collect();
        (x, n, d)
    }

    /// value and gradient of `f` at `p` on the tape
    fn grad(f: impl Fn(&[Var]) -> Var, p: &[f64]) -> (f64, Vec<f64>) {
        ad::reset();
        let v = Var::leaves(p);
        let out = f(&v);
        (out.value(), ad::gradient(out, &v))
    }

    fn check(
        glm: impl Fn(&[Var]) -> Var,
        reference: impl Fn(&[Var]) -> Var,
        glm_f64: impl Fn(&[f64]) -> f64,
        p: &[f64],
    ) {
        let (v, g) = grad(&glm, p);
        let (v_ref, g_ref) = grad(&reference, p);
        assert!((v - v_ref).abs() < 1e-10, "value {v} vs {v_ref}");
        for (a, b) in g.iter().zip(&g_ref) {
            assert!((a - b).abs() < 1e-9, "gradient {g:?} vs {g_ref:?}");
        }
        assert!((glm_f64(p) - v).abs() < 1e-10);
        let fd = finite_diff(&glm_f64, p, 1e-6);
        for (a, b) in g.iter().zip(&fd) {
            assert!(
                (a - b).abs() < 1e-5,
                "gradient {g:?} vs finite differences {fd:?}"
            );
        }
    }

    #[test]
    fn bernoulli_logit_glm_matches_unfused() {
        let (x, n, d) = design();
        let y = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
        check(
            |p| BernoulliLogitGlm::new(&x, d, p[0], &p[1..]).log_prob_data(&y),
            |p| {
                let eta: Vec<Var> = matvec_const(&x, n, d, &p[1..])
                    .iter()
                    .map(|e| *e + p[0])
                    .collect();
                Bernoulli::logits(&eta).log_prob_data(&y)
            },
            |p| BernoulliLogitGlm::new(&x, d, p[0], &p[1..]).log_prob_data(&y),
            &[0.3, -0.5, 0.8, 0.1],
        );
    }

    #[test]
    fn poisson_log_glm_matches_unfused() {
        let (x, n, d) = design();
        let y = [0.0, 2.0, 1.0, 4.0, 0.0, 3.0, 1.0];
        check(
            |p| PoissonLogGlm::new(&x, d, p[0], &p[1..]).log_prob_data(&y),
            |p| {
                let rate: Vec<Var> = matvec_const(&x, n, d, &p[1..])
                    .iter()
                    .map(|e| (*e + p[0]).exp())
                    .collect();
                Poisson::new(&rate).log_prob_data(&y)
            },
            |p| PoissonLogGlm::new(&x, d, p[0], &p[1..]).log_prob_data(&y),
            &[0.2, 0.3, -0.4, 0.25],
        );
    }

    #[test]
    fn normal_id_glm_matches_unfused() {
        let (x, n, d) = design();
        let y = [0.5, -1.0, 2.0, 0.1, 0.9, -0.3, 1.7];
        check(
            |p| NormalIdGlm::new(&x, d, p[0], &p[1..4], p[4]).log_prob_data(&y),
            |p| {
                let mean: Vec<Var> = matvec_const(&x, n, d, &p[1..4])
                    .iter()
                    .map(|e| *e + p[0])
                    .collect();
                Normal::new(&mean, p[4]).log_prob_data(&y)
            },
            |p| NormalIdGlm::new(&x, d, p[0], &p[1..4], p[4]).log_prob_data(&y),
            &[0.3, -0.5, 0.8, 0.1, 1.3],
        );
    }

    #[test]
    #[should_panic(expected = "likelihood")]
    fn glm_cannot_be_latent() {
        let (x, _, d) = design();
        let beta = [0.1, 0.2, 0.3];
        let _ = BernoulliLogitGlm::new(&x, d, 0.0, &beta).log_prob(&[0.0; 7]);
    }
}
