//! The probabilistic-programming layer: models as generative programs, run
//! under interchangeable *handlers*.
//!
//! A model is any type implementing [`Model`]: a struct holding the data plus a
//! generic `run` method that describes the generative process by calling
//! [`Handler::sample`], [`Handler::observe`], [`Handler::factor`] and
//! [`Handler::deterministic`]. The handler decides what those calls *do*:
//!
//! * [`Tracer`] draws latent values from their priors (or replays supplied
//!   values) and records every site — used for initialization and prediction.
//! * [`LogDensity`] reads latent values from a flat unconstrained vector,
//!   applies the constraining transforms, and accumulates the log joint density
//!   plus log-Jacobian — this is what inference differentiates.
//! * [`Postprocess`] maps unconstrained samples back to constrained,
//!   named values and evaluates deterministic sites.
//!
//! Because `run` is generic over the scalar type [`Real`], the same model code
//! is evaluated with `f64` for plain evaluation and with [`Var`](crate::ad::Var)
//! for gradients. Inference algorithms never see models directly; they see a
//! [`Potential`](crate::infer::Potential), which is what decouples the two.
//!
//! ```
//! use pyroxide::prelude::*;
//!
//! struct EightSchools { y: Vec<f64>, sigma: Vec<f64> }
//!
//! impl Model for EightSchools {
//!     fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
//!         let mu = h.sample("mu", Normal::new(0.0, 5.0));
//!         let tau = h.sample("tau", HalfCauchy::new(5.0));
//!         let theta = h.sample_vec("theta", Normal::new(mu, tau).expand(8));
//!         h.observe("y", Normal::new(&theta, &self.sigma), &self.y);
//!     }
//! }
//! ```

use std::collections::HashMap;

use rand::RngCore;

use crate::ad::Real;
use crate::dist::{Distribution, Support};

pub mod loglik;
pub mod predictive;
pub mod transform;

pub use loglik::log_likelihood;
pub use predictive::Predictive;

/// The interface a model program uses to declare random variables.
///
/// All methods take the distribution by value; distributions are small structs
/// that borrow their parameters.
pub trait Handler<R: Real> {
    /// Declare a latent random variable and return its (constrained) value(s).
    fn sample_vec<D: Distribution<R>>(&mut self, name: &str, dist: D) -> Vec<R>;

    /// Declare a scalar latent random variable.
    fn sample<D: Distribution<R>>(&mut self, name: &str, dist: D) -> R {
        let v = self.sample_vec(name, dist);
        assert_eq!(v.len(), 1, "site '{name}' is not scalar; use sample_vec");
        v[0]
    }

    /// Condition on observed data. `value` has length `dist.len()`.
    fn observe<D: Distribution<R>>(&mut self, name: &str, dist: D, value: &[f64]);

    /// Add an arbitrary term to the log joint density.
    fn factor(&mut self, name: &str, log_factor: R);

    /// Record a derived quantity so it appears in the posterior samples.
    fn deterministic(&mut self, name: &str, value: &[R]);

    /// Declare a learnable parameter (variational guides). `init` is the
    /// initial value in constrained space; `support` selects the constraining
    /// transform applied to the underlying unconstrained parameter. Returns
    /// the current (constrained) value. Handlers that do not hold parameters
    /// return `init`.
    fn param(&mut self, _name: &str, init: &[f64], _support: Support) -> Vec<R> {
        init.iter().map(|v| R::constant(*v)).collect()
    }

    /// Multiply the log density of every site declared until the matching
    /// [`pop_scale`](Self::pop_scale) by `scale` (minibatch upweighting; nested
    /// scales multiply).
    fn push_scale(&mut self, _scale: f64) {}
    /// End the innermost [`push_scale`](Self::push_scale) region.
    fn pop_scale(&mut self) {}

    /// Declare a latent site whose value and log density are supplied
    /// directly (numpyro's `Delta(value, log_density)` idiom, used by guides
    /// that draw several sites jointly). Returns `value`.
    fn sample_given(&mut self, _name: &str, value: Vec<R>, _log_prob: R) -> Vec<R> {
        value
    }

    /// An auxiliary (reparameterized) random draw that is *not* a site.
    /// Available in sampling handlers only.
    fn draw<D: Distribution<R>>(&mut self, _dist: D) -> Vec<R> {
        panic!("this handler cannot draw random values")
    }

    /// Declare `n` conditionally independent discrete latent variables
    /// `z_i ~ dist` and sum them out of the joint density.
    ///
    /// `dist` is the prior of one element (length 1, finite support) and
    /// `log_lik(i, k)` returns the log density of everything that depends on
    /// `z_i` when `z_i = k`. The site contributes
    /// `sum_i log sum_k p(z_i = k) exp(log_lik(i, k))` to the log joint, at a
    /// cost of `n * K` evaluations, so gradient-based inference sees only
    /// continuous parameters. Posterior draws of `z` are recovered when
    /// samples are postprocessed, so the site appears in
    /// [`Samples`](crate::infer::Samples) like any other.
    ///
    /// This is the counterpart of numpyro's enumeration inside a plate. Use a
    /// plain discrete [`sample`](Self::sample) site when the variable is
    /// global or changes the model's control flow.
    ///
    /// ```
    /// use pyroxide::prelude::*;
    ///
    /// struct Mixture { y: Vec<f64> }
    ///
    /// impl Model for Mixture {
    ///     fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
    ///         let w = h.sample_vec("w", Dirichlet::new(&[1.0, 1.0][..]));
    ///         let mu = h.sample_vec("mu", Ordered::new(Normal::new(0.0, 5.0).expand(2), 2));
    ///         h.marginalize("z", Categorical::new(&w), self.y.len(), |i, k| {
    ///             Normal::new(mu[k], 1.0).log_prob_data(&self.y[i..i + 1])
    ///         });
    ///     }
    /// }
    /// ```
    fn marginalize<D: Distribution<R>, F: FnMut(usize, usize) -> R>(
        &mut self,
        name: &str,
        dist: D,
        n: usize,
        log_lik: F,
    ) {
        let total = marginal_log_lik(name, &dist, n, log_lik);
        self.factor(name, total);
    }

    /// Add `n` conditionally independent terms to the log joint density:
    /// `sum_i log_factor(i)`, typically the log-likelihood of datum `i`.
    ///
    /// For most handlers this is the same as a [`factor`](Self::factor) of
    /// the sum. Declaring the terms separately lets inference treat them
    /// individually: [`HmcEcs`](crate::infer::HmcEcs) evaluates only a
    /// subsample of them per step, and
    /// [`log_likelihood`] reports them
    /// pointwise.
    ///
    /// ```
    /// use pyroxide::prelude::*;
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
    /// ```
    fn plate_factor<F: FnMut(usize) -> R>(&mut self, name: &str, n: usize, log_factor: F) {
        let total: R = (0..n).map(log_factor).sum();
        self.factor(name, total);
    }
}

/// The values `lo..lo + k` a discrete site with this support can take.
/// Panics if the support is unbounded or not discrete.
pub(crate) fn enumerable_support(name: &str, support: Support) -> (i64, usize) {
    match support {
        Support::Boolean => (0, 2),
        Support::IntegerInterval(lo, hi) => (lo, (hi - lo + 1) as usize),
        Support::NonNegativeInteger => panic!(
            "latent site '{name}' has unbounded discrete support and cannot be enumerated; \
             truncate it or marginalize it by hand"
        ),
        _ => panic!("site '{name}' is not discrete"),
    }
}

/// Prior log-probabilities of each value of a one-element discrete distribution.
fn enum_prior<R: Real, D: Distribution<R>>(name: &str, dist: &D) -> (usize, Vec<R>) {
    assert_eq!(
        dist.len(),
        1,
        "marginalize site '{name}': the distribution describes one element (do not expand it)"
    );
    let (lo, k) = enumerable_support(name, dist.support());
    assert!(lo >= 0, "marginalize site '{name}': support must be non-negative");
    let prior = (0..k)
        .map(|j| dist.log_prob_data(&[(lo as usize + j) as f64]))
        .collect();
    (lo as usize, prior)
}

/// `sum_i log sum_k p(k) exp(log_lik(i, k))`: the marginal log-likelihood of
/// `n` conditionally independent discrete variables (see [`Handler::marginalize`]).
pub fn marginal_log_lik<R: Real, D: Distribution<R>, F: FnMut(usize, usize) -> R>(
    name: &str,
    dist: &D,
    n: usize,
    mut log_lik: F,
) -> R {
    let (lo, prior) = enum_prior(name, dist);
    let mut terms = Vec::with_capacity(prior.len());
    let mut total = R::zero();
    for i in 0..n {
        terms.clear();
        for (j, p) in prior.iter().enumerate() {
            terms.push(*p + log_lik(i, lo + j));
        }
        total += crate::ad::logsumexp(&terms);
    }
    total
}

/// Draw an index from unnormalized log-weights.
pub fn sample_log_weights(log_w: &[f64], rng: &mut dyn RngCore) -> usize {
    let m = log_w.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let total: f64 = log_w.iter().map(|l| (l - m).exp()).sum();
    let mut u = rand::Rng::random::<f64>(rng) * total;
    for (j, l) in log_w.iter().enumerate() {
        u -= (l - m).exp();
        if u <= 0.0 {
            return j;
        }
    }
    log_w.len() - 1
}

/// Static description of one learnable parameter (see [`Handler::param`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ParamInfo {
    /// Parameter name, unique within the guide.
    pub name: String,
    /// Number of constrained scalars.
    pub len: usize,
    /// Support whose constraining transform maps the unconstrained values.
    pub support: Support,
    /// Number of unconstrained scalars.
    pub unconstrained_len: usize,
    /// Offset into the flat unconstrained parameter vector.
    pub offset: usize,
    /// Initial value in constrained space.
    pub init: Vec<f64>,
}

/// The layout of a guide's parameters in a flat unconstrained vector.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParamLayout {
    /// Every declared parameter, in program order.
    pub params: Vec<ParamInfo>,
    /// Total length of the flat unconstrained parameter vector.
    pub dim: usize,
}

impl ParamLayout {
    /// Look up a parameter by name.
    pub fn param(&self, name: &str) -> Option<&ParamInfo> {
        self.params.iter().find(|p| p.name == name)
    }

    /// Flat unconstrained vector holding the initial values.
    pub fn initial_vector(&self) -> Vec<f64> {
        let mut z = vec![0.0; self.dim];
        for p in &self.params {
            let u = transform::to_unconstrained(p.support, p.len, &p.init);
            z[p.offset..p.offset + p.unconstrained_len].copy_from_slice(&u);
        }
        z
    }

    /// Named constrained values from a flat unconstrained vector.
    pub fn constrain(&self, theta: &[f64]) -> HashMap<String, Vec<f64>> {
        self.params
            .iter()
            .map(|p| {
                let mut out = Vec::with_capacity(p.len);
                transform::to_constrained::<f64>(
                    p.support,
                    p.len,
                    &theta[p.offset..p.offset + p.unconstrained_len],
                    &mut out,
                );
                (p.name.clone(), out)
            })
            .collect()
    }
}

/// A generative model. Implement this for a struct holding your data.
pub trait Model: Send + Sync {
    /// Run the generative program, declaring every random choice through `handler`.
    ///
    /// This is called under several handlers (layout discovery, log density,
    /// tracing) and many times per sample, so it must declare the same sites,
    /// with the same lengths, in the same order on every call: the structure may
    /// depend on the data but not on latent values. All randomness goes
    /// through the handler.
    fn run<R: Real, H: Handler<R>>(&self, handler: &mut H);
}

/// Static description of one latent site, discovered by running the model.
#[derive(Clone, Debug, PartialEq)]
pub struct SiteInfo {
    /// Site name, unique within the model.
    pub name: String,
    /// Number of constrained scalars.
    pub len: usize,
    /// Size of one event (1 for univariate sites).
    pub event_len: usize,
    /// Support whose constraining transform maps the unconstrained values.
    pub support: Support,
    /// Number of unconstrained scalars.
    pub unconstrained_len: usize,
    /// Offset into the flat unconstrained vector.
    pub offset: usize,
}

/// Static description of one discrete latent site.
#[derive(Clone, Debug, PartialEq)]
pub struct DiscreteSiteInfo {
    /// Site name, unique within the model.
    pub name: String,
    /// Number of elements.
    pub len: usize,
    /// Smallest value an element can take.
    pub lo: i64,
    /// Number of values an element can take (`lo..lo + cardinality`).
    pub cardinality: usize,
    /// Offset into the flat vector of discrete values.
    pub offset: usize,
}

/// The layout of a model's latent sites in the flat unconstrained vector.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SiteLayout {
    /// Every latent site, in program order.
    pub sites: Vec<SiteInfo>,
    /// Names of deterministic sites, in program order.
    pub deterministic: Vec<String>,
    /// Total length of the flat unconstrained vector.
    pub dim: usize,
    /// Learnable parameters declared with [`Handler::param`] (guides).
    pub params: ParamLayout,
    /// Discrete latent sites, in program order. Their values live in a
    /// separate flat vector of length [`discrete_dim`](Self::discrete_dim).
    pub discrete: Vec<DiscreteSiteInfo>,
    /// Total number of discrete latent elements.
    pub discrete_dim: usize,
    /// Whether the model has [`Handler::marginalize`] sites.
    pub has_marginalized: bool,
}

impl SiteLayout {
    /// Discover the layout by running the model once (with all unconstrained
    /// values at zero).
    pub fn discover<M: Model>(model: &M) -> SiteLayout {
        let mut h = LayoutDiscovery::default();
        model.run(&mut h);
        SiteLayout {
            sites: h.sites,
            deterministic: h.deterministic,
            dim: h.dim,
            params: h.params,
            discrete: h.discrete,
            discrete_dim: h.discrete_dim,
            has_marginalized: h.has_marginalized,
        }
    }

    /// Number of joint assignments of the discrete latent sites (1 if there
    /// are none); `None` on overflow.
    pub fn num_assignments(&self) -> Option<usize> {
        self.discrete.iter().try_fold(1usize, |acc, s| {
            (0..s.len).try_fold(acc, |a, _| a.checked_mul(s.cardinality))
        })
    }

    /// Write joint assignment number `idx` (mixed radix, first element fastest)
    /// into `out`, which has length `discrete_dim`.
    pub fn assignment(&self, mut idx: usize, out: &mut [f64]) {
        for s in &self.discrete {
            for o in &mut out[s.offset..s.offset + s.len] {
                *o = (s.lo + (idx % s.cardinality) as i64) as f64;
                idx /= s.cardinality;
            }
        }
    }

    /// Cardinality and lowest value of every discrete element, flattened.
    pub fn discrete_elements(&self) -> Vec<(i64, usize)> {
        self.discrete
            .iter()
            .flat_map(|s| std::iter::repeat_n((s.lo, s.cardinality), s.len))
            .collect()
    }

    /// Look up a latent site by name.
    pub fn site(&self, name: &str) -> Option<&SiteInfo> {
        self.sites.iter().find(|s| s.name == name)
    }

    /// Map named constrained values to the flat unconstrained vector.
    /// Sites missing from `values` are filled with `default` (unconstrained).
    pub fn unconstrain(&self, values: &HashMap<String, Vec<f64>>, default: &[f64]) -> Vec<f64> {
        let mut z = default.to_vec();
        for s in &self.sites {
            if let Some(v) = values.get(&s.name) {
                assert_eq!(
                    v.len(),
                    s.len,
                    "site '{}' has length {}, expected {}",
                    s.name,
                    v.len(),
                    s.len
                );
                let u = transform::to_unconstrained(s.support, s.event_len, v);
                z[s.offset..s.offset + s.unconstrained_len].copy_from_slice(&u);
            }
        }
        z
    }

    /// Map a flat unconstrained vector to named constrained values.
    pub fn constrain(&self, z: &[f64]) -> Vec<(String, Vec<f64>)> {
        self.sites
            .iter()
            .map(|s| {
                let mut out = Vec::with_capacity(s.len);
                transform::to_constrained::<f64>(
                    s.support,
                    s.event_len,
                    &z[s.offset..s.offset + s.unconstrained_len],
                    &mut out,
                );
                (s.name.clone(), out)
            })
            .collect()
    }
}

#[derive(Default)]
struct LayoutDiscovery {
    sites: Vec<SiteInfo>,
    deterministic: Vec<String>,
    dim: usize,
    params: ParamLayout,
    discrete: Vec<DiscreteSiteInfo>,
    discrete_dim: usize,
    has_marginalized: bool,
    names: Vec<String>,
}

impl Handler<f64> for LayoutDiscovery {
    fn sample_vec<D: Distribution<f64>>(&mut self, name: &str, dist: D) -> Vec<f64> {
        assert!(
            !self.sites.iter().any(|s| s.name == name),
            "duplicate sample site '{name}'"
        );
        assert!(
            !self.discrete.iter().any(|s| s.name == name) && !self.names.iter().any(|n| n == name),
            "duplicate sample site '{name}'"
        );
        let support = dist.support();
        let len = dist.len();
        if support.is_discrete() {
            let (lo, cardinality) = enumerable_support(name, support);
            self.discrete.push(DiscreteSiteInfo {
                name: name.to_string(),
                len,
                lo,
                cardinality,
                offset: self.discrete_dim,
            });
            self.discrete_dim += len;
            return vec![lo as f64; len];
        }
        let event_len = dist.event_len();
        let ulen = transform::unconstrained_len(support, len, event_len);
        let zeros = vec![0.0; ulen];
        let mut out = Vec::with_capacity(len);
        transform::to_constrained::<f64>(support, event_len, &zeros, &mut out);
        self.sites.push(SiteInfo {
            name: name.to_string(),
            len,
            event_len,
            support,
            unconstrained_len: ulen,
            offset: self.dim,
        });
        self.dim += ulen;
        out
    }
    fn observe<D: Distribution<f64>>(&mut self, name: &str, dist: D, value: &[f64]) {
        assert_eq!(
            value.len(),
            dist.len(),
            "observed site '{name}': value length {} != distribution length {}",
            value.len(),
            dist.len()
        );
    }
    fn factor(&mut self, _name: &str, _log_factor: f64) {}
    fn deterministic(&mut self, name: &str, _value: &[f64]) {
        self.deterministic.push(name.to_string());
    }
    fn marginalize<D: Distribution<f64>, F: FnMut(usize, usize) -> f64>(
        &mut self,
        name: &str,
        dist: D,
        _n: usize,
        _log_lik: F,
    ) {
        assert!(
            !self.sites.iter().any(|s| s.name == name)
                && !self.discrete.iter().any(|s| s.name == name)
                && !self.names.iter().any(|n| n == name),
            "duplicate sample site '{name}'"
        );
        enum_prior(name, &dist);
        self.names.push(name.to_string());
        self.has_marginalized = true;
    }
    fn param(&mut self, name: &str, init: &[f64], support: Support) -> Vec<f64> {
        assert!(self.params.param(name).is_none(), "duplicate param site '{name}'");
        let event_len = match support {
            Support::Simplex | Support::CorrCholesky | Support::LowerCholesky => init.len(),
            _ => 1,
        };
        let ulen = transform::unconstrained_len(support, init.len(), event_len);
        self.params.params.push(ParamInfo {
            name: name.to_string(),
            len: init.len(),
            support,
            unconstrained_len: ulen,
            offset: self.params.dim,
            init: init.to_vec(),
        });
        self.params.dim += ulen;
        init.to_vec()
    }
    fn sample_given(&mut self, name: &str, value: Vec<f64>, _log_prob: f64) -> Vec<f64> {
        assert!(
            !self.sites.iter().any(|s| s.name == name),
            "duplicate sample site '{name}'"
        );
        self.sites.push(SiteInfo {
            name: name.to_string(),
            len: value.len(),
            event_len: 1,
            support: Support::Real,
            unconstrained_len: value.len(),
            offset: self.dim,
        });
        self.dim += value.len();
        value
    }
    fn draw<D: Distribution<f64>>(&mut self, dist: D) -> Vec<f64> {
        // layout discovery has no RNG: use the transform of zeros as a stand-in
        let mut out = Vec::with_capacity(dist.len());
        let zeros = vec![0.0; transform::unconstrained_len(dist.support(), dist.len(), dist.event_len())];
        transform::to_constrained::<f64>(dist.support(), dist.event_len(), &zeros, &mut out);
        out
    }
}

/// Computes the log joint density (plus log-Jacobian) of a model at a point in
/// unconstrained space. This is the handler inference differentiates.
pub struct LogDensity<'a, R: Real> {
    z: &'a [R],
    layout: &'a SiteLayout,
    site_idx: usize,
    discrete: &'a [f64],
    discrete_idx: usize,
    /// Accumulated log joint density.
    pub log_prob: R,
    scratch: Vec<R>,
    scale: f64,
    scale_stack: Vec<f64>,
}

impl<'a, R: Real> LogDensity<'a, R> {
    /// Evaluate at unconstrained `z`, which must have length `layout.dim`.
    pub fn new(z: &'a [R], layout: &'a SiteLayout) -> Self {
        assert_eq!(z.len(), layout.dim, "unconstrained vector has wrong length");
        LogDensity {
            z,
            layout,
            site_idx: 0,
            discrete: &[],
            discrete_idx: 0,
            log_prob: R::zero(),
            scratch: Vec::new(),
            scale: 1.0,
            scale_stack: Vec::new(),
        }
    }

    /// Fix the discrete latent sites at `values` (length
    /// `layout.discrete_dim`, in layout order).
    pub fn with_discrete(mut self, values: &'a [f64]) -> Self {
        assert_eq!(
            values.len(),
            self.layout.discrete_dim,
            "discrete value vector has wrong length"
        );
        self.discrete = values;
        self
    }

    /// Evaluate the log joint density of `model` at `z` with the discrete
    /// latent sites fixed at `discrete`.
    pub fn eval_with<M: Model>(model: &M, z: &'a [R], discrete: &'a [f64], layout: &'a SiteLayout) -> R {
        let mut h = LogDensity::new(z, layout).with_discrete(discrete);
        model.run(&mut h);
        h.log_prob
    }

    /// Evaluate the log joint density of `model` at `z`.
    pub fn eval<M: Model>(model: &M, z: &'a [R], layout: &'a SiteLayout) -> R {
        let mut h = LogDensity::new(z, layout);
        model.run(&mut h);
        h.log_prob
    }
}

impl<'a, R: Real> Handler<R> for LogDensity<'a, R> {
    #[inline]
    fn sample_vec<D: Distribution<R>>(&mut self, name: &str, dist: D) -> Vec<R> {
        if dist.support().is_discrete() {
            let info = &self.layout.discrete[self.discrete_idx];
            debug_assert_eq!(info.name, name, "site order changed between model executions");
            assert_eq!(
                self.discrete.len(),
                self.layout.discrete_dim,
                "model has discrete latent sites but no values were supplied for them"
            );
            self.discrete_idx += 1;
            let v = &self.discrete[info.offset..info.offset + info.len];
            let term = dist.log_prob_data(v);
            self.log_prob += if self.scale == 1.0 {
                term
            } else {
                term * self.scale
            };
            return v.iter().map(|x| R::constant(*x)).collect();
        }
        let info = &self.layout.sites[self.site_idx];
        debug_assert_eq!(info.name, name, "site order changed between model executions");
        debug_assert_eq!(
            info.len,
            dist.len(),
            "site '{name}' changed size between executions"
        );
        self.site_idx += 1;
        let u = &self.z[info.offset..info.offset + info.unconstrained_len];
        let mut x = std::mem::take(&mut self.scratch);
        x.clear();
        let logdet = transform::to_constrained(info.support, info.event_len, u, &mut x);
        let term = dist.log_prob(&x) + logdet;
        self.log_prob += if self.scale == 1.0 {
            term
        } else {
            term * self.scale
        };
        // hand back an owned vector; keep the scratch allocation for reuse
        let out = x.clone();
        self.scratch = x;
        out
    }
    #[inline]
    fn observe<D: Distribution<R>>(&mut self, _name: &str, dist: D, value: &[f64]) {
        let term = dist.log_prob_data(value);
        self.log_prob += if self.scale == 1.0 {
            term
        } else {
            term * self.scale
        };
    }
    #[inline]
    fn factor(&mut self, _name: &str, log_factor: R) {
        self.log_prob += if self.scale == 1.0 {
            log_factor
        } else {
            log_factor * self.scale
        };
    }
    #[inline]
    fn deterministic(&mut self, _name: &str, _value: &[R]) {}
    fn push_scale(&mut self, scale: f64) {
        self.scale_stack.push(self.scale);
        self.scale *= scale;
    }
    fn pop_scale(&mut self) {
        self.scale = self.scale_stack.pop().expect("pop_scale without push_scale");
    }
    fn sample_given(&mut self, name: &str, value: Vec<R>, log_prob: R) -> Vec<R> {
        let info = &self.layout.sites[self.site_idx];
        debug_assert_eq!(info.name, name);
        self.site_idx += 1;
        // the value is fixed by the caller; the unconstrained coordinates are unused
        self.log_prob += if self.scale == 1.0 {
            log_prob
        } else {
            log_prob * self.scale
        };
        value
    }
}

/// Replays given latent values through a model and accumulates `log p(x, z)`
/// (with scaling). This is the model side of the ELBO: the guide supplies the
/// values, the model supplies the joint density.
pub struct Replay<'a, R: Real> {
    values: &'a [(String, Vec<R>)],
    /// Accumulated log joint density of the model at the replayed values.
    pub log_prob: R,
    scale: f64,
    scale_stack: Vec<f64>,
}

impl<'a, R: Real> Replay<'a, R> {
    /// Replay the given `(site name, constrained value)` pairs.
    pub fn new(values: &'a [(String, Vec<R>)]) -> Self {
        Replay {
            values,
            log_prob: R::zero(),
            scale: 1.0,
            scale_stack: Vec::new(),
        }
    }

    fn lookup(&self, name: &str) -> &'a [R] {
        &self
            .values
            .iter()
            .find(|(n, _)| n == name)
            .unwrap_or_else(|| panic!("the guide did not provide a value for model site '{name}'"))
            .1
    }

    #[inline]
    fn add(&mut self, term: R) {
        self.log_prob += if self.scale == 1.0 {
            term
        } else {
            term * self.scale
        };
    }
}

impl<'a, R: Real> Handler<R> for Replay<'a, R> {
    fn sample_vec<D: Distribution<R>>(&mut self, name: &str, dist: D) -> Vec<R> {
        let v = self.lookup(name);
        assert_eq!(
            v.len(),
            dist.len(),
            "guide value for '{name}' has the wrong length"
        );
        let lp = dist.log_prob(v);
        self.add(lp);
        v.to_vec()
    }
    fn observe<D: Distribution<R>>(&mut self, _name: &str, dist: D, value: &[f64]) {
        let lp = dist.log_prob_data(value);
        self.add(lp);
    }
    fn factor(&mut self, _name: &str, log_factor: R) {
        self.add(log_factor);
    }
    fn deterministic(&mut self, _name: &str, _value: &[R]) {}
    fn push_scale(&mut self, scale: f64) {
        self.scale_stack.push(self.scale);
        self.scale *= scale;
    }
    fn pop_scale(&mut self) {
        self.scale = self.scale_stack.pop().expect("pop_scale without push_scale");
    }
    fn sample_given(&mut self, name: &str, _value: Vec<R>, log_prob: R) -> Vec<R> {
        self.add(log_prob);
        self.lookup(name).to_vec()
    }
}

/// What kind of site a [`Trace`] entry is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiteKind {
    /// A random variable drawn from (or replayed into) its distribution.
    Latent,
    /// A site conditioned on data with [`Handler::observe`].
    Observed,
    /// A derived value recorded with [`Handler::deterministic`].
    Deterministic,
    /// An extra log-density term added with [`Handler::factor`].
    Factor,
}

/// One recorded site.
#[derive(Clone, Debug)]
pub struct TraceSite {
    /// Site name.
    pub name: String,
    /// What kind of site this is.
    pub kind: SiteKind,
    /// Value in constrained space (empty for factors).
    pub value: Vec<f64>,
    /// Log density contribution, including any active [`Handler::push_scale`].
    pub log_prob: f64,
    /// Support of the site's distribution (`None` for deterministic and factor sites).
    pub support: Option<Support>,
    /// Size of one event (1 for univariate sites).
    pub event_len: usize,
}

/// An execution trace: every site in program order.
#[derive(Clone, Debug, Default)]
pub struct Trace {
    /// Sites in the order the model declared them.
    pub sites: Vec<TraceSite>,
}

impl Trace {
    /// First site with this name.
    pub fn get(&self, name: &str) -> Option<&TraceSite> {
        self.sites.iter().find(|s| s.name == name)
    }
    /// Sum of log probabilities of all latent and observed sites and factors.
    pub fn log_joint(&self) -> f64 {
        self.sites.iter().map(|s| s.log_prob).sum()
    }
    /// Latent site values as a map (constrained space).
    pub fn latent_values(&self) -> HashMap<String, Vec<f64>> {
        self.sites
            .iter()
            .filter(|s| s.kind == SiteKind::Latent)
            .map(|s| (s.name.clone(), s.value.clone()))
            .collect()
    }
}

/// Runs a model forward with `f64`, drawing latent sites from their priors
/// unless a value is supplied in `values`, and records a [`Trace`].
pub struct Tracer<'a> {
    rng: &'a mut dyn RngCore,
    values: Option<&'a HashMap<String, Vec<f64>>>,
    /// Sample observed sites instead of conditioning on the given data.
    predictive: bool,
    /// Learned parameter values (constrained) returned by `param`.
    params: Option<&'a HashMap<String, Vec<f64>>>,
    scale: f64,
    scale_stack: Vec<f64>,
    /// The trace recorded so far.
    pub trace: Trace,
}

impl<'a> Tracer<'a> {
    /// Sample every latent site from its prior.
    pub fn new(rng: &'a mut dyn RngCore) -> Self {
        Tracer {
            rng,
            values: None,
            predictive: false,
            params: None,
            scale: 1.0,
            scale_stack: Vec::new(),
            trace: Trace::default(),
        }
    }

    /// Use learned parameter values (constrained, by name) for `param` sites;
    /// used to sample from a fitted guide.
    pub fn with_params(mut self, params: &'a HashMap<String, Vec<f64>>) -> Self {
        self.params = Some(params);
        self
    }

    /// Predictive mode: latent sites are replayed from `values` (or drawn from
    /// the prior) and observed sites are *sampled* from their distributions.
    pub fn predictive(rng: &'a mut dyn RngCore, values: &'a HashMap<String, Vec<f64>>) -> Self {
        Tracer {
            rng,
            values: Some(values),
            predictive: true,
            params: None,
            scale: 1.0,
            scale_stack: Vec::new(),
            trace: Trace::default(),
        }
    }

    /// Replay the given latent values (sampling any site not present).
    pub fn with_values(rng: &'a mut dyn RngCore, values: &'a HashMap<String, Vec<f64>>) -> Self {
        Tracer {
            rng,
            values: Some(values),
            predictive: false,
            params: None,
            scale: 1.0,
            scale_stack: Vec::new(),
            trace: Trace::default(),
        }
    }

    /// Run `model` and return the trace.
    pub fn trace<M: Model>(mut self, model: &M) -> Trace {
        model.run(&mut self);
        self.trace
    }
}

impl<'a> Handler<f64> for Tracer<'a> {
    fn sample_vec<D: Distribution<f64>>(&mut self, name: &str, dist: D) -> Vec<f64> {
        let value = match self.values.and_then(|v| v.get(name)) {
            Some(v) => {
                assert_eq!(
                    v.len(),
                    dist.len(),
                    "replayed value for '{name}' has wrong length"
                );
                v.clone()
            }
            None => dist.sample_vec(self.rng),
        };
        let log_prob = dist.log_prob_data(&value) * self.scale;
        self.trace.sites.push(TraceSite {
            name: name.to_string(),
            kind: SiteKind::Latent,
            value: value.clone(),
            log_prob,
            support: Some(dist.support()),
            event_len: dist.event_len(),
        });
        value
    }
    fn observe<D: Distribution<f64>>(&mut self, name: &str, dist: D, value: &[f64]) {
        let value = if self.predictive {
            dist.sample_vec(self.rng)
        } else {
            value.to_vec()
        };
        let log_prob = dist.log_prob_data(&value) * self.scale;
        self.trace.sites.push(TraceSite {
            name: name.to_string(),
            kind: SiteKind::Observed,
            value,
            log_prob,
            support: Some(dist.support()),
            event_len: dist.event_len(),
        });
    }
    fn factor(&mut self, name: &str, log_factor: f64) {
        self.trace.sites.push(TraceSite {
            name: name.to_string(),
            kind: SiteKind::Factor,
            value: vec![],
            log_prob: log_factor,
            support: None,
            event_len: 1,
        });
    }
    fn deterministic(&mut self, name: &str, value: &[f64]) {
        self.trace.sites.push(TraceSite {
            name: name.to_string(),
            kind: SiteKind::Deterministic,
            value: value.to_vec(),
            log_prob: 0.0,
            support: None,
            event_len: 1,
        });
    }
    fn param(&mut self, name: &str, init: &[f64], _support: Support) -> Vec<f64> {
        match self.params.and_then(|p| p.get(name)) {
            Some(v) => v.clone(),
            None => init.to_vec(),
        }
    }
    fn push_scale(&mut self, scale: f64) {
        self.scale_stack.push(self.scale);
        self.scale *= scale;
    }
    fn pop_scale(&mut self) {
        self.scale = self.scale_stack.pop().expect("pop_scale without push_scale");
    }
    fn sample_given(&mut self, name: &str, value: Vec<f64>, log_prob: f64) -> Vec<f64> {
        let value = match self.values.and_then(|v| v.get(name)) {
            Some(v) => v.clone(),
            None => value,
        };
        self.trace.sites.push(TraceSite {
            name: name.to_string(),
            kind: SiteKind::Latent,
            value: value.clone(),
            log_prob: log_prob * self.scale,
            support: None,
            event_len: 1,
        });
        value
    }
    fn draw<D: Distribution<f64>>(&mut self, dist: D) -> Vec<f64> {
        dist.sample_vec(self.rng)
    }
    /// Draws `z` from its prior (or replays it) and records it as a latent
    /// site whose log density includes `log_lik(i, z_i)`. Data that the
    /// closure conditions on are not resampled in predictive mode.
    fn marginalize<D: Distribution<f64>, F: FnMut(usize, usize) -> f64>(
        &mut self,
        name: &str,
        dist: D,
        n: usize,
        mut log_lik: F,
    ) {
        let (lo, prior) = enum_prior(name, &dist);
        let value: Vec<f64> = match self.values.and_then(|v| v.get(name)) {
            Some(v) => {
                assert_eq!(v.len(), n, "replayed value for '{name}' has wrong length");
                v.clone()
            }
            None => (0..n).map(|_| dist.sample_vec(self.rng)[0]).collect(),
        };
        let mut log_prob = 0.0;
        for (i, v) in value.iter().enumerate() {
            let k = *v as usize;
            log_prob += prior[k - lo] + log_lik(i, k);
        }
        self.trace.sites.push(TraceSite {
            name: name.to_string(),
            kind: SiteKind::Latent,
            value,
            log_prob: log_prob * self.scale,
            support: Some(dist.support()),
            event_len: 1,
        });
    }
}

/// Runs the model forward with `f64` from an unconstrained vector, recording
/// constrained latent values and deterministic sites (observed sites are
/// skipped). Used to turn raw MCMC states into named samples.
pub struct Postprocess<'a> {
    z: &'a [f64],
    layout: &'a SiteLayout,
    site_idx: usize,
    discrete: &'a [f64],
    discrete_idx: usize,
    rng: Option<&'a mut dyn RngCore>,
    /// `(name, value)` for latent (constrained) and deterministic sites.
    pub values: Vec<(String, Vec<f64>)>,
}

impl<'a> Postprocess<'a> {
    /// Postprocess the unconstrained state `z` (length `layout.dim`).
    pub fn new(z: &'a [f64], layout: &'a SiteLayout) -> Self {
        Postprocess {
            z,
            layout,
            site_idx: 0,
            discrete: &[],
            discrete_idx: 0,
            rng: None,
            values: Vec::with_capacity(layout.sites.len() + layout.deterministic.len()),
        }
    }

    /// Values of the discrete latent sites (length `layout.discrete_dim`).
    pub fn with_discrete(mut self, values: &'a [f64]) -> Self {
        assert_eq!(values.len(), self.layout.discrete_dim);
        self.discrete = values;
        self
    }

    /// Random number generator used to draw [`Handler::marginalize`] sites
    /// from their conditional posterior.
    pub fn with_rng(mut self, rng: &'a mut dyn RngCore) -> Self {
        self.rng = Some(rng);
        self
    }

    /// Run `model` at `z` with discrete latent sites at `discrete`.
    pub fn run_with<M: Model>(
        model: &M,
        z: &'a [f64],
        discrete: &'a [f64],
        layout: &'a SiteLayout,
    ) -> Vec<(String, Vec<f64>)> {
        let mut h = Postprocess::new(z, layout).with_discrete(discrete);
        model.run(&mut h);
        h.values
    }

    /// Run `model` at `z` and return named latent (constrained) and deterministic values.
    pub fn run<M: Model>(model: &M, z: &'a [f64], layout: &'a SiteLayout) -> Vec<(String, Vec<f64>)> {
        let mut h = Postprocess::new(z, layout);
        model.run(&mut h);
        h.values
    }
}

impl<'a> Handler<f64> for Postprocess<'a> {
    fn sample_vec<D: Distribution<f64>>(&mut self, name: &str, dist: D) -> Vec<f64> {
        if dist.support().is_discrete() {
            let info = &self.layout.discrete[self.discrete_idx];
            debug_assert_eq!(info.name, name);
            assert_eq!(
                self.discrete.len(),
                self.layout.discrete_dim,
                "model has discrete latent sites but no values were supplied for them"
            );
            self.discrete_idx += 1;
            let v = self.discrete[info.offset..info.offset + info.len].to_vec();
            self.values.push((name.to_string(), v.clone()));
            return v;
        }
        let info = &self.layout.sites[self.site_idx];
        debug_assert_eq!(info.name, name);
        self.site_idx += 1;
        let u = &self.z[info.offset..info.offset + info.unconstrained_len];
        let mut x = Vec::with_capacity(info.len);
        transform::to_constrained::<f64>(info.support, info.event_len, u, &mut x);
        self.values.push((name.to_string(), x.clone()));
        x
    }
    fn observe<D: Distribution<f64>>(&mut self, _name: &str, _dist: D, _value: &[f64]) {}
    fn factor(&mut self, _name: &str, _log_factor: f64) {}
    fn deterministic(&mut self, name: &str, value: &[f64]) {
        self.values.push((name.to_string(), value.to_vec()));
    }
    fn sample_given(&mut self, name: &str, _value: Vec<f64>, _log_prob: f64) -> Vec<f64> {
        let info = &self.layout.sites[self.site_idx];
        debug_assert_eq!(info.name, name);
        self.site_idx += 1;
        let v = self.z[info.offset..info.offset + info.unconstrained_len].to_vec();
        self.values.push((name.to_string(), v.clone()));
        v
    }
    /// Draws each `z_i` from its conditional posterior given the continuous
    /// state (numpyro's `infer_discrete`).
    fn marginalize<D: Distribution<f64>, F: FnMut(usize, usize) -> f64>(
        &mut self,
        name: &str,
        dist: D,
        n: usize,
        mut log_lik: F,
    ) {
        let (lo, prior) = enum_prior(name, &dist);
        let rng = self
            .rng
            .as_deref_mut()
            .expect("postprocessing a model with marginalize sites needs a random number generator");
        let mut w = vec![0.0; prior.len()];
        let value = (0..n)
            .map(|i| {
                for (j, (w, p)) in w.iter_mut().zip(&prior).enumerate() {
                    *w = p + log_lik(i, lo + j);
                }
                (lo + sample_log_weights(&w, rng)) as f64
            })
            .collect();
        self.values.push((name.to_string(), value));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ad::{self, Var};
    use crate::dist::*;
    use rand::SeedableRng;
    use rand_xoshiro::Xoshiro256PlusPlus;

    struct EightSchools {
        y: Vec<f64>,
        sigma: Vec<f64>,
    }

    impl Model for EightSchools {
        fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
            let mu = h.sample("mu", Normal::new(0.0, 5.0));
            let tau = h.sample("tau", HalfCauchy::new(5.0));
            let theta = h.sample_vec("theta", Normal::new(mu, tau).expand(8));
            let mean: R = theta.iter().copied().sum::<R>() / 8.0;
            h.deterministic("theta_mean", &[mean]);
            h.observe("y", Normal::new(&theta, &self.sigma), &self.y);
        }
    }

    fn schools() -> EightSchools {
        EightSchools {
            y: vec![28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
            sigma: vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
        }
    }

    #[test]
    fn layout_discovery() {
        let m = schools();
        let layout = SiteLayout::discover(&m);
        assert_eq!(layout.dim, 10);
        assert_eq!(layout.sites.len(), 3);
        assert_eq!(layout.sites[1].support, Support::Positive);
        assert_eq!(layout.sites[2].offset, 2);
        assert_eq!(layout.deterministic, vec!["theta_mean".to_string()]);
    }

    #[test]
    fn log_density_matches_manual() {
        let m = schools();
        let layout = SiteLayout::discover(&m);
        let z: Vec<f64> = (0..10).map(|i| 0.1 * i as f64 - 0.3).collect();
        let lp = LogDensity::eval(&m, &z, &layout);
        // manual computation
        let mu = z[0];
        let tau = z[1].exp();
        let theta = &z[2..];
        let mut expect = Normal::<f64>::new(0.0, 5.0).log_prob_data(&[mu]);
        expect += HalfCauchy::<f64>::new(5.0).log_prob_data(&[tau]) + z[1]; // + log|d tau / d u|
        expect += Normal::<f64>::new(mu, tau).expand(8).log_prob_data(theta);
        expect += Normal::<f64>::new(&theta.to_vec(), &m.sigma).log_prob_data(&m.y);
        assert!((lp - expect).abs() < 1e-10, "{lp} vs {expect}");
    }

    #[test]
    fn log_density_gradient() {
        let m = schools();
        let layout = SiteLayout::discover(&m);
        let z: Vec<f64> = (0..10).map(|i| 0.1 * i as f64 - 0.3).collect();
        ad::reset();
        let zv = Var::leaves(&z);
        let lp = LogDensity::eval(&m, &zv, &layout);
        let g = ad::gradient(lp, &zv);
        let fd = ad::finite_diff(|z| LogDensity::eval(&m, z, &layout), &z, 1e-6);
        for (a, b) in g.iter().zip(&fd) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
        // tape stays small: 3 latent sites + observe + transforms + deterministic
        assert!(ad::tape_len() < 60, "tape has {} nodes", ad::tape_len());
    }

    #[test]
    fn tracer_and_postprocess() {
        let m = schools();
        let layout = SiteLayout::discover(&m);
        let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
        let trace = Tracer::new(&mut rng).trace(&m);
        assert_eq!(trace.sites.len(), 5);
        assert_eq!(trace.get("tau").unwrap().kind, SiteKind::Latent);
        assert!(trace.get("tau").unwrap().value[0] > 0.0);
        assert_eq!(trace.get("y").unwrap().kind, SiteKind::Observed);
        assert_eq!(trace.get("theta_mean").unwrap().kind, SiteKind::Deterministic);

        // unconstrain the traced values and check the log joint matches
        let values = trace.latent_values();
        let z = layout.unconstrain(&values, &vec![0.0; layout.dim]);
        let lp = LogDensity::eval(&m, &z, &layout);
        let logdet = z[1]; // tau = exp(u)
        assert!((lp - logdet - trace.log_joint()).abs() < 1e-9);

        // postprocess reproduces constrained values and deterministic sites
        let post = Postprocess::run(&m, &z, &layout);
        assert_eq!(post.len(), 4);
        let (n, tau) = &post[1];
        assert_eq!(n, "tau");
        assert!((tau[0] - values["tau"][0]).abs() < 1e-12);
        let theta_mean = &post[3].1[0];
        let expect: f64 = values["theta"].iter().sum::<f64>() / 8.0;
        assert!((theta_mean - expect).abs() < 1e-12);

        // replaying values reproduces them
        let trace2 = Tracer::with_values(&mut rng, &values).trace(&m);
        assert_eq!(trace2.get("theta").unwrap().value, values["theta"]);
    }

    struct SimplexModel;
    impl Model for SimplexModel {
        fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
            let p = h.sample_vec("p", Dirichlet::new(&[1.0, 1.0, 1.0][..]));
            h.observe("obs", Categorical::new(&p).expand(3), &[0.0, 1.0, 1.0]);
        }
    }

    #[test]
    fn simplex_site_layout_and_gradient() {
        let layout = SiteLayout::discover(&SimplexModel);
        assert_eq!(layout.dim, 2);
        assert_eq!(layout.sites[0].len, 3);
        let z = [0.4, -0.2];
        ad::reset();
        let zv = Var::leaves(&z);
        let lp = LogDensity::eval(&SimplexModel, &zv, &layout);
        let g = ad::gradient(lp, &zv);
        let fd = ad::finite_diff(|z| LogDensity::eval(&SimplexModel, z, &layout), &z, 1e-6);
        for (a, b) in g.iter().zip(&fd) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }
}
