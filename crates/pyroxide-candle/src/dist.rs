//! Tensor-valued distributions.
//!
//! A [`TensorDist`] maps a tensor of values to a tensor of log densities.
//! Parameters are an [`Arg`]: a host scalar or a tensor, broadcast against the
//! value with the usual trailing-dimension rules. Unlike the scalar layer in
//! `pyroxide`, sites here carry shapes, because a tensor program is only worth
//! running when whole arrays move through each operation.

use candle_core::{DType, Result, Tensor, D};

use crate::ops::{self, lgamma, scalar_like, softplus, Design, HALF_LN_2PI};

/// The set a distribution's values live in, which fixes the transform to
/// unconstrained space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Support {
    /// The real line; no transform.
    Real,
    /// `x > 0`; `x = exp(u)`.
    Positive,
    /// `0 < x < 1`; `x = sigmoid(u)`.
    UnitInterval,
    /// `lo < x < hi`; `x = lo + (hi - lo) sigmoid(u)`.
    Interval(f64, f64),
    /// Integer valued. Such a site can be observed but not sampled: the tensor
    /// layer does not enumerate discrete latents.
    Discrete,
}

/// A distribution parameter: a host scalar or a tensor.
#[derive(Clone, Debug)]
pub enum Arg {
    /// The same value for every element.
    Scalar(f64),
    /// A tensor, broadcast against the value.
    Tensor(Tensor),
}

impl From<f64> for Arg {
    fn from(v: f64) -> Self {
        Arg::Scalar(v)
    }
}
impl From<Tensor> for Arg {
    fn from(t: Tensor) -> Self {
        Arg::Tensor(t)
    }
}
impl From<&Tensor> for Arg {
    fn from(t: &Tensor) -> Self {
        Arg::Tensor(t.clone())
    }
}

impl Arg {
    /// The parameter as a tensor with the dtype and device of `like`.
    pub fn on(&self, like: &Tensor) -> Result<Tensor> {
        match self {
            Arg::Scalar(v) => scalar_like(*v, like),
            Arg::Tensor(t) => Ok(t.clone()),
        }
    }
}

/// A distribution over tensors.
pub trait TensorDist {
    /// Log density of `x`. The handler sums the result, so any shape is
    /// allowed: elementwise for univariate families, one entry per event for
    /// multivariate ones.
    fn log_prob(&self, x: &Tensor) -> Result<Tensor>;

    /// Terms whose elements add up to the joint log density of `x`. Families
    /// with a cheaper gradient for the sum than for the elements override it;
    /// every term keeps the leading chain dimension of a batched evaluation.
    fn log_prob_terms(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        Ok(vec![self.log_prob(x)?])
    }

    /// The support of the distribution.
    fn support(&self) -> Support {
        Support::Real
    }
}

impl<T: TensorDist + ?Sized> TensorDist for &T {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        (**self).log_prob(x)
    }
    fn log_prob_terms(&self, x: &Tensor) -> Result<Vec<Tensor>> {
        (**self).log_prob_terms(x)
    }
    fn support(&self) -> Support {
        (**self).support()
    }
}

/// Values as a float tensor of the same dtype as `like` (observed counts are
/// often stored as integers).
fn float_like(x: &Tensor, like: &Tensor) -> Result<Tensor> {
    if x.dtype() == like.dtype() {
        Ok(x.clone())
    } else {
        x.to_dtype(like.dtype())
    }
}

fn standardize(x: &Tensor, loc: &Arg, scale: &Tensor) -> Result<Tensor> {
    match loc {
        Arg::Scalar(m) if *m == 0.0 => x.broadcast_div(scale),
        _ => x.broadcast_sub(&loc.on(x)?)?.broadcast_div(scale),
    }
}

macro_rules! two_params {
    ($name:ident, $a:ident, $b:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Debug)]
        pub struct $name {
            $a: Arg,
            $b: Arg,
        }
        impl $name {
            #[doc = concat!("A `", stringify!($name), "` with the given `", stringify!($a), "` and `", stringify!($b), "`.")]
            pub fn new($a: impl Into<Arg>, $b: impl Into<Arg>) -> Self {
                Self { $a: $a.into(), $b: $b.into() }
            }
        }
    };
}

macro_rules! one_param {
    ($name:ident, $a:ident, $doc:literal) => {
        #[doc = $doc]
        #[derive(Clone, Debug)]
        pub struct $name {
            $a: Arg,
        }
        impl $name {
            #[doc = concat!("A `", stringify!($name), "` with the given `", stringify!($a), "`.")]
            pub fn new($a: impl Into<Arg>) -> Self {
                Self { $a: $a.into() }
            }
        }
    };
}

two_params!(Normal, loc, scale, "Normal distribution.");
impl TensorDist for Normal {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let scale = self.scale.on(x)?;
        let z = standardize(x, &self.loc, &scale)?;
        z.sqr()?.affine(-0.5, -HALF_LN_2PI)?.broadcast_sub(&scale.log()?)
    }
}

one_param!(HalfNormal, scale, "Half-normal distribution on `x > 0`.");
impl TensorDist for HalfNormal {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let scale = self.scale.on(x)?;
        let z = x.broadcast_div(&scale)?;
        z.sqr()?
            .affine(-0.5, std::f64::consts::LN_2 - HALF_LN_2PI)?
            .broadcast_sub(&scale.log()?)
    }
    fn support(&self) -> Support {
        Support::Positive
    }
}

two_params!(
    LogNormal,
    loc,
    scale,
    "Log-normal distribution: `ln x` is normal."
);
impl TensorDist for LogNormal {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let lx = x.log()?;
        let scale = self.scale.on(x)?;
        let z = standardize(&lx, &self.loc, &scale)?;
        z.sqr()?
            .affine(-0.5, -HALF_LN_2PI)?
            .broadcast_sub(&scale.log()?)?
            - lx
    }
    fn support(&self) -> Support {
        Support::Positive
    }
}

fn cauchy_log_prob(x: &Tensor, loc: &Arg, scale: &Arg, shift: f64) -> Result<Tensor> {
    let scale = scale.on(x)?;
    let z = standardize(x, loc, &scale)?;
    let body = (z.sqr()? + 1.0)?.log()?.neg()?;
    body.broadcast_sub(&scale.log()?)? + (shift - std::f64::consts::PI.ln())
}

two_params!(Cauchy, loc, scale, "Cauchy distribution.");
impl TensorDist for Cauchy {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        cauchy_log_prob(x, &self.loc, &self.scale, 0.0)
    }
}

one_param!(HalfCauchy, scale, "Half-Cauchy distribution on `x > 0`.");
impl TensorDist for HalfCauchy {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        cauchy_log_prob(x, &Arg::Scalar(0.0), &self.scale, std::f64::consts::LN_2)
    }
    fn support(&self) -> Support {
        Support::Positive
    }
}

/// Student's t distribution with a host-scalar number of degrees of freedom.
#[derive(Clone, Debug)]
pub struct StudentT {
    df: f64,
    loc: Arg,
    scale: Arg,
}
impl StudentT {
    /// A Student's t with `df` degrees of freedom, location `loc` and scale `scale`.
    pub fn new(df: f64, loc: impl Into<Arg>, scale: impl Into<Arg>) -> Self {
        Self {
            df,
            loc: loc.into(),
            scale: scale.into(),
        }
    }
}
impl TensorDist for StudentT {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let nu = self.df;
        let scale = self.scale.on(x)?;
        let z = standardize(x, &self.loc, &scale)?;
        let norm = pyroxide::special::ln_gamma(0.5 * (nu + 1.0))
            - pyroxide::special::ln_gamma(0.5 * nu)
            - 0.5 * (nu * std::f64::consts::PI).ln();
        let body = z
            .sqr()?
            .affine(1.0 / nu, 1.0)?
            .log()?
            .affine(-0.5 * (nu + 1.0), norm)?;
        body.broadcast_sub(&scale.log()?)
    }
}

one_param!(Exponential, rate, "Exponential distribution with the given rate.");
impl TensorDist for Exponential {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let rate = self.rate.on(x)?;
        rate.log()?.broadcast_sub(&x.broadcast_mul(&rate)?)
    }
    fn support(&self) -> Support {
        Support::Positive
    }
}

two_params!(
    Gamma,
    concentration,
    rate,
    "Gamma distribution with shape `concentration` and `rate`."
);
impl TensorDist for Gamma {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let a = self.concentration.on(x)?;
        let b = self.rate.on(x)?;
        let norm = a.broadcast_mul(&b.log()?)?.broadcast_sub(&lgamma(&a)?)?;
        let body = x
            .log()?
            .broadcast_mul(&(&a - 1.0)?)?
            .broadcast_sub(&x.broadcast_mul(&b)?)?;
        body.broadcast_add(&norm)
    }
    fn support(&self) -> Support {
        Support::Positive
    }
}

two_params!(Beta, alpha, beta, "Beta distribution on the unit interval.");
impl TensorDist for Beta {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let a = self.alpha.on(x)?;
        let b = self.beta.on(x)?;
        let norm = lgamma(&a.broadcast_add(&b)?)?
            .broadcast_sub(&lgamma(&a)?)?
            .broadcast_sub(&lgamma(&b)?)?;
        let one_minus = x.affine(-1.0, 1.0)?;
        let body = x
            .log()?
            .broadcast_mul(&(&a - 1.0)?)?
            .broadcast_add(&one_minus.log()?.broadcast_mul(&(&b - 1.0)?)?)?;
        body.broadcast_add(&norm)
    }
    fn support(&self) -> Support {
        Support::UnitInterval
    }
}

/// Uniform distribution on `(low, high)` with host-scalar bounds.
#[derive(Clone, Copy, Debug)]
pub struct Uniform {
    low: f64,
    high: f64,
}
impl Uniform {
    /// A uniform distribution on `(low, high)`.
    pub fn new(low: f64, high: f64) -> Self {
        Self { low, high }
    }
}
impl TensorDist for Uniform {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        x.affine(0.0, -(self.high - self.low).ln())
    }
    fn support(&self) -> Support {
        Support::Interval(self.low, self.high)
    }
}

/// Bernoulli distribution parameterized by log odds.
#[derive(Clone, Debug)]
pub struct Bernoulli {
    logits: Arg,
}
impl Bernoulli {
    /// A Bernoulli with the given log odds.
    pub fn logits(logits: impl Into<Arg>) -> Self {
        Self {
            logits: logits.into(),
        }
    }
}
impl TensorDist for Bernoulli {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let eta = self.logits.on(x)?;
        let x = float_like(x, &eta)?;
        x.broadcast_mul(&eta)?.broadcast_sub(&softplus(&eta)?)
    }
    fn support(&self) -> Support {
        Support::Discrete
    }
}

/// Logistic regression likelihood: `Bernoulli::logits(alpha + x beta)` as one
/// fused site, the counterpart of `pyroxide::dist::BernoulliLogitGlm`.
///
/// The joint log density carries the closed-form gradient `x^T (y - p)`, so
/// the backward pass is one matrix product and not a replay of every
/// elementwise operation.
#[derive(Clone, Debug)]
pub struct BernoulliLogitGlm {
    x: Design,
    alpha: Tensor,
    beta: Tensor,
}
impl BernoulliLogitGlm {
    /// A likelihood for `x` with a scalar intercept and `d` coefficients.
    pub fn new(x: &Design, alpha: &Tensor, beta: &Tensor) -> Self {
        Self {
            x: x.clone(),
            alpha: alpha.clone(),
            beta: beta.clone(),
        }
    }
}
impl TensorDist for BernoulliLogitGlm {
    fn log_prob(&self, y: &Tensor) -> Result<Tensor> {
        let eta = self.x.matvec(&self.beta)?.broadcast_add(&self.alpha)?;
        Bernoulli::logits(eta).log_prob(y)
    }
    fn log_prob_terms(&self, y: &Tensor) -> Result<Vec<Tensor>> {
        let (alpha, beta) = (self.alpha.detach(), self.beta.detach());
        let eta = self.x.matvec(&beta)?.broadcast_add(&alpha)?;
        let y = float_like(y, &eta)?;
        let sp = softplus(&eta)?;
        let resid = y.broadcast_sub(&(&eta - &sp)?.exp()?)?;
        let value = (y.broadcast_mul(&eta)? - sp)?;
        // Zero-valued terms that carry the gradient.
        let g_beta = self.x.tr_matvec(&resid)?;
        let g_alpha = resid.sum_keepdim(D::Minus1)?.reshape(alpha.shape())?;
        Ok(vec![
            value,
            ((&self.beta - beta)? * g_beta)?,
            ((&self.alpha - alpha)? * g_alpha)?,
        ])
    }
    fn support(&self) -> Support {
        Support::Discrete
    }
}

/// Binomial distribution parameterized by log odds.
#[derive(Clone, Debug)]
pub struct Binomial {
    total: Arg,
    logits: Arg,
}
impl Binomial {
    /// A binomial with `total` trials and success log odds `logits`.
    pub fn logits(total: impl Into<Arg>, logits: impl Into<Arg>) -> Self {
        Self {
            total: total.into(),
            logits: logits.into(),
        }
    }
}
impl TensorDist for Binomial {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let eta = match &self.logits {
            Arg::Tensor(t) => t.clone(),
            Arg::Scalar(v) => ops::tensor(&[*v], (), float_dtype(x), x.device())?,
        };
        let x = float_like(x, &eta)?;
        let n = float_like(&self.total.on(&eta)?, &eta)?;
        // ln C(n, x), a constant of the data.
        let coef = lgamma(&(&n + 1.0)?)?
            .broadcast_sub(&lgamma(&(&x + 1.0)?)?)?
            .broadcast_sub(&lgamma(&(n.broadcast_sub(&x)? + 1.0)?)?)?;
        let body = x
            .broadcast_mul(&eta)?
            .broadcast_sub(&n.broadcast_mul(&softplus(&eta)?)?)?;
        body.broadcast_add(&coef)
    }
    fn support(&self) -> Support {
        Support::Discrete
    }
}

fn float_dtype(x: &Tensor) -> DType {
    match x.dtype() {
        DType::F64 => DType::F64,
        _ => DType::F32,
    }
}

/// Poisson distribution.
#[derive(Clone, Debug)]
pub struct Poisson {
    log_rate: Arg,
    is_log: bool,
}
impl Poisson {
    /// A Poisson with the given rate.
    pub fn new(rate: impl Into<Arg>) -> Self {
        Self {
            log_rate: rate.into(),
            is_log: false,
        }
    }
    /// A Poisson with the given log rate, the form a log-linear model produces.
    pub fn log_rate(log_rate: impl Into<Arg>) -> Self {
        Self {
            log_rate: log_rate.into(),
            is_log: true,
        }
    }
}
impl TensorDist for Poisson {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let p = match &self.log_rate {
            Arg::Tensor(t) => t.clone(),
            Arg::Scalar(v) => ops::tensor(&[*v], (), float_dtype(x), x.device())?,
        };
        let x = float_like(x, &p)?;
        let (eta, rate) = if self.is_log {
            (p.clone(), p.exp()?)
        } else {
            (p.log()?, p)
        };
        let body = x.broadcast_mul(&eta)?.broadcast_sub(&rate)?;
        body.broadcast_sub(&lgamma(&(&x + 1.0)?)?)
    }
    fn support(&self) -> Support {
        Support::Discrete
    }
}

/// Categorical distribution over `k` classes, parameterized by unnormalized
/// log probabilities of shape `[..., k]`. Values are class indices of shape
/// `[...]`.
#[derive(Clone, Debug)]
pub struct Categorical {
    logits: Tensor,
}
impl Categorical {
    /// A categorical with the given unnormalized log probabilities.
    pub fn logits(logits: &Tensor) -> Self {
        Self {
            logits: logits.clone(),
        }
    }
}
impl TensorDist for Categorical {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let norm = self.logits.log_sum_exp(D::Minus1)?;
        let idx = x.to_dtype(DType::U32)?.unsqueeze(D::Minus1)?;
        let idx = idx.broadcast_as([&self.logits.dims()[..self.logits.rank() - 1], &[1]].concat())?;
        self.logits
            .gather(&idx.contiguous()?, D::Minus1)?
            .squeeze(D::Minus1)?
            - norm
    }
    fn support(&self) -> Support {
        Support::Discrete
    }
}

/// Multivariate normal with a dense covariance matrix. One event: the value
/// has `n` elements and the covariance is `n x n`.
///
/// The covariance is factored on the host; see [`ops::mvn_log_prob`].
#[derive(Clone, Debug)]
pub struct MultivariateNormal {
    loc: Arg,
    cov: Tensor,
}
impl MultivariateNormal {
    /// A multivariate normal with mean `loc` and covariance `cov`.
    pub fn new(loc: impl Into<Arg>, cov: &Tensor) -> Self {
        Self {
            loc: loc.into(),
            cov: cov.clone(),
        }
    }
}
impl TensorDist for MultivariateNormal {
    fn log_prob(&self, x: &Tensor) -> Result<Tensor> {
        let resid = match &self.loc {
            Arg::Scalar(m) if *m == 0.0 => x.clone(),
            loc => x.broadcast_sub(&loc.on(x)?)?,
        };
        ops::mvn_log_prob(&resid, &self.cov)
    }
}
