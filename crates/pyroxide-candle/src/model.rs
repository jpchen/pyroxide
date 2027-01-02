//! Tensor-valued models and the bridge from a model to a [`Potential`].

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Shape, Tensor};
use pyroxide::infer::Potential;

use crate::dist::{Support, TensorDist};
use crate::ops::{log_sigmoid, tensor, to_host};
use crate::potential::{default_dtype, device_lock, neg_value, neg_value_and_grad};

/// The effects a tensor model performs. The counterpart of
/// `pyroxide::model::Handler` with tensor-valued sites that carry a shape.
pub trait TensorHandler {
    /// Declare a latent site of the given shape and return its value.
    fn sample<D: TensorDist, S: Into<Shape>>(&mut self, name: &str, dist: D, shape: S) -> Result<Tensor>;

    /// Condition on observed data.
    fn observe<D: TensorDist>(&mut self, name: &str, dist: D, value: &Tensor) -> Result<()>;

    /// Add an arbitrary term to the log density; its elements are summed.
    fn factor(&mut self, name: &str, log_factor: &Tensor) -> Result<()>;

    /// Record a derived quantity so it appears in the posterior samples.
    fn deterministic(&mut self, name: &str, value: &Tensor) -> Result<()>;

    /// The device the model is being evaluated on.
    fn device(&self) -> &Device;

    /// The floating type the model is being evaluated in.
    fn dtype(&self) -> DType;
}

/// A generative model written against tensors.
///
/// ```
/// use candle_core::{Result, Tensor};
/// use pyroxide_candle::prelude::*;
///
/// struct Regression { x: Tensor, y: Tensor }
///
/// impl TensorModel for Regression {
///     fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
///         let d = self.x.dim(1)?;
///         let beta = h.sample("beta", Normal::new(0.0, 1.0), d)?;
///         let sigma = h.sample("sigma", HalfNormal::new(1.0), ())?;
///         let mean = self.x.matmul(&beta.unsqueeze(1)?)?.squeeze(1)?;
///         h.observe("y", Normal::new(mean, sigma), &self.y)
///     }
/// }
/// ```
pub trait TensorModel: Send + Sync {
    /// Run the model once under a handler.
    fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()>;
}

/// A latent site of a [`TensorModel`].
#[derive(Clone, Debug)]
pub struct Site {
    /// Site name.
    pub name: String,
    /// Shape of the site's value.
    pub dims: Vec<usize>,
    /// Number of elements, which is also its unconstrained size.
    pub len: usize,
    /// Offset into the unconstrained vector.
    pub offset: usize,
    /// Support of the site's distribution.
    pub support: Support,
}

/// Map unconstrained `u` to the support and return the value with the
/// elementwise log Jacobian, if the transform has one.
fn constrain(u: &Tensor, support: Support) -> Result<(Tensor, Option<Tensor>)> {
    match support {
        Support::Real => Ok((u.clone(), None)),
        Support::Positive => Ok((u.exp()?, Some(u.clone()))),
        Support::UnitInterval | Support::Interval(_, _) => {
            let (lo, hi) = match support {
                Support::Interval(lo, hi) => (lo, hi),
                _ => (0.0, 1.0),
            };
            let ls = log_sigmoid(u)?;
            let ls_neg = log_sigmoid(&u.neg()?)?;
            let x = ls.exp()?.affine(hi - lo, lo)?;
            let jac = ((ls + ls_neg)? + (hi - lo).ln())?;
            Ok((x, Some(jac)))
        }
        Support::Discrete => {
            candle_core::bail!("discrete sites can be observed but not sampled in a TensorModel")
        }
    }
}

fn constrain_host(u: &[f64], support: Support) -> Vec<f64> {
    let (lo, hi) = match support {
        Support::Real | Support::Discrete => return u.to_vec(),
        Support::Positive => return u.iter().map(|v| v.exp()).collect(),
        Support::UnitInterval => (0.0, 1.0),
        Support::Interval(lo, hi) => (lo, hi),
    };
    u.iter().map(|v| lo + (hi - lo) / (1.0 + (-v).exp())).collect()
}

fn check<T>(r: Result<T>) -> T {
    r.unwrap_or_else(|e| panic!("TensorModelPotential: model failed: {e}"))
}

fn unconstrain_host(x: &[f64], support: Support) -> Vec<f64> {
    let logit = |p: f64| p.ln() - (1.0 - p).ln();
    match support {
        Support::Real | Support::Discrete => x.to_vec(),
        Support::Positive => x.iter().map(|v| v.ln()).collect(),
        Support::UnitInterval => x.iter().map(|v| logit(*v)).collect(),
        Support::Interval(lo, hi) => x.iter().map(|v| logit((v - lo) / (hi - lo))).collect(),
    }
}

/// Discovers the latent sites by running the model at the unconstrained origin.
struct Layout {
    device: Device,
    dtype: DType,
    sites: Vec<Site>,
    dim: usize,
    deterministics: bool,
}

impl TensorHandler for Layout {
    fn sample<D: TensorDist, S: Into<Shape>>(&mut self, name: &str, dist: D, shape: S) -> Result<Tensor> {
        let shape = shape.into();
        if self.sites.iter().any(|s| s.name == name) {
            candle_core::bail!("duplicate sample site '{name}'");
        }
        let support = dist.support();
        let len = shape.elem_count();
        self.sites.push(Site {
            name: name.to_string(),
            dims: shape.dims().to_vec(),
            len,
            offset: self.dim,
            support,
        });
        self.dim += len;
        let u = Tensor::zeros(shape, self.dtype, &self.device)?;
        Ok(constrain(&u, support)?.0)
    }
    fn observe<D: TensorDist>(&mut self, _: &str, _: D, _: &Tensor) -> Result<()> {
        Ok(())
    }
    fn factor(&mut self, _: &str, _: &Tensor) -> Result<()> {
        Ok(())
    }
    fn deterministic(&mut self, _: &str, _: &Tensor) -> Result<()> {
        self.deterministics = true;
        Ok(())
    }
    fn device(&self) -> &Device {
        &self.device
    }
    fn dtype(&self) -> DType {
        self.dtype
    }
}

/// Evaluates the log joint at an unconstrained vector, or at one vector per
/// chain when `z` is a `[chains, dim]` matrix. Can instead record constrained
/// site values or pointwise log likelihoods.
struct Eval<'a> {
    z: &'a Tensor,
    /// Number of chains, if `z` is a batch.
    batch: Option<usize>,
    offset: usize,
    terms: Vec<Tensor>,
    record: Option<Vec<(String, Tensor)>>,
    pointwise: Option<Vec<(String, Tensor)>>,
}

impl<'a> Eval<'a> {
    fn new(z: &'a Tensor) -> Self {
        Eval {
            z,
            batch: (z.rank() == 2).then(|| z.dims()[0]),
            offset: 0,
            terms: Vec::new(),
            record: None,
            pointwise: None,
        }
    }

    fn dim(&self) -> usize {
        self.z.dims().last().copied().unwrap_or(0)
    }

    /// Add a term, summed over everything but the chain dimension.
    fn push(&mut self, what: &str, term: &Tensor) -> Result<()> {
        let term = match self.batch {
            None => term.sum_all()?,
            Some(c) if term.rank() > 0 && term.dims()[0] == c => {
                term.reshape((c, term.elem_count() / c))?.sum(1)?
            }
            Some(c) => candle_core::bail!(
                "'{what}': log density of shape {:?} has no leading dimension of {c} chains",
                term.dims()
            ),
        };
        self.terms.push(term);
        Ok(())
    }

    fn total(self) -> Result<Tensor> {
        if self.offset != self.dim() {
            candle_core::bail!(
                "model consumed {} unconstrained values but its layout has {}; \
                 sample sites must not depend on latent values",
                self.offset,
                self.dim()
            );
        }
        let mut it = self.terms.into_iter();
        let Some(mut acc) = it.next() else {
            return Tensor::zeros(self.batch.unwrap_or(1), self.z.dtype(), self.z.device());
        };
        for t in it {
            acc = (acc + t)?;
        }
        Ok(acc)
    }
}

impl TensorHandler for Eval<'_> {
    fn sample<D: TensorDist, S: Into<Shape>>(&mut self, name: &str, dist: D, shape: S) -> Result<Tensor> {
        let shape = shape.into();
        let len = shape.elem_count();
        if self.offset + len > self.dim() {
            candle_core::bail!("site '{name}' runs past the end of the unconstrained vector");
        }
        let u = match self.batch {
            None => self.z.narrow(0, self.offset, len)?.reshape(shape)?,
            Some(c) => {
                // A scalar becomes [chains, 1] so that it broadcasts against
                // [chains, n] sites.
                let site: &[usize] = if shape.rank() == 0 { &[1] } else { shape.dims() };
                let u = self.z.narrow(1, self.offset, len)?.contiguous()?;
                u.reshape([&[c], site].concat())?
            }
        };
        self.offset += len;
        let (x, jac) = constrain(&u, dist.support())?;
        if let Some(rec) = &mut self.record {
            rec.push((name.to_string(), x.clone()));
        } else if self.pointwise.is_none() {
            for term in dist.log_prob_terms(&x)? {
                self.push(name, &term)?;
            }
            if let Some(jac) = jac {
                self.push(name, &jac)?;
            }
        }
        Ok(x)
    }

    fn observe<D: TensorDist>(&mut self, name: &str, dist: D, value: &Tensor) -> Result<()> {
        if let Some(pw) = &mut self.pointwise {
            pw.push((name.to_string(), dist.log_prob(value)?));
        } else if self.record.is_none() {
            for term in dist.log_prob_terms(value)? {
                self.push(name, &term)?;
            }
        }
        Ok(())
    }

    fn factor(&mut self, name: &str, log_factor: &Tensor) -> Result<()> {
        if self.pointwise.is_none() && self.record.is_none() {
            self.push(name, log_factor)?;
        }
        Ok(())
    }

    fn deterministic(&mut self, name: &str, value: &Tensor) -> Result<()> {
        if let Some(rec) = &mut self.record {
            rec.push((name.to_string(), value.clone()));
        }
        Ok(())
    }

    fn device(&self) -> &Device {
        self.z.device()
    }
    fn dtype(&self) -> DType {
        self.z.dtype()
    }
}

/// The [`Potential`] of a [`TensorModel`]: the negative log joint over the
/// unconstrained latent vector, evaluated on a device.
///
/// Sites are laid out in the order the model declares them and transformed to
/// unconstrained space with the same transforms `pyroxide` uses for scalar
/// models (`exp` for positive values, a scaled logistic for intervals), so a
/// tensor model and its scalar twin have the same potential.
pub struct TensorModelPotential<'m, M: TensorModel> {
    model: &'m M,
    device: Device,
    dtype: DType,
    sites: Vec<Site>,
    dim: usize,
    deterministics: bool,
    vectorized: bool,
}

impl<'m, M: TensorModel> TensorModelPotential<'m, M> {
    /// Build the potential on `device` in the device's
    /// [default floating type](default_dtype). The model runs once to
    /// discover its sites and once more with gradients, so shape and device
    /// errors surface here.
    pub fn new(model: &'m M, device: &Device) -> Result<Self> {
        Self::with_dtype(model, device, default_dtype(device))
    }

    /// Like [`new`](Self::new) with an explicit floating type (`F32` or `F64`).
    pub fn with_dtype(model: &'m M, device: &Device, dtype: DType) -> Result<Self> {
        if !matches!(dtype, DType::F32 | DType::F64) {
            candle_core::bail!("TensorModelPotential supports F32 and F64, got {dtype:?}");
        }
        let mut layout = Layout {
            device: device.clone(),
            dtype,
            sites: Vec::new(),
            dim: 0,
            deterministics: false,
        };
        model.run(&mut layout)?;
        let p = Self {
            model,
            device: device.clone(),
            dtype,
            sites: layout.sites,
            dim: layout.dim,
            deterministics: layout.deterministics,
            vectorized: false,
        };
        let mut grad = vec![0.0; p.dim];
        p.evaluate(&vec![0.0; p.dim], &[p.dim], &mut [0.0], &mut grad)?;
        Ok(p)
    }

    /// Evaluate batches of chains in one tensor program.
    ///
    /// The model is then run with a leading chain dimension on every latent: a
    /// site of shape `[a, b]` is returned as `[chains, a, b]` and a scalar as
    /// `[chains, 1]`. Models built from broadcasting operations,
    /// [`Design::matvec`](crate::ops::Design::matvec) and the distributions in
    /// [`dist`](crate::dist) usually work unchanged; code that names
    /// dimensions by position from the front does not. This method evaluates a
    /// batch both ways and returns an error if the results differ.
    ///
    /// Combine with [`Batched`](pyroxide::infer::Batched) to run chains of a
    /// gradient kernel together; the ensemble kernels use it directly.
    pub fn vectorize(mut self) -> Result<Self> {
        // An unusual batch size, so that it is unlikely to equal a dimension
        // of the model and broadcast by accident.
        let (c, d) = (7, self.dim);
        let z: Vec<f64> = (0..c * d).map(|i| 0.3 * (1.7 * i as f64).sin()).collect();
        let (mut v1, mut g1) = (vec![0.0; c], vec![0.0; c * d]);
        let (mut v2, mut g2) = (v1.clone(), g1.clone());
        for i in 0..c {
            let row = i * d..(i + 1) * d;
            self.evaluate(&z[row.clone()], &[d], &mut v1[i..=i], &mut g1[row])?;
        }
        self.evaluate(&z, &[c, d], &mut v2, &mut g2)?;
        let tol = if self.dtype == DType::F64 { 1e-8 } else { 1e-2 };
        let differ = |a: &[f64], b: &[f64]| {
            let scale = a.iter().fold(1.0f64, |m, v| m.max(v.abs()));
            a.iter().zip(b).any(|(x, y)| {
                // NaN is never close.
                let close = (x - y).abs() <= tol * scale;
                x != y && !close
            })
        };
        if differ(&v1, &v2) || differ(&g1, &g2) {
            candle_core::bail!(
                "the model gives different results for a batch of chains than for each chain alone; \
                 check operations that assume a fixed rank or broadcast over the first dimension"
            );
        }
        self.vectorized = true;
        Ok(self)
    }

    fn evaluate(&self, z: &[f64], shape: &[usize], values: &mut [f64], grads: &mut [f64]) -> Result<()> {
        let f = |z: &Tensor| self.log_joint(z);
        neg_value_and_grad(&f, z, shape, values, grads, self.dtype, &self.device)
    }

    /// The latent sites, in layout order.
    pub fn sites(&self) -> &[Site] {
        &self.sites
    }

    /// The device the potential evaluates on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The floating type the potential evaluates in.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    fn log_joint(&self, z: &Tensor) -> Result<Tensor> {
        let mut h = Eval::new(z);
        self.model.run(&mut h)?;
        h.total()
    }

    /// Constrained site values and deterministics at `z`, in model order.
    pub fn constrained(&self, z: &[f64]) -> Result<Vec<(String, Vec<f64>)>> {
        let _guard = device_lock(&self.device);
        let z = tensor(z, z.len(), self.dtype, &self.device)?;
        let mut h = Eval::new(&z);
        h.record = Some(Vec::new());
        self.model.run(&mut h)?;
        h.record
            .take()
            .unwrap_or_default()
            .into_iter()
            .map(|(name, t)| Ok((name, to_host(&t)?)))
            .collect()
    }

    /// The log likelihood of every observed site at `z`, with whatever
    /// granularity the site's distribution reports: one entry per element for
    /// univariate families, one per event for multivariate ones.
    pub fn pointwise_log_likelihood(&self, z: &[f64]) -> Result<Vec<(String, Vec<f64>)>> {
        let _guard = device_lock(&self.device);
        let z = tensor(z, z.len(), self.dtype, &self.device)?;
        let mut h = Eval::new(&z);
        h.pointwise = Some(Vec::new());
        self.model.run(&mut h)?;
        h.pointwise
            .take()
            .unwrap_or_default()
            .into_iter()
            .map(|(name, t)| Ok((name, to_host(&t)?)))
            .collect()
    }
}

impl<M: TensorModel> Potential for TensorModelPotential<'_, M> {
    fn dim(&self) -> usize {
        self.dim
    }

    fn value(&self, z: &[f64]) -> f64 {
        let (f, mut v) = (|z: &Tensor| self.log_joint(z), [0.0]);
        check(neg_value(&f, z, &[z.len()], &mut v, self.dtype, &self.device));
        v[0]
    }

    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        let mut v = [0.0];
        check(self.evaluate(z, &[z.len()], &mut v, grad));
        v[0]
    }

    fn value_batch(&self, z: &[f64], values: &mut [f64]) {
        if self.vectorized {
            let (f, shape) = (|z: &Tensor| self.log_joint(z), [values.len(), self.dim]);
            check(neg_value(&f, z, &shape, values, self.dtype, &self.device));
        } else {
            let rows = z.chunks_exact(self.dim);
            values.iter_mut().zip(rows).for_each(|(v, z)| *v = self.value(z));
        }
    }

    fn value_and_grad_batch(&self, z: &[f64], values: &mut [f64], grads: &mut [f64]) {
        if self.vectorized {
            let shape = [values.len(), self.dim];
            check(self.evaluate(z, &shape, values, grads));
        } else {
            let rows = z.chunks_exact(self.dim).zip(grads.chunks_exact_mut(self.dim));
            for (v, (z, g)) in values.iter_mut().zip(rows) {
                *v = self.value_and_grad(z, g);
            }
        }
    }

    fn postprocess(&self, z: &[f64]) -> Vec<(String, Vec<f64>)> {
        if self.deterministics {
            return check(self.constrained(z));
        }
        // Without deterministics the values follow from the site layout, which
        // avoids a model evaluation per draw.
        self.sites
            .iter()
            .map(|s| {
                let u = &z[s.offset..s.offset + s.len];
                (s.name.clone(), constrain_host(u, s.support))
            })
            .collect()
    }

    fn unconstrain(&self, values: &HashMap<String, Vec<f64>>, default: &[f64]) -> Vec<f64> {
        let mut z = default.to_vec();
        for site in &self.sites {
            if let Some(x) = values.get(&site.name) {
                assert_eq!(
                    x.len(),
                    site.len,
                    "site '{}' has {} elements, got {}",
                    site.name,
                    site.len,
                    x.len()
                );
                z[site.offset..site.offset + site.len].copy_from_slice(&unconstrain_host(x, site.support));
            }
        }
        z
    }
}
