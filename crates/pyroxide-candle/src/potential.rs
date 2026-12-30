//! A [`Potential`] backed by a candle tensor program.

use candle_core::{DType, Device, Result, Tensor, Var};
use pyroxide::infer::Potential;

use crate::ops::{tensor, to_host, to_scalar};

/// The floating type a device computes in by default: `F32` on Metal, which
/// has no double precision, and `F64` elsewhere.
pub fn default_dtype(device: &Device) -> DType {
    if device.is_metal() {
        DType::F32
    } else {
        DType::F64
    }
}

/// Evaluate `-f(z)` and its gradient. `f` returns the log density; the sum of
/// its elements is used, so a rank-0 result is not required.
pub(crate) fn neg_value_and_grad<F>(
    f: &F,
    z: &[f64],
    grad: &mut [f64],
    dtype: DType,
    device: &Device,
) -> Result<f64>
where
    F: Fn(&Tensor) -> Result<Tensor> + ?Sized,
{
    let var = match dtype {
        DType::F64 => Var::from_slice(z, z.len(), device)?,
        _ => {
            let v: Vec<f32> = z.iter().map(|x| *x as f32).collect();
            Var::from_vec(v, z.len(), device)?
        }
    };
    let lp = f(var.as_tensor())?.sum_all()?;
    let value = to_scalar(&lp)?;
    let grads = lp.backward()?;
    match grads.get(var.as_tensor()) {
        Some(g) => {
            for (out, g) in grad.iter_mut().zip(to_host(g)?) {
                *out = -g;
            }
        }
        // The log density does not depend on z (for example a constant -inf).
        None => grad.fill(0.0),
    }
    Ok(-value)
}

pub(crate) fn neg_value<F>(f: &F, z: &[f64], dtype: DType, device: &Device) -> Result<f64>
where
    F: Fn(&Tensor) -> Result<Tensor> + ?Sized,
{
    let z = tensor(z, z.len(), dtype, device)?;
    Ok(-to_scalar(&f(&z)?)?)
}

/// A potential defined by a closure from the unconstrained vector, as a
/// rank-1 tensor on the chosen device, to the log density.
///
/// Data tensors captured by the closure live on the device. Only `z` and its
/// gradient cross the host boundary, `dim` floats each way per evaluation, so
/// every pyroxide kernel runs on it unchanged.
///
/// ```
/// use candle_core::{Device, Tensor};
/// use pyroxide::prelude::*;
/// use pyroxide_candle::CandlePotential;
///
/// // A standard normal in three dimensions.
/// let potential = CandlePotential::new(3, &Device::Cpu, |z: &Tensor| {
///     z.sqr()?.sum_all()?.affine(-0.5, 0.0)
/// })
/// .unwrap();
/// let samples = MCMC::new(HmcKernel::nuts(potential), 300, 300).run(0);
/// assert!(samples.get("z").mean()[0].abs() < 0.3);
/// ```
pub struct CandlePotential<F> {
    dim: usize,
    device: Device,
    dtype: DType,
    log_density: F,
}

impl<F> CandlePotential<F>
where
    F: Fn(&Tensor) -> Result<Tensor> + Send + Sync,
{
    /// A potential of dimension `dim` on `device`, using the device's
    /// [default floating type](default_dtype). The closure is evaluated once
    /// at the origin, so shape and device errors surface here and not inside
    /// a sampler.
    pub fn new(dim: usize, device: &Device, log_density: F) -> Result<Self> {
        Self::with_dtype(dim, device, default_dtype(device), log_density)
    }

    /// Like [`new`](Self::new) with an explicit floating type (`F32` or `F64`).
    pub fn with_dtype(dim: usize, device: &Device, dtype: DType, log_density: F) -> Result<Self> {
        if !matches!(dtype, DType::F32 | DType::F64) {
            candle_core::bail!("CandlePotential supports F32 and F64, got {dtype:?}");
        }
        let p = Self {
            dim,
            device: device.clone(),
            dtype,
            log_density,
        };
        let mut grad = vec![0.0; dim];
        neg_value_and_grad(&p.log_density, &vec![0.0; dim], &mut grad, dtype, device)?;
        Ok(p)
    }

    /// The device the potential evaluates on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The floating type the potential evaluates in.
    pub fn dtype(&self) -> DType {
        self.dtype
    }
}

impl<F> Potential for CandlePotential<F>
where
    F: Fn(&Tensor) -> Result<Tensor> + Send + Sync,
{
    fn dim(&self) -> usize {
        self.dim
    }

    fn value(&self, z: &[f64]) -> f64 {
        neg_value(&self.log_density, z, self.dtype, &self.device)
            .unwrap_or_else(|e| panic!("CandlePotential: log density failed: {e}"))
    }

    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        neg_value_and_grad(&self.log_density, z, grad, self.dtype, &self.device)
            .unwrap_or_else(|e| panic!("CandlePotential: log density failed: {e}"))
    }
}
