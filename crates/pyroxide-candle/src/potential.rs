//! A [`Potential`] backed by a candle tensor program.

use std::sync::{Mutex, MutexGuard};

use candle_core::{DType, Device, Result, Tensor, Var};
use pyroxide::infer::Potential;

use crate::ops::{tensor, to_host};

/// The floating type a device computes in by default: `F32` on Metal, which
/// has no double precision, and `F64` elsewhere.
pub fn default_dtype(device: &Device) -> DType {
    if device.is_metal() {
        DType::F32
    } else {
        DType::F64
    }
}

/// Serializes use of a GPU between chains.
///
/// candle's Metal backend crashes when several threads encode work at the same
/// time. The device runs one evaluation at a time anyway, so a lock around
/// whole evaluations loses little. The CPU backend needs none.
pub(crate) fn device_lock(device: &Device) -> Option<MutexGuard<'static, ()>> {
    static LOCK: Mutex<()> = Mutex::new(());
    (!device.is_cpu()).then(|| LOCK.lock().unwrap_or_else(|e| e.into_inner()))
}

/// Evaluate `-f(z)` and its gradient for `values.len()` states stored row by
/// row in `z`, which `f` receives with the given shape. `f` returns log
/// densities; the elements belonging to each state are summed.
pub(crate) fn neg_value_and_grad<F>(
    f: &F,
    z: &[f64],
    shape: &[usize],
    values: &mut [f64],
    grads: &mut [f64],
    dtype: DType,
    device: &Device,
) -> Result<()>
where
    F: Fn(&Tensor) -> Result<Tensor> + ?Sized,
{
    let _guard = device_lock(device);
    let var = Var::from_tensor(&tensor(z, shape, dtype, device)?)?;
    let n = values.len();
    let lp = f(var.as_tensor())?;
    let lp = lp.reshape((n, lp.elem_count() / n))?.sum(1)?;
    // States do not interact, so the gradient of the sum is every gradient.
    let store = lp.sum_all()?.backward()?;
    let g = store.get(var.as_tensor());
    // One transfer for values and gradients: each readback waits on the device.
    let host = match g {
        Some(g) => to_host(&Tensor::cat(&[&lp.detach(), &g.flatten_all()?], 0)?)?,
        // The log density does not depend on z (for example a constant -inf).
        None => to_host(&lp)?,
    };
    let negate = |out: &mut [f64], from: &[f64]| out.iter_mut().zip(from).for_each(|(o, v)| *o = -v);
    negate(values, &host[..n]);
    if g.is_some() {
        negate(grads, &host[n..]);
    } else {
        grads.fill(0.0);
    }
    Ok(())
}

/// Evaluate `-f(z)` for `values.len()` states stored row by row in `z`.
pub(crate) fn neg_value<F>(
    f: &F,
    z: &[f64],
    shape: &[usize],
    values: &mut [f64],
    dtype: DType,
    device: &Device,
) -> Result<()>
where
    F: Fn(&Tensor) -> Result<Tensor> + ?Sized,
{
    let _guard = device_lock(device);
    let lp = f(&tensor(z, shape, dtype, device)?)?;
    let n = values.len();
    let lp = to_host(&lp.reshape((n, lp.elem_count() / n))?.sum(1)?)?;
    values.iter_mut().zip(lp).for_each(|(v, lp)| *v = -lp);
    Ok(())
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
        neg_value_and_grad(
            &p.log_density,
            &vec![0.0; dim],
            &[dim],
            &mut [0.0],
            &mut grad,
            dtype,
            device,
        )?;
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
        let mut v = [0.0];
        neg_value(&self.log_density, z, &[z.len()], &mut v, self.dtype, &self.device)
            .unwrap_or_else(|e| panic!("CandlePotential: log density failed: {e}"));
        v[0]
    }

    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        let mut v = [0.0];
        neg_value_and_grad(
            &self.log_density,
            z,
            &[z.len()],
            &mut v,
            grad,
            self.dtype,
            &self.device,
        )
        .unwrap_or_else(|e| panic!("CandlePotential: log density failed: {e}"));
        v[0]
    }
}
