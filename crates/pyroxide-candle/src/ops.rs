//! Tensor functions that candle does not provide and probabilistic models need.
//!
//! Everything here is built from candle's differentiable primitives and stays
//! on the tensor's device, with one exception: [`mvn_log_prob`] factors the
//! covariance on the host (see its documentation).

use candle_core::backend::BackendStorage;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp2, DType, Device, Layout, MetalStorage, Result, Shape, Tensor,
};
use faer::linalg::solvers::{DenseSolveCore, Solve};
use faer::{ColRef, MatRef, Side};
use rayon::prelude::*;

/// `0.5 * ln(2 pi)`.
pub const HALF_LN_2PI: f64 = 0.918_938_533_204_672_8;

/// Build a tensor of the given floating dtype from host `f64` data.
pub fn tensor(
    data: &[f64],
    shape: impl Into<candle_core::Shape>,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    match dtype {
        DType::F64 => Tensor::from_slice(data, shape.into(), device),
        DType::F32 => {
            let v: Vec<f32> = data.iter().map(|x| *x as f32).collect();
            Tensor::from_vec(v, shape.into(), device)
        }
        other => candle_core::bail!("pyroxide-candle supports F32 and F64 tensors, got {other:?}"),
    }
}

/// A rank-0 tensor with the dtype and device of `like`.
pub fn scalar_like(value: f64, like: &Tensor) -> Result<Tensor> {
    tensor(&[value], (), like.dtype(), like.device())
}

/// Copy a floating tensor of any shape to the host as a flat `f64` vector.
pub fn to_host(t: &Tensor) -> Result<Vec<f64>> {
    let flat = t.flatten_all()?;
    match flat.dtype() {
        DType::F64 => flat.to_vec1::<f64>(),
        DType::F32 => Ok(flat.to_vec1::<f32>()?.into_iter().map(f64::from).collect()),
        _ => to_host(&flat.to_dtype(DType::F32)?),
    }
}

/// The sum of all elements of a floating tensor, as a host `f64`.
pub fn to_scalar(t: &Tensor) -> Result<f64> {
    let s = t.sum_all()?;
    match s.dtype() {
        DType::F64 => s.to_scalar::<f64>(),
        DType::F32 => Ok(f64::from(s.to_scalar::<f32>()?)),
        _ => Ok(f64::from(s.to_dtype(DType::F32)?.to_scalar::<f32>()?)),
    }
}

/// `ln(1 + exp(x))`, stable for large `|x|`.
pub fn softplus(x: &Tensor) -> Result<Tensor> {
    // max(x, 0) + ln(1 + exp(-|x|))
    let tail = (x.abs()?.neg()?.exp()? + 1.0)?.log()?;
    x.relu()? + tail
}

/// `ln(sigmoid(x)) = -softplus(-x)`.
pub fn log_sigmoid(x: &Tensor) -> Result<Tensor> {
    softplus(&x.neg()?)?.neg()
}

/// The logistic function `1 / (1 + exp(-x))`.
pub fn sigmoid(x: &Tensor) -> Result<Tensor> {
    log_sigmoid(x)?.exp()
}

/// `ln Gamma(x)` for `x > 0`, elementwise and differentiable.
///
/// Uses the recurrence to shift the argument by 8 and a four-term Stirling
/// series there; the absolute error is below `1e-11` in `f64`.
pub fn lgamma(x: &Tensor) -> Result<Tensor> {
    let mut shift = x.log()?;
    for k in 1..8 {
        shift = (shift + (x + f64::from(k))?.log()?)?;
    }
    let z = (x + 8.0)?;
    let r = z.recip()?;
    let r2 = r.sqr()?;
    // 1/(12 z) - 1/(360 z^3) + 1/(1260 z^5) - 1/(1680 z^7), by Horner in 1/z^2.
    let mut series = r2.affine(-1.0 / 1680.0, 1.0 / 1260.0)?;
    series = ((series * &r2)? - 1.0 / 360.0)?;
    series = ((series * &r2)? + 1.0 / 12.0)?;
    series = (series * &r)?;
    let main = (((&z - 0.5)? * z.log()?)? - &z)?;
    (main + series)? + HALF_LN_2PI - shift
}

/// Give `t` extra trailing unit dimensions so a per-chain scalar broadcasts
/// against a matrix. In a batched evaluation a scalar site is `[chains, 1]`;
/// multiplying it into an `[n, n]` matrix needs `[chains, 1, 1]`. Outside a
/// batch the result is a tensor that broadcasts like the scalar.
pub fn expand_scalar(t: &Tensor) -> Result<Tensor> {
    t.unsqueeze(t.rank())
}

/// Log density of a multivariate normal with covariance `cov`, evaluated at
/// the residual `resid = x - mean`. For a residual of shape `[n]` and a
/// covariance `[n, n]` the result is a rank-0 tensor; with a leading batch
/// dimension on `cov`, and optionally on `resid`, it has shape `[batch, 1]`.
///
/// candle has no Cholesky factorization, so this function copies `cov` and
/// `resid` to the host, factors in `f64` there (with `faer`, multithreaded),
/// and returns a tensor whose value is the log density and whose gradient with
/// respect to `cov` and `resid` is the analytic one:
///
/// ```text
/// d/dK = 0.5 (a a^T - K^-1),   d/dr = -a,   a = K^-1 r.
/// ```
///
/// The kernel matrix and everything upstream of it still run on the device;
/// the `O(n^3)` factorization does not. If a covariance is not positive
/// definite its result is `-inf` with zero gradient, which a sampler treats as
/// a rejection.
pub fn mvn_log_prob(resid: &Tensor, cov: &Tensor) -> Result<Tensor> {
    let n = resid.dims().last().copied().unwrap_or(0);
    let (batch, batched) = match *cov.dims() {
        [a, b] if a == n && b == n => (1, false),
        [c, a, b] if a == n && b == n => (c, true),
        _ => candle_core::bail!(
            "mvn_log_prob: covariance has shape {:?}, expected [{n}, {n}] or [batch, {n}, {n}]",
            cov.dims()
        ),
    };
    let resid = match (batched, resid.rank()) {
        (false, 1) => resid.unsqueeze(0)?,
        (true, 1 | 2) => resid.broadcast_as((batch, n))?,
        _ => candle_core::bail!(
            "mvn_log_prob: residual {:?} does not match covariance {:?}",
            resid.dims(),
            cov.dims()
        ),
    };
    let (r, k) = (to_host(&resid)?, to_host(cov)?);
    let mut g_cov = vec![0.0; batch * n * n];
    let mut g_resid = vec![0.0; batch * n];
    let values: Vec<f64> = g_cov
        .par_chunks_mut(n * n)
        .zip(g_resid.par_chunks_mut(n))
        .enumerate()
        .map(|(c, (gk, gr))| mvn_host(&k[c * n * n..(c + 1) * n * n], &r[c * n..(c + 1) * n], gk, gr))
        .collect();

    // value + <K - stop(K), dK> + <r - stop(r), dr>: the two inner products
    // are exactly zero and carry the gradient.
    let shape: &[usize] = if batched { &[batch, 1] } else { &[] };
    let (dtype, device) = (cov.dtype(), cov.device());
    let g_cov = tensor(&g_cov, cov.shape(), dtype, device)?;
    let g_resid = tensor(&g_resid, (batch, n), dtype, device)?;
    let d_cov = ((cov - cov.detach())? * g_cov)?;
    let d_cov = d_cov.reshape((batch, n * n))?.sum(1)?;
    let d_resid = ((&resid - resid.detach())? * g_resid)?.sum(1)?;
    let value = tensor(&values, batch, dtype, device)?;
    ((d_cov + d_resid)? + value)?.reshape(shape)
}

/// Value and gradients of one multivariate normal log density, `k` row-major.
fn mvn_host(k: &[f64], r: &[f64], g_cov: &mut [f64], g_resid: &mut [f64]) -> f64 {
    let n = r.len();
    let k = MatRef::from_row_major_slice(k, n, n);
    let Ok(llt) = k.llt(Side::Lower) else {
        return f64::NEG_INFINITY;
    };
    let alpha = llt.solve(ColRef::from_slice(r));
    let logdet: f64 = 2.0 * (0..n).map(|i| llt.L()[(i, i)].ln()).sum::<f64>();
    let quad: f64 = r.iter().enumerate().map(|(i, v)| v * alpha[i]).sum();
    let value = -0.5 * (quad + logdet) - n as f64 * HALF_LN_2PI;
    if !value.is_finite() {
        return f64::NEG_INFINITY;
    }
    let inv = llt.inverse();
    for i in 0..n {
        g_resid[i] = -alpha[i];
        // The inverse is symmetric, so read it along faer's contiguous columns.
        let column = inv.col(i);
        for (j, g) in g_cov[i * n..(i + 1) * n].iter_mut().enumerate() {
            *g = 0.5 * (alpha[i] * alpha[j] - column[j]);
        }
    }
    value
}

/// A constant design matrix prepared for repeated products with a parameter.
///
/// `x.matmul(beta)` works, but candle's backward pass for it is wasteful when
/// `x` is data: it forms the `n x d` gradient with respect to `x` and copies a
/// transposed `x` on every call. `Design` stores a contiguous transpose once
/// and its products back-propagate only into the parameter, as `x^T g`. The
/// cost is a second copy of the matrix on the device.
#[derive(Clone, Debug)]
pub struct Design {
    x: Tensor,
    xt: Tensor,
}

impl Design {
    /// Prepare the `n x d` matrix `x`.
    pub fn new(x: &Tensor) -> Result<Self> {
        if x.rank() != 2 {
            candle_core::bail!("Design expects a matrix, got shape {:?}", x.dims());
        }
        Ok(Design {
            x: x.detach().contiguous()?,
            xt: x.detach().t()?.contiguous()?,
        })
    }

    /// The matrix itself.
    pub fn matrix(&self) -> &Tensor {
        &self.x
    }

    /// `x @ w` for a `d x k` matrix `w`; the result is `n x k`.
    pub fn matmul(&self, w: &Tensor) -> Result<Tensor> {
        let d = self.x.dim(1)?;
        if w.rank() != 2 || w.dim(0)? != d {
            candle_core::bail!("Design::matmul: expected [{d}, k], got {:?}", w.dims());
        }
        let op = DesignProduct {
            other: self.xt.clone(),
            data_first: true,
        };
        self.x.apply_op2(&w.contiguous()?, op)
    }

    /// The linear predictor `x @ beta`. A vector `beta` of length `d` gives a
    /// vector of length `n`; in a batched evaluation `beta` is `[chains, d]`
    /// and the result is `[chains, n]`.
    pub fn matvec(&self, beta: &Tensor) -> Result<Tensor> {
        if beta.rank() == 1 {
            return self.matmul(&beta.unsqueeze(1)?)?.squeeze(1);
        }
        let d = self.x.dim(1)?;
        if beta.rank() != 2 || beta.dim(1)? != d {
            candle_core::bail!(
                "Design::matvec: expected [{d}] or [chains, {d}], got {:?}",
                beta.dims()
            );
        }
        let op = DesignProduct {
            other: self.x.clone(),
            data_first: false,
        };
        beta.contiguous()?.apply_op2(&self.xt, op)
    }

    /// `x^T @ r`, the transpose of [`matvec`](Self::matvec): `[n]` to `[d]`, or
    /// `[chains, n]` to `[chains, d]`.
    pub fn tr_matvec(&self, r: &Tensor) -> Result<Tensor> {
        if r.rank() == 1 {
            self.xt.matmul(&r.unsqueeze(1)?)?.squeeze(1)
        } else {
            rows_times(r, &self.x, &self.xt)
        }
    }
}

/// `r @ a` for `r` of shape `[c, n]` and `a` of shape `[n, d]`, given also the
/// contiguous transpose of `a`.
///
/// Metal's matrix-matrix kernel is slow when the dimension summed over is long
/// (4 ms for `[4, 100000] @ [100000, 64]`, against 0.3 ms for four
/// matrix-vector products), so there each row is a product of its own.
fn rows_times(r: &Tensor, a: &Tensor, at: &Tensor) -> Result<Tensor> {
    let (c, n) = r.dims2()?;
    if !r.device().is_metal() || n < 1024 {
        return r.contiguous()?.matmul(a);
    }
    let row = |i| {
        at.matmul(&r.narrow(0, i, 1)?.contiguous()?.reshape((n, 1))?)?
            .reshape((1, ()))
    };
    Tensor::cat(&(0..c).map(row).collect::<Result<Vec<_>>>()?, 0)
}

/// A product of the data matrix (or its transpose) with a parameter.
struct DesignProduct {
    /// The transpose of the data operand, used by the backward pass.
    other: Tensor,
    /// Whether the data is the left operand.
    data_first: bool,
}

/// The `(batch, rows, columns, inner)` tuple candle's backends expect for
/// `[rows, inner] @ [inner, columns]`.
fn product_dims(l1: &Layout, l2: &Layout) -> Result<(usize, usize, usize, usize)> {
    let (rows, inner) = l1.shape().dims2()?;
    let (inner2, cols) = l2.shape().dims2()?;
    if inner != inner2 {
        candle_core::bail!("design product: inner dimensions {inner} and {inner2} differ");
    }
    Ok((1, rows, cols, inner))
}

impl CustomOp2 for DesignProduct {
    fn name(&self) -> &'static str {
        "design-product"
    }

    fn cpu_fwd(
        &self,
        s1: &CpuStorage,
        l1: &Layout,
        s2: &CpuStorage,
        l2: &Layout,
    ) -> Result<(CpuStorage, Shape)> {
        let bmnk = product_dims(l1, l2)?;
        Ok((s1.matmul(s2, bmnk, l1, l2)?, (bmnk.1, bmnk.2).into()))
    }

    fn cuda_fwd(
        &self,
        s1: &CudaStorage,
        l1: &Layout,
        s2: &CudaStorage,
        l2: &Layout,
    ) -> Result<(CudaStorage, Shape)> {
        let bmnk = product_dims(l1, l2)?;
        Ok((s1.matmul(s2, bmnk, l1, l2)?, (bmnk.1, bmnk.2).into()))
    }

    fn metal_fwd(
        &self,
        s1: &MetalStorage,
        l1: &Layout,
        s2: &MetalStorage,
        l2: &Layout,
    ) -> Result<(MetalStorage, Shape)> {
        let bmnk = product_dims(l1, l2)?;
        Ok((s1.matmul(s2, bmnk, l1, l2)?, (bmnk.1, bmnk.2).into()))
    }

    fn bwd(
        &self,
        _x: &Tensor,
        w: &Tensor,
        _res: &Tensor,
        grad: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        if self.data_first {
            Ok((None, Some(self.other.matmul(&grad.contiguous()?)?)))
        } else {
            // `w` is the contiguous transpose of `other`.
            Ok((Some(rows_times(grad, &self.other, w)?), None))
        }
    }
}
