//! Tensor functions that candle does not provide and probabilistic models need.
//!
//! Everything here is built from candle's differentiable primitives and stays
//! on the tensor's device, with one exception: [`mvn_log_prob`] factors the
//! covariance on the host (see its documentation).

use candle_core::backend::BackendStorage;
use candle_core::{
    CpuStorage, CudaStorage, CustomOp2, DType, Device, Layout, MetalStorage, Result, Shape, Tensor,
};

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

/// Log density of a multivariate normal with covariance `cov`, evaluated at
/// the residual `resid = x - mean`. `resid` has `n` elements and `cov` is
/// `n x n`; the result is a rank-0 tensor.
///
/// candle has no Cholesky factorization, so this function copies `cov` and
/// `resid` to the host, factors in `f64` there, and returns a tensor whose
/// value is the log density and whose gradient with respect to `cov` and
/// `resid` is the analytic one:
///
/// ```text
/// d/dK = 0.5 (a a^T - K^-1),   d/dr = -a,   a = K^-1 r.
/// ```
///
/// The kernel matrix and everything upstream of it still run on the device;
/// the `O(n^3)` factorization does not. If `cov` is not positive definite the
/// result is `-inf` with zero gradient, which a sampler treats as a rejection.
pub fn mvn_log_prob(resid: &Tensor, cov: &Tensor) -> Result<Tensor> {
    let n = resid.elem_count();
    if cov.dims() != [n, n] {
        candle_core::bail!(
            "mvn_log_prob: covariance has shape {:?}, expected [{n}, {n}]",
            cov.dims()
        );
    }
    let r = to_host(resid)?;
    let k = to_host(cov)?;
    let Some(l) = pyroxide::linalg::cholesky(&k, n) else {
        return scalar_like(f64::NEG_INFINITY, resid);
    };
    let mut tmp = vec![0.0; n];
    let mut alpha = vec![0.0; n];
    pyroxide::linalg::solve_lower(&l, n, &r, &mut tmp);
    pyroxide::linalg::solve_lower_transpose(&l, n, &tmp, &mut alpha);
    let quad: f64 = r.iter().zip(&alpha).map(|(a, b)| a * b).sum();
    let logdet: f64 = 2.0 * (0..n).map(|i| l[i * n + i].ln()).sum::<f64>();
    let value = -0.5 * quad - 0.5 * logdet - n as f64 * HALF_LN_2PI;

    let Some(mut g_cov) = pyroxide::linalg::spd_inverse(&k, n) else {
        return scalar_like(f64::NEG_INFINITY, resid);
    };
    for i in 0..n {
        for j in 0..n {
            g_cov[i * n + j] = 0.5 * (alpha[i] * alpha[j] - g_cov[i * n + j]);
        }
    }
    let g_resid: Vec<f64> = alpha.iter().map(|a| -a).collect();

    // value + <K - stop(K), dK> + <r - stop(r), dr>: the two inner products
    // are exactly zero and carry the gradient.
    let g_cov = tensor(&g_cov, (n, n), cov.dtype(), cov.device())?;
    let g_resid = tensor(&g_resid, resid.shape(), resid.dtype(), resid.device())?;
    let d_cov = ((cov - cov.detach())? * g_cov)?.sum_all()?;
    let d_resid = ((resid - resid.detach())? * g_resid)?.sum_all()?;
    (d_cov + d_resid)? + value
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
        self.x
            .apply_op2(&w.contiguous()?, DesignProduct { xt: self.xt.clone() })
    }

    /// `x @ beta` for a vector `beta` of length `d`; the result has length `n`.
    pub fn matvec(&self, beta: &Tensor) -> Result<Tensor> {
        self.matmul(&beta.unsqueeze(1)?)?.squeeze(1)
    }
}

struct DesignProduct {
    xt: Tensor,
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
        _w: &Tensor,
        _res: &Tensor,
        grad: &Tensor,
    ) -> Result<(Option<Tensor>, Option<Tensor>)> {
        Ok((None, Some(self.xt.matmul(grad)?)))
    }
}
