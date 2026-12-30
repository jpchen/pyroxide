//! Stage 1: tensor potentials against the scalar tape.

#![allow(clippy::needless_range_loop)]

use candle_core::{DType, Device, Tensor};
use pyroxide::prelude::*;
use pyroxide_candle::ops::{self, tensor};
use pyroxide_candle::CandlePotential;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution as _, StandardNormal};
use rand_xoshiro::Xoshiro256PlusPlus;

struct Logistic {
    x: Vec<f64>, // row-major n x d
    y: Vec<f64>,
    n: usize,
    d: usize,
}

fn logistic_data(n: usize, d: usize, seed: u64) -> Logistic {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    let beta: Vec<f64> = (0..d).map(|j| 0.5 - 0.3 * j as f64).collect();
    let mut x = Vec::with_capacity(n * d);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let row: Vec<f64> = (0..d)
            .map(|_| -> f64 { StandardNormal.sample(&mut rng) })
            .collect();
        let eta: f64 = 0.2 + row.iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>();
        y.push(f64::from(rng.random::<f64>() < 1.0 / (1.0 + (-eta).exp())));
        x.extend(row);
    }
    Logistic { x, y, n, d }
}

impl Model for Logistic {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let alpha = h.sample("alpha", Normal::new(0.0, 2.5));
        let beta = h.sample_vec("beta", Normal::new(0.0, 1.0).expand(self.d));
        let eta: Vec<R> = (0..self.n)
            .map(|i| {
                let mut e = alpha;
                for j in 0..self.d {
                    e += beta[j] * self.x[i * self.d + j];
                }
                e
            })
            .collect();
        h.observe("y", Bernoulli::logits(&eta), &self.y);
    }
}

/// The same log joint as [`Logistic`], as a tensor program. `z = [alpha, beta]`.
fn logistic_tensor(
    data: &Logistic,
    dtype: DType,
    device: &Device,
) -> CandlePotential<impl Fn(&Tensor) -> candle_core::Result<Tensor> + Send + Sync> {
    let x = tensor(&data.x, (data.n, data.d), dtype, device).unwrap();
    let y = tensor(&data.y, data.n, dtype, device).unwrap();
    let d = data.d;
    CandlePotential::with_dtype(d + 1, device, dtype, move |z: &Tensor| {
        let alpha = z.narrow(0, 0, 1)?;
        let beta = z.narrow(0, 1, d)?;
        let eta = x.matmul(&beta.unsqueeze(1)?)?.squeeze(1)?.broadcast_add(&alpha)?;
        let lik = ((&y * &eta)? - ops::softplus(&eta)?)?.sum_all()?;
        let prior_a = (alpha.sqr()?.sum_all()?.affine(-0.5 / 6.25, 0.0)? - (ops::HALF_LN_2PI + 2.5f64.ln()))?;
        let prior_b = (beta.sqr()?.sum_all()?.affine(-0.5, 0.0)? - d as f64 * ops::HALF_LN_2PI)?;
        lik + prior_a + prior_b
    })
    .unwrap()
}

fn random_point(dim: usize, seed: u64) -> Vec<f64> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(seed);
    (0..dim)
        .map(|_| {
            let v: f64 = StandardNormal.sample(&mut rng);
            0.7 * v
        })
        .collect()
}

#[test]
fn logistic_regression_matches_the_scalar_tape() {
    let data = logistic_data(400, 5, 1);
    let scalar = ModelPotential::new(&data);
    let tens = logistic_tensor(&data, DType::F64, &Device::Cpu);
    assert_eq!(scalar.dim(), tens.dim());
    for seed in 0..5 {
        let z = random_point(6, seed);
        let (mut g1, mut g2) = (vec![0.0; 6], vec![0.0; 6]);
        let u1 = scalar.value_and_grad(&z, &mut g1);
        let u2 = tens.value_and_grad(&z, &mut g2);
        assert!((u1 - u2).abs() < 1e-8 * u1.abs().max(1.0), "{u1} vs {u2}");
        assert!((tens.value(&z) - u2).abs() < 1e-10);
        for (a, b) in g1.iter().zip(&g2) {
            assert!((a - b).abs() < 1e-8 * a.abs().max(1.0), "{a} vs {b}");
        }
    }
}

#[test]
fn nuts_on_a_tensor_potential_agrees_with_the_scalar_tape() {
    let data = logistic_data(300, 3, 2);
    let run = |samples: &Samples, name: &str| samples.get(name).mean();
    let scalar = MCMC::new(HmcKernel::nuts(ModelPotential::new(&data)), 500, 1000)
        .num_chains(2)
        .progress(false)
        .run(0);
    let tens = MCMC::new(
        HmcKernel::nuts(logistic_tensor(&data, DType::F64, &Device::Cpu)),
        500,
        1000,
    )
    .num_chains(2)
    .progress(false)
    .run(0);
    let z = run(&tens, "z");
    let alpha = run(&scalar, "alpha")[0];
    let beta = run(&scalar, "beta");
    assert!((z[0] - alpha).abs() < 0.05, "{} vs {alpha}", z[0]);
    for j in 0..3 {
        assert!((z[j + 1] - beta[j]).abs() < 0.05, "{} vs {}", z[j + 1], beta[j]);
    }
}

#[test]
fn f32_potential_is_close_to_f64() {
    let data = logistic_data(400, 5, 3);
    let p64 = logistic_tensor(&data, DType::F64, &Device::Cpu);
    let p32 = logistic_tensor(&data, DType::F32, &Device::Cpu);
    let z = random_point(6, 9);
    let (mut g1, mut g2) = (vec![0.0; 6], vec![0.0; 6]);
    let u1 = p64.value_and_grad(&z, &mut g1);
    let u2 = p32.value_and_grad(&z, &mut g2);
    assert!((u1 - u2).abs() < 1e-4 * u1.abs());
    for (a, b) in g1.iter().zip(&g2) {
        assert!((a - b).abs() < 1e-3 * a.abs().max(1.0), "{a} vs {b}");
    }
}

#[test]
fn shape_errors_surface_at_construction() {
    let bad = CandlePotential::new(3, &Device::Cpu, |z: &Tensor| z.narrow(0, 0, 7));
    assert!(bad.is_err());
}

#[test]
fn lgamma_and_softplus_match_the_host_functions() {
    let xs = [1e-3, 0.3, 1.0, 2.5, 7.0, 40.0, 1e4];
    let t = tensor(&xs, xs.len(), DType::F64, &Device::Cpu).unwrap();
    let got = ops::to_host(&ops::lgamma(&t).unwrap()).unwrap();
    for (x, g) in xs.iter().zip(got) {
        let want = pyroxide::special::ln_gamma(*x);
        assert!(
            (g - want).abs() < 1e-10 * want.abs().max(1.0),
            "lgamma({x}): {g} vs {want}"
        );
    }
    let xs = [-800.0, -3.0, 0.0, 2.0, 800.0];
    let t = tensor(&xs, xs.len(), DType::F64, &Device::Cpu).unwrap();
    let got = ops::to_host(&ops::softplus(&t).unwrap()).unwrap();
    for (x, g) in xs.iter().zip(got) {
        let want = if *x > 30.0 { *x } else { x.exp().ln_1p() };
        assert!((g - want).abs() < 1e-12 * want.abs().max(1.0), "softplus({x})");
    }
}

/// GP regression with an RBF kernel; `z = [log amplitude, log length, log noise]`.
fn gp_potential(
    n: usize,
    dtype: DType,
    device: &Device,
) -> CandlePotential<impl Fn(&Tensor) -> candle_core::Result<Tensor> + Send + Sync> {
    let xs: Vec<f64> = (0..n).map(|i| 5.0 * i as f64 / n as f64).collect();
    let ys: Vec<f64> = xs.iter().map(|x| x.sin() + 0.1 * (7.0 * x).cos()).collect();
    let x = tensor(&xs, (n, 1), dtype, device).unwrap();
    let y = tensor(&ys, n, dtype, device).unwrap();
    let d2 = x.broadcast_sub(&x.t().unwrap()).unwrap().sqr().unwrap();
    let eye = Tensor::eye(n, dtype, device).unwrap();
    CandlePotential::with_dtype(3, device, dtype, move |z: &Tensor| {
        let amp2 = z.narrow(0, 0, 1)?.affine(2.0, 0.0)?.exp()?;
        let len2 = z.narrow(0, 1, 1)?.affine(2.0, 0.0)?.exp()?;
        let noise2 = z.narrow(0, 2, 1)?.affine(2.0, 0.0)?.exp()?;
        let k = d2
            .broadcast_div(&len2)?
            .affine(-0.5, 0.0)?
            .exp()?
            .broadcast_mul(&amp2)?;
        let k = (k + eye.broadcast_mul(&(noise2 + 1e-6)?)?)?;
        // Standard normal priors on the log hyperparameters.
        ops::mvn_log_prob(&y, &k)? + z.sqr()?.sum_all()?.affine(-0.5, 0.0)?
    })
    .unwrap()
}

#[test]
fn gp_marginal_likelihood_gradient_matches_finite_differences() {
    let p = gp_potential(40, DType::F64, &Device::Cpu);
    let z = [0.2, -0.3, -1.5];
    let mut g = [0.0; 3];
    let u = p.value_and_grad(&z, &mut g);
    assert!(u.is_finite());
    for i in 0..3 {
        let h = 1e-6;
        let (mut zp, mut zm) = (z, z);
        zp[i] += h;
        zm[i] -= h;
        let fd = (p.value(&zp) - p.value(&zm)) / (2.0 * h);
        assert!((fd - g[i]).abs() < 1e-5 * fd.abs().max(1.0), "{fd} vs {}", g[i]);
    }
}

#[test]
fn gp_value_matches_the_scalar_multivariate_normal() {
    let n = 12;
    let p = gp_potential(n, DType::F64, &Device::Cpu);
    let z = [0.1, 0.4, -1.0];
    let xs: Vec<f64> = (0..n).map(|i| 5.0 * i as f64 / n as f64).collect();
    let ys: Vec<f64> = xs.iter().map(|x| x.sin() + 0.1 * (7.0 * x).cos()).collect();
    let (a2, l2, s2) = ((2.0 * z[0]).exp(), (2.0 * z[1]).exp(), (2.0 * z[2]).exp());
    let mut k = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            k[i * n + j] = a2 * (-0.5 * (xs[i] - xs[j]).powi(2) / l2).exp();
        }
        k[i * n + i] += s2 + 1e-6;
    }
    let l = pyroxide::linalg::cholesky(&k, n).unwrap();
    let mut w = vec![0.0; n];
    pyroxide::linalg::solve_lower(&l, n, &ys, &mut w);
    let quad: f64 = w.iter().map(|v| v * v).sum();
    let logdet: f64 = (0..n).map(|i| l[i * n + i].ln()).sum::<f64>() * 2.0;
    let lp =
        -0.5 * quad - 0.5 * logdet - n as f64 * ops::HALF_LN_2PI - 0.5 * z.iter().map(|v| v * v).sum::<f64>();
    assert!((p.value(&z) + lp).abs() < 1e-9 * lp.abs());
}

fn design_agrees_with_matmul(dtype: DType, device: &Device, tol: f64) {
    let (n, d, k) = (50, 4, 3);
    let xs: Vec<f64> = (0..n * d).map(|i| (i as f64 * 0.37).sin()).collect();
    let ws: Vec<f64> = (0..d * k).map(|i| (i as f64 * 0.91).cos()).collect();
    let x = tensor(&xs, (n, d), dtype, device).unwrap();
    let design = ops::Design::new(&x).unwrap();
    // A nonlinear function of the product, so the gradient depends on it.
    let run = |use_design: bool| {
        let w = candle_core::Var::from_tensor(&tensor(&ws, (d, k), dtype, device).unwrap()).unwrap();
        let prod = if use_design {
            design.matmul(w.as_tensor()).unwrap()
        } else {
            x.matmul(w.as_tensor()).unwrap()
        };
        assert_eq!(prod.dims(), [n, k]);
        let loss = prod.sqr().unwrap().sum_all().unwrap();
        let grads = loss.backward().unwrap();
        (
            ops::to_host(&prod).unwrap(),
            ops::to_host(grads.get(w.as_tensor()).unwrap()).unwrap(),
        )
    };
    let (p1, g1) = run(true);
    let (p2, g2) = run(false);
    for (a, b) in p1.iter().zip(&p2).chain(g1.iter().zip(&g2)) {
        assert!((a - b).abs() < tol * b.abs().max(1.0), "{a} vs {b}");
    }
    // The vector form.
    let beta = tensor(&ws[..d], d, dtype, device).unwrap();
    let v1 = ops::to_host(&design.matvec(&beta).unwrap()).unwrap();
    let v2 = ops::to_host(&x.matmul(&beta.unsqueeze(1).unwrap()).unwrap()).unwrap();
    assert_eq!(v1.len(), n);
    for (a, b) in v1.iter().zip(&v2) {
        assert!((a - b).abs() < tol * b.abs().max(1.0));
    }
}

#[test]
fn design_product_matches_matmul_in_value_and_gradient() {
    design_agrees_with_matmul(DType::F64, &Device::Cpu, 1e-12);
    design_agrees_with_matmul(DType::F32, &Device::Cpu, 1e-5);
}

#[cfg(feature = "metal")]
mod metal {
    use super::*;

    #[test]
    fn design_product_on_metal() {
        design_agrees_with_matmul(DType::F32, &Device::new_metal(0).unwrap(), 1e-4);
    }

    #[test]
    fn metal_matches_cpu_to_single_precision() {
        let device = Device::new_metal(0).unwrap();
        let data = logistic_data(2000, 8, 4);
        let cpu = logistic_tensor(&data, DType::F64, &Device::Cpu);
        let gpu = logistic_tensor(&data, DType::F32, &device);
        let z = random_point(9, 5);
        let (mut g1, mut g2) = (vec![0.0; 9], vec![0.0; 9]);
        let u1 = cpu.value_and_grad(&z, &mut g1);
        let u2 = gpu.value_and_grad(&z, &mut g2);
        assert!((u1 - u2).abs() < 1e-4 * u1.abs(), "{u1} vs {u2}");
        for (a, b) in g1.iter().zip(&g2) {
            assert!((a - b).abs() < 2e-3 * a.abs().max(1.0), "{a} vs {b}");
        }
    }

    #[test]
    fn nuts_runs_on_metal() {
        let device = Device::new_metal(0).unwrap();
        let data = logistic_data(2000, 3, 6);
        let reference = MCMC::new(HmcKernel::nuts(ModelPotential::new(&data)), 300, 500)
            .progress(false)
            .run(0);
        let gpu = MCMC::new(
            HmcKernel::nuts(logistic_tensor(&data, DType::F32, &device)),
            300,
            500,
        )
        .progress(false)
        .run(0);
        let z = gpu.get("z").mean();
        let beta = reference.get("beta").mean();
        for j in 0..3 {
            assert!((z[j + 1] - beta[j]).abs() < 0.05, "{} vs {}", z[j + 1], beta[j]);
        }
    }

    #[test]
    fn gp_gradient_on_metal() {
        let device = Device::new_metal(0).unwrap();
        let cpu = gp_potential(40, DType::F64, &Device::Cpu);
        let gpu = gp_potential(40, DType::F32, &device);
        let z = [0.2, -0.3, -1.0];
        let (mut g1, mut g2) = ([0.0; 3], [0.0; 3]);
        let u1 = cpu.value_and_grad(&z, &mut g1);
        let u2 = gpu.value_and_grad(&z, &mut g2);
        assert!((u1 - u2).abs() < 2e-2 * u1.abs().max(1.0), "{u1} vs {u2}");
        for (a, b) in g1.iter().zip(&g2) {
            assert!((a - b).abs() < 5e-2 * a.abs().max(1.0), "{a} vs {b}");
        }
    }
}
