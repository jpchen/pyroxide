//! Stage 3: batches of chains in one tensor program.

use candle_core::{DType, Device, Result, Tensor};
use pyroxide::infer::{Batched, HmcKernel, Potential, AIES, ESS, MCMC};
use pyroxide_candle::prelude::*;

/// Logistic regression with a hierarchical scale, written with the fused GLM
/// or with elementwise operations.
struct Logistic {
    x: Design,
    y: Tensor,
    fused: bool,
}
impl Logistic {
    fn new(n: usize, d: usize, fused: bool, device: &Device) -> Self {
        let t = default_dtype(device);
        let xs: Vec<f64> = (0..n * d)
            .map(|i| (1.3 * i as f64 + 0.2 * (i * i % 97) as f64).sin())
            .collect();
        let ys: Vec<f64> = (0..n)
            .map(|i| f64::from(xs[i * d] - 0.5 * xs[i * d + 1] + 0.8 * (7.1 * i as f64).sin() > 0.0))
            .collect();
        Logistic {
            x: Design::new(&tensor(&xs, (n, d), t, device).unwrap()).unwrap(),
            y: tensor(&ys, n, t, device).unwrap(),
            fused,
        }
    }
}
impl TensorModel for Logistic {
    fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
        let alpha = h.sample("alpha", Normal::new(0.0, 2.5), ())?;
        let tau = h.sample("tau", HalfNormal::new(1.0), ())?;
        let beta = h.sample("beta", Normal::new(0.0, tau), self.x.matrix().dim(1)?)?;
        if self.fused {
            h.observe("y", BernoulliLogitGlm::new(&self.x, &alpha, &beta), &self.y)
        } else {
            let eta = self.x.matvec(&beta)?.broadcast_add(&alpha)?;
            h.observe("y", Bernoulli::logits(eta), &self.y)
        }
    }
}

struct Gp {
    d2: Tensor,
    eye: Tensor,
    y: Tensor,
}
impl Gp {
    fn new(n: usize, device: &Device) -> Self {
        let t = default_dtype(device);
        let xs: Vec<f64> = (0..n).map(|i| 6.0 * i as f64 / n as f64).collect();
        let ys: Vec<f64> = xs.iter().map(|x| x.sin() + 0.2 * (31.0 * x).sin()).collect();
        let x = tensor(&xs, (n, 1), t, device).unwrap();
        Gp {
            d2: x.broadcast_sub(&x.t().unwrap()).unwrap().sqr().unwrap(),
            eye: Tensor::eye(n, t, device).unwrap(),
            y: tensor(&ys, n, t, device).unwrap(),
        }
    }
}
impl TensorModel for Gp {
    fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
        let amp = expand_scalar(&h.sample("amplitude", LogNormal::new(0.0, 1.0), ())?)?;
        let len = expand_scalar(&h.sample("length", LogNormal::new(0.0, 1.0), ())?)?;
        let noise = expand_scalar(&h.sample("noise", HalfNormal::new(0.5), ())?)?;
        let k = self.d2.broadcast_div(&len.sqr()?)?.affine(-0.5, 0.0)?.exp()?;
        let k = k.broadcast_mul(&amp.sqr()?)?;
        let k = k.broadcast_add(&self.eye.broadcast_mul(&(noise.sqr()? + 1e-3)?)?)?;
        h.observe("y", MultivariateNormal::new(0.0, &k), &self.y)
    }
}

/// Every support and a matrix-shaped site.
struct Mixed;
impl TensorModel for Mixed {
    fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
        let p = h.sample("p", Beta::new(2.0, 3.0), 4)?;
        let u = h.sample("u", Uniform::new(-1.0, 4.0), ())?;
        let g = h.sample("g", Gamma::new(2.5, u.sqr()?), ())?;
        let w = h.sample("w", StudentT::new(4.0, 0.0, 1.0), (2, 4))?;
        let mean = p.broadcast_mul(&u)?.broadcast_add(&w.sum(w.rank() - 2)?)?;
        let y = tensor(&[0.3, -1.1, 0.4, 2.0], 4, h.dtype(), h.device())?;
        h.observe("y", Normal::new(&mean, &g), &y)?;
        h.observe(
            "k",
            Binomial::logits(10.0, &mean),
            &tensor(&[4., 6., 0., 9.], 4, h.dtype(), h.device())?,
        )?;
        h.factor("extra", &(p.log()? * 0.1)?)
    }
}

/// Batched and one-at-a-time evaluation agree; `vectorize` itself also checks.
fn batch_equals_rows<M: TensorModel>(model: &M, device: &Device, tol: f64) {
    let single = TensorModelPotential::new(model, device).unwrap();
    let batched = TensorModelPotential::new(model, device)
        .unwrap()
        .vectorize()
        .unwrap();
    let d = single.dim();
    for c in [1, 2, 4, 9] {
        let z: Vec<f64> = (0..c * d).map(|i| 0.5 * (2.3 * i as f64).cos()).collect();
        let (mut v1, mut g1) = (vec![0.0; c], vec![0.0; c * d]);
        let (mut v2, mut g2, mut v3) = (v1.clone(), g1.clone(), v1.clone());
        single.value_and_grad_batch(&z, &mut v1, &mut g1);
        batched.value_and_grad_batch(&z, &mut v2, &mut g2);
        batched.value_batch(&z, &mut v3);
        for (a, b) in v1
            .iter()
            .zip(&v2)
            .chain(v1.iter().zip(&v3))
            .chain(g1.iter().zip(&g2))
        {
            assert!((a - b).abs() < tol * a.abs().max(1.0), "{c} chains: {a} vs {b}");
        }
    }
}

fn fused_equals_elementwise(device: &Device, tol: f64) {
    let (a, b) = (
        Logistic::new(200, 5, false, device),
        Logistic::new(200, 5, true, device),
    );
    let a = TensorModelPotential::new(&a, device).unwrap();
    let b = TensorModelPotential::new(&b, device).unwrap();
    let z: Vec<f64> = (0..7).map(|i| 0.4 * (i as f64).sin()).collect();
    let (mut ga, mut gb) = (vec![0.0; 7], vec![0.0; 7]);
    let (ua, ub) = (a.value_and_grad(&z, &mut ga), b.value_and_grad(&z, &mut gb));
    assert!((ua - ub).abs() < tol * ua.abs());
    for (x, y) in ga.iter().zip(&gb) {
        assert!((x - y).abs() < tol * x.abs().max(1.0), "{x} vs {y}");
    }
    let (pa, pb) = (
        a.pointwise_log_likelihood(&z).unwrap(),
        b.pointwise_log_likelihood(&z).unwrap(),
    );
    assert_eq!((pa[0].1.len(), pb[0].1.len()), (200, 200));
}

#[test]
fn batched_evaluation_matches_single_evaluation() {
    let cpu = Device::Cpu;
    batch_equals_rows(&Logistic::new(60, 5, false, &cpu), &cpu, 1e-10);
    batch_equals_rows(&Logistic::new(60, 5, true, &cpu), &cpu, 1e-10);
    batch_equals_rows(&Gp::new(25, &cpu), &cpu, 1e-8);
    batch_equals_rows(&Mixed, &cpu, 1e-10);
}

#[test]
fn fused_glm_matches_the_elementwise_likelihood() {
    fused_equals_elementwise(&Device::Cpu, 1e-10);
}

#[test]
fn a_model_that_assumes_a_fixed_rank_is_rejected() {
    struct Positional;
    impl TensorModel for Positional {
        fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
            let x = h.sample("x", Normal::new(0.0, 1.0), 3)?;
            // Centers over chains, not over elements, once there is a batch.
            let centered = x.broadcast_sub(&x.mean_keepdim(0)?)?;
            h.factor("f", &centered.sqr()?)
        }
    }
    let p = TensorModelPotential::new(&Positional, &Device::Cpu).unwrap();
    assert!(p.vectorize().is_err());
}

fn nuts_batched_matches_unbatched(device: &Device, iters: usize, tol: f64) {
    let m = Logistic::new(300, 4, true, device);
    let run = |batched: bool| {
        let p = TensorModelPotential::new(&m, device).unwrap();
        if batched {
            let k = HmcKernel::nuts(Batched::new(p.vectorize().unwrap(), 4));
            MCMC::new(k, iters, iters).num_chains(4).progress(false).run(0)
        } else {
            MCMC::new(HmcKernel::nuts(p), iters, iters)
                .num_chains(4)
                .progress(false)
                .run(0)
        }
    };
    let (a, b) = (run(true), run(false));
    for (x, y) in a.get("beta").mean().iter().zip(b.get("beta").mean()) {
        assert!((x - y).abs() < tol, "{x} vs {y}");
    }
    // Fixed batch shapes make threaded runs reproducible bit for bit.
    assert_eq!(a.get("beta"), run(true).get("beta"));
}

#[test]
fn nuts_chains_run_in_batches() {
    nuts_batched_matches_unbatched(&Device::Cpu, 300, 0.08);
}

#[test]
fn ensemble_kernels_use_batched_evaluation() {
    let m = Logistic::new(300, 2, true, &Device::Cpu);
    let p = TensorModelPotential::new(&m, &Device::Cpu)
        .unwrap()
        .vectorize()
        .unwrap();
    let reference = MCMC::new(HmcKernel::nuts(&p), 500, 2000).progress(false).run(0);
    let want = reference.get("beta").mean();
    let aies = MCMC::new(AIES::new(&p), 1000, 1000)
        .num_chains(20)
        .progress(false)
        .run(1);
    let ess = MCMC::new(ESS::new(&p), 500, 500)
        .num_chains(20)
        .progress(false)
        .run(1);
    for s in [aies, ess] {
        for (a, b) in s.get("beta").mean().iter().zip(&want) {
            assert!((a - b).abs() < 0.08, "{a} vs {b}");
        }
    }
}

#[cfg(feature = "metal")]
#[test]
fn metal_batches() {
    let device = Device::new_metal(0).unwrap();
    batch_equals_rows(&Logistic::new(500, 5, false, &device), &device, 1e-3);
    batch_equals_rows(&Logistic::new(500, 5, true, &device), &device, 1e-3);
    batch_equals_rows(&Gp::new(25, &device), &device, 2e-2);
    batch_equals_rows(&Mixed, &device, 1e-3);
    fused_equals_elementwise(&device, 1e-3);
    nuts_batched_matches_unbatched(&device, 120, 0.12);
    assert_eq!(default_dtype(&device), DType::F32);
}
