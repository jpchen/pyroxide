//! Bayesian logistic regression on a large table, fitted with NUTS on the
//! scalar tape and on a tensor backend, with wall-clock time for each.
//!
//! ```text
//! cargo run --release -p pyroxide-candle --features metal --example logistic_gpu
//! cargo run --release -p pyroxide-candle --features metal --example logistic_gpu -- 500000 64 4
//! ```
//!
//! Arguments: rows, columns, chains. Without a GPU feature the tensor run
//! uses candle's CPU backend.

use std::time::Instant;

use candle_core::{Device, Result, Tensor};
use pyroxide::dist as sd;
use pyroxide::infer::{HmcKernel, ModelPotential, Potential, Samples, MCMC};
use pyroxide::model::{Handler, Model};
use pyroxide::Real;
use pyroxide_candle::prelude::*;

struct Scalar {
    x: Vec<f64>,
    y: Vec<f64>,
    d: usize,
}
impl Model for Scalar {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let alpha = h.sample("alpha", sd::Normal::new(0.0, 2.5));
        let beta = h.sample_vec("beta", sd::Normal::new(0.0, 1.0).expand(self.d));
        h.observe(
            "y",
            sd::BernoulliLogitGlm::new(&self.x, self.d, alpha, &beta),
            &self.y,
        );
    }
}

struct Tens {
    x: Design,
    y: Tensor,
}
impl TensorModel for Tens {
    fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
        let alpha = h.sample("alpha", Normal::new(0.0, 2.5), ())?;
        let beta = h.sample("beta", Normal::new(0.0, 1.0), self.x.matrix().dim(1)?)?;
        let eta = self.x.matvec(&beta)?.broadcast_add(&alpha)?;
        h.observe("y", Bernoulli::logits(eta), &self.y)
    }
}

fn simulate(n: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut unif = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let beta: Vec<f64> = (0..d).map(|j| 0.5 * ((j as f64) * 1.3).sin()).collect();
    let mut x = Vec::with_capacity(n * d);
    let mut y = Vec::with_capacity(n);
    for _ in 0..n {
        let mut eta = -0.3;
        for b in &beta {
            let v = 2.0 * unif() - 1.0;
            eta += b * v;
            x.push(v);
        }
        y.push(f64::from(unif() < 1.0 / (1.0 + (-eta).exp())));
    }
    (x, y)
}

fn fit<P: Potential>(potential: P, chains: usize) -> (Samples, f64) {
    let start = Instant::now();
    let samples = MCMC::new(HmcKernel::nuts(potential), 200, 200)
        .num_chains(chains)
        .progress(false)
        .run(0);
    (samples, start.elapsed().as_secs_f64())
}

fn main() -> Result<()> {
    let args: Vec<usize> = std::env::args().skip(1).filter_map(|a| a.parse().ok()).collect();
    let n = args.first().copied().unwrap_or(200_000);
    let d = args.get(1).copied().unwrap_or(32);
    let chains = args.get(2).copied().unwrap_or(1);

    let device = if cfg!(feature = "metal") {
        Device::new_metal(0)?
    } else if cfg!(feature = "cuda") {
        Device::new_cuda(0)?
    } else {
        Device::Cpu
    };
    let dtype = default_dtype(&device);
    println!(
        "{n} rows, {d} columns, {chains} chain(s); tensor device {:?} ({dtype:?})",
        device.location()
    );

    let (x, y) = simulate(n, d);
    let tens = Tens {
        x: Design::new(&tensor(&x, (n, d), dtype, &device)?)?,
        y: tensor(&y, n, dtype, &device)?,
    };
    let (gpu, t_gpu) = fit(TensorModelPotential::new(&tens, &device)?, chains);
    println!("tensor backend: {t_gpu:.1} s");

    let scalar = Scalar { x, y, d };
    let (cpu, t_cpu) = fit(ModelPotential::new(&scalar), chains);
    println!("scalar tape:    {t_cpu:.1} s  ({:.1}x)", t_cpu / t_gpu);

    let (a, b) = (gpu.get("beta").mean(), cpu.get("beta").mean());
    let gap = a.iter().zip(&b).map(|(u, v)| (u - v).abs()).fold(0.0, f64::max);
    println!("largest gap between posterior means of beta: {gap:.4}");
    Ok(())
}
