//! pyroxide side of the GPU comparison with NumPyro (`benchmarks/gpu`).
//!
//! ```text
//! gpu_bench <grad|nuts|batched> <scalar|cpu|gpu> <logreg|gp> <n> <d> [chains] [warmup] [samples] [seed]
//! ```
//! `nuts` evaluates each chain on its own; `batched` evaluates all chains in one
//! tensor program. Prints one JSON line.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use candle_core::{Device, Result, Tensor};
use pyroxide::dist as sd;
use pyroxide::infer::{Batched, HmcKernel, ModelPotential, Potential, MCMC};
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

enum Tens {
    Logreg { x: Design, y: Tensor },
    Gp { d2: Tensor, eye: Tensor, y: Tensor },
}
impl TensorModel for Tens {
    fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
        match self {
            Tens::Logreg { x, y } => {
                let alpha = h.sample("alpha", Normal::new(0.0, 2.5), ())?;
                let beta = h.sample("beta", Normal::new(0.0, 1.0), x.matrix().dim(1)?)?;
                h.observe("y", BernoulliLogitGlm::new(x, &alpha, &beta), y)
            }
            Tens::Gp { d2, eye, y } => {
                let amp = expand_scalar(&h.sample("amplitude", LogNormal::new(0.0, 1.0), ())?)?;
                let len = expand_scalar(&h.sample("length", LogNormal::new(0.0, 1.0), ())?)?;
                let noise = expand_scalar(&h.sample("noise", HalfNormal::new(0.5), ())?)?;
                let k = d2.broadcast_div(&len.sqr()?)?.affine(-0.5, 0.0)?.exp()?;
                let k = k.broadcast_mul(&amp.sqr()?)?;
                let k = k.broadcast_add(&eye.broadcast_mul(&(noise.sqr()? + 1e-4)?)?)?;
                h.observe("y", MultivariateNormal::new(0.0, &k), y)
            }
        }
    }
}

/// Counts gradient evaluations.
struct Counting<P> {
    inner: P,
    n: AtomicU64,
}
impl<P: Potential> Potential for Counting<P> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn value(&self, z: &[f64]) -> f64 {
        self.inner.value(z)
    }
    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        self.n.fetch_add(1, Ordering::Relaxed);
        self.inner.value_and_grad(z, grad)
    }
    fn coordinates_chains(&self) -> bool {
        self.inner.coordinates_chains()
    }
    fn chain_started(&self, chain: usize) {
        self.inner.chain_started(chain)
    }
    fn chain_finished(&self, chain: usize) {
        self.inner.chain_finished(chain)
    }
}

fn read(name: &str) -> Vec<f64> {
    let path = format!("{}/../../benchmarks/gpu/data/{name}", env!("CARGO_MANIFEST_DIR"));
    let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{path}: {e} (run numpyro_gpu.py data)"));
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f64::from(f32::from_le_bytes(*b)))
        .collect()
}

struct Args {
    mode: String,
    backend: String,
    model: String,
    n: usize,
    d: usize,
    chains: usize,
    warmup: usize,
    samples: usize,
    seed: u64,
}

fn bench<P: Potential>(p: P, a: &Args) {
    let head = format!(
        r#""system":"pyroxide","backend":"{}","model":"{}","n":{},"d":{},"mode":"{}""#,
        a.backend, a.model, a.n, a.d, a.mode
    );
    let p = Counting {
        inner: p,
        n: AtomicU64::new(0),
    };
    if a.mode == "grad" {
        let z = vec![0.1; p.dim()];
        let mut g = vec![0.0; p.dim()];
        let mut v = p.value_and_grad(&z, &mut g);
        let (mut ts, start) = (Vec::new(), Instant::now());
        while ts.len() < 5 || (start.elapsed().as_secs_f64() < 1.0 && ts.len() < 300) {
            let t = Instant::now();
            v = std::hint::black_box(p.value_and_grad(&z, &mut g));
            ts.push(1e3 * t.elapsed().as_secs_f64());
        }
        ts.sort_by(f64::total_cmp);
        println!("{{{head},\"ms\":{:.5},\"value\":{v:.3}}}", ts[ts.len() / 2]);
        return;
    }
    let start = Instant::now();
    let s = MCMC::new(HmcKernel::nuts(&p), a.warmup, a.samples)
        .num_chains(a.chains)
        .progress(false)
        .run(a.seed);
    let secs = start.elapsed().as_secs_f64();
    let z = s.get("z");
    let min_ess = (0..z.len)
        .map(|j| pyroxide::diagnostics::effective_sample_size(&z.column_per_chain(j), true))
        .fold(f64::INFINITY, f64::min);
    println!(
        "{{{head},\"chains\":{},\"seconds\":{secs:.3},\"leapfrogs\":{},\"min_ess\":{min_ess:.1},\"means\":{:?}}}",
        a.chains,
        p.n.load(Ordering::Relaxed),
        &s.get("z").mean()[..p.dim().min(4)]
    );
}

fn main() -> Result<()> {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let num = |i: usize, default: usize| v.get(i).and_then(|s| s.parse().ok()).unwrap_or(default);
    let a = Args {
        mode: v[0].clone(),
        backend: v[1].clone(),
        model: v[2].clone(),
        n: num(3, 100_000),
        d: num(4, 64),
        chains: num(5, 1),
        warmup: num(6, 200),
        samples: num(7, 200),
        seed: num(8, 0) as u64,
    };
    let x = read(&format!("{}_{}_{}_x.bin", a.model, a.n, a.d));
    let y = read(&format!("{}_{}_{}_y.bin", a.model, a.n, a.d));
    if a.backend == "scalar" {
        assert_eq!(
            a.model, "logreg",
            "the scalar baseline is only written for logreg"
        );
        let m = Scalar { x, y, d: a.d };
        bench(ModelPotential::new(&m), &a);
        return Ok(());
    }
    let device = match a.backend.as_str() {
        "cpu" => Device::Cpu,
        "gpu" if cfg!(feature = "cuda") => Device::new_cuda(0)?,
        "gpu" => Device::new_metal(0)?,
        other => panic!("unknown backend {other}"),
    };
    let t = default_dtype(&device);
    let y = tensor(&y, a.n, t, &device)?;
    let m = if a.model == "logreg" {
        Tens::Logreg {
            x: Design::new(&tensor(&x, (a.n, a.d), t, &device)?)?,
            y,
        }
    } else {
        let x = tensor(&x, (a.n, 1), t, &device)?;
        Tens::Gp {
            d2: x.broadcast_sub(&x.t()?)?.sqr()?,
            eye: Tensor::eye(a.n, t, &device)?,
            y,
        }
    };
    let p = TensorModelPotential::new(&m, &device)?;
    if a.mode == "batched" {
        let p = Batched::new(p.vectorize()?, a.chains);
        bench(&p, &a);
        let used = p.num_requests() as f64 / (p.num_evaluations() * a.chains as u64) as f64;
        eprintln!(
            "{} device evaluations, {:.0}% of rows used",
            p.num_evaluations(),
            100.0 * used
        );
    } else {
        bench(p, &a);
    }
    Ok(())
}
