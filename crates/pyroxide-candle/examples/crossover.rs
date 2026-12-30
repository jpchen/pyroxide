//! Where does a tensor backend start to pay? Time one gradient of a logistic
//! regression log joint on the scalar tape, on candle's CPU backend and (with
//! `--features metal` or `cuda`) on the GPU, over a grid of data sizes.
//!
//! ```text
//! cargo run --release -p pyroxide-candle --features metal --example crossover
//! ```

use std::time::Instant;

use candle_core::{DType, Device, Result, Tensor};
use pyroxide::dist as sd;
use pyroxide::infer::{ModelPotential, Potential};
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

fn data(n: usize, d: usize) -> (Vec<f64>, Vec<f64>) {
    // A cheap deterministic generator; the values only need to be well scaled.
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let x: Vec<f64> = (0..n * d).map(|_| 2.0 * next() - 1.0).collect();
    let y: Vec<f64> = (0..n).map(|_| f64::from(next() < 0.5)).collect();
    (x, y)
}

/// Median seconds per gradient.
fn time<P: Potential>(p: &P) -> f64 {
    let z: Vec<f64> = (0..p.dim()).map(|i| 0.1 * (i as f64).sin()).collect();
    let mut g = vec![0.0; p.dim()];
    p.value_and_grad(&z, &mut g); // warm up (shader compilation on a GPU)
    let mut times = Vec::new();
    let start = Instant::now();
    while times.len() < 5 || (start.elapsed().as_secs_f64() < 0.5 && times.len() < 200) {
        let t = Instant::now();
        std::hint::black_box(p.value_and_grad(&z, &mut g));
        times.push(t.elapsed().as_secs_f64());
    }
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

fn gpu() -> Option<Device> {
    if cfg!(feature = "metal") {
        Device::new_metal(0).ok()
    } else if cfg!(feature = "cuda") {
        Device::new_cuda(0).ok()
    } else {
        None
    }
}

fn main() -> Result<()> {
    let gpu = gpu();
    println!(
        "{:>9} {:>4} {:>13} {:>13} {:>13} {:>13}",
        "rows", "d", "scalar tape", "candle f64", "candle f32", "gpu f32"
    );
    let ms = |s: f64| format!("{:.3} ms", 1e3 * s);
    for &(n, d) in &[
        (1_000, 8),
        (10_000, 8),
        (100_000, 8),
        (10_000, 64),
        (100_000, 64),
        (500_000, 64),
        (100_000, 256),
    ] {
        let (x, y) = data(n, d);
        let on = |dtype, device: &Device| -> Result<Tens> {
            Ok(Tens {
                x: Design::new(&tensor(&x, (n, d), dtype, device)?)?,
                y: tensor(&y, n, dtype, device)?,
            })
        };
        let m64 = on(DType::F64, &Device::Cpu)?;
        let m32 = on(DType::F32, &Device::Cpu)?;
        let t64 = time(&TensorModelPotential::new(&m64, &Device::Cpu)?);
        let t32 = time(&TensorModelPotential::with_dtype(&m32, &Device::Cpu, DType::F32)?);
        let tg = match &gpu {
            Some(dev) => {
                let m = on(DType::F32, dev)?;
                ms(time(&TensorModelPotential::with_dtype(&m, dev, DType::F32)?))
            }
            None => "-".to_string(),
        };
        let scalar = Scalar {
            x: x.clone(),
            y: y.clone(),
            d,
        };
        let ts = time(&ModelPotential::new(&scalar));
        println!(
            "{n:>9} {d:>4} {:>13} {:>13} {:>13} {tg:>13}",
            ms(ts),
            ms(t64),
            ms(t32)
        );
    }
    Ok(())
}
