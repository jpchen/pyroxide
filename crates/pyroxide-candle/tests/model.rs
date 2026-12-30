//! Stage 2: tensor models against their scalar twins.

use std::collections::HashMap;

use candle_core::{DType, Device, Result, Tensor};
use pyroxide::dist as sd;
use pyroxide::dist::Distribution;
use pyroxide::infer::{HmcKernel, ModelPotential, Potential, MCMC};
use pyroxide::model::{Handler, Model};
use pyroxide::Real;
use pyroxide_candle::ops::to_host;
use pyroxide_candle::prelude::*;

const CPU: Device = Device::Cpu;

fn t(v: &[f64]) -> Tensor {
    tensor(v, v.len(), DType::F64, &CPU).unwrap()
}

fn check<D: TensorDist>(name: &str, dist: D, xs: &[f64], want: f64) {
    let got: f64 = to_host(&dist.log_prob(&t(xs)).unwrap()).unwrap().iter().sum();
    assert!(
        (got - want).abs() < 1e-9 * want.abs().max(1.0),
        "{name}: tensor {got} vs scalar {want}"
    );
}

fn scalar<D: Distribution<f64>>(d: D, xs: &[f64]) -> f64 {
    if d.len() == xs.len() {
        d.log_prob_data(xs)
    } else {
        // A scalar-parameter distribution covers one element.
        xs.iter().map(|x| d.log_prob_data(std::slice::from_ref(x))).sum()
    }
}

#[test]
fn log_densities_match_the_scalar_distributions() {
    let real = [-1.3, 0.2, 2.5];
    let pos = [0.3, 1.1, 4.0];
    let unit = [0.1, 0.5, 0.93];
    let loc = [0.5, -0.2, 1.0];
    let scale = [0.7, 1.3, 2.0];

    check(
        "normal",
        Normal::new(0.5, 1.7),
        &real,
        scalar(sd::Normal::new(0.5, 1.7), &real),
    );
    check(
        "normal (tensor params)",
        Normal::new(t(&loc), t(&scale)),
        &real,
        scalar(sd::Normal::new(&loc[..], &scale[..]), &real),
    );
    check(
        "half-normal",
        HalfNormal::new(1.4),
        &pos,
        scalar(sd::HalfNormal::new(1.4), &pos),
    );
    check(
        "log-normal",
        LogNormal::new(0.3, 0.8),
        &pos,
        scalar(sd::LogNormal::new(0.3, 0.8), &pos),
    );
    check(
        "cauchy",
        Cauchy::new(0.5, 1.7),
        &real,
        scalar(sd::Cauchy::new(0.5, 1.7), &real),
    );
    check(
        "half-cauchy",
        HalfCauchy::new(2.5),
        &pos,
        scalar(sd::HalfCauchy::new(2.5), &pos),
    );
    check(
        "student-t",
        StudentT::new(4.0, 0.5, 1.7),
        &real,
        scalar(sd::StudentT::new(4.0, 0.5, 1.7), &real),
    );
    check(
        "exponential",
        Exponential::new(1.8),
        &pos,
        scalar(sd::Exponential::new(1.8), &pos),
    );
    check(
        "gamma",
        Gamma::new(2.3, 1.8),
        &pos,
        scalar(sd::Gamma::new(2.3, 1.8), &pos),
    );
    check(
        "gamma (tensor params)",
        Gamma::new(t(&scale), t(&pos)),
        &pos,
        scalar(sd::Gamma::new(&scale[..], &pos[..]), &pos),
    );
    check(
        "beta",
        Beta::new(2.3, 0.8),
        &unit,
        scalar(sd::Beta::new(2.3, 0.8), &unit),
    );
    check(
        "uniform",
        Uniform::new(-2.0, 3.0),
        &real,
        scalar(sd::Uniform::new(-2.0, 3.0), &real),
    );

    let ys = [1.0, 0.0, 1.0];
    check(
        "bernoulli",
        Bernoulli::logits(t(&real)),
        &ys,
        scalar(sd::Bernoulli::logits(&real[..]), &ys),
    );
    let counts = [3.0, 0.0, 7.0];
    check(
        "binomial",
        Binomial::logits(9.0, t(&real)),
        &counts,
        scalar(sd::Binomial::logits(9.0, &real[..]), &counts),
    );
    check(
        "poisson",
        Poisson::new(2.2),
        &counts,
        scalar(sd::Poisson::new(2.2), &counts),
    );
    let rates: Vec<f64> = real.iter().map(|v| v.exp()).collect();
    check(
        "poisson (log rate)",
        Poisson::log_rate(t(&real)),
        &counts,
        scalar(sd::Poisson::new(&rates[..]), &counts),
    );
}

#[test]
fn categorical_matches_the_scalar_distribution() {
    let logits = [0.2, -1.0, 0.7, 1.5, 0.0, -0.3];
    let lt = tensor(&logits, (2, 3), DType::F64, &CPU).unwrap();
    let ys = [2.0, 0.0];
    let got: f64 = to_host(&Categorical::logits(&lt).log_prob(&t(&ys)).unwrap())
        .unwrap()
        .iter()
        .sum();
    let want = scalar(sd::Categorical::logits(&logits[0..3]), &ys[0..1])
        + scalar(sd::Categorical::logits(&logits[3..6]), &ys[1..2]);
    assert!((got - want).abs() < 1e-10, "{got} vs {want}");
}

const Y: [f64; 8] = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0];
const SIGMA: [f64; 8] = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0];

struct Schools;
impl Model for Schools {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let mu = h.sample("mu", sd::Normal::new(0.0, 5.0));
        let tau = h.sample("tau", sd::HalfCauchy::new(5.0));
        let eta = h.sample_vec("eta", sd::Normal::new(0.0, 1.0).expand(8));
        let theta: Vec<R> = eta.iter().map(|e| mu + tau * *e).collect();
        h.deterministic("theta", &theta);
        h.observe("y", sd::Normal::new(&theta, &SIGMA[..]), &Y);
    }
}

struct TensorSchools {
    y: Tensor,
    sigma: Tensor,
}
impl TensorSchools {
    fn new(dtype: DType, device: &Device) -> Self {
        TensorSchools {
            y: tensor(&Y, 8, dtype, device).unwrap(),
            sigma: tensor(&SIGMA, 8, dtype, device).unwrap(),
        }
    }
}
impl TensorModel for TensorSchools {
    fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
        let mu = h.sample("mu", Normal::new(0.0, 5.0), ())?;
        let tau = h.sample("tau", HalfCauchy::new(5.0), ())?;
        let eta = h.sample("eta", Normal::new(0.0, 1.0), 8)?;
        let theta = eta.broadcast_mul(&tau)?.broadcast_add(&mu)?;
        h.deterministic("theta", &theta)?;
        h.observe("y", Normal::new(theta, &self.sigma), &self.y)
    }
}

fn points(dim: usize) -> Vec<Vec<f64>> {
    (0..4)
        .map(|s| {
            (0..dim)
                .map(|i| ((s * 7 + i * 3) as f64 * 0.37).sin() * 1.2)
                .collect()
        })
        .collect()
}

fn assert_same_potential<A: Potential, B: Potential>(a: &A, b: &B, tol: f64) {
    assert_eq!(a.dim(), b.dim());
    for z in points(a.dim()) {
        let (mut ga, mut gb) = (vec![0.0; z.len()], vec![0.0; z.len()]);
        let ua = a.value_and_grad(&z, &mut ga);
        let ub = b.value_and_grad(&z, &mut gb);
        assert!((ua - ub).abs() < tol * ua.abs().max(1.0), "value {ua} vs {ub}");
        assert!((b.value(&z) - ub).abs() < tol * ub.abs().max(1.0));
        for (x, y) in ga.iter().zip(&gb) {
            assert!((x - y).abs() < tol * x.abs().max(1.0), "grad {x} vs {y}");
        }
    }
}

#[test]
fn eight_schools_has_the_same_potential_as_the_scalar_model() {
    let model = TensorSchools::new(DType::F64, &CPU);
    let tens = TensorModelPotential::new(&model, &CPU).unwrap();
    let scalar = ModelPotential::new(&Schools);
    assert_same_potential(&scalar, &tens, 1e-9);

    let names: Vec<&str> = tens.sites().iter().map(|s| s.name.as_str()).collect();
    assert_eq!(names, ["mu", "tau", "eta"]);

    // Constrained output, including the deterministic, matches site by site.
    let z = &points(10)[1];
    let want: HashMap<_, _> = scalar.postprocess(z).into_iter().collect();
    let got = tens.postprocess(z);
    assert_eq!(got.len(), 4);
    for (name, v) in &got {
        for (a, b) in v.iter().zip(&want[name]) {
            assert!((a - b).abs() < 1e-12, "{name}: {a} vs {b}");
        }
    }

    // unconstrain inverts postprocess.
    let values: HashMap<_, _> = got.into_iter().collect();
    let back = tens.unconstrain(&values, &[0.0; 10]);
    for (a, b) in back.iter().zip(z) {
        assert!((a - b).abs() < 1e-10);
    }
}

struct Bounded;
impl Model for Bounded {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let p = h.sample_vec("p", sd::Beta::new(2.0, 3.0).expand(2));
        let u = h.sample("u", sd::Uniform::new(-1.0, 4.0));
        let g = h.sample("g", sd::Gamma::new(2.5, 1.5));
        let s = h.sample("s", sd::HalfNormal::new(2.0));
        let mean = [p[0] * u + g, p[1] * u - g];
        h.observe("y", sd::Normal::new(&mean[..], s), &[0.3, -1.1]);
        h.observe("k", sd::Binomial::logits(10.0, &mean[..]), &[4.0, 6.0]);
    }
}

struct TensorBounded;
impl TensorModel for TensorBounded {
    fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
        let p = h.sample("p", Beta::new(2.0, 3.0), 2)?;
        let u = h.sample("u", Uniform::new(-1.0, 4.0), ())?;
        let g = h.sample("g", Gamma::new(2.5, 1.5), ())?;
        let s = h.sample("s", HalfNormal::new(2.0), ())?;
        let sign = tensor(&[1.0, -1.0], 2, h.dtype(), h.device())?;
        let mean = (p.broadcast_mul(&u)? + sign.broadcast_mul(&g)?)?;
        let y = tensor(&[0.3, -1.1], 2, h.dtype(), h.device())?;
        let k = tensor(&[4.0, 6.0], 2, h.dtype(), h.device())?;
        h.observe("y", Normal::new(&mean, s), &y)?;
        h.observe("k", Binomial::logits(10.0, &mean), &k)
    }
}

#[test]
fn constraint_transforms_match_the_scalar_layer() {
    let tens = TensorModelPotential::new(&TensorBounded, &CPU).unwrap();
    assert_same_potential(&ModelPotential::new(&Bounded), &tens, 1e-9);
}

#[test]
fn nuts_on_tensor_eight_schools_matches_the_scalar_run() {
    let model = TensorSchools::new(DType::F64, &CPU);
    let tens = TensorModelPotential::new(&model, &CPU).unwrap();
    let a = MCMC::new(HmcKernel::nuts(tens), 500, 1000)
        .num_chains(2)
        .progress(false)
        .run(1);
    let b = MCMC::new(HmcKernel::nuts(ModelPotential::new(&Schools)), 500, 1000)
        .num_chains(2)
        .progress(false)
        .run(1);
    // The potentials agree to rounding, so the chains track each other
    // closely; compare posterior summaries with Monte Carlo slack.
    assert!((a.get("mu").scalar_mean() - b.get("mu").scalar_mean()).abs() < 0.6);
    assert!((a.get("tau").scalar_mean() - b.get("tau").scalar_mean()).abs() < 0.8);
    assert_eq!(a.get("theta").mean().len(), 8);
}

#[test]
fn pointwise_log_likelihood_is_per_observation() {
    let model = TensorSchools::new(DType::F64, &CPU);
    let tens = TensorModelPotential::new(&model, &CPU).unwrap();
    let z = &points(10)[2];
    let pw = tens.pointwise_log_likelihood(z).unwrap();
    assert_eq!(pw.len(), 1);
    assert_eq!(pw[0].0, "y");
    assert_eq!(pw[0].1.len(), 8);
    let (mu, tau) = (z[0], z[1].exp());
    for i in 0..8 {
        let want = scalar(sd::Normal::new(mu + tau * z[2 + i], SIGMA[i]), &Y[i..i + 1]);
        assert!((pw[0].1[i] - want).abs() < 1e-10);
    }
}

#[test]
fn model_errors_are_reported_at_construction() {
    struct Discrete;
    impl TensorModel for Discrete {
        fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
            h.sample("k", Poisson::new(2.0), ()).map(|_| ())
        }
    }
    assert!(TensorModelPotential::new(&Discrete, &CPU).is_err());

    struct Duplicate;
    impl TensorModel for Duplicate {
        fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
            h.sample("x", Normal::new(0.0, 1.0), ())?;
            h.sample("x", Normal::new(0.0, 1.0), ()).map(|_| ())
        }
    }
    assert!(TensorModelPotential::new(&Duplicate, &CPU).is_err());
}

struct GpModel {
    d2: Tensor,
    eye: Tensor,
    y: Tensor,
}
impl TensorModel for GpModel {
    fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
        let amp = h.sample("amplitude", LogNormal::new(0.0, 1.0), ())?;
        let len = h.sample("length", LogNormal::new(0.0, 1.0), ())?;
        let noise = h.sample("noise", HalfNormal::new(0.5), ())?;
        let k = self.d2.broadcast_div(&len.sqr()?)?.affine(-0.5, 0.0)?.exp()?;
        let k = k.broadcast_mul(&amp.sqr()?)?;
        let k = (k + self.eye.broadcast_mul(&(noise.sqr()? + 1e-6)?)?)?;
        h.observe("y", MultivariateNormal::new(0.0, &k), &self.y)
    }
}

#[test]
fn gp_regression_recovers_the_noise_scale() {
    let n = 40;
    let xs: Vec<f64> = (0..n).map(|i| 6.0 * i as f64 / n as f64).collect();
    // Deterministic pseudo-noise with standard deviation about 0.2.
    let ys: Vec<f64> = xs
        .iter()
        .enumerate()
        .map(|(i, x)| x.sin() + 0.28 * ((i * i) as f64 * 1.7).sin())
        .collect();
    let x = tensor(&xs, (n, 1), DType::F64, &CPU).unwrap();
    let model = GpModel {
        d2: x.broadcast_sub(&x.t().unwrap()).unwrap().sqr().unwrap(),
        eye: Tensor::eye(n, DType::F64, &CPU).unwrap(),
        y: t(&ys),
    };
    let p = TensorModelPotential::new(&model, &CPU).unwrap();
    assert_eq!(p.dim(), 3);
    let s = MCMC::new(HmcKernel::nuts(p), 300, 400).progress(false).run(0);
    let noise = s.get("noise").scalar_mean();
    let length = s.get("length").scalar_mean();
    assert!(noise > 0.1 && noise < 0.35, "noise {noise}");
    assert!(length > 0.5 && length < 3.5, "length {length}");
}

#[cfg(feature = "metal")]
mod metal {
    use super::*;

    #[test]
    fn eight_schools_on_metal_matches_cpu_to_single_precision() {
        let device = Device::new_metal(0).unwrap();
        let cpu_model = TensorSchools::new(DType::F64, &CPU);
        let gpu_model = TensorSchools::new(DType::F32, &device);
        let cpu = TensorModelPotential::new(&cpu_model, &CPU).unwrap();
        let gpu = TensorModelPotential::new(&gpu_model, &device).unwrap();
        assert_eq!(gpu.dtype(), DType::F32);
        assert_same_potential(&cpu, &gpu, 1e-4);
    }

    #[test]
    fn bounded_model_on_metal() {
        let device = Device::new_metal(0).unwrap();
        let cpu = TensorModelPotential::new(&TensorBounded, &CPU).unwrap();
        let gpu = TensorModelPotential::new(&TensorBounded, &device).unwrap();
        assert_same_potential(&cpu, &gpu, 2e-3);
    }
}
