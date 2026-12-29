//! Experiments for the pyroxide paper. Each subcommand prints JSON lines.
//!
//! ```text
//! python benchmarks/paper/make_data.py
//! cargo run --release --example paper -- sbc 10000
//! cargo run --release --example paper -- lfo
//! cargo run --release --example paper -- sweep
//! cargo run --release --example paper -- ablation
//! cargo run --release --example paper -- ode
//! ```
//!
//! The same experiments are implemented for NumPyro and Stan under
//! `benchmarks/paper/`.

#![allow(clippy::assign_op_pattern, clippy::too_many_arguments)]

use std::time::Instant;

use pyroxide::ad::{self, matvec_const, Real};
use pyroxide::diagnostics::effective_sample_size;
use pyroxide::prelude::*;
use rayon::prelude::*;

fn data_dir() -> String {
    format!("{}/benchmarks/paper/data", env!("CARGO_MANIFEST_DIR"))
}

fn read_csv(name: &str) -> Vec<Vec<f64>> {
    let path = format!("{}/{name}", data_dir());
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {path}: {e}; run benchmarks/paper/make_data.py"));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| l.split(',').map(|v| v.trim().parse::<f64>().unwrap()).collect())
        .collect()
}

fn min_ess(samples: &Samples) -> f64 {
    let mut m = f64::INFINITY;
    for (_, arr) in &samples.sites {
        for j in 0..arr.len {
            m = m.min(effective_sample_size(&arr.column_per_chain(j), true));
        }
    }
    m
}

fn leapfrogs(samples: &Samples) -> f64 {
    samples
        .extras
        .iter()
        .find(|(n, _)| n == "num_steps")
        .map(|(_, a)| a.data().iter().sum())
        .unwrap_or(0.0)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

// ------------------------------------------------------------------- SBC ---

/// Eight schools, non-centered.
struct EightSchools {
    y: Vec<f64>,
    sigma: Vec<f64>,
}
impl Model for EightSchools {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let mu = h.sample("mu", Normal::new(0.0, 5.0));
        let tau = h.sample("tau", HalfCauchy::new(5.0));
        let eta = h.sample_vec("eta", Normal::new(0.0, 1.0).expand(8));
        let theta: Vec<R> = eta.iter().map(|e| mu + tau * *e).collect();
        h.observe("y", Normal::new(&theta, &self.sigma), &self.y);
    }
}

/// Simulation-based calibration (Talts et al. 2018): one full NUTS fit per
/// prior-predictive dataset, then the rank of the true `mu` among 100 thinned
/// posterior draws. Ranks are uniform if the sampler is calibrated.
fn sbc(n: usize) {
    let rows = read_csv("sbc.csv");
    let n = n.min(rows.len());
    let fit = |i: usize| -> (usize, usize, f64) {
        let row = &rows[i];
        let model = EightSchools {
            y: row[2..10].to_vec(),
            sigma: vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
        };
        let s = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 1000, 1000)
            .parallel(false)
            .run(i as u64);
        let draws = s.get("mu").column(0);
        let rank = draws.iter().step_by(10).filter(|d| **d < row[0]).count();
        (rank, s.num_divergences(), leapfrogs(&s))
    };
    // single-core rate on the first fits
    let k = n.min(200);
    let t = Instant::now();
    for i in 0..k {
        std::hint::black_box(fit(i));
    }
    let seq = t.elapsed().as_secs_f64() / k as f64;
    // all cores
    let t = Instant::now();
    let res: Vec<_> = (0..n).into_par_iter().map(fit).collect();
    let wall = t.elapsed().as_secs_f64();
    let mut bins = [0usize; 10];
    for (r, _, _) in &res {
        bins[(*r * 10 / 101).min(9)] += 1;
    }
    let e = n as f64 / 10.0;
    let chi2: f64 = bins.iter().map(|b| (*b as f64 - e).powi(2) / e).sum();
    println!(
        "{{\"exp\": \"sbc\", \"lib\": \"pyroxide\", \"fits\": {n}, \"threads\": {}, \"seq_ms_per_fit\": {:.3}, \"par_wall_s\": {:.3}, \"par_fits_per_s\": {:.1}, \"rank_hist\": {:?}, \"chi2_9\": {:.2}, \"divergences\": {}, \"leapfrogs\": {}}}",
        rayon::current_num_threads(),
        seq * 1e3,
        wall,
        n as f64 / wall,
        bins,
        chi2,
        res.iter().map(|r| r.1).sum::<usize>(),
        res.iter().map(|r| r.2).sum::<f64>() as u64,
    );
}

// ------------------------------------------------------------------- LFO ---

/// AR(2) as a regression on the two previous values.
struct Ar2 {
    /// rows `[1, y_{t-1}, y_{t-2}]`
    x: Vec<f64>,
    y: Vec<f64>,
}
impl Ar2 {
    fn new(series: &[f64]) -> Self {
        let mut x = Vec::new();
        for t in 2..series.len() {
            x.extend_from_slice(&[1.0, series[t - 1], series[t - 2]]);
        }
        Ar2 {
            x,
            y: series[2..].to_vec(),
        }
    }
}
impl Model for Ar2 {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let coef = h.sample_vec("coef", Normal::new(0.0, 1.0).expand(3));
        let sigma = h.sample("sigma", HalfNormal::new(1.0));
        let mean = matvec_const(&self.x, self.y.len(), 3, &coef);
        h.observe("y", Normal::new(&mean, sigma), &self.y);
    }
}

/// Exact leave-future-out cross-validation (Bürkner, Gabry & Vehtari 2020):
/// refit on `y[..t]` for every `t >= 50` and score the one-step-ahead
/// predictive density of `y[t]`. Every refit has a different data length.
fn lfo() {
    let series: Vec<f64> = read_csv("ar2.csv").into_iter().map(|r| r[0]).collect();
    let (start, end) = (50, series.len());
    let fit = |t: usize| -> f64 {
        let model = Ar2::new(&series[..t]);
        let s = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 1000, 1000)
            .parallel(false)
            .run(t as u64);
        let coef = s.get("coef");
        let sigma = s.get("sigma").column(0);
        let n = sigma.len();
        let lps: Vec<f64> = (0..n)
            .map(|i| {
                let c = coef.draw(0, i);
                let m = c[0] + c[1] * series[t - 1] + c[2] * series[t - 2];
                let zz = (series[t] - m) / sigma[i];
                -0.5 * zz * zz - sigma[i].ln() - 0.5 * (2.0 * std::f64::consts::PI).ln()
            })
            .collect();
        ad::logsumexp(&lps) - (n as f64).ln()
    };
    let t0 = Instant::now();
    let seq: Vec<f64> = (start..end).map(fit).collect();
    let seq_s = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let par: Vec<f64> = (start..end).into_par_iter().map(fit).collect();
    let par_s = t0.elapsed().as_secs_f64();
    assert_eq!(seq.len(), par.len());
    println!(
        "{{\"exp\": \"lfo\", \"lib\": \"pyroxide\", \"fits\": {}, \"seq_s\": {:.3}, \"par_s\": {:.3}, \"threads\": {}, \"elpd\": {:.3}}}",
        seq.len(),
        seq_s,
        par_s,
        rayon::current_num_threads(),
        seq.iter().sum::<f64>(),
    );
}

// ----------------------------------------------------------------- sweep ---

struct LogReg {
    x: Vec<f64>,
    n: usize,
    d: usize,
    y: Vec<f64>,
}
/// The whole regression as one tape node.
impl Model for LogReg {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let coefs = h.sample_vec("coefs", Normal::new(0.0, 1.0).expand(self.d));
        h.observe(
            "obs",
            BernoulliLogitGlm::new(&self.x, self.d, R::zero(), &coefs),
            &self.y,
        );
    }
}

/// One tape node per row for the linear predictor, one for the likelihood.
struct LogRegRowNodes<'a>(&'a LogReg);
impl Model for LogRegRowNodes<'_> {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let m = self.0;
        let coefs = h.sample_vec("coefs", Normal::new(0.0, 1.0).expand(m.d));
        let logits = matvec_const(&m.x, m.n, m.d, &coefs);
        h.observe("obs", Bernoulli::logits(&logits), &m.y);
    }
}

/// Median time of `value_and_grad` in microseconds.
fn time_grad<P: Potential>(pot: &P, z: &[f64]) -> f64 {
    let mut g = vec![0.0; z.len()];
    let mut reps = 1usize;
    // calibrate so one batch takes about 20 ms
    loop {
        let t = Instant::now();
        for _ in 0..reps {
            std::hint::black_box(pot.value_and_grad(std::hint::black_box(z), &mut g));
        }
        if t.elapsed().as_secs_f64() > 0.02 || reps > 1 << 20 {
            break;
        }
        reps *= 2;
    }
    let batches: Vec<f64> = (0..15)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..reps {
                std::hint::black_box(pot.value_and_grad(std::hint::black_box(z), &mut g));
            }
            t.elapsed().as_secs_f64() / reps as f64 * 1e6
        })
        .collect();
    median(batches)
}

/// Logistic regression with the number of rows swept over four orders of
/// magnitude: where does a per-row scalar tape stop beating a vectorizing
/// compiler?
fn sweep() {
    let x = read_csv("sweep_X.csv");
    let y = read_csv("sweep_y.csv");
    let d = x[0].len();
    for &n in &[10usize, 100, 1000, 10_000, 100_000] {
        let model = LogReg {
            x: x[..n].iter().flatten().cloned().collect(),
            n,
            d,
            y: y[..n].iter().map(|r| r[0]).collect(),
        };
        let pot = ModelPotential::new(&model);
        let grad_us = time_grad(&pot, &vec![0.1; d]);
        let reps = if n >= 100_000 { 1 } else { 3 };
        let mut times = Vec::new();
        let mut per_lf = Vec::new();
        let mut ess = Vec::new();
        for seed in 0..reps {
            let t = Instant::now();
            let s = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 500, 500)
                .collect_warmup(true)
                .run(seed);
            let secs = t.elapsed().as_secs_f64();
            times.push(secs);
            per_lf.push(secs / leapfrogs(&s) * 1e6);
            ess.push(min_ess(&s));
        }
        println!(
            "{{\"exp\": \"sweep\", \"lib\": \"pyroxide\", \"n\": {n}, \"d\": {d}, \"grad_us\": {:.3}, \"time_s\": {:.4}, \"us_per_leapfrog\": {:.3}}}",
            grad_us,
            median(times),
            median(per_lf),
        );
        let _ = ess;
    }
}

// -------------------------------------------------------------- ablation ---

/// Logistic regression with the linear predictor built from scalar tape
/// operations (one multiply and one add per coefficient per row) instead of
/// one fused node per row.
struct LogRegScalarPredictor<'a>(&'a LogReg);
impl Model for LogRegScalarPredictor<'_> {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let m = self.0;
        let coefs = h.sample_vec("coefs", Normal::new(0.0, 1.0).expand(m.d));
        let logits: Vec<R> = (0..m.n)
            .map(|i| {
                let row = &m.x[i * m.d..(i + 1) * m.d];
                let mut acc = coefs[0] * row[0];
                for j in 1..m.d {
                    acc = acc + coefs[j] * row[j];
                }
                acc
            })
            .collect();
        h.observe("obs", Bernoulli::logits(&logits), &m.y);
    }
}

/// As above, and the likelihood is also assembled from scalar operations
/// (what a tape that knows nothing about distributions would record).
struct LogRegScalarAll<'a>(&'a LogReg);
impl Model for LogRegScalarAll<'_> {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let m = self.0;
        let coefs = h.sample_vec("coefs", Normal::new(0.0, 1.0).expand(m.d));
        let mut lp = R::zero();
        for i in 0..m.n {
            let row = &m.x[i * m.d..(i + 1) * m.d];
            let mut acc = coefs[0] * row[0];
            for j in 1..m.d {
                acc = acc + coefs[j] * row[j];
            }
            // log Bernoulli(y | logit) = y * logit - softplus(logit)
            lp = lp + acc * m.y[i] - acc.softplus();
        }
        h.factor("obs", lp);
    }
}

/// Hierarchical regression, default (fused) form.
struct Hier {
    groups: usize,
    n_per: usize,
    x: Vec<f64>,
    y: Vec<f64>,
}
impl Hier {
    fn new() -> Self {
        let (groups, n_per) = (50usize, 40usize);
        let (mut x, mut y) = (Vec::new(), Vec::new());
        let mut seed = 12345u64;
        let mut unif = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1u64 << 53) as f64
        };
        for g in 0..groups {
            let a = 1.0 + 0.5 * ((g as f64) * 0.7).sin();
            let b = -0.5 + 0.3 * ((g as f64) * 1.3).cos();
            for _ in 0..n_per {
                let xi = unif() * 4.0 - 2.0;
                let (u1, u2) = (unif().max(1e-12), unif());
                let e = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
                x.push(xi);
                y.push(a + b * xi + 0.5 * e);
            }
        }
        Hier { groups, n_per, x, y }
    }
    fn priors<R: Real, H: Handler<R>>(&self, h: &mut H) -> (Vec<R>, Vec<R>, R) {
        let mu_a = h.sample("mu_a", Normal::new(0.0, 5.0));
        let sigma_a = h.sample("sigma_a", HalfNormal::new(2.0));
        let mu_b = h.sample("mu_b", Normal::new(0.0, 5.0));
        let sigma_b = h.sample("sigma_b", HalfNormal::new(2.0));
        let a = h.sample_vec("a", Normal::new(mu_a, sigma_a).expand(self.groups));
        let b = h.sample_vec("b", Normal::new(mu_b, sigma_b).expand(self.groups));
        let sigma = h.sample("sigma", HalfNormal::new(1.0));
        (a, b, sigma)
    }
}
impl Model for Hier {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let (a, b, sigma) = self.priors(h);
        let coef: Vec<R> = (0..self.x.len()).map(|i| b[i / self.n_per]).collect();
        let add: Vec<R> = (0..self.x.len()).map(|i| a[i / self.n_per]).collect();
        let mean = ad::mul_add_vec(&coef, &self.x, &add);
        h.observe("y", Normal::new(&mean, sigma), &self.y);
    }
}
struct HierScalarPredictor<'a>(&'a Hier);
impl Model for HierScalarPredictor<'_> {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let m = self.0;
        let (a, b, sigma) = m.priors(h);
        let mean: Vec<R> = (0..m.x.len())
            .map(|i| a[i / m.n_per] + b[i / m.n_per] * m.x[i])
            .collect();
        h.observe("y", Normal::new(&mean, sigma), &m.y);
    }
}
struct HierScalarAll<'a>(&'a Hier);
impl Model for HierScalarAll<'_> {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let m = self.0;
        let (a, b, sigma) = m.priors(h);
        let mut lp = R::zero();
        let half_log_2pi = 0.5 * (2.0 * std::f64::consts::PI).ln();
        for i in 0..m.x.len() {
            let mean = a[i / m.n_per] + b[i / m.n_per] * m.x[i];
            let zz = (mean - m.y[i]) / sigma;
            lp = lp - zz * zz * 0.5 - sigma.ln() - half_log_2pi;
        }
        h.factor("y", lp);
    }
}

fn ablate<M: Model>(model_name: &str, variant: &str, model: &M) {
    let pot = ModelPotential::new(model);
    let z = vec![0.1; pot.dim()];
    let mut g = vec![0.0; z.len()];
    let u = pot.value_and_grad(&z, &mut g);
    let nodes = ad::tape_len();
    let grad_us = time_grad(&pot, &z);
    // plain f64 evaluation of the same generic model
    let t = Instant::now();
    let reps = 2000;
    for _ in 0..reps {
        std::hint::black_box(pot.value(std::hint::black_box(&z)));
    }
    let value_us = t.elapsed().as_secs_f64() / reps as f64 * 1e6;
    println!(
        "{{\"exp\": \"ablation\", \"model\": \"{model_name}\", \"variant\": \"{variant}\", \"potential\": {u:.6}, \"tape_nodes\": {nodes}, \"grad_us\": {grad_us:.3}, \"value_us\": {value_us:.3}}}"
    );
}

fn ablation() {
    let x = read_csv("sweep_X.csv");
    let y = read_csv("sweep_y.csv");
    let (n, d) = (1000, x[0].len());
    let lr = LogReg {
        x: x[..n].iter().flatten().cloned().collect(),
        n,
        d,
        y: y[..n].iter().map(|r| r[0]).collect(),
    };
    ablate("logreg", "GLM node", &lr);
    ablate("logreg", "site nodes + fused predictor", &LogRegRowNodes(&lr));
    ablate(
        "logreg",
        "site nodes, scalar predictor",
        &LogRegScalarPredictor(&lr),
    );
    ablate("logreg", "scalar tape", &LogRegScalarAll(&lr));
    let hier = Hier::new();
    ablate("hier", "site nodes + fused predictor", &hier);
    ablate(
        "hier",
        "site nodes, scalar predictor",
        &HierScalarPredictor(&hier),
    );
    ablate("hier", "scalar tape", &HierScalarAll(&hier));
}

// ------------------------------------------------------------------- ODE ---

/// Lotka-Volterra right-hand side; `th = (alpha, beta, gamma, delta)`.
#[inline]
fn lotka_volterra<R: Real>(z: [R; 2], th: &[R]) -> [R; 2] {
    [(th[0] - th[1] * z[1]) * z[0], (th[3] * z[0] - th[2]) * z[1]]
}

/// Dormand-Prince 5(4) with adaptive step size, integrating from `t0` to `t1`.
///
/// This is ordinary Rust: a `while` loop whose trip count depends on the
/// parameters, with accept/reject branches. Step-size control reads values
/// only; the accepted arithmetic is recorded on the tape when `R = Var`.
fn dopri5<R: Real>(
    f: impl Fn([R; 2], &[R]) -> [R; 2],
    mut z: [R; 2],
    th: &[R],
    t0: f64,
    t1: f64,
    h: &mut f64,
    rtol: f64,
    atol: f64,
    steps: &mut usize,
) -> [R; 2] {
    const A: [[f64; 6]; 6] = [
        [1.0 / 5.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [3.0 / 40.0, 9.0 / 40.0, 0.0, 0.0, 0.0, 0.0],
        [44.0 / 45.0, -56.0 / 15.0, 32.0 / 9.0, 0.0, 0.0, 0.0],
        [
            19372.0 / 6561.0,
            -25360.0 / 2187.0,
            64448.0 / 6561.0,
            -212.0 / 729.0,
            0.0,
            0.0,
        ],
        [
            9017.0 / 3168.0,
            -355.0 / 33.0,
            46732.0 / 5247.0,
            49.0 / 176.0,
            -5103.0 / 18656.0,
            0.0,
        ],
        [
            35.0 / 384.0,
            0.0,
            500.0 / 1113.0,
            125.0 / 192.0,
            -2187.0 / 6784.0,
            11.0 / 84.0,
        ],
    ];
    // difference between the 5th- and 4th-order weights
    const E: [f64; 7] = [
        71.0 / 57600.0,
        0.0,
        -71.0 / 16695.0,
        71.0 / 1920.0,
        -17253.0 / 339200.0,
        22.0 / 525.0,
        -1.0 / 40.0,
    ];
    let mut t = t0;
    let mut local = 0usize;
    while t1 - t > 1e-12 {
        let dt = h.min(t1 - t);
        let mut k = [[R::zero(); 2]; 7];
        k[0] = f(z, th);
        for s in 0..6 {
            // z + dt * sum_j a_sj k_j as one tape node per component
            let mut zs = z;
            for i in 0..2 {
                let mut inputs = [z[i]; 7];
                let mut partials = [1.0; 7];
                let mut value = z[i].value();
                let mut m = 1;
                for j in 0..=s {
                    if A[s][j] != 0.0 {
                        inputs[m] = k[j][i];
                        partials[m] = dt * A[s][j];
                        value += partials[m] * k[j][i].value();
                        m += 1;
                    }
                }
                zs[i] = R::node(value, &inputs[..m], &partials[..m]);
            }
            k[s + 1] = f(zs, th);
            if s == 5 {
                // zs is the 5th-order solution; k[6] is its derivative (FSAL)
                let mut err: f64 = 0.0;
                for i in 0..2 {
                    let e: f64 = (0..7).map(|j| E[j] * k[j][i].value()).sum::<f64>() * dt;
                    let scale = atol + rtol * z[i].value().abs().max(zs[i].value().abs());
                    err = err.max((e / scale).abs());
                }
                *steps += 1;
                if err <= 1.0 {
                    t += dt;
                    z = zs;
                }
                let factor = if err == 0.0 {
                    5.0
                } else {
                    (0.9 * err.powf(-0.2)).clamp(0.2, 5.0)
                };
                // do not let the clipped final step shrink the controller's step
                if err > 1.0 || dt >= *h {
                    *h = dt * factor;
                }
            }
        }
        local += 1;
        if local > 7 * 10_000 {
            // too stiff at this parameter value: return NaN so the proposal is
            // rejected (Stan and JAX also cap the number of steps)
            return [R::constant(f64::NAN); 2];
        }
    }
    z
}

/// Predator-prey dynamics fitted to the Hudson's Bay lynx-hare pelt counts.
struct PredatorPrey {
    hare: Vec<f64>,
    lynx: Vec<f64>,
}
impl Model for PredatorPrey {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let theta = h.sample_vec(
            "theta",
            LogNormal::new(&[0.0, -3.0, 0.0, -3.0][..], &[0.5, 0.5, 0.5, 0.5][..]),
        );
        let sigma = h.sample_vec("sigma", LogNormal::new(-1.0, 1.0).expand(2));
        let z_init = h.sample_vec("z_init", LogNormal::new(10.0f64.ln(), 1.0).expand(2));
        let n = self.hare.len();
        let mut z = [z_init[0], z_init[1]];
        let (mut log_hare, mut log_lynx) = (Vec::with_capacity(n), Vec::with_capacity(n));
        let (mut step, mut steps) = (0.1, 0usize);
        for t in 0..n {
            if t > 0 {
                z = dopri5(
                    lotka_volterra,
                    z,
                    &theta,
                    (t - 1) as f64,
                    t as f64,
                    &mut step,
                    1e-6,
                    1e-5,
                    &mut steps,
                );
            }
            log_hare.push(z[0].ln());
            log_lynx.push(z[1].ln());
        }
        h.observe("hare", LogNormal::new(&log_hare, sigma[0]), &self.hare);
        h.observe("lynx", LogNormal::new(&log_lynx, sigma[1]), &self.lynx);
    }
}

fn ode() {
    let rows = read_csv("lynxhare.csv");
    let model = PredatorPrey {
        hare: rows.iter().map(|r| r[1]).collect(),
        lynx: rows.iter().map(|r| r[2]).collect(),
    };
    let pot = ModelPotential::new(&model);
    for seed in 0..5u64 {
        let t = Instant::now();
        // start every system at the prior medians: from a diffuse random start
        // all three samplers can fall into a stiff, non-oscillating mode
        let init: std::collections::HashMap<String, Vec<f64>> = [
            (
                "theta".to_string(),
                vec![1.0, (-3.0f64).exp(), 1.0, (-3.0f64).exp()],
            ),
            ("sigma".to_string(), vec![(-1.0f64).exp(); 2]),
            ("z_init".to_string(), vec![10.0, 10.0]),
        ]
        .into_iter()
        .collect();
        let s = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 1000, 1000)
            .init_to_value(init)
            .collect_warmup(true)
            .run(seed);
        let secs = t.elapsed().as_secs_f64();
        // posterior summaries over the 1000 post-warmup draws only
        let post = |name: &str, len: usize| -> Vec<f64> {
            let a = s.get(name);
            (0..len)
                .map(|j| a.column(j)[1000..].iter().sum::<f64>() / 1000.0)
                .collect()
        };
        let (th, sg) = (post("theta", 4), post("sigma", 2));
        let ess = s
            .sites
            .iter()
            .flat_map(|(_, a)| {
                (0..a.len).map(move |j| effective_sample_size(&[a.column(j)[1000..].to_vec()], true))
            })
            .fold(f64::INFINITY, f64::min);
        let mut g = vec![0.0; pot.dim()];
        let z0 = vec![0.0; pot.dim()];
        pot.value_and_grad(&z0, &mut g);
        println!(
            "{{\"exp\": \"ode\", \"lib\": \"pyroxide\", \"seed\": {seed}, \"time_s\": {:.4}, \"ess_min\": {:.1}, \"ess_min_per_s\": {:.1}, \"leapfrogs\": {}, \"divergences\": {}, \"theta\": {:?}, \"sigma\": {:?}, \"tape_nodes_at_init\": {}}}",
            secs,
            ess,
            ess / secs,
            leapfrogs(&s) as u64,
            s.extra("diverging").data()[1000..].iter().sum::<f64>() as u64,
            th,
            sg,
            ad::tape_len(),
        );
    }
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    match argv.get(1).map(|s| s.as_str()) {
        Some("sbc") => sbc(argv.get(2).map(|s| s.parse().unwrap()).unwrap_or(1000)),
        Some("lfo") => lfo(),
        Some("sweep") => sweep(),
        Some("ablation") => ablation(),
        Some("ode") => ode(),
        _ => eprintln!("usage: paper <sbc [n] | lfo | sweep | ablation | ode>"),
    }
}
