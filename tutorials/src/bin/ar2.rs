//! # AR(2): time series without `scan`
//!
//! An autoregressive process of order 2 models each value as a linear function
//! of the two before it:
//!
//! ```text
//! y_t = c + alpha_1 y_{t-1} + alpha_2 y_{t-2} + eps_t,    eps_t ~ Normal(0, sigma)
//! ```
//!
//! NumPyro's [AR(2) example](https://num.pyro.ai/en/stable/examples/ar2.html)
//! is about performance under JAX. A Python `for` loop is unrolled into the
//! compiled graph and is slow to compile, so the model should be written with
//! `jax.lax.scan`. pyroxide has no tracing step, so a Rust loop *is* the fast
//! version. This tutorial writes the model both ways NumPyro does: one sample
//! site per time step, and one vectorized site. It times both.

// %%
use std::time::Instant;

use pyroxide::infer::ChainRng;
use pyroxide::prelude::*;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

// %% md
// ## Data
//
// As in NumPyro: `y_t = sin(t) + 0.1 eps_t` for `t = 0..142`. A pure sine
// wave satisfies an AR(2) recursion exactly, since
// `sin(t) = 2 cos(1) sin(t-1) - sin(t-2)`. So we expect
// `alpha_1 ≈ 2 cos(1) = 1.081`, `alpha_2 ≈ -1` and `c ≈ 0`, with some
// attenuation from the noise.

// %%
fn simulate(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = ChainRng::seed_from_u64(seed);
    (0..n)
        .map(|t| (t as f64).sin() + 0.1 * rng.sample::<f64, _>(StandardNormal))
        .collect()
}

// %% md
// ## Model 1: one site per time step
//
// This is NumPyro's `ar2_for_loop`: each `y_t` is its own observed site
// `y_2, y_3, ...`, and the loop carries the two previous values. The
// one-step-ahead means are recorded as the deterministic site `mu`.

// %%
struct Ar2Loop {
    y: Vec<f64>,
}

impl Model for Ar2Loop {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let alpha_1 = h.sample("alpha_1", Normal::new(0.0, 1.0));
        let alpha_2 = h.sample("alpha_2", Normal::new(0.0, 1.0));
        let c = h.sample("const", Normal::new(0.0, 1.0));
        let sigma = h.sample("sigma", HalfNormal::new(1.0));
        let mut mu = Vec::with_capacity(self.y.len() - 2);
        for t in 2..self.y.len() {
            let m = c + alpha_1 * self.y[t - 1] + alpha_2 * self.y[t - 2];
            h.observe(&format!("y_{t}"), Normal::new(m, sigma), &self.y[t..t + 1]);
            mu.push(m);
        }
        h.deterministic("mu", &mu);
    }
}

// %% md
// ## Model 2: one vectorized site
//
// Because every `y_t` is observed, the means depend only on data and the
// four parameters. We can compute all of them first and declare one observed
// site of length `T - 2`. This is the analogue of NumPyro's `ar2_scan`
// (which conditions a single site `y` inside `scan`). Each `Normal` site
// becomes one autodiff node regardless of length, so this version builds a
// much smaller tape.

// %%
struct Ar2Vectorized {
    y: Vec<f64>,
}

impl Model for Ar2Vectorized {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let alpha_1 = h.sample("alpha_1", Normal::new(0.0, 1.0));
        let alpha_2 = h.sample("alpha_2", Normal::new(0.0, 1.0));
        let c = h.sample("const", Normal::new(0.0, 1.0));
        let sigma = h.sample("sigma", HalfNormal::new(1.0));
        let mu: Vec<R> = (2..self.y.len())
            .map(|t| c + alpha_1 * self.y[t - 1] + alpha_2 * self.y[t - 2])
            .collect();
        h.observe("y", Normal::new(&mu, sigma), &self.y[2..]);
        h.deterministic("mu", &mu);
    }
}

fn main() {
    // %% md
    // ## Inference
    //
    // NUTS, 1000 warmup and 1000 samples, as in NumPyro.

    // %%
    let y = simulate(142, 0);
    let t0 = Instant::now();
    let samples_loop = MCMC::new(
        HmcKernel::nuts(ModelPotential::new(&Ar2Loop { y: y.clone() })),
        1000,
        1000,
    )
    .run(0);
    let time_loop = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let samples_vec = MCMC::new(
        HmcKernel::nuts(ModelPotential::new(&Ar2Vectorized { y: y.clone() })),
        1000,
        1000,
    )
    .run(0);
    let time_vec = t0.elapsed().as_secs_f64();

    for (name, s) in [("loop", &samples_loop), ("vectorized", &samples_vec)] {
        print!("{name:<11}");
        for site in ["alpha_1", "alpha_2", "const", "sigma"] {
            print!(
                "  {site} = {:>6.3} ± {:.3}",
                s.get(site).scalar_mean(),
                s.get(site).scalar_std()
            );
        }
        println!();
    }
    println!("2 cos(1) = {:.3}", 2.0 * 1f64.cos());

    // %% md
    // Both models define the same posterior, and the estimates agree to Monte
    // Carlo error. (They are not bit-identical: the two tapes sum the same
    // terms in a different order, and the tiny differences in the gradients
    // send the chains along different paths.)
    //
    // `alpha_1` and `alpha_2` are close to the noiseless values `1.081` and
    // `-1`, shrunk slightly toward zero because the lagged values are noisy.
    //
    // ## Timing
    //
    // Wall-clock time for warmup plus sampling.

    // %%
    println!("one site per step: {time_loop:.3} s");
    println!("vectorized site:   {time_vec:.3} s");
    println!("ratio: {:.1}x", time_loop / time_vec);

    // %% md
    // The per-step model is slower. It records a tape node and a site lookup
    // for each of the 140 observations on every gradient evaluation, where the
    // vectorized model records one. Both are still fast in absolute terms:
    // there is no compilation step to amortize. NumPyro's example reports
    // that `scan` is about 3x faster than the unrolled Python loop with 1000
    // data points.
    //
    // ## One-step-ahead predictions
    //
    // `mu` is the posterior mean of `y_t` given `y_{t-1}` and `y_{t-2}`. A
    // few values next to the data. The one-step error is larger than the
    // noise level of 0.1, because the lagged values carry noise too: it is
    // about `0.1 * sqrt(1 + alpha_1^2 + alpha_2^2) ≈ 0.17`. That matches the
    // posterior of `sigma`.

    // %%
    let mu = samples_vec.get("mu").mean();
    println!("{:>4} {:>8} {:>8}", "t", "y", "mean mu");
    for t in [2usize, 3, 4, 50, 100, 141] {
        println!("{t:>4} {:>8.3} {:>8.3}", y[t], mu[t - 2]);
    }
    let rmse = (mu.iter().zip(&y[2..]).map(|(m, y)| (m - y).powi(2)).sum::<f64>() / mu.len() as f64).sqrt();
    println!("RMSE of one-step predictions: {rmse:.3}");
}
