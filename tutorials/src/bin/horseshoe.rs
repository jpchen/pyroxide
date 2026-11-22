//! # Horseshoe regression
//!
//! With many candidate covariates and few relevant ones, we want a prior that
//! shrinks irrelevant coefficients hard to zero while leaving large ones
//! alone. The horseshoe prior (Carvalho, Polson & Scott 2009) does this with
//! a global scale `tau` and one local scale `lambda_i` per coefficient, both
//! half-Cauchy:
//!
//! ```text
//! beta_i ~ Normal(0, tau * lambda_i),   tau, lambda_i ~ HalfCauchy(1)
//! ```
//!
//! The heavy Cauchy tails let individual `lambda_i` escape the shrinkage. We
//! fit it to synthetic data with 32 covariates of which only 3 matter, with
//! both a Gaussian and a Bernoulli (logistic) likelihood.
//!
//! Port of NumPyro's
//! [horseshoe regression example](https://num.pyro.ai/en/stable/examples/horseshoe_regression.html).

// %% md
// ## Synthetic data
//
// `X` is standard normal with 32 columns. The response depends only on the
// first three, with weights `2, -1, 0.5`. NumPyro generates the data with
// NumPy's random generator; we use pyroxide's (so the draws differ, but the
// design is identical).

// %%
use pyroxide::diagnostics::format_summary;
use pyroxide::infer::ChainRng;
use pyroxide::prelude::*;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

/// `n x d` design matrix (row-major) and response.
struct Data {
    x: Vec<f64>,
    y: Vec<f64>,
    n: usize,
    d: usize,
}

fn get_data(n: usize, d: usize, binary: bool, seed: u64) -> Data {
    let mut rng = ChainRng::seed_from_u64(seed);
    let x: Vec<f64> = (0..n * d).map(|_| rng.sample(StandardNormal)).collect();
    let w = [2.0, -1.0, 0.5];
    let mut y: Vec<f64> = (0..n)
        .map(|i| (0..3).map(|j| x[i * d + j] * w[j]).sum())
        .collect();
    let mean = y.iter().sum::<f64>() / n as f64;
    for v in y.iter_mut() {
        *v -= mean;
    }
    for v in y.iter_mut() {
        if binary {
            let p = 1.0 / (1.0 + (-*v).exp());
            *v = if rng.random::<f64>() < p { 1.0 } else { 0.0 };
        } else {
            *v += 0.05 * rng.sample::<f64, _>(StandardNormal);
        }
    }
    Data { x, y, n, d }
}

// %% md
// ## The model
//
// We use the non-centered form `beta = tau * lambda * beta_raw` with
// `beta_raw ~ Normal(0, 1)` (see the [funnel tutorial](funnel.md) for why).
// `betas` is recorded as a deterministic site. One struct serves both
// likelihoods.
//
// `R::matvec_const` multiplies the constant design matrix by the
// coefficient vector as one autodiff node per row, which keeps the gradient
// cheap.

// %%
struct Horseshoe<'d> {
    data: &'d Data,
    binary: bool,
}

impl Model for Horseshoe<'_> {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let (n, d) = (self.data.n, self.data.d);
        let lambdas = h.sample_vec("lambdas", HalfCauchy::new(1.0).expand(d));
        let tau = h.sample("tau", HalfCauchy::new(1.0));
        let raw = h.sample_vec("unscaled_betas", Normal::new(0.0, 1.0).expand(d));
        let betas: Vec<R> = raw.iter().zip(&lambdas).map(|(z, l)| tau * *l * *z).collect();
        h.deterministic("betas", &betas);
        let mean = R::matvec_const(&self.data.x, n, d, &betas);
        if self.binary {
            h.observe("Y", Bernoulli::logits(&mean), &self.data.y);
        } else {
            let prec_obs = h.sample("prec_obs", Gamma::new(3.0, 1.0));
            let sigma_obs = prec_obs.sqrt().recip();
            h.observe("Y", Normal::new(&mean, sigma_obs), &self.data.y);
        }
    }
}

/// Posterior median of `lambdas` and mean of `betas` for the leading 5 dimensions.
fn report(samples: &Samples) {
    let lambdas = samples.get("lambdas");
    let medians: Vec<String> = (0..5)
        .map(|j| {
            let mut c = lambdas.column(j);
            c.sort_by(|a, b| a.partial_cmp(b).unwrap());
            format!("{:.2}", c[c.len() / 2])
        })
        .collect();
    let means: Vec<String> = samples.get("betas").mean()[..5]
        .iter()
        .map(|m| format!("{m:.3}"))
        .collect();
    println!(
        "Posterior median over lambdas (leading 5 dimensions): [{}]",
        medians.join(", ")
    );
    println!(
        "Posterior mean over betas (leading 5 dimensions):     [{}]",
        means.join(", ")
    );
    let tau = &samples
        .summary(0.9)
        .into_iter()
        .filter(|s| s.name == "tau")
        .collect::<Vec<_>>();
    print!("{}", format_summary(tau, 0.9));
    println!("divergences: {}", samples.num_divergences());
}

fn main() {
    // %% md
    // ## Continuous responses
    //
    // 100 observations, 32 covariates; NUTS for 1000 warmup and 2000 samples.

    // %%
    let data = get_data(100, 32, false, 0);
    let samples = MCMC::new(
        HmcKernel::nuts(ModelPotential::new(&Horseshoe {
            data: &data,
            binary: false,
        })),
        1000,
        2000,
    )
    .run(0);
    report(&samples);

    // %% md
    // The local scales `lambda` are large for the first three dimensions and
    // small for the rest, and the coefficients are recovered: about
    // `2, -1, 0.5`, then (near) zero.
    //
    // NUTS also reports divergent transitions. That is a property of the
    // horseshoe posterior, not of pyroxide. The half-Cauchy scales create
    // funnels (see the [funnel tutorial](funnel.md)) that no single step size
    // fits. NumPyro's NUTS reports 79 and 130 divergences on its version of
    // this example with two different seeds. The counts vary a lot from seed
    // to seed, in both libraries. We come back to them at the end.
    //
    // ## Binary responses
    //
    // Each binary response carries much less information than a real number,
    // so we use 4 times as much data (400 observations). The same sparsity
    // pattern emerges, but with less information per observation the
    // shrinkage bites harder. The two large coefficients are recovered on the
    // logit scale, while the smallest one (true value 0.5) is pulled toward
    // zero.

    // %%
    let data_bin = get_data(400, 32, true, 0);
    let samples_bin = MCMC::new(
        HmcKernel::nuts(ModelPotential::new(&Horseshoe {
            data: &data_bin,
            binary: true,
        })),
        1000,
        2000,
    )
    .run(0);
    report(&samples_bin);

    // %% md
    // ## How sparse is the fit?
    //
    // A simple summary of shrinkage: for each coefficient, the posterior
    // probability that `|beta_i| > 0.1`. The three relevant covariates should
    // be near 1 and the rest near 0.

    // %%
    let betas = samples.get("betas").clone();
    let probs: Vec<String> = (0..32)
        .map(|j| {
            let c = betas.column(j);
            format!(
                "{:.2}",
                c.iter().filter(|b| b.abs() > 0.1).count() as f64 / c.len() as f64
            )
        })
        .collect();
    println!("P(|beta| > 0.1), continuous model:");
    for row in probs.chunks(8) {
        println!("  {}", row.join("  "));
    }

    // %% md
    // ## Fewer divergences: a smaller step size
    //
    // Divergences mean the sampler struggled somewhere, so its estimates of
    // the hardest quantities (here the small local scales and `tau`) may be
    // biased. The standard remedy short of changing the model is to raise
    // `target_accept_prob`. Step-size adaptation then aims for a higher
    // acceptance rate, which means smaller steps. At 0.99 the divergences
    // nearly disappear, at the price of several times more leapfrog steps.
    // (Changing the model helps more: the *regularized* horseshoe of Piironen
    // & Vehtari (2017) caps the slab and tames the funnels.)

    // %%
    for (name, data, binary) in [("continuous", &data, false), ("binary", &data_bin, true)] {
        let s = MCMC::new(
            HmcKernel::nuts(ModelPotential::new(&Horseshoe { data, binary })).target_accept_prob(0.99),
            1000,
            2000,
        )
        .run(0);
        let means: Vec<String> = s.get("betas").mean()[..3]
            .iter()
            .map(|m| format!("{m:.3}"))
            .collect();
        let steps: f64 = s.extra("num_steps").data().iter().sum();
        println!(
            "{name:<10} target 0.99: divergences {:>3}, leading betas [{}], leapfrog steps {steps}",
            s.num_divergences(),
            means.join(", ")
        );
    }
    for (name, s) in [("continuous", &samples), ("binary", &samples_bin)] {
        let steps: f64 = s.extra("num_steps").data().iter().sum();
        println!(
            "{name:<10} target 0.80: divergences {:>3}, leapfrog steps {steps}",
            s.num_divergences()
        );
    }
}
