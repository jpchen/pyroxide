//! # Neal's funnel: reparameterization
//!
//! Hierarchical models often have a posterior shaped like a funnel: when a
//! scale parameter is small, the parameters it controls are squeezed together.
//! A sampler that picks one step size for the wide mouth of the funnel cannot
//! fit into its narrow neck. Neal's funnel (Neal 2003) is the cleanest
//! example:
//!
//! ```text
//! y ~ Normal(0, 3)
//! x ~ Normal(0, exp(y / 2))      (9 dimensions)
//! ```
//!
//! This tutorial shows how NUTS warns you about this geometry (divergent
//! transitions) and how the *non-centered* parameterization fixes it.
//!
//! Port of NumPyro's [funnel example](https://num.pyro.ai/en/stable/examples/funnel.html).
//! NumPyro applies the reparameterization with the `reparam` handler and
//! `LocScaleReparam`. In pyroxide you write the non-centered model directly,
//! which is a two-line change.

// %%
use pyroxide::prelude::*;

/// The centered funnel: `x` is sampled directly with scale `exp(y / 2)`.
struct Funnel {
    dim: usize,
}

impl Model for Funnel {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let y = h.sample("y", Normal::new(0.0, 3.0));
        h.sample_vec("x", Normal::new(0.0, (y * 0.5).exp()).expand(self.dim - 1));
    }
}

/// Summarize where the divergent transitions of a run happened.
fn report_divergences(samples: &Samples) {
    let div = samples.extra("diverging").data().to_vec();
    let y = samples.get("y").column(0);
    let n_div = div.iter().filter(|d| **d > 0.5).count();
    let y_min = y.iter().cloned().fold(f64::INFINITY, f64::min);
    println!("divergent transitions: {n_div} of {}", div.len());
    println!("smallest y reached: {y_min:.2}");
    if n_div > 0 {
        let y_div: Vec<f64> = y
            .iter()
            .zip(&div)
            .filter(|(_, d)| **d > 0.5)
            .map(|(y, _)| *y)
            .collect();
        let mean = y_div.iter().sum::<f64>() / y_div.len() as f64;
        println!("mean y at divergent transitions: {mean:.2} (posterior mean of y is 0)");
    }
}

fn main() {
    // %% md
    // ## Centered parameterization
    //
    // We run NUTS for 1000 warmup and 1000 sampling iterations per chain, as
    // in the NumPyro example, but with four chains. The true marginal of `y`
    // is `Normal(0, 3)`, so a correct sampler should report a mean near 0 and
    // a standard deviation near 3.

    // %%
    let centered = Funnel { dim: 10 };
    let samples = MCMC::new(HmcKernel::nuts(ModelPotential::new(&centered)), 1000, 1000)
        .num_chains(4)
        .run(0);
    let y_row: Vec<_> = samples
        .summary(0.9)
        .into_iter()
        .filter(|s| s.name == "y")
        .collect();
    print!("{}", pyroxide::diagnostics::format_summary(&y_row, 0.9));
    report_divergences(&samples);

    // %% md
    // Everything about this is wrong, and the diagnostics say so:
    //
    // * the mean of `y` is well above 0 and its standard deviation is below 3:
    //   the chains never reach the neck of the funnel. The true distribution
    //   puts about 5% of its mass below `y = -5`, yet the smallest `y` visited
    //   is far above that;
    // * the effective sample size of `y` is tiny: the chains move through `y`
    //   very slowly;
    // * NUTS reports divergent transitions. They happen where the chains try
    //   to enter the neck, at lower `y` than typical draws.
    //
    // How many divergences you see depends on the seed. A single chain can get
    // lucky and report none, simply because it never ventures toward the
    // neck. The bias and the low effective sample size are still there. This
    // is one reason to always run several chains.
    //
    // Divergences are not a nuisance to suppress with a higher
    // `target_accept_prob`. They mark the region the sampler cannot explore.
    //
    // ## Non-centered parameterization
    //
    // Write `x = exp(y / 2) * x_raw` with `x_raw ~ Normal(0, 1)`. This is the
    // same distribution, but the sampler now explores `(y, x_raw)`, which are
    // independent standard-shaped variables: no funnel. `x` is recorded as a
    // deterministic site so it still appears in the samples.

    // %%
    struct NonCenteredFunnel {
        dim: usize,
    }

    impl Model for NonCenteredFunnel {
        fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
            let y = h.sample("y", Normal::new(0.0, 3.0));
            let x_raw = h.sample_vec("x_raw", Normal::new(0.0, 1.0).expand(self.dim - 1));
            let scale = (y * 0.5).exp();
            let x: Vec<R> = x_raw.iter().map(|z| *z * scale).collect();
            h.deterministic("x", &x);
        }
    }

    let non_centered = NonCenteredFunnel { dim: 10 };
    let samples_nc = MCMC::new(HmcKernel::nuts(ModelPotential::new(&non_centered)), 1000, 1000)
        .num_chains(4)
        .run(0);
    report_divergences(&samples_nc);
    let y = samples_nc.get("y").clone();
    println!(
        "y: mean {:.2}, std {:.2} (true: 0, 3)",
        y.scalar_mean(),
        y.scalar_std()
    );

    // %% md
    // No divergences, and `y` now reaches deep into the neck of the funnel.
    // Its mean and standard deviation match the true `Normal(0, 3)`.
    //
    // ## Recovering `x`
    //
    // `x` was recorded with `h.deterministic`, so it is in the samples, on its
    // original scale. Its marginal has very heavy tails. For example, the
    // fraction of draws with `|x[0]| > 10` should be about 5% (4.8% exactly,
    // by simulating the funnel directly).

    // %%
    let x0 = samples_nc.get("x").column(0);
    let frac = x0.iter().filter(|v| v.abs() > 10.0).count() as f64 / x0.len() as f64;
    println!("P(|x[0]| > 10) ≈ {frac:.3}");

    // %% md
    // ## Why not just use a smaller step size?
    //
    // Raising `target_accept_prob` shrinks the adapted step size, which helps a
    // little in the neck but slows down sampling everywhere else, and it does
    // not remove the bias. Reparameterization changes the geometry instead of
    // fighting it.

    // %%
    let careful = MCMC::new(
        HmcKernel::nuts(ModelPotential::new(&centered)).target_accept_prob(0.99),
        1000,
        1000,
    )
    .num_chains(4)
    .run(0);
    report_divergences(&careful);
    let (y_mean, y_sd) = (careful.get("y").scalar_mean(), careful.get("y").scalar_std());
    println!("y: mean {y_mean:.2}, std {y_sd:.2} (true: 0, 3)");
    let steps: f64 = careful.extra("num_steps").data().iter().sum();
    let steps_nc: f64 = samples_nc.extra("num_steps").data().iter().sum();
    println!("leapfrog steps: centered with target 0.99 = {steps}, non-centered = {steps_nc}");
}
