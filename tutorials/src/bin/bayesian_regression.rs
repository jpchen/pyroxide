//! # Bayesian regression
//!
//! This tutorial fits a few linear regressions with NUTS, following the
//! divorce-rate example from Chapter 5 of *Statistical Rethinking*
//! (McElreath 2016). It covers
//!
//! * writing a model as a [`Model`](https://jpchen.github.io/pyroxide/api/pyroxide/model/trait.Model.html) with `sample` and `observe` sites,
//! * running NUTS and reading the summary table,
//! * prior and posterior predictive simulation with `Predictive`, and how
//!   `Predictive` is built from a handler,
//! * computing the log posterior predictive density by hand, and
//! * a measurement-error model with one latent variable per observation.
//!
//! It is a port of NumPyro's
//! [Bayesian Regression](https://num.pyro.ai/en/stable/tutorials/bayesian_regression.html)
//! tutorial. The data, priors and sampler settings are the same, so the
//! numbers can be compared directly.

// %% md
// ## Dataset
//
// The `WaffleDivorce` dataset records, for each of the 50 US states, the
// divorce rate, the marriage rate, the median age at marriage, and (curiously)
// the number of Waffle House restaurants. We parse the semicolon-separated
// file into columns.

// %%
use std::collections::HashMap;

use pyroxide::diagnostics::{format_summary, hpdi};
use pyroxide::infer::ChainRng;
use pyroxide::model::Tracer;
use pyroxide::prelude::*;
use rand::SeedableRng;

/// The columns of `WaffleDivorce.csv` that this tutorial uses.
struct Waffle {
    location: Vec<String>,
    marriage: Vec<f64>,
    age: Vec<f64>,
    divorce: Vec<f64>,
    divorce_se: Vec<f64>,
}

fn parse_waffle(csv: &str) -> Waffle {
    let mut rows = csv.lines();
    let header: Vec<&str> = rows.next().unwrap().split(';').collect();
    let col = |name: &str| header.iter().position(|h| *h == name).unwrap();
    let (loc, mar, age, div, se) = (
        col("Location"),
        col("Marriage"),
        col("MedianAgeMarriage"),
        col("Divorce"),
        col("Divorce SE"),
    );
    let mut w = Waffle {
        location: vec![],
        marriage: vec![],
        age: vec![],
        divorce: vec![],
        divorce_se: vec![],
    };
    for row in rows.filter(|r| !r.trim().is_empty()) {
        let f: Vec<&str> = row.split(';').collect();
        w.location.push(f[loc].to_string());
        w.marriage.push(f[mar].parse().unwrap());
        w.age.push(f[age].parse().unwrap());
        w.divorce.push(f[div].parse().unwrap());
        w.divorce_se.push(f[se].parse().unwrap());
    }
    w
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

/// Standard deviation with `ddof` degrees of freedom removed (pandas uses 1, NumPy 0).
fn std(x: &[f64], ddof: f64) -> f64 {
    let m = mean(x);
    (x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len() as f64 - ddof)).sqrt()
}

/// `(x - mean) / std`, with pandas' sample standard deviation.
fn standardize(x: &[f64]) -> Vec<f64> {
    let (m, s) = (mean(x), std(x, 1.0));
    x.iter().map(|v| (v - m) / s).collect()
}

// %% md
// ## Regression model to predict divorce rate
//
// The predictors are on different scales, so we standardize the predictors and
// the response to mean 0 and standard deviation 1, which makes default-scale
// priors sensible.
//
// A pyroxide model is a struct holding its data, plus a `run` method that
// declares the generative process through a handler `h`. `h.sample` declares a
// latent variable, `h.observe` conditions on data. `run` is generic over the
// scalar type `R`, so the same code is evaluated with plain `f64` (to draw
// from the prior or simulate predictions) and with the autodiff type `Var` (to
// compute gradients for NUTS).
//
// As in the NumPyro version, the predictors are optional. One struct covers
// all three models below, and the sites `bM` and `bA` only exist when the
// corresponding predictor is present.

// %%
struct Regression {
    marriage: Option<Vec<f64>>,
    age: Option<Vec<f64>>,
    divorce: Vec<f64>,
}

impl Model for Regression {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let a = h.sample("a", Normal::new(0.0, 0.2));
        let mut mu = vec![a; self.divorce.len()];
        if let Some(marriage) = &self.marriage {
            let b_m = h.sample("bM", Normal::new(0.0, 0.5));
            for (mu, x) in mu.iter_mut().zip(marriage) {
                *mu += b_m * *x;
            }
        }
        if let Some(age) = &self.age {
            let b_a = h.sample("bA", Normal::new(0.0, 0.5));
            for (mu, x) in mu.iter_mut().zip(age) {
                *mu += b_a * *x;
            }
        }
        let sigma = h.sample("sigma", Exponential::new(1.0));
        h.observe("obs", Normal::new(&mu, sigma), &self.divorce);
    }
}

/// Print the summary rows for the named sites only.
fn print_sites(samples: &Samples, names: &[&str]) {
    let rows: Vec<_> = samples
        .summary(0.9)
        .into_iter()
        .filter(|s| names.contains(&s.name.as_str()))
        .collect();
    print!("{}", format_summary(&rows, 0.9));
    println!("Number of divergences: {}", samples.num_divergences());
}

/// All draws of a scalar site, chains concatenated.
fn draws(samples: &Samples, name: &str) -> Vec<f64> {
    samples.get(name).column(0)
}

fn main() {
    let data = parse_waffle(include_str!("../../data/WaffleDivorce.csv"));
    let marriage = standardize(&data.marriage);
    let age = standardize(&data.age);
    let divorce = standardize(&data.divorce);
    println!("{} states; first: {}", data.location.len(), data.location[0]);

    // %% md
    // ### Model 1: marriage rate as the predictor
    //
    // We run NUTS for 1000 warmup and 2000 sampling iterations. The kernel
    // sees the model only through a `ModelPotential`: the negative log joint
    // density on unconstrained space. The summary reports posterior means,
    // standard deviations, 90% highest posterior density intervals, the
    // effective sample size and split R-hat.

    // %%
    let model_1 = Regression {
        marriage: Some(marriage.clone()),
        age: None,
        divorce: divorce.clone(),
    };
    let samples_1 = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model_1)), 1000, 2000).run(0);
    print_sites(&samples_1, &["a", "bM", "sigma"]);

    // %% md
    // NumPyro reports `a = 0.00 ± 0.11`, `bM = 0.35 ± 0.13`,
    // `sigma = 0.95 ± 0.10` on this model: the same posterior.
    //
    // #### The regression line
    //
    // The posterior over the regression line `mu = a + bM * marriage` is a
    // deterministic function of the samples. For a few states we compute its
    // mean and 90% HPDI. The interval is wider for states with unusual marriage
    // rates, where the data constrain the line less.

    // %%
    let (a, b_m) = (draws(&samples_1, "a"), draws(&samples_1, "bM"));
    println!(
        "{:<14} {:>9} {:>9} {:>17}",
        "state", "marriage", "mean mu", "90% HPDI"
    );
    for i in [0, 1, 2, 3, 4, 11] {
        let mu: Vec<f64> = a.iter().zip(&b_m).map(|(a, b)| a + b * marriage[i]).collect();
        let (lo, hi) = hpdi(&mu, 0.9);
        let state = &data.location[i];
        println!(
            "{state:<14} {:>9.2} {:>9.2}   [{lo:>6.2}, {hi:>5.2}]",
            marriage[i],
            mean(&mu)
        );
    }

    // %% md
    // #### Prior predictive distribution
    //
    // Before trusting the posterior, check that the priors produce plausible
    // data. `Predictive` runs the model forward: latent sites are drawn from
    // their priors and observed sites are *sampled* instead of conditioned on.
    // With standardized data, predictions should mostly lie within a few units
    // of zero.

    // %%
    let prior = Predictive::new(&model_1).num_samples(100).run(1);
    let obs = prior.get("obs").clone();
    println!(
        "prior predictive draws: {} x {} x {}",
        obs.chains, obs.draws, obs.len
    );
    for i in 0..5 {
        let (lo, hi) = hpdi(&obs.column(i), 0.9);
        let m = mean(&obs.column(i));
        println!(
            "{:<12} mean {m:>6.2}   90% HPDI [{lo:>5.2}, {hi:>5.2}]",
            data.location[i]
        );
    }

    // %% md
    // #### Posterior predictive distribution
    //
    // Passing the posterior samples replays every latent site from one
    // posterior draw at a time, producing one simulated dataset per draw.

    // %%
    let post_pred = Predictive::new(&model_1).posterior(&samples_1).run(2);
    let mean_pred_1 = post_pred.get("obs").mean();
    println!("{:<12} {:>17}", "state", "mean prediction");
    for i in 0..5 {
        println!("{:<12} {:>17.4}", data.location[i], mean_pred_1[i]);
    }

    // %% md
    // #### `Predictive` from a handler
    //
    // There is nothing special about `Predictive`. It runs the model under the
    // `Tracer` handler, which records every site in a `Trace`. Given a map of
    // latent values, `Tracer::predictive` replays them and samples the observed
    // sites. Here is a hand-rolled version that returns the mean prediction per
    // state.

    // %%
    fn predict(model: &Regression, samples: &Samples, seed: u64) -> Vec<f64> {
        let mut rng = ChainRng::seed_from_u64(seed);
        let n = model.divorce.len();
        let mut total = vec![0.0; n];
        let num_draws = samples.num_chains * samples.num_samples;
        for d in 0..num_draws {
            let (c, s) = (d / samples.num_samples, d % samples.num_samples);
            let values: HashMap<String, Vec<f64>> = samples
                .sites
                .iter()
                .map(|(name, arr)| (name.clone(), arr.draw(c, s).to_vec()))
                .collect();
            let trace = Tracer::predictive(&mut rng, &values).trace(model);
            for (t, y) in total.iter_mut().zip(&trace.get("obs").unwrap().value) {
                *t += y;
            }
        }
        total.iter().map(|t| t / num_draws as f64).collect()
    }
    let manual = predict(&model_1, &samples_1, 2);
    for i in 0..5 {
        println!(
            "{:<12} {:>9.4} (Predictive: {:.4})",
            data.location[i], manual[i], mean_pred_1[i]
        );
    }

    // %% md
    // The numbers are identical: with the same seed, `Predictive` performs
    // exactly this loop.
    //
    // #### Log posterior predictive density
    //
    // To compare models we compute the log pointwise predictive density,
    // `sum_i log( (1/S) sum_s p(y_i | theta_s) )`, using the same `Normal` the
    // model uses. `log_prob_data` evaluates a distribution's log density at
    // observed values.

    // %%
    fn log_pred_density(samples: &Samples, model: &Regression) -> f64 {
        let n = model.divorce.len();
        let a = draws(samples, "a");
        let b_m = samples.try_get("bM").map(|x| x.column(0));
        let b_a = samples.try_get("bA").map(|x| x.column(0));
        let sigma = draws(samples, "sigma");
        let s = a.len();
        let mut total = 0.0;
        for i in 0..n {
            let ll: Vec<f64> = (0..s)
                .map(|k| {
                    let mut mu = a[k];
                    if let (Some(b), Some(x)) = (&b_m, &model.marriage) {
                        mu += b[k] * x[i];
                    }
                    if let (Some(b), Some(x)) = (&b_a, &model.age) {
                        mu += b[k] * x[i];
                    }
                    Normal::<f64>::new(mu, sigma[k]).log_prob_data(&[model.divorce[i]])
                })
                .collect();
            total += pyroxide::ad::logsumexp(&ll) - (s as f64).ln();
        }
        total
    }
    println!(
        "Log posterior predictive density: {:.2}",
        log_pred_density(&samples_1, &model_1)
    );

    // %% md
    // NumPyro reports -66.70 for this model.
    //
    // ### Model 2: median age at marriage as the predictor
    //
    // Divorce rate falls with the median age at marriage. This model predicts
    // better, with a higher log predictive density.

    // %%
    let model_2 = Regression {
        marriage: None,
        age: Some(age.clone()),
        divorce: divorce.clone(),
    };
    let samples_2 = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model_2)), 1000, 2000).run(3);
    print_sites(&samples_2, &["a", "bA", "sigma"]);
    println!(
        "Log posterior predictive density: {:.2}",
        log_pred_density(&samples_2, &model_2)
    );

    // %% md
    // (NumPyro: `bA = -0.57 ± 0.12`, `sigma = 0.82 ± 0.08`, density -59.25.)
    //
    // ### Model 3: both predictors
    //
    // With both predictors, the marriage-rate coefficient collapses toward zero.
    // Once the median age is known, the marriage rate adds little information,
    // and the predictive density barely moves.

    // %%
    let model_3 = Regression {
        marriage: Some(marriage.clone()),
        age: Some(age.clone()),
        divorce: divorce.clone(),
    };
    let samples_3 = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model_3)), 1000, 2000).run(4);
    print_sites(&samples_3, &["a", "bA", "bM", "sigma"]);
    println!(
        "Log posterior predictive density: {:.2}",
        log_pred_density(&samples_3, &model_3)
    );

    // %% md
    // (NumPyro: `bA = -0.61 ± 0.16`, `bM = -0.07 ± 0.16`, density -59.06.)
    //
    // ### Divorce rate residuals by state
    //
    // The residual `observed - predicted` shows where model 3 over- or
    // under-predicts. These are the states with the largest residuals in
    // absolute value.

    // %%
    let pred_3 = Predictive::new(&model_3).posterior(&samples_3).run(5);
    let pred_mean_3 = pred_3.get("obs").mean();
    let resid_3: Vec<f64> = divorce.iter().zip(&pred_mean_3).map(|(y, p)| y - p).collect();
    let mut order: Vec<usize> = (0..50).collect();
    order.sort_by(|&i, &j| resid_3[j].abs().partial_cmp(&resid_3[i].abs()).unwrap());
    println!(
        "{:<14} {:>9} {:>10} {:>9}",
        "state", "observed", "predicted", "residual"
    );
    for &i in &order[..6] {
        let state = &data.location[i];
        println!(
            "{state:<14} {:>9.2} {:>10.2} {:>9.2}",
            divorce[i], pred_mean_3[i], resid_3[i]
        );
    }

    // %% md
    // ## Regression model with measurement error
    //
    // Each state's divorce rate is itself an estimate, with a standard error
    // (`Divorce SE`). So far every state influenced the line equally. Now we
    // treat the *true* rate of each state as a latent variable, drawn from the
    // regression, and observe the reported rate with the known error. States
    // with precise measurements then pull harder on the regression line.
    //
    // `h.sample_vec` declares a vector-valued latent site (50 values, one per
    // state). The model now has 54 parameters.

    // %%
    struct MeasurementError {
        marriage: Vec<f64>,
        age: Vec<f64>,
        divorce_sd: Vec<f64>,
        divorce: Vec<f64>,
    }

    impl Model for MeasurementError {
        fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
            let a = h.sample("a", Normal::new(0.0, 0.2));
            let b_m = h.sample("bM", Normal::new(0.0, 0.5));
            let b_a = h.sample("bA", Normal::new(0.0, 0.5));
            let sigma = h.sample("sigma", Exponential::new(1.0));
            let mu: Vec<R> = self
                .marriage
                .iter()
                .zip(&self.age)
                .map(|(m, x)| a + b_m * *m + b_a * *x)
                .collect();
            let rate = h.sample_vec("divorce_rate", Normal::new(&mu, sigma));
            h.observe("obs", Normal::new(&rate, &self.divorce_sd), &self.divorce);
        }
    }

    let divorce_sd: Vec<f64> = {
        let s = std(&data.divorce, 0.0);
        data.divorce_se.iter().map(|v| v / s).collect()
    };
    let model_4 = MeasurementError {
        marriage: marriage.clone(),
        age: age.clone(),
        divorce_sd: divorce_sd.clone(),
        divorce: divorce.clone(),
    };
    let samples_4 = MCMC::new(
        HmcKernel::nuts(ModelPotential::new(&model_4)).target_accept_prob(0.9),
        1000,
        3000,
    )
    .run(6);
    print_sites(&samples_4, &["a", "bA", "bM", "sigma"]);

    // %% md
    // The coefficients are close to model 3's (NumPyro: `a = -0.06`,
    // `bA = -0.61`, `bM = 0.06`).
    //
    // ### Effect of measurement noise on the residuals
    //
    // Adding a latent rate per state lets the fit move toward the observations
    // it trusts. Residuals shrink most for the most precisely measured states.
    // Idaho and Maine stand out, as in the NumPyro tutorial.

    // %%
    let pred_4 = Predictive::new(&model_4).posterior(&samples_4).run(7);
    let pred_mean_4 = pred_4.get("obs").mean();
    let resid_4: Vec<f64> = divorce.iter().zip(&pred_mean_4).map(|(y, p)| y - p).collect();
    let mut by_noise: Vec<usize> = (0..50).collect();
    by_noise.sort_by(|&i, &j| divorce_sd[i].partial_cmp(&divorce_sd[j]).unwrap());
    println!(
        "{:<20} {:>6} {:>13} {:>13}",
        "state", "noise", "resid model 3", "resid model 4"
    );
    for &i in by_noise[..5].iter().chain(&by_noise[45..]) {
        let state = &data.location[i];
        println!(
            "{state:<20} {:>6.2} {:>13.2} {:>13.2}",
            divorce_sd[i], resid_3[i], resid_4[i]
        );
    }
    for state in ["Idaho", "Maine"] {
        let i = data.location.iter().position(|l| l == state).unwrap();
        println!("{state}: residual {:.2} -> {:.2}", resid_3[i], resid_4[i]);
    }

    // %% md
    // ## Counting gradient evaluations
    //
    // NUTS evaluates the gradient once per leapfrog step, and that dominates its
    // cost. Every kernel records per-iteration statistics; for NUTS,
    // `num_steps` is the number of leapfrog steps. With `collect_warmup(true)`
    // the warmup iterations are kept too.

    // %%
    let run = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model_1)), 1000, 2000)
        .collect_warmup(true)
        .run(0);
    let steps = run.extra("num_steps").data().to_vec();
    let warmup_steps: f64 = steps[..1000].iter().sum();
    let total_steps: f64 = steps.iter().sum();
    println!("Number of warmup steps: {warmup_steps}. Total number of gradient evaluations: {total_steps}");
}
