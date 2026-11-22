//! # Gaussian mixture: marginalizing discrete latents by hand
//!
//! A mixture model assigns each data point to one of `K` components. Those
//! assignments are discrete latent variables. NumPyro sums them out
//! automatically with parallel enumeration (`config_enumerate`,
//! `TraceEnum_ELBO`, `infer_discrete`). pyroxide has no enumeration, but for
//! a mixture the sum is one line. Each point's likelihood is
//!
//! ```text
//! p(x_i) = sum_k w_k Normal(x_i | loc_k, scale)
//! ```
//!
//! computed stably in log space with `logsumexp`. This tutorial follows
//! NumPyro's [Gaussian Mixture Model](https://num.pyro.ai/en/stable/tutorials/gmm.html)
//! tutorial: MAP estimation with SVI, predicting assignments (what
//! `infer_discrete` does), and full posterior inference with collapsed NUTS.
//! It ends with a fix for label switching that NumPyro's version does not
//! attempt.

// %%
use std::collections::HashMap;

use pyroxide::ad::logsumexp;
use pyroxide::infer::ChainRng;
use pyroxide::prelude::*;
use rand::{Rng, SeedableRng};

// %% md
// ## Data and model
//
// Five points, two clusters: `[0, 1, 10, 11, 12]`. `K = 2` components with
// weights `~ Dirichlet(0.5, 0.5)`, a shared `scale ~ LogNormal(0, 2)`, and
// locations `~ Normal(0, 10)`.
//
// The model computes the marginal log-likelihood of all points and adds it
// with `h.factor`. `log_prob_data` evaluates a distribution's log density at
// data and, inside `run`, returns an autodiff value, so the factor is
// differentiable in `weights`, `locs` and `scale`.

// %%
const K: usize = 2;

struct Mixture {
    data: Vec<f64>,
}

impl Model for Mixture {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let weights = h.sample_vec("weights", Dirichlet::new(&[0.5; K]));
        let scale = h.sample("scale", LogNormal::new(0.0, 2.0));
        let locs = h.sample_vec("locs", Normal::new(0.0, 10.0).expand(K));
        h.factor("obs", marginal_log_lik(&self.data, &weights, &locs, scale));
    }
}

/// `sum_i log sum_k w_k Normal(x_i | loc_k, scale)`; generic so it serves both
/// the model (autodiff) and post-processing (`f64`).
fn marginal_log_lik<R: Real>(data: &[f64], weights: &[R], locs: &[R], scale: R) -> R {
    data.iter()
        .map(|x| {
            let terms: Vec<R> = (0..K)
                .map(|k| weights[k].ln() + Normal::new(locs[k], scale).log_prob_data(&[*x]))
                .collect();
            logsumexp(&terms)
        })
        .sum()
}

/// Posterior probability that `x` belongs to each component (the
/// "responsibilities"), given parameter values.
fn responsibilities(x: f64, weights: &[f64], locs: &[f64], scale: f64) -> Vec<f64> {
    let logp: Vec<f64> = (0..K)
        .map(|k| weights[k].ln() + Normal::<f64>::new(locs[k], scale).log_prob_data(&[x]))
        .collect();
    let z = logsumexp(&logp);
    logp.iter().map(|l| (l - z).exp()).collect()
}

fn main() {
    let data = vec![0.0, 1.0, 10.0, 11.0, 12.0];
    let model = Mixture { data: data.clone() };

    // %% md
    // ## MAP estimation with SVI
    //
    // An `AutoDelta` guide places a point mass on every latent site, so
    // maximizing the ELBO is maximum a posteriori estimation. Mixtures have
    // many local optima, so, as in NumPyro, we try several random
    // initializations and keep the one with the lowest initial loss. Weights
    // start uniform, the scale at `sqrt(var(data) / 2)`, and the locations at
    // two randomly chosen data points.
    //
    // `SVI` borrows the model and the guide, so we keep it inside a block and
    // return only the owned results.

    // %%
    let mean = data.iter().sum::<f64>() / data.len() as f64;
    let var = data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / data.len() as f64;
    fn init_values(seed: u64, data: &[f64], var: f64) -> HashMap<String, Vec<f64>> {
        let mut rng = ChainRng::seed_from_u64(seed);
        let locs: Vec<f64> = (0..K).map(|_| data[rng.random_range(0..data.len())]).collect();
        HashMap::from([
            ("weights_auto_loc".to_string(), vec![1.0 / K as f64; K]),
            ("scale_auto_loc".to_string(), vec![(var / 2.0).sqrt()]),
            ("locs_auto_loc".to_string(), locs),
        ])
    }
    let guide = AutoDelta::new(&model);
    let (best_seed, best_loss) = (0..100)
        .map(|seed| {
            let svi = SVI::new(&model, &guide, Adam::new(0.1)).init_params(&init_values(seed, &data, var));
            (seed, svi.evaluate(0, 1))
        })
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap();
    println!("seed = {best_seed}, initial_loss = {best_loss:.4}");

    let (losses, map) = {
        let mut svi = SVI::new(&model, &guide, Adam::new(0.1).betas(0.8, 0.99))
            .init_params(&init_values(best_seed, &data, var));
        let losses = svi.run(0, 200);
        (losses, svi.params())
    };
    println!("loss: {:.4} -> {:.4}", losses[0], losses[losses.len() - 1]);
    let (weights, locs, scale) = (
        map["weights_auto_loc"].clone(),
        map["locs_auto_loc"].clone(),
        map["scale_auto_loc"][0],
    );
    println!("weights = {weights:.3?}");
    println!("locs = {locs:.3?}");
    println!("scale = {scale:.4}");

    // %% md
    // NumPyro finds `weights = [0.375, 0.625]`, `locs = [0.50, 10.98]`,
    // `scale = 0.65`: two points in one component and three in the other.
    //
    // ## Predicting assignments
    //
    // Given the parameters, the posterior over each point's assignment is
    // available in closed form (Bayes' rule over `K` options). NumPyro gets the
    // same quantity from `infer_discrete`: `temperature=0` takes the most
    // likely assignment, `temperature=1` samples from these probabilities.

    // %%
    fn map_assignment(x: f64, weights: &[f64], locs: &[f64], scale: f64) -> usize {
        let r = responsibilities(x, weights, locs, scale);
        (0..K).max_by(|&a, &b| r[a].partial_cmp(&r[b]).unwrap()).unwrap()
    }
    let assignments: Vec<usize> = data
        .iter()
        .map(|x| map_assignment(*x, &weights, &locs, scale))
        .collect();
    println!("MAP assignments of the data: {assignments:?}");
    let left = map_assignment(-3.0, &weights, &locs, scale);
    let boundary = (0..2000)
        .map(|i| -3.0 + i as f64 * 0.01)
        .find(|x| map_assignment(*x, &weights, &locs, scale) != left)
        .unwrap();
    println!("the classifier switches component at x ≈ {boundary:.2}");
    for x in [5.5, 5.7, 5.75, 5.8, 6.0] {
        let r = responsibilities(x, &weights, &locs, scale);
        println!("  x = {x:.2}: P(component 0) = {:.3}", r[0]);
    }

    // %% md
    // NumPyro reports the boundary near 5.75. Near it the assignment is
    // genuinely uncertain, which is what sampling with `temperature=1` shows
    // in NumPyro's tutorial.
    //
    // ## Collapsed NUTS
    //
    // With the assignments summed out, the posterior over the continuous
    // parameters can be sampled with NUTS. NumPyro runs a single short chain
    // (50 warmup, 250 samples) and observes poor mixing.

    // %%
    let short = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 50, 250).run(2);
    short.print_summary();

    // %% md
    // The summary looks bad, for a reason that has nothing to do with the
    // sampler's tuning. The likelihood is invariant to swapping the two
    // components, so the posterior has two mirror-image modes, near
    // `locs = (0.5, 11)` and `(11, 0.5)`. NUTS moves between them (through
    // the region where one wide component covers everything), so `locs[0]`
    // is sometimes the left cluster and sometimes the right one.
    //
    // Longer chains do not help. With four chains of 1000 draws, every chain
    // switches labels, and the average of `locs[0]` lands between the
    // clusters, describing neither. R-hat stays close to 1 because all chains
    // switch in the same way. That is the nasty part: the diagnostics look
    // passable, but the summary is meaningless.

    // %%
    let chains = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 1000, 1000)
        .num_chains(4)
        .run(3);
    let locs_s = chains.get("locs").clone();
    for c in 0..4 {
        let first: Vec<f64> = (0..1000).map(|d| locs_s.draw(c, d)[0]).collect();
        println!(
            "chain {c}: mean locs[0] = {:.2}",
            first.iter().sum::<f64>() / 1000.0
        );
    }
    let rhat = chains
        .summary(0.9)
        .into_iter()
        .find(|s| s.name == "locs")
        .unwrap();
    println!(
        "R-hat of locs: {:.2}, {:.2}",
        rhat.elements[0].r_hat, rhat.elements[1].r_hat
    );

    // %% md
    // ## Breaking the symmetry with an ordering constraint
    //
    // A standard fix is to require `locs[0] < locs[1]`. That leaves exactly
    // one of the two equivalent modes. pyroxide's `Ordered` wrapper restricts
    // a distribution to increasing vectors and uses the ordered-vector
    // constraining transform, so the sampler only ever sees ordered
    // locations. (NumPyro has no equivalent distribution wrapper; you would
    // use `ImproperUniform` with an `ordered_vector` support plus a `factor`.)

    // %%
    struct OrderedMixture {
        data: Vec<f64>,
    }

    impl Model for OrderedMixture {
        fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
            let weights = h.sample_vec("weights", Dirichlet::new(&[0.5; K]));
            let scale = h.sample("scale", LogNormal::new(0.0, 2.0));
            let locs = h.sample_vec("locs", Ordered::new(Normal::new(0.0, 10.0).expand(K), K));
            h.factor("obs", marginal_log_lik(&self.data, &weights, &locs, scale));
        }
    }

    let ordered = OrderedMixture { data: data.clone() };
    let fixed = MCMC::new(
        HmcKernel::nuts(ModelPotential::new(&ordered)).target_accept_prob(0.95),
        1000,
        1000,
    )
    .num_chains(4)
    .run(3);
    fixed.print_summary();

    // %% md
    // Now `locs[0]` is the left cluster (about 0.5) and `locs[1]` the right
    // one (about 10.9) in every draw, and R-hat is close to 1. The posterior
    // is still honest about the uncertainty: with five points, the scale and
    // the weights are only loosely determined, and some draws put almost all
    // the weight on one wide component.
    //
    // We raised `target_accept_prob` to 0.95. With the default of 0.8, NUTS
    // reports around 200 divergent transitions on this tiny-data posterior,
    // whose curvature changes sharply between the "two tight clusters" and
    // "one wide component" regions. A smaller step size removes them.
}
