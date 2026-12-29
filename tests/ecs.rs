//! HMC with energy-conserving subsampling against full-data posteriors.

use std::collections::HashMap;

use pyroxide::diagnostics::loo;
use pyroxide::prelude::*;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;
use rand_xoshiro::Xoshiro256PlusPlus;

/// `mu ~ N(0, 1)`, `y_i ~ N(mu, 1)`: the posterior is `N(sum y / (n + 1), 1 / (n + 1))`.
struct Tall {
    y: Vec<f64>,
}

impl Model for Tall {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let mu = h.sample("mu", Normal::new(0.0, 1.0));
        h.plate_factor("y", self.y.len(), |i| {
            Normal::new(mu, 1.0).log_prob_data(&self.y[i..i + 1])
        });
    }
}

fn tall(n: usize) -> (Tall, f64, f64) {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
    let y: Vec<f64> = (0..n)
        .map(|_| 1.0 + rng.sample::<f64, _>(StandardNormal))
        .collect();
    let mean = y.iter().sum::<f64>() / (n as f64 + 1.0);
    (Tall { y }, mean, 1.0 / (n as f64 + 1.0).sqrt())
}

#[test]
fn plate_factor_is_a_plain_likelihood_for_other_kernels() {
    let (m, mean, sd) = tall(400);
    let s = MCMC::new(HmcKernel::nuts(ModelPotential::new(&m)), 500, 4000)
        .num_chains(2)
        .run(0);
    assert!((s.get("mu").scalar_mean() - mean).abs() < 0.1 * sd);
    assert!((s.get("mu").scalar_std() - sd).abs() < 0.1 * sd);
    // and its terms are reported pointwise
    let ll = log_likelihood(&m, &s);
    assert_eq!(ll.get("y").len, 400);
    let mu = s.get("mu").draw(1, 7)[0];
    let want: f64 = Normal::new(mu, 1.0).log_prob_data(&m.y[3..4]);
    assert!((ll.get("y").draw(1, 7)[3] - want).abs() < 1e-12);
    assert_eq!(loo(ll.get("y")).num_bad_k(0.7), 0);
}

#[test]
fn taylor_proxy_is_exact_for_a_gaussian_likelihood() {
    // a quadratic log-likelihood equals its second-order expansion, and its
    // first-order remainder is the same for every item, so both proxies
    // leave an estimator with no variance: the exact posterior
    let (m, mean, sd) = tall(10_000);
    let reference: HashMap<String, Vec<f64>> = [("mu".to_string(), vec![0.9])].into();
    for degree in [1, 2] {
        let kernel = HmcEcs::nuts(&m, 100)
            .num_blocks(10)
            .taylor_proxy(&reference, degree);
        let s = MCMC::new(kernel, 500, 4000).num_chains(2).run(1);
        let mu = s.get("mu");
        assert!(
            (mu.scalar_mean() - mean).abs() < 0.15 * sd,
            "degree {degree}: mean {} vs {mean}",
            mu.scalar_mean()
        );
        assert!(
            (mu.scalar_std() - sd).abs() < 0.1 * sd,
            "degree {degree}: sd {} vs {sd}",
            mu.scalar_std()
        );
        assert!(s.extra("subsample_accept_prob").scalar_mean() > 0.99);
    }
}

#[test]
fn naive_subsampling_finds_the_mode_but_not_the_posterior() {
    // numpyro's HMCECS example. Without a control variate the chain follows
    // the mean of whichever 100 items it holds (standard deviation 0.1, ten
    // times the posterior's), so only the rough location is right.
    let (m, mean, sd) = tall(10_000);
    let s = MCMC::new(HmcEcs::nuts(&m, 100).num_blocks(10), 1000, 4000)
        .num_chains(4)
        .run(0);
    let mu = s.get("mu");
    assert!(
        (mu.scalar_mean() - mean).abs() < 0.25,
        "mean {}",
        mu.scalar_mean()
    );
    assert!(
        mu.scalar_std() > 2.0 * sd,
        "naive subsampling should overstate the width"
    );
}

/// Logistic regression with per-row likelihood terms.
struct Logistic {
    x: Vec<f64>,
    y: Vec<f64>,
    d: usize,
}

impl Model for Logistic {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let beta = h.sample_vec("beta", Normal::new(0.0, 2.0).expand(self.d));
        h.plate_factor("y", self.y.len(), |i| {
            let row = &self.x[i * self.d..(i + 1) * self.d];
            let eta: R = row.iter().zip(&beta).map(|(x, b)| *b * *x).sum();
            Bernoulli::logits(eta).log_prob_data(&self.y[i..i + 1])
        });
    }
}

#[test]
fn logistic_regression_matches_full_data_nuts() {
    let (n, d) = (5000, 3);
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(3);
    let truth = [0.5, -1.0, 0.25];
    let x: Vec<f64> = (0..n * d)
        .map(|i| {
            if i % d == 0 {
                1.0
            } else {
                rng.sample::<f64, _>(StandardNormal)
            }
        })
        .collect();
    let y: Vec<f64> = (0..n)
        .map(|i| {
            let eta: f64 = (0..d).map(|k| x[i * d + k] * truth[k]).sum();
            (rng.random::<f64>() < 1.0 / (1.0 + (-eta).exp())) as u8 as f64
        })
        .collect();
    let m = Logistic { x, y, d };
    let full = MCMC::new(HmcKernel::nuts(ModelPotential::new(&m)), 500, 2000)
        .num_chains(2)
        .run(0);
    let (mean, sd) = (full.get("beta").mean(), full.get("beta").std());
    // reference point: the full-data posterior mean, rounded as a MAP estimate would be
    let reference: HashMap<String, Vec<f64>> = [(
        "beta".to_string(),
        mean.iter().map(|v| (v * 20.0).round() / 20.0).collect(),
    )]
    .into();
    for degree in [1, 2] {
        let kernel = HmcEcs::nuts(&m, 200)
            .num_blocks(20)
            .taylor_proxy(&reference, degree);
        let s = MCMC::new(kernel, 500, 4000).num_chains(2).run(5);
        let (em, es) = (s.get("beta").mean(), s.get("beta").std());
        for k in 0..d {
            assert!(
                (em[k] - mean[k]).abs() < 0.25 * sd[k],
                "degree {degree}: beta[{k}] mean {} vs {}",
                em[k],
                mean[k]
            );
            assert!(
                (es[k] / sd[k] - 1.0).abs() < 0.2,
                "degree {degree}: beta[{k}] sd {} vs {}",
                es[k],
                sd[k]
            );
        }
        assert!(s.extra("subsample_accept_prob").scalar_mean() > 0.3);
    }
}
