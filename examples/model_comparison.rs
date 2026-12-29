//! Model comparison with PSIS-LOO and WAIC, and export for ArviZ.
//!
//! Fits a linear and a quadratic regression to data with a quadratic trend,
//! compares them by expected log predictive density, and writes the better
//! fit (posterior, sampler statistics, log-likelihood) as JSON:
//!
//! ```python
//! import json, numpy as np, arviz as az
//! groups = json.load(open("fit.json"))
//! idata = az.from_dict({g: {k: np.asarray(v) for k, v in vs.items()} for g, vs in groups.items()})
//! ```
//!
//! Run with `cargo run --release --example model_comparison [out.json]`.

use pyroxide::diagnostics::{elpd_diff, loo, waic};
use pyroxide::infer::to_arviz_json;
use pyroxide::prelude::*;

struct Poly {
    x: Vec<f64>,
    y: Vec<f64>,
    degree: usize,
}

impl Model for Poly {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let beta = h.sample_vec("beta", Normal::new(0.0, 5.0).expand(self.degree + 1));
        let sigma = h.sample("sigma", HalfNormal::new(2.0));
        let mu: Vec<R> = self
            .x
            .iter()
            .map(|x| {
                let mut m = beta[self.degree];
                for b in beta[..self.degree].iter().rev() {
                    m = m * *x + *b;
                }
                m
            })
            .collect();
        h.observe("y", Normal::new(&mu, sigma), &self.y);
    }
}

fn main() {
    // y = 0.5 - x + 0.8 x^2 + noise, with a fixed pseudo-random noise sequence
    let n = 60;
    let x: Vec<f64> = (0..n).map(|i| -2.0 + 4.0 * i as f64 / (n - 1) as f64).collect();
    let y: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(i, x)| 0.5 - x + 0.8 * x * x + 0.6 * ((i * 7919 % 97) as f64 / 48.0 - 1.0))
        .collect();

    let mut fits = Vec::new();
    for degree in [1, 2] {
        let model = Poly {
            x: x.clone(),
            y: y.clone(),
            degree,
        };
        let samples = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 1000, 1000)
            .num_chains(4)
            .run(0);
        let ll = log_likelihood(&model, &samples);
        let (l, w) = (loo(ll.get("y")), waic(ll.get("y")));
        println!(
            "degree {degree}: elpd_loo {:8.2} (se {:.2}, p_loo {:.2}, {} k > 0.7)   elpd_waic {:8.2}",
            l.elpd,
            l.se,
            l.p,
            l.num_bad_k(0.7),
            w.elpd
        );
        fits.push((samples, ll, l));
    }
    let (diff, se) = elpd_diff(&fits[1].2, &fits[0].2);
    println!("quadratic - linear: elpd difference {diff:.2} (se {se:.2})");

    if let Some(path) = std::env::args().nth(1) {
        let (samples, ll, _) = &fits[1];
        std::fs::write(&path, to_arviz_json(samples, &[("log_likelihood", ll)])).expect("write failed");
        println!("wrote {path}");
    }
}
