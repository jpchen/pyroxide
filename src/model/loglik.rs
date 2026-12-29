//! Pointwise log-likelihoods of posterior draws (numpyro's `log_likelihood`).
//!
//! [`log_likelihood`] replays every posterior draw through the model and
//! records, for each observed site, the log density of each observation. The
//! result feeds [`waic`](crate::diagnostics::waic) and
//! [`loo`](crate::diagnostics::loo).
//!
//! ```no_run
//! # use pyroxide::prelude::*;
//! # struct M; impl Model for M { fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {} }
//! # let model = M;
//! # let samples = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 10, 10).run(0);
//! let ll = log_likelihood(&model, &samples);
//! let loo = pyroxide::diagnostics::loo(ll.get("y"));
//! println!("elpd_loo = {:.1} +- {:.1}", loo.elpd, loo.se);
//! ```

use std::collections::HashMap;

use super::{enum_prior, Handler, Model};
use crate::dist::{pointwise, Distribution, Support};
use crate::infer::{Array, Samples};

/// Replays one posterior draw and records pointwise observed log densities.
struct PointwiseLogLik<'a> {
    values: &'a HashMap<String, Vec<f64>>,
    out: Vec<(String, Vec<f64>)>,
}

impl<'a> PointwiseLogLik<'a> {
    fn lookup(&self, name: &str) -> Vec<f64> {
        self.values
            .get(name)
            .unwrap_or_else(|| panic!("log_likelihood: the samples have no latent site '{name}'"))
            .clone()
    }
}

impl<'a> Handler<f64> for PointwiseLogLik<'a> {
    fn sample_vec<D: Distribution<f64>>(&mut self, name: &str, _dist: D) -> Vec<f64> {
        self.lookup(name)
    }
    fn observe<D: Distribution<f64>>(&mut self, name: &str, dist: D, value: &[f64]) {
        let events = dist.len() / dist.event_len().max(1);
        let (total, mut terms) = pointwise::capture(|| dist.log_prob_data(value));
        if terms.len() != events {
            // a family without per-element capture: one joint observation
            terms = vec![total];
        }
        self.out.push((name.to_string(), terms));
    }
    fn factor(&mut self, _name: &str, _log_factor: f64) {}
    fn deterministic(&mut self, _name: &str, _value: &[f64]) {}
    fn param(&mut self, name: &str, init: &[f64], _support: Support) -> Vec<f64> {
        self.values.get(name).cloned().unwrap_or_else(|| init.to_vec())
    }
    fn sample_given(&mut self, name: &str, _value: Vec<f64>, _log_prob: f64) -> Vec<f64> {
        self.lookup(name)
    }
    fn plate_factor<F: FnMut(usize) -> f64>(&mut self, name: &str, n: usize, log_factor: F) {
        self.out
            .push((name.to_string(), (0..n).map(log_factor).collect()));
    }
    /// A marginalized site carries the likelihood of its elements: element
    /// `i` contributes `log sum_k p(k) exp(log_lik(i, k))`.
    fn marginalize<D: Distribution<f64>, F: FnMut(usize, usize) -> f64>(
        &mut self,
        name: &str,
        dist: D,
        n: usize,
        mut log_lik: F,
    ) {
        let (lo, prior) = enum_prior(name, &dist);
        let mut terms = Vec::with_capacity(prior.len());
        let out = (0..n)
            .map(|i| {
                terms.clear();
                for (j, p) in prior.iter().enumerate() {
                    terms.push(*p + log_lik(i, lo + j));
                }
                crate::ad::logsumexp(&terms)
            })
            .collect();
        self.out.push((name.to_string(), out));
    }
}

/// Pointwise log-likelihood of every observed site, for every posterior draw.
///
/// Returns one `chains x draws x n` array per observed site, where `n` is the
/// number of observations (events, for multivariate likelihoods) at the site.
/// Sites declared with [`Handler::plate_factor`] report their terms, and
/// sites declared with [`Handler::marginalize`] are included with the
/// discrete variable summed out per element. Minibatch scales
/// ([`Handler::push_scale`]) are not applied. A family that cannot report
/// per-element terms contributes its whole site as a single observation.
///
/// `samples` must contain every latent site of `model`, which is the case for
/// the output of [`MCMC::run`](crate::infer::MCMC::run) on the same model.
pub fn log_likelihood<M: Model>(model: &M, samples: &Samples) -> Samples {
    let (chains, draws) = (samples.num_chains, samples.num_samples);
    let mut sites: Vec<(String, Array)> = Vec::new();
    let mut values: HashMap<String, Vec<f64>> = HashMap::new();
    for c in 0..chains {
        for d in 0..draws {
            for (name, arr) in &samples.sites {
                values.insert(name.clone(), arr.draw(c, d).to_vec());
            }
            let mut h = PointwiseLogLik {
                values: &values,
                out: Vec::new(),
            };
            model.run(&mut h);
            for (name, terms) in h.out {
                let idx = match sites.iter().position(|(n, _)| n == &name) {
                    Some(i) => i,
                    None => {
                        sites.push((name.clone(), Array::new(chains, draws, terms.len())));
                        sites.len() - 1
                    }
                };
                assert_eq!(
                    sites[idx].1.len,
                    terms.len(),
                    "log_likelihood: site '{name}' changed size between draws"
                );
                sites[idx].1.set_draw(c, d, &terms);
            }
        }
    }
    Samples {
        sites,
        extras: Vec::new(),
        num_chains: chains,
        num_samples: draws,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dist::*;
    use crate::infer::{HmcKernel, ModelPotential, MCMC};
    use crate::Real;

    struct Reg {
        x: Vec<f64>,
        y: Vec<f64>,
        k: Vec<f64>,
    }
    impl Model for Reg {
        fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
            let a = h.sample("a", Normal::new(0.0, 5.0));
            let b = h.sample("b", Normal::new(0.0, 5.0));
            let s = h.sample("s", HalfNormal::new(2.0));
            let mu: Vec<R> = self.x.iter().map(|x| a + b * *x).collect();
            h.observe("y", Normal::new(&mu, s), &self.y);
            h.observe("k", Poisson::new(s).expand(self.k.len()), &self.k);
            h.observe(
                "glm",
                NormalIdGlm::new(&self.x, 1, a, std::slice::from_ref(&b), s),
                &self.y,
            );
        }
    }

    #[test]
    fn pointwise_terms_match_scalar_log_probs() {
        let m = Reg {
            x: vec![-1.0, 0.0, 0.5, 2.0],
            y: vec![-0.8, 0.3, 0.2, 2.5],
            k: vec![0.0, 2.0, 1.0],
        };
        let s = MCMC::new(HmcKernel::nuts(ModelPotential::new(&m)), 100, 50)
            .num_chains(2)
            .run(0);
        let ll = log_likelihood(&m, &s);
        assert_eq!(ll.site_names(), vec!["y", "k", "glm"]);
        assert_eq!((ll.get("y").len, ll.get("k").len), (4, 3));
        for c in 0..2 {
            for d in 0..50 {
                let (a, b, sd) = (
                    s.get("a").draw(c, d)[0],
                    s.get("b").draw(c, d)[0],
                    s.get("s").draw(c, d)[0],
                );
                for i in 0..4 {
                    let want: f64 = Normal::new(a + b * m.x[i], sd).log_prob_data(&m.y[i..i + 1]);
                    assert!((ll.get("y").draw(c, d)[i] - want).abs() < 1e-12);
                    assert!((ll.get("glm").draw(c, d)[i] - want).abs() < 1e-10);
                }
                for i in 0..3 {
                    let want: f64 = Poisson::new(sd).log_prob_data(&m.k[i..i + 1]);
                    assert!((ll.get("k").draw(c, d)[i] - want).abs() < 1e-12);
                }
            }
        }
    }
}
