//! # Effect handlers
//!
//! A pyroxide model never decides what its random choices *mean*. Every
//! `sample`, `observe`, `factor` and `deterministic` call goes to a
//! *handler*, and the handler decides: draw a value, read one from a vector,
//! add a log density, record a trace. The same model code is used to simulate,
//! to compute gradients for NUTS, and to make predictions, just by running it
//! under different handlers.
//!
//! This is the effect-handler idea from Pyro and NumPyro. The difference is
//! mechanical: NumPyro keeps a global stack of handlers installed with `with`
//! blocks, while pyroxide passes the handler explicitly as `&mut H` to
//! `Model::run`. Composing handlers means wrapping one in another.
//!
//! This tutorial adapts NumPyro's
//! [Effect Handlers: A Practical Guide](https://num.pyro.ai/en/stable/tutorials/effect_handlers.html)
//! to pyroxide. It covers the built-in handlers (tracing, substitution,
//! prediction, log density), scaling, and writing two handlers of your own:
//! a logger that wraps any handler, and a causal intervention (`do`).

// %%
use std::collections::HashMap;

use pyroxide::dist::Distribution;
use pyroxide::infer::ChainRng;
use pyroxide::model::{LogDensity, SiteKind, SiteLayout, Tracer};
use pyroxide::prelude::*;
use rand::SeedableRng;

// %% md
// ## The model
//
// The linear model from the NumPyro guide. `x` is data. For this tutorial
// the observed `y` is generated from the model itself.

// %%
struct Linear {
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Model for Linear {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let intercept = h.sample("intercept", Normal::new(0.0, 10.0));
        let slope = h.sample("slope", Normal::new(0.0, 5.0));
        let sigma = h.sample("sigma", HalfNormal::new(1.0));
        let mu: Vec<R> = self.x.iter().map(|x| intercept + slope * *x).collect();
        h.deterministic("mu", &mu);
        h.observe("obs", Normal::new(&mu, sigma), &self.y);
    }
}

fn print_trace(trace: &pyroxide::model::Trace) {
    println!(
        "{:<10} {:<14} {:>4} {:>10} {:>12}",
        "site", "kind", "len", "value[0]", "log_prob"
    );
    for s in &trace.sites {
        let kind = format!("{:?}", s.kind);
        let v0 = s.value.first().copied().unwrap_or(f64::NAN);
        println!(
            "{:<10} {kind:<14} {:>4} {v0:>10.3} {:>12.3}",
            s.name,
            s.value.len(),
            s.log_prob
        );
    }
}

fn main() {
    let x: Vec<f64> = (0..20).map(|i| i as f64 / 4.0 - 2.5).collect();

    // %% md
    // ## `Tracer`: running the model forward
    //
    // `Tracer` plays the role of NumPyro's `seed` plus `trace`. It draws every
    // latent site from its prior with the random number generator you give
    // it, and records every site: its kind, value, and log density. Observed
    // sites are scored at their data.
    //
    // We use it first to *generate* a dataset. `Tracer::predictive` samples
    // the observed sites instead of scoring them, so a prior draw gives us
    // synthetic `y` values.

    // %%
    let mut rng: ChainRng = ChainRng::seed_from_u64(0);
    let truth = HashMap::from([
        ("intercept".to_string(), vec![1.0]),
        ("slope".to_string(), vec![2.0]),
        ("sigma".to_string(), vec![0.5]),
    ]);
    let template = Linear {
        x: x.clone(),
        y: vec![0.0; x.len()],
    };
    let generated = Tracer::predictive(&mut rng, &truth).trace(&template);
    let model = Linear {
        x: x.clone(),
        y: generated.get("obs").unwrap().value.clone(),
    };
    println!("first observations: {:.3?}", &model.y[..4]);

    // %% md
    // Now trace the real model with prior draws. `mu` is deterministic, so it
    // has no log density.

    // %%
    let trace = Tracer::new(&mut rng).trace(&model);
    print_trace(&trace);
    println!("log joint = {:.3}", trace.log_joint());

    // %% md
    // ## Substituting values
    //
    // `Tracer::with_values` replays given values for latent sites and draws
    // the rest from the prior. This is NumPyro's `substitute`. Replaying the
    // generating values gives the log joint density at the truth; every other
    // site is untouched.

    // %%
    let at_truth = Tracer::with_values(&mut rng, &truth).trace(&model);
    print_trace(&at_truth);
    println!("log joint at the truth = {:.3}", at_truth.log_joint());

    // %% md
    // NumPyro distinguishes `substitute` (replace a value) from `condition`
    // (turn a latent site into an observed one). In pyroxide, whether a site
    // is observed is part of the model's code (`observe` versus `sample`).
    // The idiom for "sometimes observed" is an `Option` field, as in the
    // causal example below.
    //
    // ## `LogDensity`: what inference sees
    //
    // Inference algorithms run the model under `LogDensity`. It reads every
    // latent site from one flat vector `z` in *unconstrained* space, maps it to
    // the site's support (here `sigma = exp(z_sigma)`), and accumulates the log
    // joint density *plus the log-Jacobian* of that transform. The layout of
    // `z` is discovered by running the model once.

    // %%
    fn log_density_demo(model: &Linear, truth: &HashMap<String, Vec<f64>>, traced: f64) {
        let layout = SiteLayout::discover(model);
        for s in &layout.sites {
            println!(
                "site {:<10} offset {} len {} support {:?}",
                s.name, s.offset, s.len, s.support
            );
        }
        let z = layout.unconstrain(truth, &vec![0.0; layout.dim]);
        let lp = LogDensity::eval(model, &z, &layout);
        println!("z = {z:.4?}");
        println!("LogDensity at z      = {lp:.4}");
        println!("Tracer log joint     = {traced:.4}");
        println!(
            "difference           = {:.4} (log-Jacobian: log sigma = {:.4})",
            lp - traced,
            0.5f64.ln()
        );
    }
    log_density_demo(&model, &truth, at_truth.log_joint());

    // %% md
    // `ModelPotential` is exactly this, negated and differentiated: it calls
    // `LogDensity::eval` with autodiff values. That is the entire interface
    // between models and inference.
    //
    // ## Scaling log densities
    //
    // `push_scale` / `pop_scale` multiply the log density of every site in
    // between. This is NumPyro's `scale` handler. Its main use is minibatching,
    // where a batch of `b` out of `n` points is upweighted by `n / b`. It also
    // works for tempering, or for downweighting a suspect data source.

    // %%
    struct Scaled {
        inner: Linear,
        scale: f64,
    }

    impl Model for Scaled {
        fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
            let intercept = h.sample("intercept", Normal::new(0.0, 10.0));
            let slope = h.sample("slope", Normal::new(0.0, 5.0));
            let sigma = h.sample("sigma", HalfNormal::new(1.0));
            let mu: Vec<R> = self.inner.x.iter().map(|x| intercept + slope * *x).collect();
            h.push_scale(self.scale);
            h.observe("obs", Normal::new(&mu, sigma), &self.inner.y);
            h.pop_scale();
        }
    }

    let scaled = Scaled {
        inner: Linear {
            x: x.clone(),
            y: model.y.clone(),
        },
        scale: 10.0,
    };
    let t1 = Tracer::with_values(&mut rng, &truth).trace(&model);
    let t10 = Tracer::with_values(&mut rng, &truth).trace(&scaled);
    println!(
        "obs log_prob: unscaled {:.3}, scaled by 10 {:.3}",
        t1.get("obs").unwrap().log_prob,
        t10.get("obs").unwrap().log_prob
    );

    // %% md
    // ## Writing a handler: a logger that wraps any handler
    //
    // A handler implements four methods: `sample_vec`, `observe`, `factor` and
    // `deterministic`. The others (`param`, `push_scale`, ...) have defaults.
    // `Logged<H>` prints every message and forwards it to an inner handler `H`.
    // That makes it generic over the scalar type `R` and over the handler it
    // wraps. It plays the role of NumPyro's `Messenger` base class, without a
    // global stack.

    // %%
    struct Logged<H> {
        inner: H,
    }

    impl<R: Real, H: Handler<R>> Handler<R> for Logged<H> {
        fn sample_vec<D: Distribution<R>>(&mut self, name: &str, dist: D) -> Vec<R> {
            let support = dist.support();
            let v = self.inner.sample_vec(name, dist);
            println!(
                "  sample  {name:<10} support {support:?}, value[0] = {:.3}",
                v[0].value()
            );
            v
        }
        fn observe<D: Distribution<R>>(&mut self, name: &str, dist: D, value: &[f64]) {
            println!("  observe {name:<10} {} values", value.len());
            self.inner.observe(name, dist, value)
        }
        fn factor(&mut self, name: &str, log_factor: R) {
            println!("  factor  {name}");
            self.inner.factor(name, log_factor)
        }
        fn deterministic(&mut self, name: &str, value: &[R]) {
            println!("  record  {name:<10} {} values", value.len());
            self.inner.deterministic(name, value)
        }
        fn push_scale(&mut self, scale: f64) {
            self.inner.push_scale(scale)
        }
        fn pop_scale(&mut self) {
            self.inner.pop_scale()
        }
    }

    // %% md
    // Wrapped around a `Tracer`, it shows the prior draws. Wrapped around
    // `LogDensity` with autodiff values (`Var`), it shows the constrained
    // values inference computes from an unconstrained point. It is the same
    // logger, under a different interpretation.

    // %%
    fn logging_demo(model: &Linear, rng: &mut ChainRng) {
        println!("under Tracer:");
        let mut h = Logged {
            inner: Tracer::new(rng),
        };
        model.run(&mut h);
        println!("under LogDensity<Var> at z = [0.5, 1.5, -0.7]:");
        let layout = SiteLayout::discover(model);
        pyroxide::ad::reset();
        let z = Var::leaves(&[0.5, 1.5, -0.7]);
        let mut h = Logged {
            inner: LogDensity::new(&z, &layout),
        };
        model.run(&mut h);
        let lp = h.inner.log_prob;
        let grad = pyroxide::ad::gradient(lp, &z);
        println!("log density {:.3}, gradient {grad:.3?}", lp.value());
    }
    logging_demo(&model, &mut rng);

    // %% md
    // ## Writing a handler: causal intervention
    //
    // In the causal chain `x → z → y`, *conditioning* on `y` and *intervening*
    // on `z` are different questions:
    //
    // * condition on `y = 3`: given that we saw `y = 3`, what was `z`?
    // * `do(z = 3)`: if we *set* `z` to 3, what happens to `y`?
    //
    // The model observes `y` when a value is given, and samples it otherwise.

    // %%
    struct CausalChain {
        x: f64,
        y: Option<f64>,
    }

    impl Model for CausalChain {
        fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
            let z = h.sample("z", Normal::new(self.x, 1.0));
            match self.y {
                Some(y) => h.observe("y", Normal::new(z, 0.5), &[y]),
                None => {
                    h.sample("y", Normal::new(z, 0.5));
                }
            }
        }
    }

    // %% md
    // Conditioning is ordinary inference. With `x = 1` the posterior of `z` is
    // Gaussian with mean `(1 + 3 * 4) / 5 = 2.6` and standard deviation
    // `sqrt(1/5) = 0.447`.

    // %%
    let conditioned = CausalChain { x: 1.0, y: Some(3.0) };
    let post = MCMC::new(HmcKernel::nuts(ModelPotential::new(&conditioned)), 1000, 4000).run(0);
    let (z_mean, z_sd) = (post.get("z").scalar_mean(), post.get("z").scalar_std());
    println!("z | y = 3:   mean {z_mean:.3}, sd {z_sd:.3}   (exact: 2.600, 0.447)");

    // %% md
    // An intervention replaces a site's mechanism with a constant. `Do` wraps
    // a `Tracer`. For an intervened site it returns the fixed value, records
    // it as a deterministic site (it no longer has a distribution, so it
    // contributes no log density), and leaves every other site to the tracer.

    // %%
    struct Do<'a> {
        tracer: Tracer<'a>,
        fixed: &'a HashMap<String, Vec<f64>>,
    }

    impl Handler<f64> for Do<'_> {
        fn sample_vec<D: Distribution<f64>>(&mut self, name: &str, dist: D) -> Vec<f64> {
            match self.fixed.get(name) {
                Some(v) => {
                    self.tracer.deterministic(name, v);
                    v.clone()
                }
                None => self.tracer.sample_vec(name, dist),
            }
        }
        fn observe<D: Distribution<f64>>(&mut self, name: &str, dist: D, value: &[f64]) {
            self.tracer.observe(name, dist, value)
        }
        fn factor(&mut self, name: &str, log_factor: f64) {
            self.tracer.factor(name, log_factor)
        }
        fn deterministic(&mut self, name: &str, value: &[f64]) {
            self.tracer.deterministic(name, value)
        }
    }

    fn intervene(model: &CausalChain, fixed: &HashMap<String, Vec<f64>>, n: usize, seed: u64) -> Vec<f64> {
        let mut rng = ChainRng::seed_from_u64(seed);
        (0..n)
            .map(|_| {
                let mut h = Do {
                    tracer: Tracer::new(&mut rng),
                    fixed,
                };
                model.run(&mut h);
                let z = h.tracer.trace.get("z").unwrap();
                assert_eq!(z.kind, SiteKind::Deterministic);
                h.tracer.trace.get("y").unwrap().value[0]
            })
            .collect()
    }

    let open = CausalChain { x: 1.0, y: None };
    let fixed = HashMap::from([("z".to_string(), vec![3.0])]);
    let ys = intervene(&open, &fixed, 20000, 1);
    let mean = ys.iter().sum::<f64>() / ys.len() as f64;
    let sd = (ys.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / ys.len() as f64).sqrt();
    println!("y | do(z = 3): mean {mean:.3}, sd {sd:.3}   (exact: 3.000, 0.500)");

    // %% md
    // Under the intervention, `y` follows `Normal(3, 0.5)`, because `z` no
    // longer depends on `x`. Under conditioning, the observation pulls `z`
    // only part of the way from its prior mean of 1 toward 3. Both answers
    // come from the same model code.
}
