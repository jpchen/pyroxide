//! # One model, every sampler
//!
//! NumPyro's [Integration with Other Libraries](https://num.pyro.ai/en/stable/tutorials/other_samplers.html)
//! tutorial extracts a model's log density with `initialize_model` and hands it to
//! samplers from other libraries (BlackJAX's Pathfinder and MCLMC, FlowMC).
//! The pyroxide analogue is the `Potential` trait. A `Model` becomes a
//! `ModelPotential`, and every algorithm in the library consumes that
//! potential. This tutorial
//!
//! * fits one model with all seven MCMC kernels and with SVI, and compares
//!   them,
//! * shows the `Potential` interface directly (the "model ingredients"), and
//! * writes a new MCMC kernel (MALA) from scratch, which then runs under the
//!   standard `MCMC` driver with multiple chains and diagnostics.

// %%
use std::time::Instant;

use pyroxide::diagnostics::format_summary;
use pyroxide::infer::{ChainRng, Kernel};
use pyroxide::prelude::*;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

// %% md
// ## Data and model
//
// Synthetic linear regression, as in NumPyro: `y = a + b x + eps` with
// `a = 1`, `b = 2`, `sigma = 0.5` and 100 points.

// %%
struct Linear {
    x: Vec<f64>,
    y: Vec<f64>,
}

impl Model for Linear {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let a = h.sample("a", Normal::new(0.0, 2.0));
        let b = h.sample("b", HalfNormal::new(2.0));
        let sigma = h.sample("sigma", Exponential::new(1.0));
        let mu: Vec<R> = self.x.iter().map(|x| a + b * *x).collect();
        h.deterministic("mu", &mu);
        h.observe("likelihood", Normal::new(&mu, sigma), &self.y);
    }
}

fn generate(n: usize, seed: u64) -> Linear {
    let mut rng = ChainRng::seed_from_u64(seed);
    let x: Vec<f64> = (0..n).map(|_| rng.sample(StandardNormal)).collect();
    let y = x
        .iter()
        .map(|x| 1.0 + 2.0 * x + 0.5 * rng.sample::<f64, _>(StandardNormal))
        .collect();
    Linear { x, y }
}

/// Posterior mean of each parameter, the smallest effective sample size
/// across them, and that ESS per second.
fn row(name: &str, samples: &Samples, seconds: f64) {
    let summary = samples.summary(0.9);
    let get = |site: &str| summary.iter().find(|s| s.name == site).unwrap().elements[0].clone();
    let (a, b, s) = (get("a"), get("b"), get("sigma"));
    let min_ess = a.n_eff.min(b.n_eff).min(s.n_eff);
    println!(
        "{name:<10} {:>6.3} {:>6.3} {:>6.3} {:>9.0} {:>8.3} {:>10.0}",
        a.mean,
        b.mean,
        s.mean,
        min_ess,
        seconds,
        min_ess / seconds
    );
}

fn main() {
    let model = generate(100, 42);

    // %% md
    // ## Every kernel
    //
    // Each kernel gets iteration counts appropriate to its cost per
    // iteration, as in pyroxide's benchmarks. Gradient-based kernels mix in
    // few iterations; random-walk and ensemble kernels need many more but
    // each iteration is cheap. The ensemble kernels (AIES, ESS) run 20
    // walkers, reported as 20 chains.

    // %%
    println!(
        "{:<10} {:>6} {:>6} {:>6} {:>9} {:>8} {:>10}",
        "kernel", "a", "b", "sigma", "min ESS", "time (s)", "ESS / s"
    );
    let t = Instant::now();
    let s = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 1000, 1000)
        .num_chains(4)
        .run(0);
    row("NUTS", &s, t.elapsed().as_secs_f64());
    let t = Instant::now();
    let s = MCMC::new(
        HmcKernel::hmc(ModelPotential::new(&model)).trajectory_length(1.0),
        1000,
        1000,
    )
    .num_chains(4)
    .run(0);
    row("HMC", &s, t.elapsed().as_secs_f64());
    let t = Instant::now();
    let s = MCMC::new(MAMS::new(ModelPotential::new(&model)), 1000, 1000)
        .num_chains(4)
        .run(0);
    row("MAMS", &s, t.elapsed().as_secs_f64());
    let t = Instant::now();
    let s = MCMC::new(BarkerMH::new(ModelPotential::new(&model)), 2000, 4000)
        .num_chains(4)
        .run(0);
    row("Barker", &s, t.elapsed().as_secs_f64());
    let t = Instant::now();
    let s = MCMC::new(MetropolisHastings::new(ModelPotential::new(&model)), 10000, 20000)
        .num_chains(4)
        .run(0);
    row("MH", &s, t.elapsed().as_secs_f64());
    let t = Instant::now();
    let aies = MCMC::new(AIES::new(ModelPotential::new(&model)), 2000, 1000)
        .num_chains(20)
        .run(0);
    row("AIES", &aies, t.elapsed().as_secs_f64());
    let t = Instant::now();
    let ess = MCMC::new(ESS::new(ModelPotential::new(&model)), 2000, 1000)
        .num_chains(20)
        .run(0);
    row("ESS", &ess, t.elapsed().as_secs_f64());

    // %% md
    // The five single-chain kernels agree on the posterior (`a ≈ 1`,
    // `b ≈ 2`, `sigma ≈ 0.46`). On a three-parameter problem everything is
    // fast. The cheap random-walk kernels are competitive per second here,
    // but that ordering changes with dimension: in tens or hundreds of
    // dimensions the gradient-free kernels fall far behind.
    //
    // The two ensemble samplers report a far smaller effective sample size,
    // and their means are off. That is not noise. Look at the walkers one at
    // a time:

    // %%
    fn walker_means(name: &str, samples: &Samples) {
        let b = samples.get("b");
        let means: Vec<f64> = (0..b.chains)
            .map(|w| (0..b.draws).map(|d| b.draw(w, d)[0]).sum::<f64>() / b.draws as f64)
            .collect();
        let mut sorted = means.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let median = sorted[sorted.len() / 2];
        let mut order: Vec<usize> = (0..means.len()).collect();
        order.sort_by(|&i, &j| {
            (means[j] - median)
                .abs()
                .partial_cmp(&(means[i] - median).abs())
                .unwrap()
        });
        let worst: Vec<String> = order[..3]
            .iter()
            .map(|&w| format!("walker {w}: {:.3}", means[w]))
            .collect();
        println!(
            "{name}: median walker mean of b = {median:.3}; most deviant: {}",
            worst.join(", ")
        );
    }
    walker_means("AIES", &aies);
    walker_means("ESS", &ess);

    // %% md
    // Most walkers agree with the other kernels (`b ≈ 2.02`). The exceptions
    // are *stragglers*: in this run AIES has walkers whose average `b` is far
    // below 2, and ESS has one whose average is pulled down because it spent
    // part of the run away from the posterior before rejoining. Early in
    // warmup, while the ensemble is still spread over
    // the initialization box, a walker can accept a long jump into the region
    // where `b ≈ 0` and `sigma ≈ 2`: "y is a constant plus noise". There, the
    // likelihood barely depends on `b`. Ensemble moves are scaled by the
    // spread of the *other* walkers, which by then is tiny, so the straggler
    // random-walks back with tiny steps and can take tens of thousands of
    // iterations to rejoin.
    //
    // This is a property of the algorithms, not of pyroxide. On this model,
    // NumPyro's AIES leaves a straggler in 10 of 20 seeds in our tests,
    // exactly as often as pyroxide's. (NumPyro's ESS *looks* better by default
    // because its `randomize_split` shuffles walker positions between chains
    // every iteration, which spreads a straggler's draws across all reported
    // chains; with `randomize_split=False` its effective sample size drops to
    // pyroxide's.) The lesson is the general one for MCMC: read the
    // diagnostics, here the effective sample size and per-walker behavior,
    // before trusting a summary.
    //
    // ## Variational inference
    //
    // SVI takes the model itself (it needs the model's sites, not only its
    // density) plus a guide. A full-rank Gaussian guide captures the
    // correlation between `a` and `b`. `sample_posterior` draws from the
    // fitted guide in the same `Samples` format MCMC returns.

    // %%
    let t = Instant::now();
    let vi = {
        let guide = AutoMultivariateNormal::new(&model);
        let mut svi = SVI::new(&model, &guide, Adam::new(0.01)).num_particles(4);
        let losses = svi.run(0, 3000);
        println!("ELBO loss: {:.1} -> {:.1}", losses[0], losses[losses.len() - 1]);
        svi.sample_posterior(1, 4000)
    };
    row("SVI (MVN)", &vi, t.elapsed().as_secs_f64());

    // %% md
    // (The "ESS" of independent draws from a guide is close to the number of
    // draws. That says nothing about the guide's accuracy, which here is good
    // because the posterior is nearly Gaussian.)
    //
    // ## Model ingredients: the `Potential`
    //
    // NumPyro's `initialize_model` returns a potential function, a transform
    // to constrained space, and an initial point. A `ModelPotential` provides
    // the same things:
    //
    // * `dim()`: the length of the unconstrained parameter vector,
    // * `value_and_grad(z)`: `-log p(z)` (including the log-Jacobian of the
    //   constraining transforms) and its gradient,
    // * `postprocess(z)`: named, constrained values (and deterministic sites).
    //
    // `b` and `sigma` are positive, so they are sampled as logarithms. At
    // `z = 0` they are both 1.

    // %%
    fn ingredients(model: &Linear) {
        let potential = ModelPotential::new(model);
        let z = vec![0.0; potential.dim()];
        let mut grad = vec![0.0; potential.dim()];
        let u = potential.value_and_grad(&z, &mut grad);
        println!("dim = {}, U(0) = {u:.3}, grad U(0) = {grad:.3?}", potential.dim());
        for (name, value) in potential.postprocess(&z).iter().filter(|(n, _)| n != "mu") {
            println!("  {name} = {value:?}");
        }
    }
    ingredients(&model);

    // %% md
    // ## Writing a kernel: MALA
    //
    // NumPyro's tutorial wraps BlackJAX's MCLMC in a custom `MCMCKernel`. In
    // pyroxide, implementing the `Kernel` trait is enough to get the `MCMC`
    // driver: initialization, warmup, parallel chains, and the summary.
    //
    // The Metropolis-adjusted Langevin algorithm proposes one gradient step
    // plus Gaussian noise, `z' = z - eps * grad U(z) + sqrt(2 eps) xi`, and
    // accepts or rejects it with the Metropolis-Hastings ratio, which corrects
    // for the asymmetric proposal. During warmup we adapt `eps` toward the
    // optimal acceptance rate of 0.574 with a simple Robbins–Monro rule.

    // %%
    struct Mala<P: Potential> {
        potential: P,
    }

    #[derive(Clone)]
    struct MalaState {
        z: Vec<f64>,
        u: f64,
        grad: Vec<f64>,
        log_eps: f64,
        accept_prob: f64,
        i: usize,
        num_warmup: usize,
    }

    impl<P: Potential> Mala<P> {
        /// `log q(to | from)` for the Langevin proposal, up to a constant.
        fn log_q(to: &[f64], from: &[f64], grad_from: &[f64], eps: f64) -> f64 {
            -to.iter()
                .zip(from)
                .zip(grad_from)
                .map(|((t, f), g)| (t - f + eps * g).powi(2))
                .sum::<f64>()
                / (4.0 * eps)
        }
    }

    impl<P: Potential> Kernel for Mala<P> {
        type State = MalaState;

        fn potential(&self) -> &dyn Potential {
            &self.potential
        }

        fn init(&self, z: Vec<f64>, num_warmup: usize, _rng: &mut ChainRng) -> MalaState {
            let mut grad = vec![0.0; z.len()];
            let u = self.potential.value_and_grad(&z, &mut grad);
            MalaState {
                z,
                u,
                grad,
                log_eps: (0.1f64).ln(),
                accept_prob: 0.0,
                i: 0,
                num_warmup,
            }
        }

        fn step(&self, st: &mut MalaState, rng: &mut ChainRng) {
            let eps = st.log_eps.exp();
            let prop: Vec<f64> =
                st.z.iter()
                    .zip(&st.grad)
                    .map(|(z, g)| z - eps * g + (2.0 * eps).sqrt() * rng.sample::<f64, _>(StandardNormal))
                    .collect();
            let mut grad_prop = vec![0.0; prop.len()];
            let u_prop = self.potential.value_and_grad(&prop, &mut grad_prop);
            let log_ratio = (st.u - u_prop) + Self::log_q(&st.z, &prop, &grad_prop, eps)
                - Self::log_q(&prop, &st.z, &st.grad, eps);
            st.accept_prob = if log_ratio.is_nan() {
                0.0
            } else {
                log_ratio.exp().min(1.0)
            };
            if rng.random::<f64>() < st.accept_prob {
                (st.z, st.u, st.grad) = (prop, u_prop, grad_prop);
            }
            if st.i < st.num_warmup {
                st.log_eps += (st.accept_prob - 0.574) / (st.i as f64 + 10.0).sqrt();
            }
            st.i += 1;
        }

        fn position(st: &MalaState) -> &[f64] {
            &st.z
        }

        fn stat_names(&self) -> &'static [&'static str] {
            &["accept_prob", "step_size"]
        }

        fn stats(&self, st: &MalaState, out: &mut [f64]) {
            out[0] = st.accept_prob;
            out[1] = st.log_eps.exp();
        }
    }

    let t = Instant::now();
    let mala = MCMC::new(
        Mala {
            potential: ModelPotential::new(&model),
        },
        2000,
        4000,
    )
    .num_chains(4)
    .run(0);
    row("MALA", &mala, t.elapsed().as_secs_f64());
    let accept =
        mala.extra("accept_prob").data().iter().sum::<f64>() / mala.extra("accept_prob").data().len() as f64;
    println!("mean acceptance after warmup: {accept:.3}");
    let rows: Vec<_> = mala.summary(0.9).into_iter().filter(|s| s.name != "mu").collect();
    print!("{}", format_summary(&rows, 0.9));

    // %% md
    // This short kernel recovers the same posterior (`a ≈ 1`, `b ≈ 2`,
    // `sigma ≈ 0.5`), with the summary table, R-hat across four parallel
    // chains, and per-iteration statistics, all provided by the driver.
}
