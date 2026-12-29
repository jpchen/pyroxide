# Inference

Inference never sees your model. It sees a `Potential` — a differentiable
function `U(z) = -log p(z)` on unconstrained space — and `ModelPotential::new(&model)`
turns any model into one. That separation is what lets you swap kernels without
touching the model.

```rust
let potential = ModelPotential::new(&model);
```

## Kernels

### NUTS

```rust
let kernel = HmcKernel::nuts(potential)
    .target_accept_prob(0.8)   // default; raise toward 0.95 if you see divergences
    .max_tree_depth(10)        // default; 2^10 leapfrog steps at most per iteration
    .dense_mass(false)         // true adapts a full covariance (good for correlated posteriors)
    .step_size(1.0)            // initial step size (adapted during warmup)
    .find_heuristic_step_size(false);
```

NUTS adapts the step size by dual averaging and the (inverse) mass matrix by
Welford estimation in Stan's windowed schedule (75 / 25·2^k / 50 iterations).
Use `max_tree_depths(warmup, sampling)` to cap tree depth separately during
warmup, and `inverse_mass_matrix(vec)` to supply a starting metric.

### HMC

```rust
let kernel = HmcKernel::hmc(potential).trajectory_length(4.0);   // or .num_steps(20)
```

Fixed-length HMC shares NUTS's integrator and adaptation. With the default
`2π` trajectory it is a poor sampler on many targets (a standard normal has
period `2π`), so prefer NUTS unless you have a reason.

### MAMS (Metropolis-adjusted microcanonical sampler)

```rust
let kernel = MAMS::new(potential).target_accept_prob(0.9);
```

The most recent of the "life after NUTS" samplers (Robnik, Cohn-Gordon &
Seljak 2025). Momentum lives on the unit sphere and follows isokinetic Langevin
dynamics integrated with a two-stage McLachlan scheme; each transition draws a
fresh momentum, integrates for a Halton-jittered number of steps set by an
adapted trajectory length, and Metropolis-corrects the exact energy change.
It is exact like NUTS, has no tree to build, and on smooth targets typically
gives more effective samples per gradient. Warmup tunes the step size by dual
averaging in two phases and sets the trajectory length from posterior
variances. Needs at least two dimensions. Optional `.preconditioning(true)`
learns a diagonal metric.

### Barker proposal MH

```rust
let kernel = BarkerMH::new(potential).dense_mass(true);
```

Gradient-based Metropolis–Hastings with a proposal skewed toward the gradient
(Livingstone & Zanella 2022): each coordinate step keeps its sign with
probability `sigmoid(z ∂ log π)`. Robust to step-size misspecification and
heavy tails; competitive with HMC in low to moderate dimension, with one
gradient per iteration. Adapts step size (toward 0.4 acceptance) and mass
matrix like NUTS.

### Ensemble samplers: AIES and ESS

```rust
let samples = MCMC::new(AIES::new(potential), 2000, 1000).num_chains(20).run(0);
let samples = MCMC::new(ESS::new(potential), 2000, 1000).num_chains(20).run(0);
```

Gradient-free samplers that move a population of walkers, each half using the
other as the proposal ensemble. `num_chains` is the number of walkers (even,
at least `2 × dim` is recommended; the default is `max(4, 2 dim)`), and every
walker is reported as a chain. AIES (Goodman & Weare / `emcee`) uses the
differential-evolution move by default (`.stretch_move(2.0)` for the classic
stretch move); ESS (Karamanis & Beutler / `zeus`) slice-samples along
differential directions and tunes its scale `mu` during warmup. Both only
evaluate the density, never its gradient — they work for black-box or
non-differentiable targets.

### Metropolis–Hastings

```rust
let kernel = MetropolisHastings::new(potential)
    .dense_mass(true)            // full proposal covariance
    .target_accept_prob(0.234);  // default
```

Random-walk MH with the proposal covariance estimated during warmup and the
scale tuned toward the target acceptance rate. It uses only `Potential::value`,
so it works for any density, including ones without gradients.

### MCLMC (unadjusted microcanonical Langevin)

```rust
let kernel = MCLMC::new(potential).desired_energy_var(5e-4);
let samples = MCMC::new(kernel, 5_000, 50_000).thinning(10).run(0);
```

The same isokinetic dynamics as MAMS without the accept/reject step. Each
iteration is one integrator step (two gradients), so draws are cheap and
strongly correlated: run many and thin. The price is a small bias, set by
`desired_energy_var`; watch the `alarm` diagnostic the way you would watch
divergences. Needs at least two dimensions.

### Sample adaptive (SA)

```rust
let kernel = SA::new(potential).adapt_state_size(40);
```

Gradient-free: keeps a population of points, proposes from the Gaussian fitted
to them, and needs one density evaluation per iteration. It wants a long
warmup (tens of thousands of iterations) and a posterior that is roughly
Gaussian.

### Discrete sites and blocked updates

`DiscreteHmcGibbs::nuts(&model)` resamples discrete sites from their full
conditionals between NUTS steps. `MixedHmc::new(&model)` embeds the discrete
updates in the HMC trajectory, which mixes better when discrete and continuous
sites are strongly coupled. `HmcGibbs::nuts(&model, &["x"], gibbs_fn)` updates
the named sites with your own function, which must draw from their conditional
distribution, and everything else with NUTS:

```rust
// x | y ~ N(-y / 2, 1 / 2)
let kernel = HmcGibbs::nuts(&model, &["x"], |rng, _gibbs, hmc| {
    let e: f64 = rng.sample(StandardNormal);
    [("x".to_string(), vec![-0.5 * hmc["y"][0] + e * 0.5f64.sqrt()])].into()
});
```

These three take the model directly instead of a `ModelPotential`.

### Subsampling: HMCECS

For a likelihood that is a sum over many rows, declare the rows with
`plate_factor` and let `HmcEcs` evaluate only a subsample per gradient:

```rust
impl Model for Tall {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let mu = h.sample("mu", Normal::new(0.0, 1.0));
        h.plate_factor("y", self.y.len(), |i| {
            Normal::new(mu, 1.0).log_prob_data(&self.y[i..i + 1])
        });
    }
}

let reference = [("mu".to_string(), vec![1.0])].into();   // a MAP estimate
let kernel = HmcEcs::nuts(&model, 100).num_blocks(10).taylor_proxy(&reference, 2);
```

Always use `taylor_proxy` with a reference near the mode. Without it the
estimator is so noisy that the posterior width is wrong. The model still works
unchanged with every other kernel, which see the full sum.

## Running

```rust
let mcmc = MCMC::new(kernel, num_warmup, num_samples)
    .num_chains(4)                         // run on separate threads (rayon)
    .init_strategy(InitStrategy::Uniform { radius: 2.0 })
    .collect_warmup(false)
    .thinning(1)                           // keep every n-th draw
    .progress(true);                       // live bar on a terminal
let samples = mcmc.run(seed);
```

To reuse an adapted sampler, keep the checkpoint:

```rust
let (first, checkpoint) = mcmc.run_with_checkpoint(seed);
let (more, checkpoint) = mcmc.resume(checkpoint);   // num_samples more, no new warmup

let adapted = mcmc.warmup(seed);                    // or adapt once ...
let (a, _) = mcmc.resume(adapted.clone());          // ... and sample from it repeatedly
```

Chains are seeded from `seed` with independent Xoshiro256++ streams, so runs
are reproducible and give identical results whether chains run in parallel or
sequentially.

### Initialization

By default each chain starts uniformly in `(-2, 2)` on every unconstrained
coordinate, retrying until the density and gradient are finite (up to 100
times). To start from chosen constrained values:

```rust
let mut init = HashMap::new();
init.insert("lambda1".to_string(), vec![1.0]);
init.insert("lambda2".to_string(), vec![72.0]);
let mcmc = MCMC::new(kernel, 1000, 3000).init_to_value(init);
```

Sites not listed are initialized uniformly.

## Working with samples

`run` returns `Samples`:

```rust
let theta = samples.get("theta");          // Array: chains × draws × len
theta.mean();                              // Vec<f64>, one per element
theta.std();
theta.draw(chain, i);                      // &[f64] of length len
theta.column(j);                           // all draws of element j, chains concatenated
theta.column_per_chain(j);                 // Vec<Vec<f64>>, one per chain
theta.covariance();                        // len × len sample covariance

samples.get("tau").scalar_mean();          // for length-1 sites
samples.extra("accept_prob");              // per-iteration kernel diagnostics
samples.num_divergences();
samples.print_summary();

samples.save("fit.json")?;                 // ArviZ-layout JSON
let again = Samples::load("fit.json")?;    // exact round trip
```

Kernel diagnostics available through `extra`: `accept_prob`, `step_size`,
`num_steps`, `diverging`, `energy`, `potential_energy`, `mean_accept_prob`
(NUTS/HMC); MAMS adds `energy_change` and `trajectory_length`; MH and Barker
report `accept_prob`, `step_size`, `potential_energy`, `mean_accept_prob`; AIES
reports acceptance and ESS its scale `mu` and expansion/contraction counts.

## Writing a kernel

A kernel implements the `Kernel` trait: `init` builds a per-chain `State`,
`step` advances it, and `stats` reports diagnostics. The kernel itself is
immutable and shared across threads; every mutable buffer lives in the state,
which is what makes parallel chains free. See `src/infer/mh.rs` for a compact
example (about 150 lines including adaptation).
