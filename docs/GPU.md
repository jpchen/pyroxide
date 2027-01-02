# GPU support

Status: stages 1 and 2 are implemented in `crates/pyroxide-candle` and tested
on CPU and Metal. The `cuda` feature type-checks (against a stub `nvcc`)
but has never been built or run on a CUDA machine. Stages 3 and 4 are not started.

## What exists

```rust
use pyroxide::prelude::*;
use pyroxide_candle::prelude::*;
use candle_core::{Device, Result, Tensor};

struct Logistic { x: Design, y: Tensor }

impl TensorModel for Logistic {
    fn run<H: TensorHandler>(&self, h: &mut H) -> Result<()> {
        let alpha = h.sample("alpha", Normal::new(0.0, 2.5), ())?;
        let beta = h.sample("beta", Normal::new(0.0, 1.0), self.x.matrix().dim(1)?)?;
        let eta = self.x.matvec(&beta)?.broadcast_add(&alpha)?;
        h.observe("y", Bernoulli::logits(eta), &self.y)
    }
}

let device = Device::new_metal(0)?;                       // or new_cuda(0), or Device::Cpu
let potential = TensorModelPotential::new(&model, &device)?;
let samples = MCMC::new(HmcKernel::nuts(potential), 500, 500).run(0);
```

* `CandlePotential`: a closure from the unconstrained vector to the log
  density, as a `Potential`. Every kernel runs on it unchanged.
* `TensorModel` / `TensorHandler` / `TensorModelPotential`: a model layer with
  shaped sites, the same constraint transforms as the scalar layer, named and
  constrained output, deterministics and pointwise log likelihood.
* `dist`: Normal, HalfNormal, LogNormal, Cauchy, HalfCauchy, StudentT,
  Exponential, Gamma, Beta, Uniform, Bernoulli, Binomial, Poisson, Categorical,
  MultivariateNormal. Each is checked against the scalar distribution.
* `ops`: `softplus`, `log_sigmoid`, a differentiable `lgamma`, `Design`, and
  `mvn_log_prob`.

A tensor model and its scalar twin have the same potential: eight schools
agrees to 1e-9 in value and gradient in `f64`, and to 1e-4 on Metal in `f32`.

## Measurements

Apple silicon Mac, Metal, `f32` on the GPU. One gradient of a logistic
regression log joint (`examples/crossover.rs`); the scalar tape uses its fused
GLM likelihood:

| rows | columns | scalar tape | candle CPU f64 | Metal f32 |
|---:|---:|---:|---:|---:|
| 1,000 | 8 | 0.011 ms | 0.071 ms | 1.9 ms |
| 10,000 | 8 | 0.10 ms | 0.26 ms | 2.2 ms |
| 100,000 | 8 | 1.0 ms | 1.3 ms | 2.8 ms |
| 100,000 | 64 | 3.7 ms | 3.2 ms | 2.9 ms |
| 500,000 | 64 | 18.6 ms | 26 ms | 3.2 ms |
| 100,000 | 256 | 18.0 ms | 11 ms | 3.8 ms |

Full NUTS, 200 warmup and 200 draws (`examples/logistic_gpu.rs`), 500,000 rows
by 64 columns: 37.9 s on Metal against 120.7 s on the scalar tape with one
chain (3.2x), and 54.7 s against 160.6 s with four chains (2.9x). Posterior
means agree to 0.0015. At 200,000 by 32 the two are level (21.8 s and 23.9 s).

What this says:

* There is a floor of about 2 ms per gradient on Metal regardless of size:
  roughly 60 small tensor operations, each a kernel dispatch, and two
  readbacks. Below about 10^5 rows by 32 columns, or 3 x 10^6 matrix entries,
  use the scalar tape.
* Chains run on host threads and share one device, so four chains cost 1.4x
  one chain on the GPU (1.3x on the CPU, on sixteen cores). Batched chains
  (stage 3) are the fix.
* Not yet compared with NumPyro on a GPU, so the success criterion below is
  open.

## Things that turned out to matter

* **candle's matmul backward is wasteful for data matrices.** For `x @ beta` it
  always forms the `n x d` gradient with respect to `x` and copies a
  transposed `x`, every call. With plain `matmul` the GPU lost to the CPU at
  every size (29 ms at 500,000 by 64). `ops::Design` stores a contiguous
  transpose once and back-propagates only into the parameter; that is where
  the 3.2 ms comes from. Use it for any design matrix.
* **No Cholesky in candle.** `mvn_log_prob` copies the covariance to the host,
  factors it there in `f64`, and returns a tensor with the analytic gradient
  attached. Kernel-matrix construction runs on the device; the `O(n^3)` part
  does not. A GP is therefore correct on any device but not accelerated.
  A device Cholesky needs another backend (`burn`) or custom kernels.
* **Metal is `f32` only.** It was accurate enough for the models tested.
* **No discrete latents** in the tensor layer: they can be observed, not
  sampled.

## Why it is a separate layer

pyroxide's speed on small models comes from having no per-operation overhead:
a scalar `Var` is 16 bytes, a whole plate is one tape node, and a NUTS leaf on
eight schools costs about 2 µs. A tensor operation costs microseconds on the
CPU and tens of microseconds on a GPU before any arithmetic. The two regimes
want different model layers, and the `Potential` trait lets them share every
sampler.

## Design

The seam already exists: `Potential::value_and_grad(z, grad)`. Kernels are
generic over `P: Potential` and nothing in `infer/` imports `Model`.

**Stage 1. `pyroxide-candle` crate: tensor potentials. Done.**
* `CandlePotential` wrapping a closure `Fn(&Tensor) -> Result<Tensor>` that
  returns the log joint. `value_and_grad` builds a candle `Var` from `z`, calls
  `backward()`, copies the gradient out.
* Device selection (CPU, CUDA, Metal) on the potential. Data tensors live on the
  device; only `z` and its gradient cross the boundary (`dim` floats per step).
* NUTS, HMC, MAMS, Barker and the ensemble samplers run unchanged.
* Test: logistic regression and a GP regression against the scalar tape to
  1e-8 in f64; Metal is f32 only, so tolerance tests there.

**Stage 2. Tensor-valued model layer. Done, as the parallel-trait design
below. Not yet: prior and posterior predictive sampling for tensor models, a
simplex transform, and `log_likelihood` over a whole `Samples` (per-draw
`pointwise_log_likelihood` exists).**
* `Real` requires `Copy`; a tensor handle is `Clone`. Either relax the handler
  layer to `R: Clone`, or add a parallel `TensorHandler` with `sample` returning
  `Tensor`. Recommendation: parallel trait. It keeps the scalar path's codegen
  untouched and lets tensor distributions carry batch and event shapes, which
  the scalar layer deliberately lacks.
* `TensorDistribution`: `log_prob(&Tensor) -> Tensor`, `sample`, `support`.
  Start with Normal, HalfNormal, Bernoulli/Binomial logits, Poisson, Gamma,
  MultivariateNormal (Cholesky), Categorical.
* Constraint transforms on tensors (`exp`, sigmoid, stick-breaking).
* `TensorModelPotential` gives the same model-to-`Potential` bridge.

**Stage 3. Keep the sampler on the device (2 weeks, only if profiling says so).**
* With Stage 1 the integrator state lives on the host. For `dim` below about
  10^4 the transfer is noise. For Bayesian neural networks it is not: implement
  `DevicePotential` with tensor-typed `z` and a leapfrog that stays on the
  device, synchronising only the scalar energy for the U-turn and accept tests.
* Batched chains: one potential call evaluates all chains (`z` of shape
  `[chains, dim]`). This is also what makes ensemble samplers pay on a GPU.

**Stage 4. Stochastic-gradient kernels.**
* SGLD and SGHMC over minibatched tensor potentials, sharing the subsampling
  plumbing SVI already has. This is the route to posteriors over network
  weights and LoRA adapters.

## Risks

* candle's autodiff has gaps (some linear-algebra ops have no backward, e.g.
  Cholesky). `burn` with the candle or wgpu backend is the fallback; the
  `Potential` seam makes the choice reversible.
* Metal is f32 only. HMC on badly scaled posteriors needs care in f32; NumPyro's
  paper reports lower ESS in single precision.
* Per-op dispatch means small models stay on the scalar tape. Document the
  crossover; do not route everything through tensors.

## Success criterion

Within 2x of NumPyro on GPU for a 500k-row logistic regression and a
1000-point GP, with no change to `infer/`.
