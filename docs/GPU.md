# GPU support: plan

Status: not started. Scheduled after the paper.

## Why it is not in the core today

pyroxide's speed comes from having no per-operation overhead: a scalar `Var` is
16 bytes, a whole plate is one tape node, and a NUTS leaf on eight schools costs
about 2 µs. A GPU kernel launch costs 10 to 100 µs before any work is done. For
the models the scalar tape targets (up to a few thousand parameters, likelihoods
that are sums over rows) a GPU is slower, not faster.

A GPU pays when one gradient is dominated by large dense tensor work: 10^5+
rows, wide design matrices, Gaussian-process Cholesky factors, neural-network
likelihoods. That regime needs a tensor backend. It does not need a change to
the samplers.

## Why not before the paper

JAX/XLA has years of GPU and TPU tuning: operator fusion, whole-sampler
compilation, vmapped chains on device. A first candle backend would launch one
kernel per tensor op with a host round trip per leapfrog step. The realistic
outcome is parity at best on large models, and it would dilute a paper whose
claim is about the low-overhead CPU regime. GPU is worth supporting for users;
it is not a result.

## Design

The seam already exists: `Potential::value_and_grad(z, grad)`. Kernels are
generic over `P: Potential` and nothing in `infer/` imports `Model`.

**Stage 1. `pyroxide-candle` crate: tensor potentials (about 1 week).**
* `CandlePotential` wrapping a closure `Fn(&Tensor) -> Result<Tensor>` that
  returns the log joint. `value_and_grad` builds a candle `Var` from `z`, calls
  `backward()`, copies the gradient out.
* Device selection (CPU, CUDA, Metal) on the potential. Data tensors live on the
  device; only `z` and its gradient cross the boundary (`dim` floats per step).
* NUTS, HMC, MAMS, Barker and the ensemble samplers run unchanged.
* Test: logistic regression and a GP regression against the scalar tape to
  1e-8 in f64; Metal is f32 only, so tolerance tests there.

**Stage 2. Tensor-valued model layer (2 to 3 weeks).**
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
