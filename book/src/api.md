# API documentation

The full `rustdoc` reference for the `main` branch is published alongside this
book:

<a href="api/pyroxide/index.html">pyroxide API documentation</a>

Released versions are documented on [docs.rs](https://docs.rs/pyroxide).
Locally:

```
cargo doc --no-deps --open
```

Key entry points:

| item | purpose |
|---|---|
| `pyroxide::prelude::*` | everything needed to write and fit a model |
| `pyroxide::model::{Model, Handler}` | the model interface |
| `pyroxide::model::{Tracer, LogDensity, Predictive}` | handlers: tracing, log density, predictive simulation |
| `pyroxide::dist` | distributions |
| `pyroxide::infer::{HmcKernel, MAMS, BarkerMH, AIES, ESS, MetropolisHastings}` | MCMC kernels |
| `pyroxide::infer::{MCMC, Samples}` | the MCMC driver and its output |
| `pyroxide::infer::svi` | `SVI`, autoguides, optimizers |
| `pyroxide::infer::{Potential, FnPotential, ModelPotential}` | the model/inference boundary |
| `pyroxide::diagnostics` | ESS, R-hat, HPDI, summary tables |
| `pyroxide::ad` | the autodiff tape and fused vector operations |
