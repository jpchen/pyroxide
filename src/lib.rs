//! # pyroxide
//!
//! Fast, decoupled probabilistic programming in Rust. Write a generative model
//! once, as ordinary Rust, and fit it with NUTS, HMC, microcanonical samplers
//! (MAMS, MCLMC), Barker MH, ensemble and other gradient-free samplers, Gibbs
//! and subsampling variants of HMC, or stochastic variational inference,
//! without changing the model.
//!
//! pyroxide re-creates the core of [NumPyro](https://github.com/pyro-ppl/numpyro)
//! without JAX: a Stan-style reverse-mode autodiff tape, distributions with
//! analytic gradients, Pyro-style effect handlers, and a line-by-line port of
//! NumPyro's NUTS. There is no JIT step and no Python runtime.
//!
//! The [user guide and tutorials](https://jpchen.github.io/pyroxide/) cover
//! modeling and inference in depth; this reference documents every public item.
//!
//! ## Example
//!
//! ```
//! use pyroxide::prelude::*;
//!
//! /// Eight schools (Rubin 1981), non-centered.
//! struct EightSchools { y: Vec<f64>, sigma: Vec<f64> }
//!
//! impl Model for EightSchools {
//!     fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
//!         let mu = h.sample("mu", Normal::new(0.0, 5.0));
//!         let tau = h.sample("tau", HalfCauchy::new(5.0));
//!         let eta = h.sample_vec("eta", Normal::new(0.0, 1.0).expand(8));
//!         let theta: Vec<R> = eta.iter().map(|e| mu + tau * *e).collect();
//!         h.deterministic("theta", &theta);
//!         h.observe("y", Normal::new(&theta, &self.sigma), &self.y);
//!     }
//! }
//!
//! let model = EightSchools {
//!     y: vec![28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
//!     sigma: vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
//! };
//! let kernel = HmcKernel::nuts(ModelPotential::new(&model));
//! let samples = MCMC::new(kernel, 500, 500).num_chains(2).run(0);
//! let mu = samples.get("mu").scalar_mean();
//! assert!(mu > -5.0 && mu < 15.0);
//! ```
//!
//! ## Modules
//!
//! * [`model`] – the [`Model`](model::Model) and [`Handler`](model::Handler)
//!   traits, constraint transforms, and [`Predictive`](model::Predictive)
//!   simulation.
//! * [`dist`] – distributions with analytic gradients.
//! * [`infer`] – the [`Potential`](infer::Potential) boundary, MCMC kernels
//!   ([`HmcKernel`](infer::HmcKernel), [`MAMS`](infer::MAMS),
//!   [`MCLMC`](infer::MCLMC), [`BarkerMH`](infer::BarkerMH),
//!   [`AIES`](infer::AIES), [`ESS`](infer::ESS), [`SA`](infer::SA),
//!   [`MetropolisHastings`](infer::MetropolisHastings),
//!   [`DiscreteHmcGibbs`](infer::DiscreteHmcGibbs),
//!   [`MixedHmc`](infer::MixedHmc), [`HmcGibbs`](infer::HmcGibbs),
//!   [`HmcEcs`](infer::HmcEcs)), the [`MCMC`](infer::MCMC) driver, and
//!   [`svi`](infer::svi).
//! * [`diagnostics`] – effective sample size, R-hat, HPDI, summary tables,
//!   WAIC and PSIS-LOO.
//! * [`ad`] – the reverse-mode autodiff tape and the [`Real`] scalar trait.
//! * [`linalg`], [`special`] – the dense linear algebra and special functions
//!   the above are built on.
//!
//! Start with [`prelude`], which re-exports everything needed to write and fit
//! a model.

#![warn(missing_docs, rustdoc::broken_intra_doc_links)]
#![allow(
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::too_many_arguments
)]

pub mod ad;
pub mod diagnostics;
pub mod dist;
pub mod infer;
pub mod linalg;
pub mod model;
pub mod special;

pub use ad::{Real, Var};

/// Convenient glob import for writing models and running inference.
pub mod prelude {
    pub use crate::ad::{Real, Var};
    pub use crate::dist::*;
    pub use crate::infer::svi::subsample;
    pub use crate::infer::{
        to_arviz_json, Adam, AutoDelta, AutoDiagonalNormal, AutoMultivariateNormal, BarkerMH, Batched,
        ChainRng, Checkpoint, DiscreteHmcGibbs, FnPotential, HmcEcs, HmcGibbs, HmcKernel, InitStrategy,
        MetropolisHastings, MixedHmc, ModelPotential, Potential, Samples, SiteValues, AIES, ESS, MAMS, MCLMC,
        MCMC, SA, SVI,
    };
    pub use crate::model::{log_likelihood, Handler, Model, Predictive};
}
