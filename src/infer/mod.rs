//! Inference algorithms and the MCMC driver.
//!
//! * [`Potential`] – what every algorithm targets: `U(z) = -log p(z)` with gradient.
//! * [`ModelPotential`] – a [`Model`](crate::model::Model) as a potential.
//! * [`HmcKernel`] – NUTS ([`HmcKernel::nuts`]) and HMC ([`HmcKernel::hmc`]).
//! * [`MetropolisHastings`] – adaptive random-walk Metropolis–Hastings.
//! * [`BarkerMH`] – gradient-based Barker proposal (robust, low/moderate dimension).
//! * [`AIES`], [`ESS`] – gradient-free ensemble samplers (affine-invariant / slice).
//! * [`DiscreteHmcGibbs`] – Gibbs updates for discrete sites within HMC/NUTS.
//! * [`MixedHmc`] – discrete updates embedded in the HMC trajectory.
//! * [`HmcGibbs`] – a user-supplied Gibbs step on some sites, HMC/NUTS on the rest.
//! * [`HmcEcs`] – HMC/NUTS on a subsample of a tall likelihood, with a Taylor control variate.
//! * [`MAMS`] – Metropolis-adjusted microcanonical (isokinetic Langevin) sampler.
//! * [`MCLMC`] – unadjusted microcanonical Langevin sampler (cheap steps, small bias).
//! * [`SA`] – sample adaptive MCMC: gradient-free, one density evaluation per step.
//! * [`MCMC`] – warmup + sampling over parallel chains, returning [`Samples`].
//! * [`svi`] – stochastic variational inference: [`SVI`], autoguides, optimizers.

pub mod adapt;
pub mod barker;
pub mod batched;
pub mod ecs;
pub mod ensemble;
pub mod gibbs;
pub mod hmc;
pub mod io;
pub mod mams;
pub mod mclmc;
pub mod mcmc;
pub mod mh;
pub mod potential;
pub mod sa;
pub mod svi;

pub use adapt::{AdaptConfig, MassMatrix, WarmupAdapter};
pub use barker::{BarkerMH, BarkerState};
pub use batched::Batched;
pub use ecs::{EcsPotential, HmcEcs, HmcEcsState, Subsample};
pub use ensemble::{AiesMove, EnsembleState, AIES, ESS};
pub use gibbs::{
    ConditionedPotential, DiscreteGibbsState, DiscreteHmcGibbs, HmcGibbs, HmcGibbsState, MixedHmc,
    MixedHmcState, SiteValues,
};
pub use hmc::{Algo, HmcConfig, HmcKernel, HmcState};
pub use io::to_arviz_json;
pub use mams::{Integrator, MamsState, MAMS};
pub use mclmc::{MclmcState, MCLMC};
pub use mcmc::{Array, ChainRng, Checkpoint, InitStrategy, Kernel, Samples, MCMC};
pub use mh::{MetropolisHastings, MhState};
pub use potential::{FnPotential, ModelPotential, Potential};
pub use sa::{SaState, SA};
pub use svi::{
    Adam, AutoDelta, AutoDiagonalNormal, AutoMultivariateNormal, ClippedAdam, Optimizer, Sgd, SVI,
};
