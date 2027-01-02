//! # pyroxide-candle
//!
//! Tensor potentials for [pyroxide](https://github.com/jpchen/pyroxide): the
//! log density is a [candle](https://github.com/huggingface/candle) tensor
//! program that runs on the CPU, on Metal or on CUDA, and pyroxide's samplers
//! drive it through the same [`Potential`](pyroxide::infer::Potential)
//! interface they use for the scalar tape.
//!
//! Use this crate when one gradient is dominated by large dense tensor work
//! (hundreds of thousands of rows, wide design matrices). For small models the
//! scalar tape in `pyroxide` is far faster: a tensor operation costs
//! microseconds before any arithmetic happens.
//!
//! * [`CandlePotential`] wraps a closure from the unconstrained vector to the
//!   log density.
//! * [`TensorModel`] is a model written against tensors, with [`dist`]
//!   supplying the distributions; [`TensorModelPotential`] turns one into a
//!   potential with constraint transforms and named, constrained output.
//! * [`ops`] has the tensor functions models need and candle lacks.
//!
//! Enable the `metal` or `cuda` feature for a GPU device. Metal computes in
//! `f32` only.

#![warn(missing_docs, rustdoc::broken_intra_doc_links)]

pub mod dist;
mod model;
pub mod ops;
mod potential;

pub use candle_core;
pub use model::{Site, TensorHandler, TensorModel, TensorModelPotential};
pub use potential::{default_dtype, CandlePotential};

/// Everything needed to write a tensor model and build its potential.
pub mod prelude {
    pub use crate::dist::*;
    pub use crate::ops::{expand_scalar, tensor, Design};
    pub use crate::{default_dtype, CandlePotential, TensorHandler, TensorModel, TensorModelPotential};
}
