//! Automatic guides generated from a model's latent-site layout.
//!
//! Each autoguide is an ordinary [`Model`] whose `run` declares parameters
//! with [`Handler::param`] and samples every latent site of the target model
//! from a tractable family in unconstrained space, pushed through the site's
//! constraining transform ([`Transformed`]).

use crate::ad::Real;
use crate::dist::{Delta, Distribution, MultivariateNormal, Normal, Support, Transformed};
use crate::model::{transform, Handler, Model, SiteLayout};

fn interior_init(support: Support, ulen: usize, event_len: usize) -> Vec<f64> {
    let mut out = Vec::new();
    transform::to_constrained::<f64>(support, event_len, &vec![0.0; ulen], &mut out);
    out
}

/// MAP estimation: a point mass per latent site.
///
/// Parameters are named `"{site}_auto_loc"` (constrained space).
pub struct AutoDelta {
    layout: SiteLayout,
}

impl AutoDelta {
    /// Build a MAP guide for `model`. Every point mass starts at the image of
    /// the unconstrained origin (e.g. `1` for a positive site).
    pub fn new<M: Model>(model: &M) -> Self {
        AutoDelta {
            layout: continuous_layout(model),
        }
    }
}

impl Model for AutoDelta {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        for s in &self.layout.sites {
            let init = interior_init(s.support, s.unconstrained_len, s.event_len);
            let v = h.param(&format!("{}_auto_loc", s.name), &init, s.support);
            h.sample_vec(
                &s.name,
                Delta::new(&v).with_support(s.support).with_event_len(s.event_len),
            );
        }
    }
}

/// Mean-field Gaussian guide: an independent `Normal(loc, scale)` on each
/// unconstrained coordinate, transformed to the site's support.
///
/// Parameters: `"{site}_auto_loc"` (unconstrained), `"{site}_auto_scale"` (positive).
pub struct AutoDiagonalNormal {
    layout: SiteLayout,
    /// Initial standard deviation of every coordinate (default `0.1`).
    pub init_scale: f64,
}

impl AutoDiagonalNormal {
    /// Build a mean-field guide for `model`, with locations at the
    /// unconstrained origin and scales at `init_scale`.
    pub fn new<M: Model>(model: &M) -> Self {
        AutoDiagonalNormal {
            layout: continuous_layout(model),
            init_scale: 0.1,
        }
    }
    /// Set the initial standard deviation of every coordinate.
    pub fn init_scale(mut self, s: f64) -> Self {
        self.init_scale = s;
        self
    }
}

impl Model for AutoDiagonalNormal {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        for s in &self.layout.sites {
            let n = s.unconstrained_len;
            let loc = h.param(&format!("{}_auto_loc", s.name), &vec![0.0; n], Support::Real);
            let scale = h.param(
                &format!("{}_auto_scale", s.name),
                &vec![self.init_scale; n],
                Support::Positive,
            );
            h.sample_vec(
                &s.name,
                Transformed::new(Normal::new(&loc, &scale), s.support, s.event_len),
            );
        }
    }
}

/// Full-rank Gaussian guide over the concatenated unconstrained latents.
///
/// Parameters: `"auto_loc"` (length `d`) and `"auto_scale_tril"` (row-major
/// `d x d` lower Cholesky factor).
pub struct AutoMultivariateNormal {
    layout: SiteLayout,
    /// Initial scale of the diagonal of the Cholesky factor (default `0.1`).
    pub init_scale: f64,
}

impl AutoMultivariateNormal {
    /// Build a full-rank guide for `model`, with location at the unconstrained
    /// origin and a diagonal initial covariance `init_scale^2 * I`.
    pub fn new<M: Model>(model: &M) -> Self {
        AutoMultivariateNormal {
            layout: continuous_layout(model),
            init_scale: 0.1,
        }
    }
    /// Set the initial scale of the Cholesky factor's diagonal.
    pub fn init_scale(mut self, s: f64) -> Self {
        self.init_scale = s;
        self
    }
}

impl Model for AutoMultivariateNormal {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let d = self.layout.dim;
        let loc = h.param("auto_loc", &vec![0.0; d], Support::Real);
        let mut tril_init = vec![0.0; d * d];
        for i in 0..d {
            tril_init[i * d + i] = self.init_scale;
        }
        let tril = h.param("auto_scale_tril", &tril_init, Support::LowerCholesky);
        let mvn = MultivariateNormal::new(&loc, &tril);
        let u = h.draw(mvn);
        // joint log q of the unconstrained draw, corrected by each site's Jacobian
        let mvn = MultivariateNormal::new(&loc, &tril);
        let mut log_q = mvn.log_prob(&u);
        let mut xs = Vec::with_capacity(self.layout.sites.len());
        for s in &self.layout.sites {
            let us = &u[s.offset..s.offset + s.unconstrained_len];
            let mut x = Vec::with_capacity(s.len);
            let logdet = transform::to_constrained(s.support, s.event_len, us, &mut x);
            log_q -= logdet;
            xs.push(x);
        }
        // attribute the whole log q to the first site (only the sum matters)
        for (i, (s, x)) in self.layout.sites.iter().zip(xs).enumerate() {
            let lq = if i == 0 { log_q } else { R::zero() };
            h.sample_given(&s.name, x, lq);
        }
    }
}

/// Autoguides cover continuous sites only.
fn continuous_layout<M: Model>(model: &M) -> SiteLayout {
    let layout = SiteLayout::discover(model);
    assert!(
        layout.discrete_dim == 0,
        "autoguides do not support discrete latent sites; sum them out with Handler::marginalize"
    );
    layout
}
