//! Unadjusted Microcanonical Langevin Monte Carlo (MCLMC; Robnik, De Luca,
//! Silverstein & Seljak 2022; Robnik & Seljak 2023).
//!
//! One iteration is one step of isokinetic Langevin dynamics: half a partial
//! momentum refreshment, one deterministic energy-conserving integrator step,
//! and another half refreshment. There is no accept/reject step, so the
//! chain has a small asymptotic bias controlled by the variance of the energy
//! error per dimension; warmup tunes the step size so that this variance
//! stays at `desired_energy_var`. Each iteration is cheap (two gradients with
//! the McLachlan integrator) and consecutive draws are strongly correlated,
//! so run many iterations and thin.
//!
//! Port of `numpyro.contrib.microcanonical.MCLMC` (itself a port of
//! BlackJAX's `mclmc_find_L_and_step_size`). Warmup has three stages: the
//! step size is tuned from the energy-error variance, then posterior
//! variances are collected to set the momentum decoherence length `L`
//! (and optionally a diagonal preconditioner), then `L` is refined from the
//! effective sample size of a short run. Unlike numpyro, which tunes inside
//! `init`, the stages run during the driver's warmup iterations. Requires
//! `dim >= 2`.

use rand::Rng;
use rand_distr::StandardNormal;

use super::mams::{isokinetic_step, Integrator, Ws};
use super::mcmc::{ChainRng, Kernel};
use super::potential::Potential;
use crate::diagnostics::effective_sample_size;

const NAN_STEP_SIZE_SHRINK: f64 = 0.8;
const TRUST_IN_ESTIMATE: f64 = 1.5;
const NUM_EFFECTIVE_SAMPLES: f64 = 150.0;
const L_FACTOR: f64 = 0.4;

/// MCLMC kernel.
pub struct MCLMC<P: Potential> {
    potential: P,
    /// Fixed step size; with [`trajectory_length`](Self::trajectory_length)
    /// also fixed, adaptation is skipped.
    pub step_size: Option<f64>,
    /// Fixed momentum decoherence length `L`.
    pub trajectory_length: Option<f64>,
    /// Learn a diagonal preconditioner from warmup variances (default `false`).
    pub preconditioning: bool,
    /// Warmup target for the energy-error variance per dimension (default `5e-4`).
    pub desired_energy_var: f64,
    /// The `alarm` statistic fires when the running energy-error variance per
    /// dimension exceeds this multiple of the target (default `10`).
    pub alarm_threshold_ratio: f64,
    /// Effective window, in steps, of the running energy-error variance (default `100`).
    pub alarm_window: usize,
    /// Splitting scheme for the isokinetic dynamics (default McLachlan).
    pub integrator: Integrator,
    /// Fractions of warmup spent on the step size, on variances and `L`, and
    /// on refining `L` (default `0.3` each; the rest is burn-in).
    pub frac_tune: [f64; 3],
}

impl<P: Potential> MCLMC<P> {
    /// MCLMC with the NumPyro defaults.
    pub fn new(potential: P) -> Self {
        MCLMC {
            potential,
            step_size: None,
            trajectory_length: None,
            preconditioning: false,
            desired_energy_var: 5e-4,
            alarm_threshold_ratio: 10.0,
            alarm_window: 100,
            integrator: Integrator::McLachlan,
            frac_tune: [0.3; 3],
        }
    }
    /// Fix the step size instead of adapting it.
    pub fn step_size(mut self, s: f64) -> Self {
        self.step_size = Some(s);
        self
    }
    /// Fix the momentum decoherence length `L` instead of adapting it.
    pub fn trajectory_length(mut self, l: f64) -> Self {
        self.trajectory_length = Some(l);
        self
    }
    /// Learn a diagonal preconditioner from warmup variances (default `false`).
    pub fn preconditioning(mut self, b: bool) -> Self {
        self.preconditioning = b;
        self
    }
    /// Warmup target for the energy-error variance per dimension. Smaller
    /// values mean smaller steps and less bias.
    pub fn desired_energy_var(mut self, v: f64) -> Self {
        self.desired_energy_var = v;
        self
    }
    /// Integrator splitting scheme.
    pub fn integrator(mut self, i: Integrator) -> Self {
        self.integrator = i;
        self
    }
    /// The potential this kernel samples from.
    pub fn potential_ref(&self) -> &P {
        &self.potential
    }

    /// One unadjusted step. Returns the energy change, or `None` (state
    /// reverted, momentum redrawn) if the step produced non-finite values.
    fn langevin_step(&self, st: &mut MclmcState, rng: &mut ChainRng) -> Option<f64> {
        st.prev_z.copy_from_slice(&st.z);
        st.prev_grad.copy_from_slice(&st.grad);
        let prev_logp = st.log_density;
        refresh(&mut st.u, 0.5 * st.step_size, st.l, rng);
        let ke = isokinetic_step(
            &self.potential,
            self.integrator.coefficients(),
            st.step_size,
            &mut st.z,
            &mut st.u,
            &mut st.log_density,
            &mut st.grad,
            &st.sqrt_inv_mass,
            &mut st.ws,
        );
        refresh(&mut st.u, 0.5 * st.step_size, st.l, rng);
        let energy_change = ke - st.log_density + prev_logp;
        let ok = energy_change.is_finite()
            && st.log_density.is_finite()
            && st.z.iter().chain(&st.u).all(|v| v.is_finite());
        if ok {
            return Some(energy_change);
        }
        st.z.copy_from_slice(&st.prev_z);
        st.grad.copy_from_slice(&st.prev_grad);
        st.log_density = prev_logp;
        unit_vector(&mut st.u, rng);
        None
    }

    /// Step-size update from the `Var[dE] = O(eps^6)` scaling of the
    /// two-stage integrator.
    fn predict_step_size(&self, st: &mut MclmcState, energy_change: Option<f64>) {
        let d = st.z.len() as f64;
        let de = match energy_change {
            Some(de) => de,
            None => {
                st.step_size_max = st.step_size * NAN_STEP_SIZE_SHRINK;
                0.0
            }
        };
        let decay = (NUM_EFFECTIVE_SAMPLES - 1.0) / (NUM_EFFECTIVE_SAMPLES + 1.0);
        let xi = de * de / (d * self.desired_energy_var) + 1e-8;
        let w = (-0.5 * (xi.ln() / (6.0 * TRUST_IN_ESTIMATE)).powi(2)).exp();
        st.x_average = decay * st.x_average + w * xi / st.step_size.powi(6);
        st.time = decay * st.time + w;
        st.step_size = (st.x_average / st.time).powf(-1.0 / 6.0).min(st.step_size_max);
    }
}

/// Uniform draw on the unit sphere.
fn unit_vector(u: &mut [f64], rng: &mut ChainRng) {
    let mut norm2 = 0.0;
    for v in u.iter_mut() {
        *v = rng.sample(StandardNormal);
        norm2 += *v * *v;
    }
    let norm = norm2.sqrt();
    u.iter_mut().for_each(|v| *v /= norm);
}

/// Partial momentum refreshment on the unit sphere: a discretized spherical
/// Ornstein–Uhlenbeck process with decoherence length `l`.
fn refresh(u: &mut [f64], step: f64, l: f64, rng: &mut ChainRng) {
    if l.is_infinite() {
        return;
    }
    let nu = ((2.0 * step / l).exp_m1() / u.len() as f64).sqrt();
    let mut norm2 = 0.0;
    for v in u.iter_mut() {
        let e: f64 = rng.sample(StandardNormal);
        *v += nu * e;
        norm2 += *v * *v;
    }
    let norm = norm2.sqrt();
    u.iter_mut().for_each(|v| *v /= norm);
}

/// Per-chain state of [`MCLMC`].
#[derive(Clone, Debug)]
pub struct MclmcState {
    /// Iteration counter (warmup and sampling combined).
    pub i: usize,
    /// Number of warmup iterations this chain runs.
    pub num_warmup: usize,
    /// Current unconstrained position.
    pub z: Vec<f64>,
    /// Unit momentum.
    pub u: Vec<f64>,
    /// Log density (negative potential) at `z`.
    pub log_density: f64,
    /// Gradient of the log density at `z`.
    pub grad: Vec<f64>,
    /// Momentum decoherence length `L`.
    pub l: f64,
    /// Step size.
    pub step_size: f64,
    /// Square root of the diagonal inverse mass (preconditioner).
    pub sqrt_inv_mass: Vec<f64>,
    /// Energy change of the last step.
    pub energy_change: f64,
    /// Exponentially weighted energy-error variance per dimension.
    pub eev_per_dim: f64,
    /// Whether `eev_per_dim` is above the alarm threshold, or the last step
    /// was reverted. Sustained alarms mean the step size is too large for the
    /// bias target; treat them like divergences.
    pub alarm: bool,
    // warmup stage boundaries (iteration indices): step size, variances,
    // step size under the new preconditioner, L refinement
    stages: [usize; 4],
    time: f64,
    x_average: f64,
    step_size_max: f64,
    sum_w: f64,
    mean: Vec<f64>,
    m2: Vec<f64>,
    trajectory: Vec<f64>,
    prev_z: Vec<f64>,
    prev_grad: Vec<f64>,
    ws: Ws,
}

impl<P: Potential> Kernel for MCLMC<P> {
    type State = MclmcState;

    fn potential(&self) -> &dyn Potential {
        &self.potential
    }

    fn init(&self, z: Vec<f64>, num_warmup: usize, rng: &mut ChainRng) -> MclmcState {
        let d = z.len();
        assert!(
            d >= 2,
            "MCLMC needs at least 2 dimensions (the isokinetic dynamics divide by d - 1)"
        );
        let mut grad = vec![0.0; d];
        let pe = self.potential.value_and_grad(&z, &mut grad);
        grad.iter_mut().for_each(|g| *g = -*g);
        let mut u = vec![0.0; d];
        unit_vector(&mut u, rng);
        let sd = (d as f64).sqrt();
        let adapt = num_warmup > 0 && !(self.step_size.is_some() && self.trajectory_length.is_some());
        let stages = if adapt {
            let n = |f: f64| (num_warmup as f64 * f).round() as usize;
            let (n1, n2) = (n(self.frac_tune[0]), n(self.frac_tune[1]));
            let extra = if self.preconditioning {
                (n2 as f64 / 3.0).round() as usize
            } else {
                0
            };
            let s1 = n1.min(num_warmup);
            let s2 = (s1 + n2).min(num_warmup);
            let s3 = (s2 + extra).min(num_warmup);
            let s4 = (s3 + n(self.frac_tune[2])).min(num_warmup);
            [s1, s2, s3, s4]
        } else {
            [0; 4]
        };
        MclmcState {
            i: 0,
            num_warmup,
            z,
            u,
            log_density: -pe,
            grad,
            l: self.trajectory_length.unwrap_or(sd),
            step_size: self.step_size.unwrap_or(0.25 * sd),
            sqrt_inv_mass: vec![1.0; d],
            energy_change: 0.0,
            eev_per_dim: 0.0,
            alarm: false,
            stages,
            time: 0.0,
            x_average: 0.0,
            step_size_max: f64::INFINITY,
            sum_w: 0.0,
            mean: vec![0.0; d],
            m2: vec![0.0; d],
            trajectory: Vec::new(),
            prev_z: vec![0.0; d],
            prev_grad: vec![0.0; d],
            ws: Ws::new(d),
        }
    }

    fn step(&self, st: &mut MclmcState, rng: &mut ChainRng) {
        let d = st.z.len();
        let [s1, s2, s3, s4] = st.stages;
        let it = st.i;
        let result = self.langevin_step(st, rng);
        if it < s3 {
            // stages 1 and 2 (and the re-tuning after preconditioning)
            if self.step_size.is_none() {
                self.predict_step_size(st, result);
            }
            if it >= s1 && it < s2 && result.is_some() {
                // streaming mean and second moment, weighted by the step size
                let w = st.step_size;
                let total = st.sum_w + w;
                for k in 0..d {
                    st.mean[k] = (st.sum_w * st.mean[k] + w * st.z[k]) / total;
                    st.m2[k] = (st.sum_w * st.m2[k] + w * st.z[k] * st.z[k]) / total;
                }
                st.sum_w = total;
            }
            if it + 1 == s2 && s2 - s1 > 1 && st.sum_w > 0.0 {
                let vars: Vec<f64> = (0..d)
                    .map(|k| (st.m2[k] - st.mean[k] * st.mean[k]).max(1e-12))
                    .collect();
                if self.trajectory_length.is_none() {
                    st.l = vars.iter().sum::<f64>().sqrt();
                }
                if self.preconditioning {
                    for k in 0..d {
                        st.sqrt_inv_mass[k] = vars[k].sqrt();
                    }
                    if self.trajectory_length.is_none() {
                        st.l = (d as f64).sqrt();
                    }
                    // re-tune the step size under the new preconditioner
                    st.time = 0.0;
                    st.x_average = 0.0;
                    st.step_size_max = f64::INFINITY;
                }
            }
        } else if it < s4 {
            // stage 3: refine L from the ESS of this stretch of the chain
            st.trajectory.extend_from_slice(&st.z);
            if it + 1 == s4 {
                let n = s4 - s3;
                if n >= 2 && self.trajectory_length.is_none() {
                    let mean_inv_ess = (0..d)
                        .map(|k| {
                            let chain: Vec<f64> = (0..n).map(|j| st.trajectory[j * d + k]).collect();
                            let ess = effective_sample_size(&[chain], true);
                            let ess = if ess.is_nan() {
                                1.0
                            } else {
                                ess.clamp(1.0, n as f64)
                            };
                            n as f64 / ess
                        })
                        .sum::<f64>()
                        / d as f64;
                    st.l = L_FACTOR * st.step_size * mean_inv_ess;
                }
                st.trajectory = Vec::new();
            }
        }
        let de = result.unwrap_or(0.0);
        let beta = 1.0 / self.alarm_window as f64;
        st.eev_per_dim = (1.0 - beta) * st.eev_per_dim + beta * de * de / d as f64;
        st.alarm = st.eev_per_dim > self.alarm_threshold_ratio * self.desired_energy_var || result.is_none();
        st.energy_change = de;
        st.i += 1;
    }

    fn position(st: &MclmcState) -> &[f64] {
        &st.z
    }

    fn stat_names(&self) -> &'static [&'static str] {
        &[
            "step_size",
            "trajectory_length",
            "energy_change",
            "eev_per_dim",
            "alarm",
            "potential_energy",
        ]
    }

    fn stats(&self, st: &MclmcState, out: &mut [f64]) {
        out[0] = st.step_size;
        out[1] = st.l;
        out[2] = st.energy_change;
        out[3] = st.eev_per_dim;
        out[4] = if st.alarm { 1.0 } else { 0.0 };
        out[5] = -st.log_density;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::infer::{FnPotential, MCMC};
    use crate::Var;

    #[test]
    fn refresh_keeps_unit_norm_and_decorrelates() {
        let mut rng: ChainRng = rand::SeedableRng::seed_from_u64(0);
        let mut u = vec![0.0; 6];
        unit_vector(&mut u, &mut rng);
        let start = u.clone();
        refresh(&mut u, 0.1, f64::INFINITY, &mut rng);
        assert_eq!(u, start, "L = inf disables refreshment");
        for _ in 0..2000 {
            refresh(&mut u, 0.1, 1.0, &mut rng);
            let n: f64 = u.iter().map(|v| v * v).sum::<f64>().sqrt();
            assert!((n - 1.0).abs() < 1e-12);
        }
        assert!(u.iter().zip(&start).any(|(a, b)| (a - b).abs() > 0.1));
    }

    #[test]
    fn samples_an_anisotropic_gaussian() {
        // independent normals with standard deviations 1..=10 and nonzero means
        let d = 10;
        let pot = FnPotential::new(d, move |z: &[Var]| {
            z.iter()
                .enumerate()
                .map(|(i, x)| {
                    let s = (i + 1) as f64;
                    let r = (*x - s) / s;
                    r * r * 0.5
                })
                .sum::<Var>()
        });
        for precondition in [false, true] {
            let kernel = MCLMC::new(&pot).preconditioning(precondition);
            let s = MCMC::new(kernel, 4000, 40_000).num_chains(4).thinning(10).run(2);
            let z = s.get("z");
            let (m, sd) = (z.mean(), z.std());
            for i in 0..d {
                let t = (i + 1) as f64;
                assert!(
                    (m[i] - t).abs() < 0.12 * t,
                    "mean[{i}] = {} (precondition {precondition})",
                    m[i]
                );
                assert!(
                    (sd[i] - t).abs() < 0.08 * t,
                    "std[{i}] = {} (precondition {precondition})",
                    sd[i]
                );
            }
            let alarms: f64 = s.extra("alarm").data().iter().sum();
            assert!(alarms < 0.01 * (z.chains * z.draws) as f64, "{alarms} alarms");
            let ss = s.extra("step_size");
            assert!(ss.data().iter().all(|v| *v > 0.0 && v.is_finite()));
            assert_eq!(
                ss.draw(0, 0),
                ss.draw(0, z.draws - 1),
                "step size is frozen after warmup"
            );
        }
    }
}
