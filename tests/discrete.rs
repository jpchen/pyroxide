//! Discrete latent variables: enumeration ([`ModelPotential`],
//! [`Handler::marginalize`]) and Gibbs within NUTS ([`DiscreteHmcGibbs`]),
//! checked against quadrature and against each other.

use pyroxide::ad::{self, Real, Var};
use pyroxide::dist::*;
use pyroxide::infer::*;
use pyroxide::model::{Handler, LogDensity, Model, Predictive, SiteLayout, Tracer};
use rand::SeedableRng;
use rand_xoshiro::Xoshiro256PlusPlus;

fn assert_close(actual: f64, expected: f64, tol: f64, what: &str) {
    assert!(
        (actual - expected).abs() <= tol,
        "{what}: got {actual}, expected {expected} (tol {tol})"
    );
}

/// A global discrete variable that selects the branch of the program.
struct Switch {
    y: Vec<f64>,
}

impl Model for Switch {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let mu = h.sample("mu", Normal::new(0.0, 1.0));
        let z = h.sample("z", Bernoulli::new(0.3));
        if z.value() == 1.0 {
            h.observe("y", Normal::new(mu + 1.0, 1.0).expand(self.y.len()), &self.y);
        } else {
            h.observe("y", StudentT::new(3.0, mu, 0.5).expand(self.y.len()), &self.y);
        }
        h.deterministic("shifted", &[mu + z]);
    }
}

fn switch() -> Switch {
    Switch {
        y: vec![0.9, 1.6, 0.2, 1.1, 2.4],
    }
}

/// `(P(z = 1 | y), E[mu | y])` by quadrature over `mu`.
fn switch_truth(m: &Switch) -> (f64, f64) {
    let (mut w0, mut w1, mut m0, mut m1) = (0.0, 0.0, 0.0, 0.0);
    let n = 40_000;
    for i in 0..n {
        let mu = -8.0 + 16.0 * (i as f64 + 0.5) / n as f64;
        let prior = Normal::<f64>::new(0.0, 1.0).log_prob_data(&[mu]);
        let l1 = Normal::<f64>::new(mu + 1.0, 1.0).expand(5).log_prob_data(&m.y);
        let l0 = StudentT::<f64>::new(3.0, mu, 0.5).expand(5).log_prob_data(&m.y);
        let (a, b) = ((prior + l0).exp() * 0.7, (prior + l1).exp() * 0.3);
        w0 += a;
        w1 += b;
        m0 += a * mu;
        m1 += b * mu;
    }
    (w1 / (w0 + w1), (m0 + m1) / (w0 + w1))
}

#[test]
fn enumerated_density_and_gradient() {
    let m = switch();
    let p = ModelPotential::new(&m);
    assert_eq!(p.dim(), 1);
    assert_eq!(p.layout.discrete_dim, 1);
    let z = [0.4];
    let lp = |mu: f64, zv: f64| {
        let d = [zv];
        LogDensity::eval_with(&m, &[mu], &d, &p.layout)
    };
    let expect = (lp(0.4, 0.0).exp() + lp(0.4, 1.0).exp()).ln();
    assert_close(-p.value(&z), expect, 1e-12, "marginal log density");
    let mut g = [0.0];
    let u = p.value_and_grad(&z, &mut g);
    assert_close(u, -expect, 1e-12, "value_and_grad value");
    let fd = ad::finite_diff(|z| p.value(z), &z, 1e-6);
    assert_close(g[0], fd[0], 1e-6, "gradient");
}

#[test]
fn nuts_enumerates_global_discrete_site() {
    let m = switch();
    let (pz, emu) = switch_truth(&m);
    let s = MCMC::new(HmcKernel::nuts(ModelPotential::new(&m)), 500, 4000)
        .num_chains(4)
        .run(1);
    assert_close(s.get("z").scalar_mean(), pz, 0.02, "P(z=1)");
    assert_close(s.get("mu").scalar_mean(), emu, 0.03, "E[mu]");
    // the deterministic site sees the drawn discrete value
    let d = s.get("shifted").scalar_mean();
    assert_close(
        d,
        s.get("mu").scalar_mean() + s.get("z").scalar_mean(),
        1e-9,
        "deterministic",
    );
    assert!(s.get("z").data().iter().all(|v| *v == 0.0 || *v == 1.0));
}

#[test]
fn gibbs_within_nuts_matches_quadrature() {
    let m = switch();
    let (pz, emu) = switch_truth(&m);
    for modified in [false, true] {
        let k = DiscreteHmcGibbs::nuts(&m).modified(modified);
        let s = MCMC::new(k, 500, 6000).num_chains(4).run(2);
        assert_close(s.get("z").scalar_mean(), pz, 0.03, "P(z=1)");
        assert_close(s.get("mu").scalar_mean(), emu, 0.04, "E[mu]");
    }
    let s = MCMC::new(DiscreteHmcGibbs::hmc(&m), 500, 6000)
        .num_chains(4)
        .run(3);
    assert_close(s.get("z").scalar_mean(), pz, 0.03, "P(z=1), HMC");
}

/// Two-component mixture with per-observation assignments, written three ways.
struct MixMarginal {
    y: Vec<f64>,
}
struct MixGibbs {
    y: Vec<f64>,
}
struct MixByHand {
    y: Vec<f64>,
}

fn mix_params<R: Real, H: Handler<R>>(h: &mut H) -> (R, Vec<R>) {
    let w = h.sample("w", Beta::new(2.0, 2.0));
    let mu = h.sample_vec("mu", Ordered::new(Normal::new(0.0, 3.0).expand(2), 2));
    (w, mu)
}

impl Model for MixMarginal {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let (w, mu) = mix_params(h);
        h.marginalize("z", Bernoulli::new(w), self.y.len(), |i, k| {
            Normal::new(mu[k], 1.0).log_prob_data(&self.y[i..i + 1])
        });
    }
}

impl Model for MixGibbs {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let (w, mu) = mix_params(h);
        let z = h.sample_vec("z", Bernoulli::new(w).expand(self.y.len()));
        let loc: Vec<R> = z.iter().map(|z| mu[z.value() as usize]).collect();
        h.observe("y", Normal::new(&loc, 1.0), &self.y);
    }
}

impl Model for MixByHand {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let (w, mu) = mix_params(h);
        let mut total = R::zero();
        for y in &self.y {
            let a = (R::one() - w).ln() + Normal::new(mu[0], 1.0).log_prob_data(&[*y]);
            let b = w.ln() + Normal::new(mu[1], 1.0).log_prob_data(&[*y]);
            total += ad::logsumexp(&[a, b]);
        }
        h.factor("mix", total);
    }
}

fn mix_data() -> Vec<f64> {
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(7);
    let lo = Normal::<f64>::new(-2.0, 1.0).expand(25).sample_vec(&mut rng);
    let hi = Normal::<f64>::new(2.5, 1.0).expand(15).sample_vec(&mut rng);
    [lo, hi].concat()
}

#[test]
fn marginalize_matches_hand_written_mixture() {
    let y = mix_data();
    let (a, b) = (MixMarginal { y: y.clone() }, MixByHand { y });
    let (pa, pb) = (ModelPotential::new(&a), ModelPotential::new(&b));
    assert_eq!(pa.dim(), 3);
    assert!(pa.layout.has_marginalized);
    let z = [0.3, -0.5, 0.8];
    let (mut ga, mut gb) = ([0.0; 3], [0.0; 3]);
    let (ua, ub) = (pa.value_and_grad(&z, &mut ga), pb.value_and_grad(&z, &mut gb));
    assert_close(ua, ub, 1e-10, "potential");
    for (x, y) in ga.iter().zip(&gb) {
        assert_close(*x, *y, 1e-10, "gradient");
    }
}

#[test]
fn mixture_marginalized_and_gibbs_agree() {
    let y = mix_data();
    let marg = MixMarginal { y: y.clone() };
    let gibbs = MixGibbs { y: y.clone() };
    let a = MCMC::new(HmcKernel::nuts(ModelPotential::new(&marg)), 500, 2000)
        .num_chains(4)
        .run(11);
    let b = MCMC::new(DiscreteHmcGibbs::nuts(&gibbs), 1000, 4000)
        .num_chains(4)
        .run(12);
    for j in 0..2 {
        assert_close(b.get("mu").mean()[j], a.get("mu").mean()[j], 0.08, "mu");
    }
    assert_close(b.get("w").scalar_mean(), a.get("w").scalar_mean(), 0.02, "w");
    // per-observation assignment probabilities: drawn during postprocessing
    // (marginalized) and sampled by Gibbs
    let (za, zb) = (a.get("z").mean(), b.get("z").mean());
    assert_eq!(za.len(), y.len());
    for i in 0..y.len() {
        assert_close(zb[i], za[i], 0.06, "P(z_i = 1)");
    }
    // well separated points are assigned to the right component
    let correct = (0..40).filter(|&i| (za[i] > 0.5) == (i >= 25)).count();
    assert!(correct >= 36, "only {correct}/40 points assigned correctly");
}

#[test]
fn tracer_and_predictive_handle_discrete_sites() {
    let m = switch();
    let mut rng = Xoshiro256PlusPlus::seed_from_u64(0);
    let t = Tracer::new(&mut rng).trace(&m);
    let z = t.get("z").unwrap().value[0];
    assert!(z == 0.0 || z == 1.0);
    let s = MCMC::new(DiscreteHmcGibbs::nuts(&m), 200, 200).run(0);
    let pred = Predictive::new(&m).posterior(&s).run(0);
    assert_eq!(pred.get("y").len, 5);

    let mm = MixMarginal { y: mix_data() };
    let t = Tracer::new(&mut rng).trace(&mm);
    assert_eq!(t.get("z").unwrap().value.len(), 40);
    assert!(t.log_joint().is_finite());
}

#[test]
fn initial_values_for_discrete_sites() {
    let m = switch();
    let mut init = std::collections::HashMap::new();
    init.insert("z".to_string(), vec![1.0]);
    init.insert("mu".to_string(), vec![0.5]);
    let s = MCMC::new(DiscreteHmcGibbs::nuts(&m).num_discrete_updates(0), 0, 5)
        .init_to_value(init)
        .collect_warmup(true)
        .run(0);
    // with no discrete updates the chain stays at the initial assignment
    assert!(s.get("z").data().iter().all(|v| *v == 1.0));
}

struct TooMany;
impl Model for TooMany {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        h.sample_vec("z", Bernoulli::new(0.5).expand(40));
    }
}

#[test]
#[should_panic(expected = "joint assignments")]
fn enumeration_is_capped() {
    ModelPotential::new(&TooMany);
}

struct Unbounded;
impl Model for Unbounded {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        h.sample("n", Poisson::new(3.0));
    }
}

#[test]
#[should_panic(expected = "unbounded discrete support")]
fn unbounded_support_is_rejected() {
    SiteLayout::discover(&Unbounded);
}

#[test]
fn var_and_f64_agree_under_enumeration() {
    let m = switch();
    let layout = SiteLayout::discover(&m);
    ad::reset();
    let zv = Var::leaves(&[0.2]);
    let a = LogDensity::eval_with(&m, &zv, &[1.0], &layout).value();
    let b = LogDensity::eval_with(&m, &[0.2], &[1.0], &layout);
    assert_close(a, b, 1e-12, "Var vs f64");
}

// ------------------------------------------------------------------ MixedHmc ---

/// numpyro's MixedHMC example: a four-component location mixture with the
/// component as a discrete latent site.
struct Modes;

impl Model for Modes {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let c = h.sample("c", Categorical::new(&[0.15, 0.3, 0.3, 0.25][..]));
        let loc = [-2.0, 0.0, 2.0, 4.0][c.value() as usize];
        h.sample("x", Normal::new(loc, 0.5));
    }
}

#[test]
fn mixed_hmc_samples_a_multimodal_mixture() {
    // E[x] = 1.3, Var[x] = 0.25 + Var[loc] = 0.25 + 4.11 = 4.36
    type Configure = fn(MixedHmc<'_, Modes>) -> MixedHmc<'_, Modes>;
    let variants: [(&str, Configure); 4] = [
        ("gibbs", |k| k),
        ("modified gibbs", |k| k.modified(true)),
        ("random walk", |k| k.random_walk(true)),
        ("modified random walk", |k| k.random_walk(true).modified(true)),
    ];
    for (name, configure) in variants {
        let kernel = configure(
            MixedHmc::new(&Modes)
                .trajectory_length(1.2)
                .num_discrete_updates(20),
        );
        let s = MCMC::new(kernel, 1000, 20_000).num_chains(2).run(0);
        let x = s.get("x");
        let (m, v) = (x.scalar_mean(), x.scalar_std().powi(2));
        assert!((m - 1.3).abs() < 0.1, "{name}: mean {m}");
        assert!((v - 4.36).abs() < 0.3, "{name}: var {v}");
        let c = s.get("c").column(0);
        for (k, p) in [0.15, 0.3, 0.3, 0.25].iter().enumerate() {
            let freq = c.iter().filter(|v| **v == k as f64).count() as f64 / c.len() as f64;
            assert!((freq - p).abs() < 0.03, "{name}: P(c = {k}) = {freq}");
        }
        let ap = s.extra("accept_prob").scalar_mean();
        assert!(ap > 0.5, "{name}: accept {ap}");
    }
}

#[test]
fn mixed_hmc_agrees_with_enumeration() {
    // the control-flow model above, whose posterior is known by quadrature
    let m = switch();
    let (pz, emu) = switch_truth(&m);
    let s = MCMC::new(MixedHmc::new(&m).trajectory_length(1.5), 1000, 20_000)
        .num_chains(2)
        .run(4);
    assert_close(s.get("z").scalar_mean(), pz, 0.03, "P(z=1), MixedHmc");
    assert_close(s.get("mu").scalar_mean(), emu, 0.04, "E[mu], MixedHmc");
}

// ------------------------------------------------------------------ HmcGibbs ---

/// `x, y ~ N(0, 1)`, `0 ~ N(x + y, 1)`: posterior variances 2/3, covariance -1/3.
struct Sum;

impl Model for Sum {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let x = h.sample("x", Normal::new(0.0, 1.0));
        let y = h.sample("y", Normal::new(0.0, 1.0));
        h.observe("obs", Normal::new(x + y, 1.0), &[0.0]);
    }
}

#[test]
fn hmc_gibbs_with_a_conjugate_update() {
    use rand::Rng;
    let conditional = |rng: &mut ChainRng, _gibbs: &SiteValues, hmc: &SiteValues| -> SiteValues {
        // x | y ~ N(-y / 2, 1 / 2)
        let e: f64 = rng.sample(rand_distr::StandardNormal);
        [("x".to_string(), vec![-0.5 * hmc["y"][0] + e * 0.5f64.sqrt()])].into()
    };
    for nuts in [true, false] {
        let kernel = if nuts {
            HmcGibbs::nuts(&Sum, &["x"], conditional)
        } else {
            // 2 pi is one full period of a unit Gaussian; use a length that mixes
            HmcGibbs::hmc(&Sum, &["x"], conditional).configure(|k| k.trajectory_length(1.3))
        };
        let s = MCMC::new(kernel, 500, 20_000).num_chains(2).run(3);
        let (x, y) = (s.get("x"), s.get("y"));
        assert!(
            x.scalar_mean().abs() < 0.05 && y.scalar_mean().abs() < 0.05,
            "nuts {nuts}: means {} {} sd {} {}",
            x.scalar_mean(),
            y.scalar_mean(),
            x.scalar_std(),
            y.scalar_std()
        );
        let want = (2.0f64 / 3.0).sqrt();
        assert!((x.scalar_std() - want).abs() < 0.03, "std x {}", x.scalar_std());
        assert!((y.scalar_std() - want).abs() < 0.03, "std y {}", y.scalar_std());
        let (xs, ys) = (x.column(0), y.column(0));
        let cov = xs.iter().zip(&ys).map(|(a, b)| a * b).sum::<f64>() / xs.len() as f64;
        assert!((cov + 1.0 / 3.0).abs() < 0.03, "cov {cov}");
    }
}

#[test]
fn hmc_gibbs_drives_a_discrete_site() {
    // the user function resamples the component of `Modes` from its conditional
    use rand::Rng;
    let kernel = HmcGibbs::nuts(
        &Modes,
        &["c"],
        |rng: &mut ChainRng, _g: &SiteValues, hmc: &SiteValues| {
            let x = hmc["x"][0];
            let w: Vec<f64> = [0.15f64, 0.3, 0.3, 0.25]
                .iter()
                .zip([-2.0, 0.0, 2.0, 4.0])
                .map(|(p, loc)| p * (-0.5 * ((x - loc) / 0.5f64).powi(2)).exp())
                .collect();
            let mut u = rng.random::<f64>() * w.iter().sum::<f64>();
            let mut c = 3;
            for (k, wk) in w.iter().enumerate() {
                u -= wk;
                if u <= 0.0 {
                    c = k;
                    break;
                }
            }
            [("c".to_string(), vec![c as f64])].into()
        },
    );
    let s = MCMC::new(kernel, 500, 40_000).num_chains(4).run(0);
    let x = s.get("x");
    assert!((x.scalar_mean() - 1.3).abs() < 0.2, "mean {}", x.scalar_mean());
    assert!(
        (x.scalar_std().powi(2) - 4.36).abs() < 0.5,
        "var {}",
        x.scalar_std().powi(2)
    );
}
