//! # UC Berkeley admissions: a GLMM with correlated effects
//!
//! In Fall 1973, UC Berkeley admitted 44% of male and 35% of female graduate
//! applicants. Bickel, Hammel & O'Connell (1975) showed that this aggregate gap
//! disappears, and slightly reverses, within departments. Women applied more
//! often to departments that admitted fewer applicants. This is the classic
//! example of Simpson's paradox. The data here are the six largest
//! departments, where the aggregate gap is even wider (printed below).
//!
//! This tutorial fits McElreath's model `m_glmm5` (*Statistical Rethinking*,
//! chapters 10 and 13), a binomial generalized linear mixed model with
//!
//! * a varying intercept per department,
//! * a varying effect of being male per department,
//! * a learned correlation between the two, with an LKJ prior, and
//! * a non-centered parameterization of the department effects.
//!
//! Port of NumPyro's
//! [Generalized Linear Mixed Models example](https://num.pyro.ai/en/stable/examples/ucbadmit.html).

// %%
use pyroxide::diagnostics::{format_summary, hpdi};
use pyroxide::prelude::*;

// %% md
// ## Data
//
// Twelve rows: six departments by two genders, with applications and
// admissions.

// %%
struct Admissions {
    dept: Vec<usize>,
    male: Vec<f64>,
    applications: Vec<f64>,
    admit: Vec<f64>,
}

fn parse_admissions(csv: &str) -> Admissions {
    let mut a = Admissions {
        dept: vec![],
        male: vec![],
        applications: vec![],
        admit: vec![],
    };
    for row in csv.lines().skip(1).filter(|r| !r.trim().is_empty()) {
        let f: Vec<&str> = row.split(';').map(|s| s.trim_matches('"')).collect();
        a.dept.push((f[1].as_bytes()[0] - b'A') as usize);
        a.male.push(if f[2] == "male" { 1.0 } else { 0.0 });
        a.admit.push(f[3].parse().unwrap());
        a.applications.push(f[5].parse().unwrap());
    }
    a
}

// %% md
// ## The model
//
// For case `i` in department `d`:
//
// ```text
// logit(p_i) = (v_mu[0] + v[d, 0]) + (v_mu[1] + v[d, 1]) * male_i
// admit_i ~ Binomial(applications_i, p_i)
// ```
//
// The department effects `v[d, :]` are bivariate normal with scales `sigma`
// and correlation Cholesky factor `L_Rho ~ LKJCholesky(2, 2)`. Non-centered:
// we sample standard normal `z[d, :]` and set `v[d, :] = diag(sigma) L_Rho z[d, :]`.
//
// `LKJCholesky` returns a row-major `2 x 2` lower-triangular matrix.
// `v_mu ~ Normal(0, [4, 1])` uses a vector scale: one prior scale per element.

// %%
struct Glmm<'a> {
    data: &'a Admissions,
}

impl Model for Glmm<'_> {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let d = self.data;
        let num_dept = 6;
        let v_mu = h.sample_vec("v_mu", Normal::new(0.0, &[4.0, 1.0]));
        let sigma = h.sample_vec("sigma", HalfNormal::new(1.0).expand(2));
        let l_rho = h.sample_vec("L_Rho", LKJCholesky::new(2, 2.0));
        let z = h.sample_vec("z", Normal::new(0.0, 1.0).expand(num_dept * 2));
        // v[k] = diag(sigma) * L_Rho * z[k], with L_Rho lower triangular
        let v: Vec<[R; 2]> = (0..num_dept)
            .map(|k| {
                let (z0, z1) = (z[2 * k], z[2 * k + 1]);
                [
                    sigma[0] * (l_rho[0] * z0),
                    sigma[1] * (l_rho[2] * z0 + l_rho[3] * z1),
                ]
            })
            .collect();
        let logits: Vec<R> = (0..d.dept.len())
            .map(|i| {
                let vd = v[d.dept[i]];
                v_mu[0] + vd[0] + (v_mu[1] + vd[1]) * d.male[i]
            })
            .collect();
        let probs: Vec<R> = logits.iter().map(|l| l.sigmoid()).collect();
        h.deterministic("probs", &probs);
        h.observe("admit", Binomial::logits(&d.applications, &logits), &d.admit);
    }
}

/// Admitted / applied, pooled over departments, for one gender.
fn aggregate_rate(data: &Admissions, male: f64) -> f64 {
    let (a, n) = (0..data.dept.len())
        .filter(|&i| data.male[i] == male)
        .fold((0.0, 0.0), |(a, n), i| {
            (a + data.admit[i], n + data.applications[i])
        });
    a / n
}

fn main() {
    let data = parse_admissions(include_str!("../../data/UCBadmit.csv"));
    println!(
        "aggregate admission rate: male {:.3}, female {:.3}",
        aggregate_rate(&data, 1.0),
        aggregate_rate(&data, 0.0)
    );

    // %% md
    // ## Inference
    //
    // NUTS with 500 warmup and 2000 sampling iterations, as in NumPyro.

    // %%
    let samples = MCMC::new(
        HmcKernel::nuts(ModelPotential::new(&Glmm { data: &data })),
        500,
        2000,
    )
    .run(1);
    let rows: Vec<_> = samples
        .summary(0.9)
        .into_iter()
        .filter(|s| ["v_mu", "sigma"].contains(&s.name.as_str()))
        .collect();
    print!("{}", format_summary(&rows, 0.9));
    println!("divergences: {}", samples.num_divergences());

    // %% md
    // `v_mu[1]` is the average effect of being male on the log-odds of
    // admission *within* a department. Its posterior straddles zero and leans
    // slightly negative. Once department is accounted for, there is no
    // evidence that men were favored.
    //
    // ## The correlation between intercepts and slopes
    //
    // The correlation matrix is `L_Rho L_Rho^T`; its off-diagonal entry is
    // `L_Rho[1, 0]`, which is element 2 of the row-major factor.

    // %%
    let rho = samples.get("L_Rho").column(2);
    let mean = rho.iter().sum::<f64>() / rho.len() as f64;
    let (lo, hi) = hpdi(&rho, 0.9);
    println!("correlation(intercept, male effect): mean {mean:.2}, 90% HPDI [{lo:.2}, {hi:.2}]");

    // %% md
    // Departments with high baseline admission rates tend to have a more
    // negative effect of being male, though with only six departments the
    // interval is wide.
    //
    // ## Posterior predictive check
    //
    // `probs` is a deterministic site, so its posterior is already in the
    // samples. (NumPyro's model records it with a `Delta` site and re-runs
    // `Predictive`. A deterministic site is the pyroxide idiom.) The model
    // reproduces every case's observed admission rate within its 90% interval.

    // %%
    let probs = samples.get("probs").clone();
    println!(
        "{:>5} {:>6} {:>12} {:>10} {:>8} {:>8} {:>8}",
        "dept", "male", "actual rate", "mean", "std", "5%", "95%"
    );
    for i in 0..12 {
        let col = probs.column(i);
        let m = col.iter().sum::<f64>() / col.len() as f64;
        let sd = (col.iter().map(|p| (p - m).powi(2)).sum::<f64>() / col.len() as f64).sqrt();
        let mut sorted = col.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let (p5, p95) = (sorted[sorted.len() / 20], sorted[sorted.len() * 19 / 20]);
        println!(
            "{:>5} {:>6} {:>12.3} {m:>10.3} {sd:>8.3} {p5:>8.3} {p95:>8.3}",
            (b'A' + data.dept[i] as u8) as char,
            data.male[i],
            data.admit[i] / data.applications[i]
        );
    }
}
