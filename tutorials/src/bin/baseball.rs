//! # Baseball batting averages: pooling
//!
//! Efron and Morris (1975) recorded the first 45 at-bats of 18 Major League
//! players in the 1970 season, together with the rest of their season. We use
//! the first 45 at-bats to estimate each player's batting average (the chance
//! of a hit per at-bat), then check the estimates against the remaining
//! season.
//!
//! It compares three ways of sharing information between players:
//!
//! * **complete pooling**: one batting average shared by everyone;
//! * **no pooling**: an independent average per player;
//! * **partial pooling**: per-player averages drawn from a common
//!   population distribution whose parameters are learned too (a
//!   hierarchical model), in two parameterizations.
//!
//! It is a port of NumPyro's
//! [baseball example](https://num.pyro.ai/en/stable/examples/baseball.html),
//! itself adapted from Bob Carpenter's Stan case study.

// %% md
// ## Data
//
// The file is tab-separated. `At-Bats` and `Hits` are the first 45 at-bats
// (the training data); `SeasonAt-Bats` and `SeasonHits` cover the whole
// season, which we use as test data.

// %%
use pyroxide::prelude::*;

struct Players {
    names: Vec<String>,
    at_bats: Vec<f64>,
    hits: Vec<f64>,
    season_at_bats: Vec<f64>,
    season_hits: Vec<f64>,
}

fn parse_players(tsv: &str) -> Players {
    let mut rows = tsv.lines();
    let header: Vec<&str> = rows.next().unwrap().split('\t').collect();
    let col = |name: &str| header.iter().position(|h| *h == name).unwrap();
    let (first, last) = (col("FirstName"), col("LastName"));
    let (ab, h, sab, sh) = (
        col("At-Bats"),
        col("Hits"),
        col("SeasonAt-Bats"),
        col("SeasonHits"),
    );
    let mut p = Players {
        names: vec![],
        at_bats: vec![],
        hits: vec![],
        season_at_bats: vec![],
        season_hits: vec![],
    };
    for row in rows.filter(|r| !r.trim().is_empty()) {
        let f: Vec<&str> = row.split('\t').collect();
        p.names.push(format!("{} {}", f[first], f[last]));
        p.at_bats.push(f[ab].parse().unwrap());
        p.hits.push(f[h].parse().unwrap());
        p.season_at_bats.push(f[sab].parse().unwrap());
        p.season_hits.push(f[sh].parse().unwrap());
    }
    p
}

// %% md
// ## Four models in one struct
//
// NumPyro writes four model functions. In Rust it is natural to use one
// struct with an enum choosing the pooling structure. Each arm is the
// corresponding NumPyro model, line for line:
//
// * `Full`: `phi ~ Uniform(0, 1)`, shared;
// * `None`: one `phi_i ~ Uniform(0, 1)` per player;
// * `Partial`: `phi_i ~ Beta(m kappa, (1 - m) kappa)` with
//   `m ~ Uniform(0, 1)`, `kappa ~ Pareto(1, 1.5)`;
// * `PartialLogit`: logits `alpha_i ~ Normal(loc, scale)` with
//   `loc ~ Normal(-1, 1)`, `scale ~ HalfCauchy(1)`.
//
// Hits are `Binomial(at_bats, phi)` in every case. `.expand(n)` makes a
// scalar-parameter distribution describe `n` independent draws (a plate).

// %%
#[derive(Clone, Copy, Debug)]
enum Pooling {
    Full,
    None,
    Partial,
    PartialLogit,
}

struct Baseball {
    pooling: Pooling,
    at_bats: Vec<f64>,
    hits: Vec<f64>,
}

impl Model for Baseball {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let n = self.at_bats.len();
        match self.pooling {
            Pooling::Full => {
                let phi = h.sample("phi", Uniform::new(0.0, 1.0));
                h.observe("obs", Binomial::new(&self.at_bats, phi), &self.hits);
            }
            Pooling::None => {
                let phi = h.sample_vec("phi", Uniform::new(0.0, 1.0).expand(n));
                h.observe("obs", Binomial::new(&self.at_bats, &phi), &self.hits);
            }
            Pooling::Partial => {
                let m = h.sample("m", Uniform::new(0.0, 1.0));
                let kappa = h.sample("kappa", Pareto::new(1.0, 1.5));
                let phi = h.sample_vec("phi", Beta::new(m * kappa, (R::one() - m) * kappa).expand(n));
                h.observe("obs", Binomial::new(&self.at_bats, &phi), &self.hits);
            }
            Pooling::PartialLogit => {
                let loc = h.sample("loc", Normal::new(-1.0, 1.0));
                let scale = h.sample("scale", HalfCauchy::new(1.0));
                let alpha = h.sample_vec("alpha", Normal::new(loc, scale).expand(n));
                h.observe("obs", Binomial::logits(&self.at_bats, &alpha), &self.hits);
            }
        }
    }
}

/// Linear-interpolation quantile (NumPy's default).
fn quantile(x: &[f64], q: f64) -> f64 {
    let mut s = x.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pos = q * (s.len() - 1) as f64;
    let (lo, frac) = (pos.floor() as usize, pos.fract());
    if lo + 1 < s.len() {
        s[lo] * (1.0 - frac) + s[lo + 1] * frac
    } else {
        s[lo]
    }
}

/// Predicted hits (25th, 50th and 75th percentiles) next to the actual hits.
fn print_predictions(title: &str, players: &Players, at_bats: &[f64], hits: &[f64], pred: &Samples) {
    println!("\n{title}\n");
    println!(
        "{:>20} {:>8} {:>8} {:>9} {:>9} {:>9}",
        "", "At-bats", "Actual", "Pred(p25)", "Pred(p50)", "Pred(p75)"
    );
    let obs = pred.get("obs");
    for (i, name) in players.names.iter().enumerate() {
        let col = obs.column(i);
        let (q25, q50, q75) = (quantile(&col, 0.25), quantile(&col, 0.5), quantile(&col, 0.75));
        println!(
            "{name:>20} {:>8} {:>8} {q25:>9.2} {q50:>9.2} {q75:>9.2}",
            at_bats[i], hits[i]
        );
    }
}

/// Success probability per player for posterior draw `k` of a fitted model.
fn success_prob(pooling: Pooling, samples: &Samples, k: usize, i: usize) -> f64 {
    let (c, d) = (k / samples.num_samples, k % samples.num_samples);
    match pooling {
        Pooling::Full => samples.get("phi").draw(c, d)[0],
        Pooling::None | Pooling::Partial => samples.get("phi").draw(c, d)[i],
        Pooling::PartialLogit => 1.0 / (1.0 + (-samples.get("alpha").draw(c, d)[i]).exp()),
    }
}

/// Log pointwise predictive density of the season data under the posterior.
fn lppd(pooling: Pooling, samples: &Samples, at_bats: &[f64], hits: &[f64]) -> f64 {
    let s = samples.num_chains * samples.num_samples;
    (0..at_bats.len())
        .map(|i| {
            let ll: Vec<f64> = (0..s)
                .map(|k| {
                    let p = success_prob(pooling, samples, k, i);
                    Binomial::<f64>::new(at_bats[i], p).log_prob_data(&[hits[i]])
                })
                .collect();
            pyroxide::ad::logsumexp(&ll) - (s as f64).ln()
        })
        .sum()
}

fn main() {
    let players = parse_players(include_str!("../../data/EfronMorrisBB.txt"));
    println!(
        "{} players, {} at-bats each",
        players.names.len(),
        players.at_bats[0]
    );

    // %% md
    // ## Complete pooling
    //
    // Every model is fit the same way: NUTS with 1500 warmup and 3000
    // sampling iterations, as in the NumPyro example. Then we
    //
    // 1. predict each player's hits in their first 45 at-bats (a check of the
    //    fit on the training data), and
    // 2. predict their hits over the whole season, by running `Predictive` with
    //    the season at-bats and the posterior from the training data, and score
    //    the predictions with the log pointwise predictive density (LPPD).
    //
    // A predictive model is just the same model struct built with different
    // data. The site names match, so the training posterior can be replayed
    // into it.

    // %%
    fn evaluate(pooling: Pooling, players: &Players, seed: u64) -> Samples {
        let train = Baseball {
            pooling,
            at_bats: players.at_bats.clone(),
            hits: players.hits.clone(),
        };
        let samples = MCMC::new(HmcKernel::nuts(ModelPotential::new(&train)), 1500, 3000).run(seed);
        let test = Baseball {
            pooling,
            at_bats: players.season_at_bats.clone(),
            hits: players.season_hits.clone(),
        };
        let pred_train = Predictive::new(&train).posterior(&samples).run(seed + 100);
        let pred_test = Predictive::new(&test).posterior(&samples).run(seed + 100);
        print_predictions(
            &format!("{pooling:?} pooling - TRAIN"),
            players,
            &train.at_bats,
            &train.hits,
            &pred_train,
        );
        print_predictions(
            &format!("{pooling:?} pooling - TEST"),
            players,
            &test.at_bats,
            &test.hits,
            &pred_test,
        );
        let score = lppd(pooling, &samples, &test.at_bats, &test.hits);
        println!("\nLog pointwise predictive density: {score:.2}");
        samples
    }

    let full = evaluate(Pooling::Full, &players, 1);
    println!(
        "phi = {:.3} ± {:.3}",
        full.get("phi").scalar_mean(),
        full.get("phi").scalar_std()
    );

    // %% md
    // Complete pooling predicts the same hits for everyone with the same
    // number of at-bats. The shared average is about 0.27, the overall hit rate.
    //
    // ## No pooling
    //
    // Treating players independently overfits: a player with 18 hits in 45
    // at-bats is predicted to bat about .400 all season, which no one did in 1970.

    // %%
    let none = evaluate(Pooling::None, &players, 2);

    // %% md
    // ## Partial pooling
    //
    // The hierarchical model shrinks each player's estimate toward the
    // population mean `m`, by an amount the data choose through `kappa`.
    // Its season predictions are far better than no pooling. They are about
    // as good as complete pooling: these 18 players really are similar, so
    // shrinking everyone to one average is hard to beat on this data.

    // %%
    let partial = evaluate(Pooling::Partial, &players, 3);
    let (m, m_sd) = (partial.get("m").scalar_mean(), partial.get("m").scalar_std());
    let kappa = quantile(&partial.get("kappa").column(0), 0.5);
    println!("m = {m:.3} ± {m_sd:.3}, kappa = {kappa:.1} (median)");

    // %% md
    // ## Partial pooling on the logit scale
    //
    // The same idea, with a normal population distribution on the log-odds of
    // a hit. It shrinks harder than the Beta version and has the best LPPD
    // of the four models.

    // %%
    let logit = evaluate(Pooling::PartialLogit, &players, 4);

    // %% md
    // ## Shrinkage, side by side
    //
    // Posterior mean batting averages from each model, next to the observed
    // average in the first 45 at-bats and over the rest of the season. Partial
    // pooling pulls the extreme early averages toward the middle, and the rest
    // of the season agrees with it.

    // %%
    fn mean_prob(pooling: Pooling, samples: &Samples, i: usize) -> f64 {
        let s = samples.num_chains * samples.num_samples;
        (0..s).map(|k| success_prob(pooling, samples, k, i)).sum::<f64>() / s as f64
    }
    println!(
        "{:>20} {:>6} {:>6} {:>6} {:>8} {:>6} {:>7}",
        "", "first", "full", "none", "partial", "logit", "season"
    );
    for (i, name) in players.names.iter().enumerate() {
        let early = players.hits[i] / players.at_bats[i];
        let rest =
            (players.season_hits[i] - players.hits[i]) / (players.season_at_bats[i] - players.at_bats[i]);
        println!(
            "{name:>20} {early:>6.3} {:>6.3} {:>6.3} {:>8.3} {:>6.3} {rest:>7.3}",
            mean_prob(Pooling::Full, &full, i),
            mean_prob(Pooling::None, &none, i),
            mean_prob(Pooling::Partial, &partial, i),
            mean_prob(Pooling::PartialLogit, &logit, i),
        );
    }

    // %% md
    // ## Other kernels
    //
    // The NumPyro example also runs HMC and the Sample Adaptive kernel. In
    // pyroxide every kernel takes the same `Potential`, so switching algorithm
    // is a one-line change. Here is the logit model under NUTS, fixed-length
    // HMC, and Barker MH, comparing the effective sample size of the
    // population `scale`.
    //
    // `scale` is the hard parameter. This is a *centered* hierarchical model:
    // when `scale` is small, every `alpha_i` is squeezed into a narrow band,
    // which is a funnel-shaped posterior. The HMC kernels report divergent
    // transitions, a warning that they cannot explore the neck of the funnel.
    // (Barker MH has no notion of divergence, so it has nothing to report.)
    // The [funnel tutorial](funnel.md) shows the standard fix: a non-centered
    // parameterization.

    // %%
    let model = Baseball {
        pooling: Pooling::PartialLogit,
        at_bats: players.at_bats.clone(),
        hits: players.hits.clone(),
    };
    fn ess(samples: &Samples, site: &str) -> f64 {
        let s = &samples
            .summary(0.9)
            .into_iter()
            .find(|s| s.name == site)
            .unwrap()
            .elements[0];
        s.n_eff
    }
    let nuts = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 1500, 3000).run(5);
    let hmc = MCMC::new(
        HmcKernel::hmc(ModelPotential::new(&model)).trajectory_length(4.0),
        1500,
        3000,
    )
    .run(5);
    let barker = MCMC::new(BarkerMH::new(ModelPotential::new(&model)), 3000, 6000).run(5);
    for (name, s) in [("NUTS", &nuts), ("HMC", &hmc), ("Barker MH", &barker)] {
        let scale = s.get("scale");
        let (mean, sd, n_eff) = (scale.scalar_mean(), scale.scalar_std(), ess(s, "scale"));
        print!("{name:<10} scale = {mean:.3} ± {sd:.3}   n_eff(scale) = {n_eff:>4.0}");
        if name == "Barker MH" {
            println!();
        } else {
            println!("   divergences = {}", s.num_divergences());
        }
    }
}
