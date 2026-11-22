//! # Hidden Markov model: the forward algorithm inside NUTS
//!
//! A hidden Markov model has a discrete latent state per time step: here,
//! the *category* of each word in a text. NUTS cannot sample discrete
//! variables, and pyroxide has no automatic enumeration. As in NumPyro's
//! example, we don't need either. The forward algorithm sums the hidden
//! categories out exactly, and we add the resulting log-likelihood to the
//! model with `factor`. NUTS then samples the continuous parameters (the
//! transition and emission probabilities).
//!
//! The problem is *semi-supervised*: for the first 100 words we know the
//! categories, for the next 500 we do not. (The fully unsupervised problem
//! is much harder for any sampler, because of label switching.)
//!
//! Port of NumPyro's
//! [Hidden Markov Model example](https://num.pyro.ai/en/stable/examples/hmm.html),
//! which follows the HMM section of the Stan user's guide.

// %%
use pyroxide::ad::logsumexp;
use pyroxide::infer::ChainRng;
use pyroxide::prelude::*;
use rand::SeedableRng;

// %% md
// ## Simulating data
//
// 3 categories and a vocabulary of 10 words. Each row of the transition
// matrix is drawn from `Dirichlet(1, 1, 1)`. Each row of the emission matrix
// is drawn from `Dirichlet(0.1, ..., 0.1)`, so each category uses only a few
// words. Distributions double as random number generators:
// `sample_vec` draws from them with plain `f64` parameters.

// %%
struct Simulated {
    transition: Vec<f64>, // row-major k x k
    emission: Vec<f64>,   // row-major k x w
    categories: Vec<usize>,
    words: Vec<usize>,
}

fn categorical(probs: &[f64], rng: &mut ChainRng) -> usize {
    Categorical::<f64>::new(probs).sample_vec(rng)[0] as usize
}

fn simulate(k: usize, w: usize, n_sup: usize, n_unsup: usize, seed: u64) -> Simulated {
    let mut rng = ChainRng::seed_from_u64(seed);
    let transition = Dirichlet::<f64>::new(&vec![1.0; k * k])
        .with_k(k)
        .sample_vec(&mut rng);
    let emission = Dirichlet::<f64>::new(&vec![0.1; k * w])
        .with_k(w)
        .sample_vec(&mut rng);
    let start = vec![1.0 / k as f64; k];
    let (mut categories, mut words) = (vec![], vec![]);
    let mut c = 0;
    for t in 0..n_sup + n_unsup {
        c = if t == 0 || t == n_sup {
            categorical(&start, &mut rng)
        } else {
            categorical(&transition[c * k..(c + 1) * k], &mut rng)
        };
        categories.push(c);
        words.push(categorical(&emission[c * w..(c + 1) * w], &mut rng));
    }
    Simulated {
        transition,
        emission,
        categories,
        words,
    }
}

// %% md
// ## The model
//
// * The rows of `transition_prob` and `emission_prob` get the same Dirichlet
//   priors used to simulate. `Dirichlet::new(..).with_k(k)` is a batch of
//   independent Dirichlets, one per row of a row-major matrix.
// * Supervised data: each known category is `Categorical` given the
//   previous category's transition row, and each word is `Categorical` given
//   its category's emission row. A `Categorical` with one row of
//   probabilities per observation is built with `with_k`.
// * Unsupervised data: the forward algorithm. `alpha[j]` is the log
//   probability of the words so far with the current category equal to `j`:
//
// ```text
// alpha_t[j] = logsumexp_i(alpha_{t-1}[i] + log T[i, j]) + log E[j, word_t]
// ```
//
// The total is `logsumexp_j(alpha_T[j])`, added with `h.factor`. This is a
// plain Rust loop over autodiff values. NumPyro needs `lax.scan` here to keep
// compilation time down; in Rust the loop is the fast version.

// %%
struct SemiSupervisedHmm {
    k: usize,
    w: usize,
    sup_categories: Vec<usize>,
    sup_words: Vec<usize>,
    unsup_words: Vec<usize>,
}

impl Model for SemiSupervisedHmm {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let (k, w) = (self.k, self.w);
        let trans = h.sample_vec("transition_prob", Dirichlet::new(&vec![1.0; k * k]).with_k(k));
        let emit = h.sample_vec("emission_prob", Dirichlet::new(&vec![0.1; k * w]).with_k(w));

        // supervised part: ordinary observed sites
        let cats = &self.sup_categories;
        let trans_rows: Vec<R> = cats[..cats.len() - 1]
            .iter()
            .flat_map(|&c| trans[c * k..(c + 1) * k].to_vec())
            .collect();
        let next: Vec<f64> = cats[1..].iter().map(|&c| c as f64).collect();
        h.observe(
            "supervised_categories",
            Categorical::new(&trans_rows).with_k(k),
            &next,
        );
        let emit_rows: Vec<R> = cats
            .iter()
            .flat_map(|&c| emit[c * w..(c + 1) * w].to_vec())
            .collect();
        let words: Vec<f64> = self.sup_words.iter().map(|&x| x as f64).collect();
        h.observe("supervised_words", Categorical::new(&emit_rows).with_k(w), &words);

        // unsupervised part: forward algorithm, categories summed out
        let log_t: Vec<R> = trans.iter().map(|p| p.ln()).collect();
        let log_e: Vec<R> = emit.iter().map(|p| p.ln()).collect();
        let first = self.unsup_words[0];
        let mut alpha: Vec<R> = (0..k).map(|j| log_e[j * w + first]).collect();
        let mut terms = vec![R::zero(); k];
        for &word in &self.unsup_words[1..] {
            alpha = (0..k)
                .map(|j| {
                    for i in 0..k {
                        terms[i] = alpha[i] + log_t[i * k + j];
                    }
                    logsumexp(&terms) + log_e[j * w + word]
                })
                .collect();
        }
        h.factor("forward_log_prob", logsumexp(&alpha));
    }
}

/// 25th, 50th and 75th percentiles of each element of a site.
fn quartiles(samples: &Samples, site: &str, j: usize) -> (f64, f64, f64) {
    let mut c = samples.get(site).column(j);
    c.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |p: f64| c[((c.len() - 1) as f64 * p).round() as usize];
    (q(0.25), q(0.5), q(0.75))
}

fn main() {
    let (k, w) = (3, 10);
    let sim = simulate(k, w, 100, 500, 1);
    let model = SemiSupervisedHmm {
        k,
        w,
        sup_categories: sim.categories[..100].to_vec(),
        sup_words: sim.words[..100].to_vec(),
        unsup_words: sim.words[100..].to_vec(),
    };
    println!(
        "{} supervised and {} unsupervised words",
        model.sup_words.len(),
        model.unsup_words.len()
    );

    // %% md
    // ## Inference
    //
    // NUTS with 500 warmup and 1000 sampling iterations, as in NumPyro.

    // %%
    let t0 = std::time::Instant::now();
    let samples = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 500, 1000).run(2);
    println!("MCMC elapsed time: {:.2} s", t0.elapsed().as_secs_f64());
    println!("divergences: {}", samples.num_divergences());

    // %% md
    // ## Results
    //
    // The true parameters next to posterior quartiles. The transition matrix
    // is learned from both the labeled categories and the forward-algorithm
    // likelihood of the unlabeled words.

    // %%
    println!(
        "{:>18} {:>10} {:>10} {:>10} {:>10}",
        "", "ActualProb", "Pred(p25)", "Pred(p50)", "Pred(p75)"
    );
    for i in 0..k {
        for j in 0..k {
            let (q25, q50, q75) = quartiles(&samples, "transition_prob", i * k + j);
            let p = sim.transition[i * k + j];
            println!(
                "{:>18} {p:>10.2} {q25:>10.2} {q50:>10.2} {q75:>10.2}",
                format!("transition[{i},{j}]")
            );
        }
    }
    for i in 0..k {
        for j in 0..w {
            let (q25, q50, q75) = quartiles(&samples, "emission_prob", i * w + j);
            let p = sim.emission[i * w + j];
            println!(
                "{:>18} {p:>10.2} {q25:>10.2} {q50:>10.2} {q75:>10.2}",
                format!("emission[{i},{j}]")
            );
        }
    }

    // %% md
    // How often does the true value fall inside the posterior interquartile
    // range? For a calibrated posterior, about half the time.
    //
    // (NUTS may report a handful of divergent transitions here. The
    // `Dirichlet(0.1)` emission prior puts most of its mass near the edges of
    // the simplex, where the stick-breaking coordinates have heavy tails.
    // NumPyro reports 0–1 on its version of this example, and pyroxide
    // reports 0–1 on NumPyro's simulated data.)

    // %%
    let mut inside = 0;
    let mut total = 0;
    for (site, truth) in [
        ("transition_prob", &sim.transition),
        ("emission_prob", &sim.emission),
    ] {
        for (j, p) in truth.iter().enumerate() {
            let (q25, _, q75) = quartiles(&samples, site, j);
            inside += (q25 <= *p && *p <= q75) as usize;
            total += 1;
        }
    }
    println!("true value inside the interquartile range: {inside} of {total}");
}
