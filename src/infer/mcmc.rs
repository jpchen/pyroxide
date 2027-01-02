//! The [`Kernel`] trait, the [`MCMC`] driver (warmup, sampling, parallel
//! chains, thinning, checkpoints) and the [`Samples`] container.

use std::collections::HashMap;
use std::io::IsTerminal;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

use rand::{Rng, SeedableRng};
use rand_xoshiro::Xoshiro256PlusPlus;
use rayon::prelude::*;

use super::potential::Potential;
use crate::diagnostics;

/// The random number generator used by every chain.
pub type ChainRng = Xoshiro256PlusPlus;

/// An MCMC transition kernel over a [`Potential`].
///
/// Kernels are shared (immutably) across chains; all per-chain mutable state,
/// including adaptation state and scratch buffers, lives in `State`.
pub trait Kernel: Sync {
    /// Per-chain mutable state: position, adaptation state and scratch buffers.
    type State: Send + Clone;

    /// The target potential (used for initialization and postprocessing).
    fn potential(&self) -> &dyn Potential;

    /// Create the state for a chain starting at unconstrained position `z`.
    fn init(&self, z: Vec<f64>, num_warmup: usize, rng: &mut ChainRng) -> Self::State;

    /// Advance the chain by one transition. Warmup adaptation happens inside
    /// `step` while the state's iteration counter is below `num_warmup`.
    fn step(&self, state: &mut Self::State, rng: &mut ChainRng);

    /// Current unconstrained position.
    fn position(state: &Self::State) -> &[f64];

    /// Names of the per-iteration diagnostics written by [`Kernel::stats`].
    fn stat_names(&self) -> &'static [&'static str];

    /// Write per-iteration diagnostics (same order as `stat_names`).
    fn stats(&self, state: &Self::State, out: &mut [f64]);

    /// Ensemble kernels move a whole population of walkers per step; the MCMC
    /// driver then reports each walker as a chain. Default: not an ensemble.
    fn is_ensemble(&self) -> bool {
        false
    }

    /// Create the state for an ensemble of walkers (only for ensemble kernels).
    fn init_ensemble(&self, zs: Vec<Vec<f64>>, num_warmup: usize, rng: &mut ChainRng) -> Self::State {
        assert_eq!(zs.len(), 1, "this kernel is not an ensemble sampler");
        self.init(zs.into_iter().next().unwrap(), num_warmup, rng)
    }

    /// Position of walker `w` (ensemble kernels).
    fn position_of(state: &Self::State, w: usize) -> &[f64] {
        debug_assert_eq!(w, 0);
        Self::position(state)
    }
}

/// A reference to a kernel is a kernel, so one kernel can back several
/// [`MCMC`] configurations.
impl<K: Kernel> Kernel for &K {
    type State = K::State;
    fn potential(&self) -> &dyn Potential {
        (**self).potential()
    }
    fn init(&self, z: Vec<f64>, num_warmup: usize, rng: &mut ChainRng) -> Self::State {
        (**self).init(z, num_warmup, rng)
    }
    fn step(&self, state: &mut Self::State, rng: &mut ChainRng) {
        (**self).step(state, rng)
    }
    fn position(state: &Self::State) -> &[f64] {
        K::position(state)
    }
    fn stat_names(&self) -> &'static [&'static str] {
        (**self).stat_names()
    }
    fn stats(&self, state: &Self::State, out: &mut [f64]) {
        (**self).stats(state, out)
    }
    fn is_ensemble(&self) -> bool {
        (**self).is_ensemble()
    }
    fn init_ensemble(&self, zs: Vec<Vec<f64>>, num_warmup: usize, rng: &mut ChainRng) -> Self::State {
        (**self).init_ensemble(zs, num_warmup, rng)
    }
    fn position_of(state: &Self::State, w: usize) -> &[f64] {
        K::position_of(state, w)
    }
}

/// How to choose each chain's initial point (in unconstrained space).
#[derive(Clone, Debug)]
pub enum InitStrategy {
    /// Uniform in `(-radius, radius)` on every unconstrained coordinate
    /// (numpyro's default, `radius = 2`).
    Uniform {
        /// Half-width of the initialization box.
        radius: f64,
    },
    /// Start every chain at the given constrained values; unspecified sites
    /// are drawn uniformly as in `Uniform { radius: 2 }`.
    Value(HashMap<String, Vec<f64>>),
    /// Start at the given unconstrained vector.
    Unconstrained(Vec<f64>),
}

impl Default for InitStrategy {
    fn default() -> Self {
        InitStrategy::Uniform { radius: 2.0 }
    }
}

/// A `chains x draws x len` array of one site's samples.
#[derive(Clone, Debug, PartialEq)]
pub struct Array {
    data: Vec<f64>,
    /// Number of chains.
    pub chains: usize,
    /// Draws per chain.
    pub draws: usize,
    /// Scalars per draw.
    pub len: usize,
}

impl Array {
    /// A zero-filled array.
    pub fn new(chains: usize, draws: usize, len: usize) -> Self {
        Array {
            data: vec![0.0; chains * draws * len],
            chains,
            draws,
            len,
        }
    }

    /// The flat data, laid out as `[(chain, draw, element)]`.
    pub fn data(&self) -> &[f64] {
        &self.data
    }

    /// One draw (length `len`).
    #[inline]
    pub fn draw(&self, chain: usize, draw: usize) -> &[f64] {
        let s = (chain * self.draws + draw) * self.len;
        &self.data[s..s + self.len]
    }

    /// Overwrite one draw.
    pub fn set_draw(&mut self, chain: usize, draw: usize, value: &[f64]) {
        self.draw_mut(chain, draw).copy_from_slice(value);
    }

    #[inline]
    fn draw_mut(&mut self, chain: usize, draw: usize) -> &mut [f64] {
        let s = (chain * self.draws + draw) * self.len;
        &mut self.data[s..s + self.len]
    }

    /// Apply `f` to every value.
    pub fn map_in_place(&mut self, f: impl Fn(f64) -> f64) {
        self.data.iter_mut().for_each(|v| *v = f(*v));
    }

    /// Overwrite the whole array from flat `[(chain, draw, element)]` data.
    pub fn fill_from(&mut self, data: &[f64]) {
        self.data.copy_from_slice(data);
    }

    /// Join the elements of several arrays with the same chains and draws
    /// (e.g. the log-likelihoods of several observed sites).
    pub fn concat(arrays: &[&Array]) -> Array {
        let first = arrays.first().expect("Array::concat: no arrays");
        let len = arrays.iter().map(|a| a.len).sum();
        let mut out = Array::new(first.chains, first.draws, len);
        for c in 0..first.chains {
            for d in 0..first.draws {
                let mut o = 0;
                for a in arrays {
                    assert_eq!(
                        (a.chains, a.draws),
                        (first.chains, first.draws),
                        "Array::concat: arrays disagree on chains x draws"
                    );
                    out.draw_mut(c, d)[o..o + a.len].copy_from_slice(a.draw(c, d));
                    o += a.len;
                }
            }
        }
        out
    }

    /// All draws of element `j`, chain by chain.
    pub fn column_per_chain(&self, j: usize) -> Vec<Vec<f64>> {
        (0..self.chains)
            .map(|c| (0..self.draws).map(|d| self.draw(c, d)[j]).collect())
            .collect()
    }

    /// All draws of element `j` with chains concatenated.
    pub fn column(&self, j: usize) -> Vec<f64> {
        (0..self.chains)
            .flat_map(|c| (0..self.draws).map(move |d| (c, d)))
            .map(|(c, d)| self.draw(c, d)[j])
            .collect()
    }

    /// Per-element posterior mean over all chains.
    pub fn mean(&self) -> Vec<f64> {
        let n = (self.chains * self.draws) as f64;
        let mut m = vec![0.0; self.len];
        for c in 0..self.chains {
            for d in 0..self.draws {
                for (m, v) in m.iter_mut().zip(self.draw(c, d)) {
                    *m += v / n;
                }
            }
        }
        m
    }

    /// Per-element posterior standard deviation (ddof = 1).
    pub fn std(&self) -> Vec<f64> {
        let m = self.mean();
        let n = (self.chains * self.draws) as f64;
        let mut s = vec![0.0; self.len];
        for c in 0..self.chains {
            for d in 0..self.draws {
                for ((s, v), m) in s.iter_mut().zip(self.draw(c, d)).zip(&m) {
                    *s += (v - m) * (v - m) / (n - 1.0);
                }
            }
        }
        s.iter().map(|v| v.sqrt()).collect()
    }

    /// Scalar convenience: the mean of a length-1 site.
    pub fn scalar_mean(&self) -> f64 {
        assert_eq!(self.len, 1);
        self.mean()[0]
    }

    /// Scalar convenience: the std of a length-1 site.
    pub fn scalar_std(&self) -> f64 {
        assert_eq!(self.len, 1);
        self.std()[0]
    }

    /// Sample covariance (row-major `len x len`) over all chains and draws.
    pub fn covariance(&self) -> Vec<f64> {
        let m = self.mean();
        let n = (self.chains * self.draws) as f64;
        let k = self.len;
        let mut cov = vec![0.0; k * k];
        for c in 0..self.chains {
            for d in 0..self.draws {
                let x = self.draw(c, d);
                for i in 0..k {
                    for j in 0..k {
                        cov[i * k + j] += (x[i] - m[i]) * (x[j] - m[j]) / (n - 1.0);
                    }
                }
            }
        }
        cov
    }
}

/// Posterior samples of every site plus per-iteration diagnostics.
#[derive(Clone, Debug)]
pub struct Samples {
    /// `(site name, array)` in program order.
    pub sites: Vec<(String, Array)>,
    /// Kernel diagnostics per iteration (e.g. `accept_prob`, `num_steps`).
    pub extras: Vec<(String, Array)>,
    /// Number of chains (walkers, for ensemble kernels).
    pub num_chains: usize,
    /// Draws per chain (including warmup draws when they were collected).
    pub num_samples: usize,
}

impl Samples {
    /// Samples of a site. Panics if the site does not exist.
    pub fn get(&self, name: &str) -> &Array {
        self.try_get(name)
            .unwrap_or_else(|| panic!("no site named '{name}'; sites: {:?}", self.site_names()))
    }

    /// Samples of a site, or `None` if there is no site with this name.
    pub fn try_get(&self, name: &str) -> Option<&Array> {
        self.sites.iter().find(|(n, _)| n == name).map(|(_, a)| a)
    }

    /// A per-iteration diagnostic. Panics if unknown.
    pub fn extra(&self, name: &str) -> &Array {
        self.extras
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, a)| a)
            .unwrap_or_else(|| panic!("no diagnostic named '{name}'"))
    }

    /// Names of every site, in program order.
    pub fn site_names(&self) -> Vec<&str> {
        self.sites.iter().map(|(n, _)| n.as_str()).collect()
    }

    /// Number of divergent transitions (HMC/NUTS kernels).
    pub fn num_divergences(&self) -> usize {
        match self.extras.iter().find(|(n, _)| n == "diverging") {
            Some((_, a)) => a.data().iter().filter(|&&v| v > 0.5).count(),
            None => 0,
        }
    }

    /// Summary statistics for every site (mean, std, median, HPDI, n_eff, r_hat).
    pub fn summary(&self, prob: f64) -> Vec<diagnostics::SiteSummary> {
        self.sites
            .iter()
            .map(|(name, arr)| diagnostics::summarize(name, arr, prob))
            .collect()
    }

    /// Print a numpyro-style summary table.
    pub fn print_summary(&self) {
        print!("{}", diagnostics::format_summary(&self.summary(0.9), 0.9));
        let nd = self.num_divergences();
        println!("Number of divergences: {nd}");
    }
}

/// The state of every chain between runs: kernel states (including adapted
/// step sizes and mass matrices) and random number generators.
///
/// Returned by [`MCMC::warmup`] and [`MCMC::run_with_checkpoint`], consumed by
/// [`MCMC::resume`]. This is the counterpart of numpyro's `post_warmup_state`.
pub struct Checkpoint<K: Kernel> {
    /// One kernel state per chain (a single state holding all walkers for
    /// ensemble kernels).
    pub states: Vec<K::State>,
    /// Iterations each chain has completed, warmup included.
    pub iterations: usize,
    rngs: Vec<ChainRng>,
    walkers: usize,
    seed: u64,
}

impl<K: Kernel> Clone for Checkpoint<K> {
    fn clone(&self) -> Self {
        Checkpoint {
            states: self.states.clone(),
            iterations: self.iterations,
            rngs: self.rngs.clone(),
            walkers: self.walkers,
            seed: self.seed,
        }
    }
}

/// A live, single-line progress report shared by all chains.
struct Progress {
    enabled: bool,
    live: bool,
    total: usize,
    warmup_total: usize,
    done: AtomicUsize,
    divergences: AtomicUsize,
    start: Instant,
    last_draw: Mutex<Instant>,
}

impl Progress {
    fn new(enabled: bool, chains: usize, iterations: usize, warmup: usize) -> Self {
        let now = Instant::now();
        Progress {
            enabled,
            live: enabled && std::io::stderr().is_terminal(),
            total: chains * iterations,
            warmup_total: chains * warmup,
            done: AtomicUsize::new(0),
            divergences: AtomicUsize::new(0),
            start: now,
            last_draw: Mutex::new(now),
        }
    }

    fn line(&self, done: usize) -> String {
        let secs = self.start.elapsed().as_secs_f64();
        let frac = done as f64 / self.total.max(1) as f64;
        let filled = (frac * 24.0).round() as usize;
        let rate = done as f64 / secs.max(1e-9);
        let eta = (self.total - done) as f64 / rate.max(1e-9);
        format!(
            "{} [{}{}] {:3.0}% {}/{} it, {:.0} it/s, {} divergences, {:.1}s elapsed, {:.1}s left",
            if done < self.warmup_total {
                "warmup"
            } else {
                "sample"
            },
            "#".repeat(filled),
            "-".repeat(24 - filled),
            100.0 * frac,
            done,
            self.total,
            rate,
            self.divergences.load(Ordering::Relaxed),
            secs,
            eta
        )
    }

    /// Record one finished iteration of one chain.
    #[inline]
    fn tick(&self, diverged: bool) {
        if !self.live {
            return;
        }
        if diverged {
            self.divergences.fetch_add(1, Ordering::Relaxed);
        }
        let done = self.done.fetch_add(1, Ordering::Relaxed) + 1;
        if !done.is_multiple_of(16) && done != self.total {
            return;
        }
        // whichever chain gets the lock redraws, at most ten times a second
        if let Ok(mut last) = self.last_draw.try_lock() {
            if last.elapsed().as_millis() >= 100 || done == self.total {
                *last = Instant::now();
                eprint!("\r\x1b[2K{}", self.line(done));
                if done == self.total {
                    eprintln!();
                }
            }
        }
    }
}

/// Runs warmup and sampling for one or more chains of a [`Kernel`].
///
/// ```no_run
/// # use pyroxide::infer::*;
/// # use pyroxide::Var;
/// let potential = FnPotential::new(2, |z: &[Var]| (z[0] * z[0] + z[1] * z[1]) * 0.5);
/// let mcmc = MCMC::new(HmcKernel::nuts(potential), 500, 1000).num_chains(4);
/// let samples = mcmc.run(0);
/// samples.print_summary();
/// ```
///
/// To reuse an adapted sampler, keep the [`Checkpoint`]:
///
/// ```no_run
/// # use pyroxide::infer::*;
/// # use pyroxide::Var;
/// # let potential = FnPotential::new(2, |z: &[Var]| (z[0] * z[0] + z[1] * z[1]) * 0.5);
/// let mcmc = MCMC::new(HmcKernel::nuts(potential), 500, 1000).num_chains(4);
/// let (first, checkpoint) = mcmc.run_with_checkpoint(0);
/// let (more, _) = mcmc.resume(checkpoint); // 1000 more draws per chain, no new warmup
/// ```
pub struct MCMC<K: Kernel> {
    /// The transition kernel, shared by all chains.
    pub kernel: K,
    /// Warmup (adaptation) iterations per chain; these draws are discarded
    /// unless [`collect_warmup`](Self::collect_warmup) is set.
    pub num_warmup: usize,
    /// Post-warmup iterations per chain (the number of draws kept is
    /// `num_samples / thinning`).
    pub num_samples: usize,
    /// Number of chains (default `1`); see [`num_chains`](Self::num_chains).
    pub num_chains: usize,
    /// How each chain's initial point is chosen.
    pub init: InitStrategy,
    /// Keep warmup draws in the output (they precede the post-warmup draws).
    pub collect_warmup: bool,
    /// Report progress on standard error.
    pub progress: bool,
    /// Run chains on separate threads (rayon). Sequential if false.
    pub parallel: bool,
    /// Keep every `thinning`-th draw (default `1`: keep all).
    pub thinning: usize,
}

impl<K: Kernel> MCMC<K> {
    /// Run `kernel` for `num_warmup` adaptation iterations followed by
    /// `num_samples` kept draws, on one chain, initialized with
    /// [`InitStrategy::Uniform`] of radius 2.
    pub fn new(kernel: K, num_warmup: usize, num_samples: usize) -> Self {
        MCMC {
            kernel,
            num_warmup,
            num_samples,
            num_chains: 1,
            init: InitStrategy::default(),
            collect_warmup: false,
            progress: false,
            parallel: true,
            thinning: 1,
        }
    }
    /// Number of chains (default `1`). For ensemble kernels this is the number
    /// of walkers, rounded up to an even number; left at `1` it defaults to
    /// `max(4, 2 * dim)`.
    pub fn num_chains(mut self, n: usize) -> Self {
        self.num_chains = n;
        self
    }
    /// How to choose each chain's initial point.
    pub fn init_strategy(mut self, s: InitStrategy) -> Self {
        self.init = s;
        self
    }
    /// Convenience for [`InitStrategy::Value`].
    pub fn init_to_value(mut self, values: HashMap<String, Vec<f64>>) -> Self {
        self.init = InitStrategy::Value(values);
        self
    }
    /// Keep warmup draws in the output (default `false`).
    pub fn collect_warmup(mut self, b: bool) -> Self {
        self.collect_warmup = b;
        self
    }
    /// Report progress on standard error (default `false`): a live
    /// single-line bar with iteration rate, divergence count and time left
    /// when standard error is a terminal, otherwise one line per chain and
    /// phase.
    pub fn progress(mut self, b: bool) -> Self {
        self.progress = b;
        self
    }
    /// Run chains in parallel with rayon (default `true`). Results are identical
    /// either way: each chain has its own seeded RNG.
    pub fn parallel(mut self, b: bool) -> Self {
        self.parallel = b;
        self
    }
    /// Keep every `n`-th draw of each phase (default `1`). The chain still
    /// runs `num_samples` post-warmup iterations and returns
    /// `num_samples / n` of them, as in numpyro.
    pub fn thinning(mut self, n: usize) -> Self {
        assert!(n >= 1, "thinning must be at least 1");
        self.thinning = n;
        self
    }

    /// Find an initial point with finite potential energy (retrying random
    /// initializations as numpyro does).
    fn initial_position(&self, rng: &mut ChainRng) -> Vec<f64> {
        let p = self.kernel.potential();
        let d = p.dim();
        let radius = match &self.init {
            InitStrategy::Uniform { radius } => *radius,
            _ => 2.0,
        };
        let mut grad = vec![0.0; d];
        for attempt in 0..100 {
            let uniform: Vec<f64> = (0..d).map(|_| rng.random_range(-radius..radius)).collect();
            let z = match &self.init {
                InitStrategy::Uniform { .. } => uniform,
                InitStrategy::Value(values) => p.unconstrain(values, &uniform),
                InitStrategy::Unconstrained(z) => z.clone(),
            };
            let u = if d == 0 {
                0.0
            } else {
                p.value_and_grad(&z, &mut grad)
            };
            if u.is_finite() && grad.iter().all(|g| g.is_finite()) {
                return z;
            }
            if matches!(self.init, InitStrategy::Unconstrained(_)) {
                panic!("initial point has non-finite potential energy or gradient");
            }
            if attempt == 99 {
                panic!("could not find a valid initial point after 100 attempts; check the model for numerical problems or supply init values");
            }
        }
        unreachable!()
    }

    /// Initialize every chain: positions, kernel states and generators.
    fn start(&self, seed: u64) -> Checkpoint<K> {
        let master = ChainRng::seed_from_u64(seed);
        let (walkers, mut rngs) = if self.kernel.is_ensemble() {
            let d = self.kernel.potential().dim();
            let mut walkers = if self.num_chains > 1 {
                self.num_chains
            } else {
                (2 * d).max(4)
            };
            if walkers % 2 == 1 {
                walkers += 1;
            }
            (walkers, vec![master])
        } else {
            let rngs = (0..self.num_chains)
                .scan(master, |r, _| {
                    let mine = r.clone();
                    r.long_jump();
                    Some(mine)
                })
                .collect();
            (1, rngs)
        };
        let init = |rng: &mut ChainRng| {
            let mut zs: Vec<Vec<f64>> = (0..walkers).map(|_| self.initial_position(rng)).collect();
            if walkers == 1 {
                self.kernel.init(zs.pop().unwrap(), self.num_warmup, rng)
            } else {
                self.kernel.init_ensemble(zs, self.num_warmup, rng)
            }
        };
        let states = self.each_chain(rngs.iter_mut().collect(), |_, rng| init(rng));
        Checkpoint {
            states,
            iterations: 0,
            rngs,
            walkers,
            seed,
        }
    }

    /// Apply `f` to every chain, in parallel if enabled, in chain order.
    fn each_chain<T: Send, R: Send>(&self, items: Vec<T>, f: impl Fn(usize, T) -> R + Sync) -> Vec<R> {
        /// Tells the potential a chain is done, also when the chain panics.
        struct Attached<'a>(&'a dyn Potential, usize);
        impl Drop for Attached<'_> {
            fn drop(&mut self) {
                self.0.chain_finished(self.1);
            }
        }
        let p = self.kernel.potential();
        let coordinated = p.coordinates_chains() && !self.kernel.is_ensemble();
        let run = |(c, item): (usize, T)| {
            let _attached = coordinated.then(|| {
                p.chain_started(c);
                Attached(p, c)
            });
            f(c, item)
        };
        let n = items.len();
        let items: Vec<_> = items.into_iter().enumerate().collect();
        if !self.parallel || n < 2 {
            items.into_iter().map(run).collect()
        } else if coordinated {
            // Chains block on one another, so each needs its own thread.
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .expect("could not start one thread per chain")
                .install(|| items.into_par_iter().with_max_len(1).map(run).collect())
        } else {
            items.into_par_iter().map(run).collect()
        }
    }

    /// Whether the draw produced by (0-based) iteration `it` is kept.
    fn keeps(&self, it: usize) -> bool {
        if it < self.num_warmup {
            self.collect_warmup && (it + 1).is_multiple_of(self.thinning)
        } else {
            (it - self.num_warmup + 1).is_multiple_of(self.thinning)
        }
    }

    /// Advance one chain (or one ensemble of `walkers` walkers) by `n`
    /// iterations starting at iteration `first`; one output per walker.
    fn run_chain(
        &self,
        chain: usize,
        state: &mut K::State,
        rng: &mut ChainRng,
        walkers: usize,
        first: usize,
        n: usize,
        collect: bool,
        progress: &Progress,
    ) -> Vec<ChainOutput> {
        let d = K::position_of(state, 0).len();
        let names = self.kernel.stat_names();
        let stat = |name: &str| names.iter().position(|s| *s == name);
        let diverging = stat("diverging");
        let kept = if collect {
            (first..first + n).filter(|it| self.keeps(*it)).count()
        } else {
            0
        };
        let mut positions: Vec<Vec<f64>> = (0..walkers).map(|_| Vec::with_capacity(kept * d)).collect();
        let mut stats = vec![Vec::with_capacity(kept); names.len()];
        let mut buf = vec![0.0; names.len()];
        let start = Instant::now();
        for it in first..first + n {
            self.kernel.step(state, rng);
            let keep = collect && self.keeps(it);
            if keep || progress.live {
                self.kernel.stats(state, &mut buf);
            }
            if keep {
                for (w, pos) in positions.iter_mut().enumerate() {
                    pos.extend_from_slice(K::position_of(state, w));
                }
                for (s, v) in stats.iter_mut().zip(&buf) {
                    s.push(*v);
                }
            }
            progress.tick(diverging.is_some_and(|i| buf[i] > 0.5));
            if progress.enabled && !progress.live && (it + 1 == self.num_warmup || it + 1 == first + n) {
                let phase = if it + 1 == self.num_warmup {
                    "warmup"
                } else {
                    "sample"
                };
                self.kernel.stats(state, &mut buf);
                let ap = stat("mean_accept_prob").map(|i| buf[i]).unwrap_or(f64::NAN);
                let ss = stat("step_size").map(|i| buf[i]).unwrap_or(f64::NAN);
                eprintln!(
                    "chain {chain}: {phase} done ({} it, {:.2}s) mean accept prob {ap:.3}, step size {ss:.3e}",
                    it + 1,
                    start.elapsed().as_secs_f64()
                );
            }
        }
        positions
            .into_iter()
            .map(|p| ChainOutput {
                positions: p,
                stats: stats.clone(),
                dim: d,
                draws: kept,
            })
            .collect()
    }

    /// Advance every chain of `ckpt` by `n` iterations.
    fn advance(&self, ckpt: &mut Checkpoint<K>, n: usize, collect: bool) -> Vec<ChainOutput> {
        let (first, walkers) = (ckpt.iterations, ckpt.walkers);
        let warmup_left = self.num_warmup.saturating_sub(first).min(n);
        let progress = Progress::new(self.progress, ckpt.states.len(), n, warmup_left);
        let chains: Vec<_> = ckpt.states.iter_mut().zip(ckpt.rngs.iter_mut()).collect();
        let outputs = self.each_chain(chains, |c, (state, rng)| {
            self.run_chain(c, state, rng, walkers, first, n, collect, &progress)
        });
        ckpt.iterations += n;
        outputs.into_iter().flatten().collect()
    }

    /// Run all chains and return postprocessed samples.
    ///
    /// For ensemble kernels (`Kernel::is_ensemble`), `num_chains` is the number
    /// of walkers (rounded up to an even number; default `max(4, 2 * dim)` when
    /// left at 1) and every walker is reported as a chain.
    pub fn run(&self, seed: u64) -> Samples {
        self.run_with_checkpoint(seed).0
    }

    /// [`run`](Self::run), also returning the final state of every chain so
    /// that sampling can be continued with [`resume`](Self::resume).
    pub fn run_with_checkpoint(&self, seed: u64) -> (Samples, Checkpoint<K>) {
        let mut ckpt = self.start(seed);
        let outputs = self.advance(&mut ckpt, self.num_warmup + self.num_samples, true);
        (self.assemble(outputs, seed), ckpt)
    }

    /// Run only the warmup phase and return the adapted chains (numpyro's
    /// `MCMC.warmup`). Warmup draws are discarded. Follow with
    /// [`resume`](Self::resume), possibly several times or from clones of the
    /// checkpoint.
    pub fn warmup(&self, seed: u64) -> Checkpoint<K> {
        let mut ckpt = self.start(seed);
        self.advance(&mut ckpt, self.num_warmup, false);
        ckpt
    }

    /// Continue the chains of `checkpoint` for `num_samples` more iterations
    /// without re-initializing or re-adapting, and return the new draws with
    /// the updated checkpoint. The checkpoint must come from this kernel with
    /// the same number of warmup iterations.
    pub fn resume(&self, mut checkpoint: Checkpoint<K>) -> (Samples, Checkpoint<K>) {
        let seed = checkpoint.seed.wrapping_add(checkpoint.iterations as u64);
        let outputs = self.advance(&mut checkpoint, self.num_samples, true);
        (self.assemble(outputs, seed), checkpoint)
    }

    fn assemble(&self, outputs: Vec<ChainOutput>, seed: u64) -> Samples {
        let p = self.kernel.potential();
        // generator for potentials whose postprocessing draws discrete sites
        let mut post_rng = ChainRng::seed_from_u64(seed ^ 0x5DEE_CE66_D1CE_5EED);
        let names = self.kernel.stat_names();
        let draws = outputs[0].draws;
        let chains = outputs.len();
        let d = outputs[0].dim;
        // discover site names/lengths from the first draw
        let first = if draws > 0 && d > 0 {
            p.postprocess(&outputs[0].positions[..d])
        } else if draws > 0 {
            p.postprocess(&[])
        } else {
            vec![]
        };
        let mut sites: Vec<(String, Array)> = first
            .iter()
            .map(|(n, v)| (n.clone(), Array::new(chains, draws, v.len())))
            .collect();
        for (c, out) in outputs.iter().enumerate() {
            for dr in 0..draws {
                let z = &out.positions[dr * d..(dr + 1) * d];
                let values = p.postprocess_rng(z, &mut post_rng);
                for ((_, arr), (_, v)) in sites.iter_mut().zip(values.iter()) {
                    arr.draw_mut(c, dr).copy_from_slice(v);
                }
            }
        }
        let mut extras: Vec<(String, Array)> = names
            .iter()
            .map(|n| (n.to_string(), Array::new(chains, draws, 1)))
            .collect();
        for (c, out) in outputs.iter().enumerate() {
            for (k, (_, arr)) in extras.iter_mut().enumerate() {
                for dr in 0..draws {
                    arr.draw_mut(c, dr)[0] = out.stats[k][dr];
                }
            }
        }
        Samples {
            sites,
            extras,
            num_chains: chains,
            num_samples: draws,
        }
    }
}

struct ChainOutput {
    positions: Vec<f64>,
    stats: Vec<Vec<f64>>,
    dim: usize,
    draws: usize,
}
