//! Evaluate many chains in one potential call.

use std::cell::Cell;
use std::collections::HashMap;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};

use rand::RngCore;

use super::potential::Potential;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// The `(Batched id, slot)` the current thread is attached to.
    static SLOT: Cell<(u64, usize)> = const { Cell::new((0, 0)) };
}

/// Gathers the gradient requests of concurrently running chains and answers
/// them with one call to [`Potential::value_and_grad_batch`].
///
/// A device evaluates 16 positions in little more time than one, but chains
/// that each launch their own evaluation queue behind one another. `Batched`
/// turns the [`MCMC`](super::MCMC) driver's chains into a batch without
/// changing the kernel: every chain runs on its own thread, a gradient request
/// blocks until all running chains have made one, and a single batched call
/// serves them all.
///
/// Chains do not have to take the same path. A NUTS chain that finishes a
/// short tree starts its next transition while another is still deep in a long
/// one, so transitions do not wait for the deepest tree of the batch, as they
/// do when the whole sampler is vectorized. The run as a whole still lasts as
/// long as the chain that needs the most gradients.
///
/// Batches always have `width` rows (idle rows repeat an old position), so the
/// shapes the device sees, and therefore rounding, do not depend on thread
/// timing and runs are reproducible.
///
/// Worth using only if the inner potential has a real batched evaluation and
/// an evaluation costs much more than a thread wake-up (tens of microseconds).
///
/// ```
/// use pyroxide::ad::Var;
/// use pyroxide::prelude::*;
///
/// let normal = FnPotential::new(2, |z: &[Var]| (z[0] * z[0] + z[1] * z[1]) * 0.5);
/// let kernel = HmcKernel::nuts(Batched::new(normal, 4));
/// let samples = MCMC::new(kernel, 300, 300).num_chains(4).progress(false).run(0);
/// assert!(samples.get("z").mean()[0].abs() < 0.3);
/// ```
pub struct Batched<P> {
    inner: P,
    id: u64,
    width: usize,
    state: Mutex<Round>,
    ready: Condvar,
    evaluations: AtomicU64,
    requests: AtomicU64,
}

struct Round {
    attached: usize,
    pending: usize,
    want_grad: bool,
    generation: u64,
    poisoned: bool,
    z: Vec<f64>,
    values: Vec<f64>,
    grads: Vec<f64>,
}

impl<P: Potential> Batched<P> {
    /// Batch the requests of up to `width` chains; use the number of chains.
    pub fn new(inner: P, width: usize) -> Self {
        assert!(width > 0, "Batched: width must be positive");
        let d = inner.dim();
        Batched {
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            width,
            state: Mutex::new(Round {
                attached: 0,
                pending: 0,
                want_grad: false,
                generation: 0,
                poisoned: false,
                z: vec![0.0; width * d],
                values: vec![0.0; width],
                grads: vec![0.0; width * d],
            }),
            ready: Condvar::new(),
            evaluations: AtomicU64::new(0),
            requests: AtomicU64::new(0),
            inner,
        }
    }

    /// The wrapped potential.
    pub fn inner(&self) -> &P {
        &self.inner
    }

    /// Batched calls made so far.
    pub fn num_evaluations(&self) -> u64 {
        self.evaluations.load(Ordering::Relaxed)
    }

    /// Single-chain requests served by those calls. Divided by
    /// `width * num_evaluations` this is the fraction of useful rows.
    pub fn num_requests(&self) -> u64 {
        self.requests.load(Ordering::Relaxed)
    }

    fn lock(&self) -> MutexGuard<'_, Round> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Serve the current round. On a panic in the potential the round is
    /// poisoned so that waiting chains fail too and do not wait forever.
    fn evaluate(&self, r: &mut Round) -> std::thread::Result<()> {
        self.evaluations.fetch_add(1, Ordering::Relaxed);
        self.requests.fetch_add(r.pending as u64, Ordering::Relaxed);
        let result = catch_unwind(AssertUnwindSafe(|| {
            if r.want_grad {
                self.inner.value_and_grad_batch(&r.z, &mut r.values, &mut r.grads);
            } else {
                self.inner.value_batch(&r.z, &mut r.values);
            }
        }));
        r.poisoned |= result.is_err();
        r.pending = 0;
        r.want_grad = false;
        r.generation += 1;
        self.ready.notify_all();
        result
    }

    /// Submit a request from an attached chain and wait for its round.
    fn request(&self, slot: usize, z: &[f64], grad: Option<&mut [f64]>) -> f64 {
        let d = z.len();
        let mut r = self.lock();
        assert!(!r.poisoned, "Batched: the potential panicked in another chain");
        r.z[slot * d..(slot + 1) * d].copy_from_slice(z);
        r.pending += 1;
        r.want_grad |= grad.is_some();
        if r.pending == r.attached {
            if let Err(e) = self.evaluate(&mut r) {
                drop(r);
                resume_unwind(e);
            }
        } else {
            let generation = r.generation;
            while r.generation == generation {
                r = self.ready.wait(r).unwrap_or_else(|e| e.into_inner());
            }
            assert!(!r.poisoned, "Batched: the potential panicked in another chain");
        }
        if let Some(g) = grad {
            g.copy_from_slice(&r.grads[slot * d..(slot + 1) * d]);
        }
        r.values[slot]
    }

    fn slot(&self) -> Option<usize> {
        let (id, slot) = SLOT.get();
        (id == self.id).then_some(slot)
    }
}

impl<P: Potential> Potential for Batched<P> {
    fn dim(&self) -> usize {
        self.inner.dim()
    }
    fn value(&self, z: &[f64]) -> f64 {
        match self.slot() {
            Some(s) => self.request(s, z, None),
            None => self.inner.value(z),
        }
    }
    fn value_and_grad(&self, z: &[f64], grad: &mut [f64]) -> f64 {
        match self.slot() {
            Some(s) => self.request(s, z, Some(grad)),
            None => self.inner.value_and_grad(z, grad),
        }
    }
    fn value_batch(&self, z: &[f64], values: &mut [f64]) {
        self.inner.value_batch(z, values);
    }
    fn value_and_grad_batch(&self, z: &[f64], values: &mut [f64], grads: &mut [f64]) {
        self.inner.value_and_grad_batch(z, values, grads);
    }
    fn coordinates_chains(&self) -> bool {
        true
    }
    fn chain_started(&self, chain: usize) {
        assert!(
            chain < self.width,
            "Batched: width is {} but the driver runs more chains",
            self.width
        );
        SLOT.set((self.id, chain));
        self.lock().attached += 1;
    }
    fn chain_finished(&self, _chain: usize) {
        SLOT.set((0, 0));
        let mut r = self.lock();
        r.attached -= 1;
        // The others may have been waiting only for this chain.
        if r.pending > 0 && r.pending == r.attached {
            // A panic is recorded in the round and raised by its waiters.
            let _ = self.evaluate(&mut r);
        }
    }
    fn postprocess(&self, z: &[f64]) -> Vec<(String, Vec<f64>)> {
        self.inner.postprocess(z)
    }
    fn postprocess_rng(&self, z: &[f64], rng: &mut dyn RngCore) -> Vec<(String, Vec<f64>)> {
        self.inner.postprocess_rng(z, rng)
    }
    fn unconstrain(&self, values: &HashMap<String, Vec<f64>>, default: &[f64]) -> Vec<f64> {
        self.inner.unconstrain(values, default)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ad::{Real, Var};
    use crate::infer::{FnPotential, HmcKernel, MCMC};

    fn funnel(z: &[Var]) -> Var {
        // Trees of very different depth across chains.
        let v = z[0];
        v * v / 18.0 + (z[1] * z[1]) * (-v).exp() * 0.5 + v * 0.5
    }

    #[test]
    fn batched_chains_equal_unbatched_chains() {
        let run = |chains: usize, batched: bool| {
            let p = FnPotential::new(2, funnel);
            if batched {
                let b = Batched::new(p, chains);
                let s = MCMC::new(HmcKernel::nuts(&b), 200, 200)
                    .num_chains(chains)
                    .collect_warmup(true)
                    .progress(false)
                    .run(3);
                assert!(b.num_requests() <= chains as u64 * b.num_evaluations());
                if chains > 1 {
                    // Transitions in lockstep would each cost the deepest tree.
                    let steps = s.extra("num_steps");
                    let deepest = |d| (0..chains).map(|c| steps.draw(c, d)[0]).fold(0.0, f64::max);
                    let lockstep: f64 = (0..steps.draws).map(deepest).sum();
                    assert!((b.num_evaluations() as f64) < 0.9 * lockstep);
                }
                s
            } else {
                MCMC::new(HmcKernel::nuts(p), 200, 200)
                    .num_chains(chains)
                    .collect_warmup(true)
                    .progress(false)
                    .run(3)
            }
        };
        // More chains than cores: every chain still needs its own thread.
        for chains in [1, 3, 40] {
            assert_eq!(run(chains, true).get("z"), run(chains, false).get("z"));
        }
    }

    struct Bomb;
    impl Potential for Bomb {
        fn dim(&self) -> usize {
            1
        }
        fn value(&self, z: &[f64]) -> f64 {
            0.5 * z[0] * z[0]
        }
        fn value_and_grad(&self, z: &[f64], g: &mut [f64]) -> f64 {
            thread_local!(static N: Cell<u32> = const { Cell::new(0) });
            N.set(N.get() + 1);
            assert!(N.get() < 200, "boom");
            g[0] = z[0];
            self.value(z)
        }
    }

    #[test]
    fn a_panic_reaches_the_caller_and_does_not_deadlock() {
        let r = catch_unwind(|| {
            MCMC::new(HmcKernel::nuts(Batched::new(Bomb, 4)), 500, 500)
                .num_chains(4)
                .progress(false)
                .run(0)
        });
        assert!(r.is_err());
    }
}
