//! A change-point model with a discrete latent variable that drives ordinary
//! control flow. NUTS sums the change point out exactly (one model execution
//! per candidate year); `DiscreteHmcGibbs` samples it instead.
//!
//!     cargo run --release --example changepoint

use pyroxide::prelude::*;

/// British coal-mining disasters per year, 1851-1962 (Jarrett 1979).
const DISASTERS: [f64; 112] = [
    4., 5., 4., 1., 0., 4., 3., 4., 0., 6., 3., 3., 4., 0., 2., 6., 3., 3., 5., 4., 5., 3., 1., 4., 4., 1.,
    5., 5., 3., 4., 2., 5., 2., 2., 3., 4., 2., 1., 3., 2., 2., 1., 1., 1., 1., 3., 0., 0., 1., 0., 1., 1.,
    0., 0., 3., 1., 0., 3., 2., 2., 0., 1., 1., 1., 0., 1., 0., 1., 0., 0., 0., 2., 1., 0., 0., 0., 1., 1.,
    0., 2., 3., 3., 1., 1., 2., 1., 1., 1., 1., 2., 4., 2., 0., 0., 0., 1., 4., 0., 0., 0., 1., 0., 0., 0.,
    0., 0., 1., 0., 0., 1., 0., 1.,
];

struct ChangePoint {
    counts: Vec<f64>,
}

impl Model for ChangePoint {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let n = self.counts.len();
        let early = h.sample("early_rate", Exponential::new(1.0));
        let late = h.sample("late_rate", Exponential::new(1.0));
        let uniform = vec![1.0 / n as f64; n];
        let tau = h.sample("tau", Categorical::new(&uniform[..])).value() as usize;
        // the discrete value is an ordinary integer: slice the data with it
        h.observe("early", Poisson::new(early).expand(tau), &self.counts[..tau]);
        h.observe("late", Poisson::new(late).expand(n - tau), &self.counts[tau..]);
    }
}

fn main() {
    let model = ChangePoint {
        counts: DISASTERS.to_vec(),
    };

    let t = std::time::Instant::now();
    let enumerated = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 1000, 1000)
        .num_chains(4)
        .run(0);
    println!("NUTS with the change point summed out ({:.2?})", t.elapsed());
    enumerated.print_summary();

    let t = std::time::Instant::now();
    let gibbs = MCMC::new(DiscreteHmcGibbs::nuts(&model), 1000, 1000)
        .num_chains(4)
        .run(0);
    println!("\nGibbs within NUTS ({:.2?})", t.elapsed());
    gibbs.print_summary();

    let year = |s: &Samples| 1851.0 + s.get("tau").scalar_mean();
    println!(
        "\nposterior mean change point: {:.1} (enumerated), {:.1} (Gibbs)",
        year(&enumerated),
        year(&gibbs)
    );
}
