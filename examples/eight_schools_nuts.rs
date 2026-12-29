//! Eight schools under NUTS and nothing else: the cold-start benchmark
//! (`benchmarks/paper/coldstart.py`) times this binary from process start to
//! the printed summary.

use pyroxide::prelude::*;

struct EightSchools {
    y: Vec<f64>,
    sigma: Vec<f64>,
}

impl Model for EightSchools {
    fn run<R: Real, H: Handler<R>>(&self, h: &mut H) {
        let mu = h.sample("mu", Normal::new(0.0, 5.0));
        let tau = h.sample("tau", HalfCauchy::new(5.0));
        let eta = h.sample_vec("eta", Normal::new(0.0, 1.0).expand(8));
        let theta: Vec<R> = eta.iter().map(|e| mu + tau * *e).collect();
        h.observe("y", Normal::new(&theta, &self.sigma), &self.y);
    }
}

fn main() {
    let model = EightSchools {
        y: vec![28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
        sigma: vec![15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0],
    };
    let samples = MCMC::new(HmcKernel::nuts(ModelPotential::new(&model)), 1000, 1000).run(0);
    samples.print_summary();
}
