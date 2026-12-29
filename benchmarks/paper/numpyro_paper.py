"""NumPyro side of the paper experiments (float64, CPU).

    python benchmarks/paper/numpyro_paper.py sbc --n 1000
    python benchmarks/paper/numpyro_paper.py lfo
    python benchmarks/paper/numpyro_paper.py sweep
    python benchmarks/paper/numpyro_paper.py ode
"""
import argparse
import json
import os
import time

import numpy as np

import jax
import jax.numpy as jnp
from jax import random
from jax.experimental.ode import odeint

import numpyro
import numpyro.distributions as dist
from numpyro.diagnostics import effective_sample_size
from numpyro.infer import MCMC, NUTS, init_to_value

numpyro.enable_x64()
numpyro.set_platform("cpu")
here = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(here, "data")
SIGMA = jnp.array([15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])


def ready(x):
    jax.block_until_ready(x)
    return x


def min_ess(samples):
    return min(float(np.min(effective_sample_size(np.asarray(v)[None]))) for v in samples.values())


# ----------------------------------------------------------------- SBC ---

def eight_schools(y):
    mu = numpyro.sample("mu", dist.Normal(0.0, 5.0))
    tau = numpyro.sample("tau", dist.HalfCauchy(5.0))
    eta = numpyro.sample("eta", dist.Normal(0.0, 1.0).expand([8]))
    numpyro.sample("y", dist.Normal(mu + tau * eta, SIGMA), obs=y)


def sbc(args):
    rows = np.loadtxt(os.path.join(data_dir, "sbc.csv"), delimiter=",")[: args.n]
    mu_true, Y = rows[:, 0], jnp.asarray(rows[:, 2:10])

    # (a) the obvious loop: one compiled sampler, data passed as an argument
    mcmc = MCMC(NUTS(eight_schools), num_warmup=1000, num_samples=1000, progress_bar=False, jit_model_args=True)
    t0 = time.perf_counter()
    mcmc.run(random.PRNGKey(0), Y[0])
    ready(mcmc.get_samples())
    first = time.perf_counter() - t0
    k = min(args.n, 100)
    t0 = time.perf_counter()
    for i in range(k):
        mcmc.run(random.PRNGKey(i), Y[i])
        ready(mcmc.get_samples())
    seq = (time.perf_counter() - t0) / k

    # (b) vmap the whole fit over datasets
    def fit(key, y):
        m = MCMC(NUTS(eight_schools), num_warmup=1000, num_samples=1000, progress_bar=False)
        m.run(key, y)
        return m.get_samples()["mu"]

    f = jax.jit(jax.vmap(fit))
    keys = random.split(random.PRNGKey(1), args.n)
    t0 = time.perf_counter()
    mu = np.asarray(ready(f(keys, Y)))
    vmap_s = time.perf_counter() - t0
    ranks = (mu[:, ::10] < mu_true[:, None]).sum(1)
    bins = np.bincount(np.minimum(ranks * 10 // 101, 9), minlength=10)
    e = args.n / 10
    print(json.dumps({
        "exp": "sbc", "lib": "numpyro", "fits": args.n, "first_fit_s": round(first, 3),
        "seq_ms_per_fit": round(seq * 1e3, 2), "vmap_wall_s": round(vmap_s, 2),
        "vmap_fits_per_s": round(args.n / vmap_s, 2), "rank_hist": bins.tolist(),
        "chi2_9": round(float(((bins - e) ** 2 / e).sum()), 2),
    }), flush=True)


# ----------------------------------------------------------------- LFO ---

def ar2(y, mask=None):
    coef = numpyro.sample("coef", dist.Normal(0.0, 1.0).expand([3]))
    sigma = numpyro.sample("sigma", dist.HalfNormal(1.0))
    mean = coef[0] + coef[1] * y[1:-1] + coef[2] * y[:-2]
    d = dist.Normal(mean, sigma)
    if mask is not None:
        d = d.mask(mask)
    numpyro.sample("y", d, obs=y[2:])


def lfo(args):
    y = np.loadtxt(os.path.join(data_dir, "ar2.csv"), delimiter=",")
    T = len(y)
    ts = range(50, T)

    def score(s, t):
        coef, sigma = np.asarray(s["coef"]), np.asarray(s["sigma"])
        m = coef[:, 0] + coef[:, 1] * y[t - 1] + coef[:, 2] * y[t - 2]
        lp = -0.5 * ((y[t] - m) / sigma) ** 2 - np.log(sigma) - 0.5 * np.log(2 * np.pi)
        return float(np.logaddexp.reduce(lp) - np.log(len(lp)))

    # (a) as written: each refit has a new data length, so XLA recompiles
    mcmc = MCMC(NUTS(ar2), num_warmup=1000, num_samples=1000, progress_bar=False, jit_model_args=True)
    t0 = time.perf_counter()
    elpd = 0.0
    for t in ts:
        mcmc.run(random.PRNGKey(t), jnp.asarray(y[:t]))
        elpd += score(ready(mcmc.get_samples()), t)
    naive_s = time.perf_counter() - t0

    # (b) expert workaround: pad every refit to full length and mask the tail
    mcmc = MCMC(NUTS(ar2), num_warmup=1000, num_samples=1000, progress_bar=False, jit_model_args=True)
    yj = jnp.asarray(y)
    idx = jnp.arange(2, T)
    t0 = time.perf_counter()
    elpd_masked = 0.0
    for t in ts:
        mcmc.run(random.PRNGKey(t), yj, idx < t)
        elpd_masked += score(ready(mcmc.get_samples()), t)
    masked_s = time.perf_counter() - t0
    print(json.dumps({
        "exp": "lfo", "lib": "numpyro", "fits": len(ts), "naive_s": round(naive_s, 2), "masked_s": round(masked_s, 2),
        "elpd": round(elpd, 3), "elpd_masked": round(elpd_masked, 3),
    }), flush=True)


# --------------------------------------------------------------- sweep ---

def logreg(X, y):
    coefs = numpyro.sample("coefs", dist.Normal(0.0, 1.0).expand([X.shape[1]]))
    numpyro.sample("obs", dist.Bernoulli(logits=X @ coefs), obs=y)


def sweep(args):
    X = np.loadtxt(os.path.join(data_dir, "sweep_X.csv"), delimiter=",")
    y = np.loadtxt(os.path.join(data_dir, "sweep_y.csv"), delimiter=",")
    for n in [10, 100, 1000, 10_000, 100_000]:
        Xn, yn = jnp.asarray(X[:n]), jnp.asarray(y[:n])
        reps = 1 if n >= 100_000 else 3
        first = None
        times, per_lf = [], []
        mcmc = MCMC(NUTS(logreg), num_warmup=500, num_samples=500, progress_bar=False, jit_model_args=True)
        for seed in range(reps + 1):
            t0 = time.perf_counter()
            # collect warm-up draws so that every leapfrog step is counted
            mcmc.warmup(random.PRNGKey(seed), Xn, yn, collect_warmup=True, extra_fields=("num_steps",))
            steps = int(ready(mcmc.get_extra_fields()["num_steps"]).sum())
            mcmc.run(random.PRNGKey(seed + 100), Xn, yn, extra_fields=("num_steps",))
            steps += int(ready(mcmc.get_extra_fields()["num_steps"]).sum())
            ready(mcmc.get_samples())
            secs = time.perf_counter() - t0
            if seed == 0:
                first = secs  # includes compilation
            else:
                times.append(secs)
                per_lf.append(secs / steps * 1e6)
        print(json.dumps({
            "exp": "sweep", "lib": "numpyro", "n": n, "d": X.shape[1], "first_s": round(first, 4),
            "time_s": round(float(np.median(times)), 4), "us_per_leapfrog": round(float(np.median(per_lf)), 3),
        }), flush=True)


# ----------------------------------------------------------------- ODE ---

def dz_dt(z, t, theta):
    u, v = z[0], z[1]
    return jnp.stack([(theta[0] - theta[1] * v) * u, (theta[3] * u - theta[2]) * v])


def predator_prey(n, hare=None, lynx=None):
    theta = numpyro.sample("theta", dist.LogNormal(jnp.array([0.0, -3.0, 0.0, -3.0]), 0.5))
    sigma = numpyro.sample("sigma", dist.LogNormal(-1.0, 1.0).expand([2]))
    z_init = numpyro.sample("z_init", dist.LogNormal(jnp.log(10.0), 1.0).expand([2]))
    z = odeint(dz_dt, z_init, jnp.arange(float(n)), theta, rtol=1e-6, atol=1e-5, mxstep=10000)
    numpyro.sample("hare", dist.LogNormal(jnp.log(z[:, 0]), sigma[0]), obs=hare)
    numpyro.sample("lynx", dist.LogNormal(jnp.log(z[:, 1]), sigma[1]), obs=lynx)


def ode(args):
    d = np.loadtxt(os.path.join(data_dir, "lynxhare.csv"), delimiter=",")
    hare, lynx = jnp.asarray(d[:, 1]), jnp.asarray(d[:, 2])
    init = init_to_value(values={
        "theta": jnp.array([1.0, np.exp(-3.0), 1.0, np.exp(-3.0)]),
        "sigma": jnp.full(2, np.exp(-1.0)), "z_init": jnp.array([10.0, 10.0]),
    })
    mcmc = MCMC(NUTS(predator_prey, init_strategy=init), num_warmup=1000, num_samples=1000, progress_bar=False)
    for seed in range(args.repeat):
        t0 = time.perf_counter()
        mcmc.warmup(random.PRNGKey(seed), d.shape[0], hare, lynx, collect_warmup=True, extra_fields=("num_steps",))
        steps = int(ready(mcmc.get_extra_fields()["num_steps"]).sum())
        mcmc.run(random.PRNGKey(seed + 100), d.shape[0], hare, lynx, extra_fields=("num_steps", "diverging"))
        s = ready(mcmc.get_samples())
        ex = mcmc.get_extra_fields()
        secs = time.perf_counter() - t0
        ess = min_ess(s)
        print(json.dumps({
            "exp": "ode", "lib": "numpyro", "seed": seed, "time_s": round(secs, 4), "includes_compile": seed == 0,
            "ess_min": round(ess, 1), "ess_min_per_s": round(ess / secs, 1),
            "leapfrogs": steps + int(ex["num_steps"].sum()), "divergences": int(ex["diverging"].sum()),
            "theta": [round(float(v), 5) for v in s["theta"].mean(0)],
            "sigma": [round(float(v), 5) for v in s["sigma"].mean(0)],
        }), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("exp", choices=["sbc", "lfo", "sweep", "ode"])
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--repeat", type=int, default=6)
    args = p.parse_args()
    {"sbc": sbc, "lfo": lfo, "sweep": sweep, "ode": ode}[args.exp](args)
