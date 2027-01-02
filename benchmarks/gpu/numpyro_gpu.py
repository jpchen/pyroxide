"""NumPyro side of the GPU comparison, and the data both sides read.

  python numpyro_gpu.py data
  JAX_PLATFORMS=mps python numpyro_gpu.py grad --model logreg --n 500000 --d 64
  JAX_PLATFORMS=mps python numpyro_gpu.py nuts --model logreg --n 500000 --d 64 --chains 4

Everything is single precision (Metal has no double). Prints one JSON line.
"""
import argparse, json, os, pathlib, time
import numpy as np

DATA = pathlib.Path(__file__).parent / "data"
SIZES = [(1000, 8), (10000, 8), (100000, 8), (100000, 64), (500000, 64), (100000, 256)]


def make_data():
    DATA.mkdir(exist_ok=True)
    for n, d in SIZES:
        rng = np.random.default_rng(n + d)
        x = rng.uniform(-1, 1, (n, d)).astype("<f4")
        eta = -0.3 + x @ (0.5 * np.sin(1.3 * np.arange(d)))
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype("<f4")
        x.tofile(DATA / f"logreg_{n}_{d}_x.bin")
        y.tofile(DATA / f"logreg_{n}_{d}_y.bin")
    for n in (200, 1000):
        rng = np.random.default_rng(n)
        x = np.linspace(0, 10, n).astype("<f4")
        y = (np.sin(x) + 0.3 * np.cos(3 * x) + 0.2 * rng.normal(size=n)).astype("<f4")
        x.tofile(DATA / f"gp_{n}_1_x.bin")
        y.tofile(DATA / f"gp_{n}_1_y.bin")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["data", "grad", "nuts"])
    p.add_argument("--model", default="logreg")
    p.add_argument("--n", type=int, default=100000)
    p.add_argument("--d", type=int, default=64)
    p.add_argument("--chains", type=int, default=1)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--samples", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.mode == "data":
        return make_data()

    import jax, jax.numpy as jnp
    import numpyro, numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS
    from numpyro.infer.util import initialize_model
    from numpyro.diagnostics import effective_sample_size

    d = a.d if a.model == "logreg" else 1
    x = np.fromfile(DATA / f"{a.model}_{a.n}_{d}_x.bin", "<f4")
    y = jnp.asarray(np.fromfile(DATA / f"{a.model}_{a.n}_{d}_y.bin", "<f4"))

    if a.model == "logreg":
        x = jnp.asarray(x.reshape(a.n, d))

        def model(x, y):
            alpha = numpyro.sample("alpha", dist.Normal(0, 2.5))
            beta = numpyro.sample("beta", dist.Normal(0, 1).expand([x.shape[1]]).to_event(1))
            numpyro.sample("y", dist.Bernoulli(logits=alpha + x @ beta), obs=y)
    else:
        x = jnp.asarray(x)

        def model(x, y):
            amp = numpyro.sample("amplitude", dist.LogNormal(0, 1))
            length = numpyro.sample("length", dist.LogNormal(0, 1))
            noise = numpyro.sample("noise", dist.HalfNormal(0.5))
            k = amp**2 * jnp.exp(-0.5 * (x[:, None] - x[None]) ** 2 / length**2)
            k = k + (noise**2 + 1e-4) * jnp.eye(x.shape[0])
            numpyro.sample("y", dist.MultivariateNormal(0.0, covariance_matrix=k), obs=y)

    out = dict(system="numpyro", backend=jax.default_backend(), model=a.model, n=a.n, d=d, mode=a.mode,
               async_dispatch=os.environ.get("JAX_MPS_ASYNC_DISPATCH", "0"))
    if a.mode == "grad":
        info = initialize_model(jax.random.PRNGKey(0), model, model_args=(x, y))
        vg = jax.jit(jax.value_and_grad(info.potential_fn))
        z = jax.tree.map(lambda v: jnp.full_like(v, 0.1), info.param_info.z)
        jax.block_until_ready(vg(z))
        ts, start = [], time.perf_counter()
        while len(ts) < 5 or (time.perf_counter() - start < 1 and len(ts) < 300):
            t = time.perf_counter()
            v, g = vg(z)
            jax.tree.map(np.asarray, (v, g))
            ts.append(time.perf_counter() - t)
        out.update(ms=1e3 * float(np.median(ts)), value=float(v))
    else:
        method = "vectorized" if a.chains > 1 else "sequential"
        kw = dict(num_warmup=a.warmup, num_samples=a.samples, num_chains=a.chains,
                  chain_method=method, progress_bar=False)
        m = MCMC(NUTS(model), **kw)
        def fit(seed):
            t = time.perf_counter()
            m.warmup(jax.random.PRNGKey(seed), x, y, collect_warmup=True, extra_fields=("num_steps",))
            w = np.asarray(m.get_extra_fields(group_by_chain=True)["num_steps"])
            m.run(m.post_warmup_state.rng_key, x, y, extra_fields=("num_steps",))
            s = np.asarray(m.get_extra_fields(group_by_chain=True)["num_steps"])
            draws = {k: np.asarray(v) for k, v in m.get_samples(group_by_chain=True).items()}
            return time.perf_counter() - t, np.concatenate([w, s], 1), draws
        # The first call compiles; time a second one that reuses the program.
        first, _, _ = fit(a.seed)
        secs, steps, draws = fit(a.seed)
        ess = min(float(np.min(effective_sample_size(v))) for v in draws.values())
        # Chains run in lockstep: a transition costs as much as its deepest tree.
        out.update(chains=a.chains, seconds=secs, first_seconds=first, leapfrogs=int(steps.sum()),
                   device_steps=int(steps.max(0).sum()), min_ess=ess,
                   means=[float(u) for k in sorted(draws) for u in np.ravel(draws[k].mean((0, 1)))][:4])
    print(json.dumps(out))


main()
