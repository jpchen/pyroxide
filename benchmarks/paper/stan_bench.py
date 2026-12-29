"""Stan (CmdStan via cmdstanpy) side of the paper experiments.

    python benchmarks/paper/stan_bench.py single --model eight_schools --repeat 5
    python benchmarks/paper/stan_bench.py sbc --n 1000
    python benchmarks/paper/stan_bench.py lfo
    python benchmarks/paper/stan_bench.py sweep
    python benchmarks/paper/stan_bench.py ode

Two times are reported for every fit. `time_s` is the wall clock of the
`sample()` call plus reading the draws back, which is what a user waits for.
`stan_s` is the warm-up + sampling time CmdStan itself reports, which excludes
process start-up, data parsing and reading the CSV output.
"""
import argparse
import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import cmdstanpy
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
here = os.path.dirname(os.path.abspath(__file__))
data_dir = os.path.join(here, "data")
META = {"lp__", "accept_stat__", "stepsize__", "treedepth__", "n_leapfrog__", "divergent__", "energy__"}


def compile_model(name, force=False):
    t0 = time.perf_counter()
    m = cmdstanpy.CmdStanModel(stan_file=os.path.join(here, "stan", name + ".stan"), force_compile=force)
    return m, time.perf_counter() - t0


def stan_elapsed(csv_file):
    with open(csv_file) as f:
        tail = f.read()[-600:]
    m = re.search(r"([\d.eE+-]+) seconds \(Total\)", tail)
    return float(m.group(1))


def fit(model, data, seed, warmup=1000, samples=1000, inits=None, save_warmup=False):
    t0 = time.perf_counter()
    f = model.sample(
        data=data, chains=1, seed=seed + 1, iter_warmup=warmup, iter_sampling=samples,
        show_progress=False, inits=inits, save_warmup=save_warmup,
    )
    draws = f.draws(inc_warmup=save_warmup)  # (draws, chains, columns)
    wall = time.perf_counter() - t0
    cols = f.column_names
    out = {c: draws[:, 0, i] for i, c in enumerate(cols)}
    return out, wall, stan_elapsed(f.csv_files[0])


def stats(out, n_keep):
    params = [c for c in out if c not in META]
    x = np.stack([out[c][-n_keep:] for c in params], axis=-1)[None]  # (1, draws, P)
    ess = np.asarray(effective_sample_size(x))
    rhat = np.asarray(split_gelman_rubin(x))
    return float(np.nanmin(ess)), float(np.nanmean(ess)), float(np.nanmax(rhat))


# ------------------------------------------------------------- datasets ---

def hier_data():
    groups, n_per = 50, 40
    seed = 12345

    def unif():
        nonlocal seed
        seed ^= (seed << 13) & 0xFFFFFFFFFFFFFFFF
        seed ^= seed >> 7
        seed ^= (seed << 17) & 0xFFFFFFFFFFFFFFFF
        return (seed >> 11) / float(1 << 53)

    xs, ys, gs = [], [], []
    for g in range(groups):
        a = 1.0 + 0.5 * np.sin(g * 0.7)
        b = -0.5 + 0.3 * np.cos(g * 1.3)
        for _ in range(n_per):
            xi = unif() * 4.0 - 2.0
            u1, u2 = max(unif(), 1e-12), unif()
            e = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
            xs.append(xi)
            ys.append(a + b * xi + 0.5 * e)
            gs.append(g + 1)
    return {"N": len(xs), "G": groups, "g": gs, "x": xs, "y": ys}


def single_data(name):
    if name == "eight_schools":
        return {"y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
                "sigma": [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]}
    if name == "baseball":
        return {"N": 18, "at_bats": [45] * 18,
                "hits": [18, 17, 16, 15, 14, 14, 13, 12, 11, 11, 10, 10, 10, 10, 10, 9, 8, 7]}
    if name == "logreg":
        X = np.loadtxt(os.path.join(here, "..", "data", "logreg_X.csv"), delimiter=",")
        y = np.loadtxt(os.path.join(here, "..", "data", "logreg_y.csv"), delimiter=",").astype(int)
        return {"N": X.shape[0], "D": X.shape[1], "X": X, "y": y}
    if name == "hier":
        return hier_data()
    return {}


# ---------------------------------------------------------- experiments ---

def single(args):
    model, compile_s = compile_model(args.model, force=args.force_compile)
    data = single_data(args.model)
    for rep in range(args.repeat):
        out, wall, stan_s = fit(model, data, args.seed + rep, args.warmup, args.samples, save_warmup=True)
        ess_min, ess_mean, rhat = stats(out, args.samples)
        print(json.dumps({
            "lib": "stan", "model": args.model, "algo": "nuts", "warmup": args.warmup, "samples": args.samples,
            "chains": 1, "seed": args.seed + rep, "time_s": round(wall, 4), "stan_s": stan_s,
            "compile_s": round(compile_s, 2), "ess_min": round(ess_min, 1), "ess_mean": round(ess_mean, 1),
            "ess_min_per_s": round(ess_min / stan_s, 1), "max_rhat": round(rhat, 4),
            "num_divergences": int(out["divergent__"][-args.samples:].sum()),
            "leapfrog_steps": int(out["n_leapfrog__"][-args.samples:].sum()),
            "leapfrog_steps_with_warmup": int(out["n_leapfrog__"].sum()),
            "mean_accept_prob": round(float(out["accept_stat__"][-args.samples:].mean()), 3),
        }), flush=True)


def sbc(args):
    rows = np.loadtxt(os.path.join(data_dir, "sbc.csv"), delimiter=",")[: args.n]
    model, _ = compile_model("eight_schools")
    sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]

    def one(i):
        out, wall, stan_s = fit(model, {"y": rows[i, 2:10].tolist(), "sigma": sigma}, i)
        rank = int((out["mu"][::10] < rows[i, 0]).sum())
        return rank, wall, stan_s, int(out["divergent__"].sum())

    k = min(args.n, 100)
    t0 = time.perf_counter()
    seq = [one(i) for i in range(k)]
    seq_wall = (time.perf_counter() - t0) / k
    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(one, range(args.n)))
    par_wall = time.perf_counter() - t0
    bins = np.bincount([min(r[0] * 10 // 101, 9) for r in res], minlength=10)
    e = args.n / 10
    print(json.dumps({
        "exp": "sbc", "lib": "stan", "fits": args.n, "threads": args.workers,
        "seq_ms_per_fit": round(seq_wall * 1e3, 2),
        "seq_stan_ms_per_fit": round(float(np.mean([r[2] for r in seq])) * 1e3, 2),
        "par_wall_s": round(par_wall, 2), "par_fits_per_s": round(args.n / par_wall, 1),
        "rank_hist": bins.tolist(), "chi2_9": round(float(((bins - e) ** 2 / e).sum()), 2),
        "divergences": int(sum(r[3] for r in res)),
    }), flush=True)


def lfo(args):
    y = np.loadtxt(os.path.join(data_dir, "ar2.csv"), delimiter=",")
    model, _ = compile_model("ar2")

    def one(t):
        out, wall, stan_s = fit(model, {"T": t, "y": y[:t].tolist()}, t)
        m = out["coef[1]"] + out["coef[2]"] * y[t - 1] + out["coef[3]"] * y[t - 2]
        s = out["sigma"]
        lp = -0.5 * ((y[t] - m) / s) ** 2 - np.log(s) - 0.5 * np.log(2 * np.pi)
        return float(np.logaddexp.reduce(lp) - np.log(len(lp))), stan_s

    ts = range(50, len(y))
    t0 = time.perf_counter()
    seq = [one(t) for t in ts]
    seq_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(one, ts))
    par_s = time.perf_counter() - t0
    print(json.dumps({
        "exp": "lfo", "lib": "stan", "fits": len(seq), "seq_s": round(seq_s, 2),
        "seq_stan_s": round(sum(r[1] for r in seq), 2), "par_s": round(par_s, 2), "threads": args.workers,
        "elpd": round(sum(r[0] for r in seq), 3),
    }), flush=True)


def sweep(args):
    X = np.loadtxt(os.path.join(data_dir, "sweep_X.csv"), delimiter=",")
    y = np.loadtxt(os.path.join(data_dir, "sweep_y.csv"), delimiter=",").astype(int)
    model, _ = compile_model("logreg")
    for n in [10, 100, 1000, 10_000, 100_000]:
        data = {"N": n, "D": X.shape[1], "X": X[:n], "y": y[:n]}
        reps = 1 if n >= 100_000 else 3
        walls, stans, per_lf = [], [], []
        for seed in range(reps):
            out, wall, stan_s = fit(model, data, seed, 500, 500, save_warmup=True)
            walls.append(wall)
            stans.append(stan_s)
            per_lf.append(stan_s / out["n_leapfrog__"].sum() * 1e6)
        print(json.dumps({
            "exp": "sweep", "lib": "stan", "n": n, "d": X.shape[1], "time_s": round(float(np.median(walls)), 4),
            "stan_s": round(float(np.median(stans)), 4), "us_per_leapfrog": round(float(np.median(per_lf)), 3),
        }), flush=True)


def ode(args):
    d = np.loadtxt(os.path.join(data_dir, "lynxhare.csv"), delimiter=",")
    n = d.shape[0]
    model, compile_s = compile_model("lv")
    data = {"N": n, "hare": d[:, 1].tolist(), "lynx": d[:, 2].tolist(), "ts": list(range(1, n))}
    inits = {"theta": [1.0, np.exp(-3.0), 1.0, np.exp(-3.0)], "sigma": [np.exp(-1.0)] * 2, "z_init": [10.0, 10.0]}
    for seed in range(5):
        out, wall, stan_s = fit(model, data, seed, inits=inits, save_warmup=True)
        ess_min, _, _ = stats(out, 1000)
        print(json.dumps({
            "exp": "ode", "lib": "stan", "seed": seed, "time_s": round(wall, 4), "stan_s": stan_s,
            "compile_s": round(compile_s, 2), "ess_min": round(ess_min, 1),
            "ess_min_per_s": round(ess_min / stan_s, 1), "leapfrogs": int(out["n_leapfrog__"].sum()),
            "divergences": int(out["divergent__"][-1000:].sum()),
            "theta": [round(float(out[f"theta[{i}]"][-1000:].mean()), 5) for i in range(1, 5)],
            "sigma": [round(float(out[f"sigma[{i}]"][-1000:].mean()), 5) for i in range(1, 3)],
        }), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("exp", choices=["single", "sbc", "lfo", "sweep", "ode"])
    p.add_argument("--model", default="eight_schools")
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--samples", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--n", type=int, default=1000)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--force-compile", action="store_true")
    args = p.parse_args()
    {"single": single, "sbc": sbc, "lfo": lfo, "sweep": sweep, "ode": ode}[args.exp](args)
