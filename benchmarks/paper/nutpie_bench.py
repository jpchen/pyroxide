"""nutpie (nuts-rs driving a Stan model through BridgeStan) on the same models.

    python benchmarks/paper/nutpie_bench.py single --repeat 5
    python benchmarks/paper/nutpie_bench.py sbc --n 1000

nutpie keeps the sampler in-process, so it has none of CmdStan's per-fit process
and file overhead. Its warm-up is its own (gradient-based mass-matrix
adaptation), not Stan's windowed scheme, so leapfrog counts differ.
"""
import argparse
import json
import os
import time
import warnings

import numpy as np

import nutpie
from numpyro.diagnostics import effective_sample_size, split_gelman_rubin

from stan_bench import data_dir, here, single_data

warnings.filterwarnings("ignore")
MODELS = ["gauss", "eight_schools", "funnel", "baseball", "logreg", "hier"]


def compile_model(name):
    t0 = time.perf_counter()
    m = nutpie.compile_stan_model(filename=os.path.join(here, "stan", name + ".stan"))
    return m, time.perf_counter() - t0


def to_numpy(group, name):
    v = group[name]
    return np.asarray(v.values if hasattr(v, "values") else v)


def fit(compiled, seed):
    t0 = time.perf_counter()
    tr = nutpie.sample(compiled, draws=1000, tune=1000, chains=1, cores=1, seed=seed + 1, progress_bar=False)
    wall = time.perf_counter() - t0
    post, stats = tr["posterior"], tr["sample_stats"]
    names = [k for k in post.data_vars] if hasattr(post, "data_vars") else list(post.keys())
    draws = {k: to_numpy(post, k) for k in names}  # (chain, draw, ...)
    return draws, stats, wall


def single(args):
    for name in MODELS:
        compiled, compile_s = compile_model(name)
        data = single_data(name)
        if data:
            compiled = compiled.with_data(**data)
        fit(compiled, 999)  # first call pays one-off set-up
        for rep in range(args.repeat):
            draws, stats, wall = fit(compiled, rep)
            x = np.concatenate([v.reshape(v.shape[0], v.shape[1], -1) for v in draws.values()], axis=-1)
            ess = np.asarray(effective_sample_size(x))
            print(json.dumps({
                "lib": "nutpie", "model": name, "algo": "nuts", "seed": rep, "time_s": round(wall, 4),
                "compile_s": round(compile_s, 2), "ess_min": round(float(np.nanmin(ess)), 1),
                "ess_min_per_s": round(float(np.nanmin(ess)) / wall, 1),
                "max_rhat": round(float(np.nanmax(np.asarray(split_gelman_rubin(x)))), 4),
                "num_divergences": int(to_numpy(stats, "diverging").sum()),
                "leapfrog_steps": int(to_numpy(stats, "n_steps").sum()),
            }), flush=True)


def sbc(args):
    rows = np.loadtxt(os.path.join(data_dir, "sbc.csv"), delimiter=",")[: args.n]
    compiled, _ = compile_model("eight_schools")
    sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]
    ranks = []
    t0 = time.perf_counter()
    for i in range(args.n):
        draws, _, _ = fit(compiled.with_data(y=rows[i, 2:10].tolist(), sigma=sigma), i)
        ranks.append(int((draws["mu"][0, ::10] < rows[i, 0]).sum()))
    wall = time.perf_counter() - t0
    bins = np.bincount([min(r * 10 // 101, 9) for r in ranks], minlength=10)
    e = args.n / 10
    print(json.dumps({
        "exp": "sbc", "lib": "nutpie", "fits": args.n, "seq_ms_per_fit": round(wall / args.n * 1e3, 2),
        "rank_hist": bins.tolist(), "chi2_9": round(float(((bins - e) ** 2 / e).sum()), 2),
    }), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("exp", choices=["single", "sbc"])
    p.add_argument("--repeat", type=int, default=5)
    p.add_argument("--n", type=int, default=1000)
    args = p.parse_args()
    {"single": single, "sbc": sbc}[args.exp](args)
