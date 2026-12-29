"""Time from process start to a printed posterior summary, and the cost of
(re)building a model, for each system.

    python benchmarks/paper/coldstart.py
"""
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.abspath(os.path.join(here, "..", ".."))


def wall(cmd, reps, env=None, cwd=None):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, cwd=cwd)
        ts.append(time.perf_counter() - t0)
    return round(statistics.median(ts), 4)


def emit(system, what, seconds):
    print(json.dumps({"exp": "cold", "system": system, "what": what, "seconds": seconds}), flush=True)


# ---- run: process start to summary -----------------------------------------
subprocess.run(["cargo", "build", "--release", "--example", "eight_schools_nuts"], cwd=root, check=True,
               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
emit("pyroxide", "run", wall([os.path.join(root, "target/release/examples/eight_schools_nuts")], 20))
emit("numpyro", "run", wall([sys.executable, os.path.join(here, "cold_numpyro.py")], 5))
wall([sys.executable, os.path.join(here, "cold_stan.py")], 1)  # make sure the Stan model is compiled
emit("stan (cmdstanpy)", "run", wall([sys.executable, os.path.join(here, "cold_stan.py")], 5))
with tempfile.TemporaryDirectory() as tmp:
    data = os.path.join(tmp, "d.json")
    with open(data, "w") as f:
        json.dump({"y": [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
                   "sigma": [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0]}, f)
    exe = os.path.join(here, "stan", "eight_schools")
    emit("stan (binary)", "run", wall([exe, "sample", "data", f"file={data}", "output", f"file={tmp}/o.csv"], 20))

# ---- build: time to an executable after editing the model ------------------
src = os.path.join(root, "examples", "eight_schools_nuts.rs")
build = ["cargo", "build", "--release", "--example", "eight_schools_nuts"]
ts = []
for _ in range(3):
    os.utime(src)
    ts.append(wall(build, 1, cwd=root))
emit("pyroxide", "rebuild (fat LTO, as shipped)", round(statistics.median(ts), 2))
fast = dict(os.environ, CARGO_PROFILE_RELEASE_LTO="off", CARGO_PROFILE_RELEASE_CODEGEN_UNITS="16",
            CARGO_TARGET_DIR=os.path.join(root, "target", "nolto"))
subprocess.run(build, cwd=root, env=fast, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
ts = []
for _ in range(3):
    os.utime(src)
    ts.append(wall(build, 1, env=fast, cwd=root))
emit("pyroxide", "rebuild (no LTO)", round(statistics.median(ts), 2))
emit("pyroxide", "run (no LTO build)", wall([os.path.join(root, "target/nolto/release/examples/eight_schools_nuts")], 20))

import cmdstanpy  # noqa: E402
import logging  # noqa: E402

logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
ts = []
for _ in range(3):
    t0 = time.perf_counter()
    cmdstanpy.CmdStanModel(stan_file=os.path.join(here, "stan", "eight_schools.stan"), force_compile=True)
    ts.append(time.perf_counter() - t0)
emit("stan", "rebuild", round(statistics.median(ts), 2))
