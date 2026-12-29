# Paper experiments

Comparison of pyroxide with NumPyro and Stan (CmdStan), and with nutpie
(nuts-rs over the same Stan models) for single fits and calibration:
`nutpie_bench.py`.

```
benchmarks/paper/run_paper.sh /path/to/python   # needs numpyro, cmdstanpy + CmdStan, nutpie, bridgestan
```

| experiment | pyroxide | NumPyro | Stan |
|---|---|---|---|
| single NUTS fits, six models | `examples/bench.rs` | `../numpyro_bench.py` | `stan_bench.py single` |
| logistic regression, 10 to 100k rows | `examples/paper.rs sweep` | `numpyro_paper.py sweep` | `stan_bench.py sweep` |
| tape ablation | `examples/paper.rs ablation` | | |
| simulation-based calibration, 1k to 10k fits | `examples/paper.rs sbc` | `numpyro_paper.py sbc` | `stan_bench.py sbc` |
| leave-future-out CV, 150 refits | `examples/paper.rs lfo` | `numpyro_paper.py lfo` | `stan_bench.py lfo` |
| cold start and rebuild time | `coldstart.py` | `cold_numpyro.py` | `cold_stan.py` |
| predator-prey ODE | `examples/paper.rs ode` | `numpyro_paper.py ode` | `stan_bench.py ode` |

`make_data.py` writes the shared datasets to `data/` (not committed, deterministic).
`results/*.jsonl` holds one JSON record per measurement from an Apple M4 Max.

Stan is timed two ways: `stan_s` is the warm-up plus sampling time CmdStan
reports, `time_s` the wall clock of the cmdstanpy call including reading the
draws. NumPyro is timed on a run that reuses the compiled sampler; first-run
times are recorded separately.

If CmdStan fails to build with `reference to 'split' is ambiguous`, a system
oneTBB under `/usr/local/include` is shadowing the bundled one. Copy
`stan/lib/stan_math/lib/tbb_2020.3/include` somewhere and add
`CXXFLAGS += -I <that copy>` to CmdStan's `make/local`.
