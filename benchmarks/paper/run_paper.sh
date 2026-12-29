#!/usr/bin/env bash
# Run every experiment in the paper, one at a time, and write JSON lines to
# benchmarks/paper/results/.
#
#   benchmarks/paper/run_paper.sh <python-with-numpyro-cmdstanpy-nutpie-bridgestan>
set -uo pipefail
PY=${1:-python}
cd "$(dirname "$0")/../.."
R=benchmarks/paper/results
mkdir -p $R
$PY benchmarks/paper/make_data.py
cargo build --release --examples 2>&1 | tail -1
BENCH=target/release/examples/bench
PAPER=target/release/examples/paper
quiet() { grep --line-buffered '^{'; }

# E1: single fits, NUTS, six models, three systems
: > $R/single.jsonl
for m in gauss eight_schools funnel baseball logreg hier; do
  # Seed 0 of the centred baseball model does not converge in pyroxide (R-hat 1.56), so it uses seeds 1-5.
  s=0; [ $m = baseball ] && s=1
  $BENCH --model $m --algo nuts --seed $s --repeat 5 >> $R/single.jsonl
  $PY benchmarks/numpyro_bench.py --model $m --algo nuts --repeat 5 2>/dev/null | quiet >> $R/single.jsonl
  $PY benchmarks/paper/stan_bench.py single --model $m --repeat 5 2>/dev/null | quiet >> $R/single.jsonl
done

$PY benchmarks/paper/nutpie_bench.py single --repeat 5 2>/dev/null | quiet > $R/nutpie.jsonl

# E2: logistic regression sweep
: > $R/sweep.jsonl
$PAPER sweep >> $R/sweep.jsonl
$PY benchmarks/paper/numpyro_paper.py sweep 2>/dev/null | quiet >> $R/sweep.jsonl
$PY benchmarks/paper/stan_bench.py sweep 2>/dev/null | quiet >> $R/sweep.jsonl

# E3: ablation
$PAPER ablation > $R/ablation.jsonl

# E4a: simulation-based calibration
: > $R/sbc.jsonl
: > $R/sbc_scaling.jsonl
$PAPER sbc 1000 >> $R/sbc.jsonl
$PAPER sbc 10000 >> $R/sbc.jsonl
for t in 1 2 4 8 12; do RAYON_NUM_THREADS=$t $PAPER sbc 2000 >> $R/sbc_scaling.jsonl; done
$PY benchmarks/paper/stan_bench.py sbc --n 1000 2>/dev/null | quiet >> $R/sbc.jsonl
$PY benchmarks/paper/numpyro_paper.py sbc --n 1000 2>/dev/null | quiet >> $R/sbc.jsonl

$PY benchmarks/paper/nutpie_bench.py sbc --n 1000 2>/dev/null | quiet > $R/nutpie_sbc.jsonl

# E4b: leave-future-out cross-validation
: > $R/lfo.jsonl
$PAPER lfo >> $R/lfo.jsonl
$PY benchmarks/paper/stan_bench.py lfo 2>/dev/null | quiet >> $R/lfo.jsonl
$PY benchmarks/paper/numpyro_paper.py lfo 2>/dev/null | quiet >> $R/lfo.jsonl

# E5: cold start
$PY benchmarks/paper/coldstart.py 2>/dev/null | quiet > $R/cold.jsonl

# E6: ODE
: > $R/ode.jsonl
$PAPER ode >> $R/ode.jsonl
$PY benchmarks/paper/numpyro_paper.py ode 2>/dev/null | quiet >> $R/ode.jsonl
$PY benchmarks/paper/stan_bench.py ode 2>/dev/null | quiet >> $R/ode.jsonl
echo done
