#!/usr/bin/env bash
# GPU comparison with NumPyro on one Apple-silicon machine, one run at a time.
#   benchmarks/gpu/run_gpu.sh <python with numpyro and jax-mps>
set -uo pipefail
PY=$(cd "$(dirname "$1")" && pwd)/$(basename "$1")
cd "$(dirname "$0")/../.."
G=benchmarks/gpu; R=$G/results
[ -d $G/data ] || $PY $G/numpyro_gpu.py data
cargo build --release -p pyroxide-candle --features metal --example gpu_bench 2>&1 | tail -1
B=target/release/examples/gpu_bench
np() { JAX_MPS_ASYNC_DISPATCH=1 JAX_PLATFORMS=$1 $PY $G/numpyro_gpu.py "${@:2}" 2>/dev/null | grep '^{'; }

# One gradient, including moving the position in and the result out.
: > $R/grad.jsonl
for s in "logreg 1000 8" "logreg 10000 8" "logreg 100000 8" "logreg 100000 64" "logreg 500000 64" \
         "logreg 100000 256" "gp 200 1" "gp 1000 1"; do
  set -- $s
  for b in gpu cpu scalar; do
    [ "$1$b" = gpscalar ] || $B grad $b $1 $2 $3 >> $R/grad.jsonl
  done
  for p in mps cpu; do np $p grad --model $1 --n $2 --d $3 >> $R/grad.jsonl; done
done

# Whole NUTS fits, 200 + 200 iterations. NumPyro chains are vectorized.
: > $R/nuts.jsonl
for seed in 0 1 2; do
  for s in "logreg 100000 64" "logreg 500000 64" "gp 200 1"; do
    set -- $s
    for c in 1 4 16; do
      mode=batched; [ $c = 1 ] && mode=nuts
      $B $mode gpu $1 $2 $3 $c 200 200 $seed 2>/dev/null >> $R/nuts.jsonl
      for p in mps cpu; do np $p nuts --model $1 --n $2 --d $3 --chains $c --seed $seed >> $R/nuts.jsonl; done
    done
  done
done
echo done
