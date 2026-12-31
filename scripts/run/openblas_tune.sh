#!/usr/bin/env bash
# OpenBLAS settings, one changed at a time: default, pinned threads, idle threads sleep early (2^10
# cycles) or late (2^30), and the Zen variant instead of Haswell.
# Output: results/<date_time>_openblas_tune/
#   ROUNDS=5 scripts/run/openblas_tune.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export TIMEOUT=${TIMEOUT:-60}

cmake --build build-gcc > /dev/null
cfg=$(mktemp)
trap 'rm -f "$cfg"' EXIT
for n in 512 2048 4096; do
    for pt in p8:8 pe24:24 all32:32; do
        for e in "" GEMM_BLAS_PIN=1 OPENBLAS_THREAD_TIMEOUT=10 OPENBLAS_THREAD_TIMEOUT=30 OPENBLAS_CORETYPE=Zen; do
            echo "${pt%:*} build-gcc ${pt#*:} openblas $n 0 $e"
        done
    done
done > "$cfg"
OUT=results/$(date +%Y%m%d_%H%M%S)_openblas_tune scripts/run/bench_mt.sh "$cfg"
