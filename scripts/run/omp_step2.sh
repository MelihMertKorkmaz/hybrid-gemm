#!/usr/bin/env bash
# OpenMP step 2: the micro-kernel with one pragma on jr (p4), static and dynamic, on every
# placement. In the same run: serial v5, p4 on one thread, and OpenBLAS.
# Output: results/<date_time>_omp_step2/
#   ROUNDS=5 scripts/run/omp_step2.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export TIMEOUT=${TIMEOUT:-120}

cmake --build build-gcc > /dev/null
ctest --test-dir build-gcc > /dev/null || { echo "wrong result" >&2; exit 1; }

cfg=$(mktemp)
trap 'rm -f "$cfg"' EXIT
{
    echo "serial build-gcc 1 micro 2048 256"
    echo "serial build-gcc 1 micro_jr_omp 2048 256 OMP_SCHEDULE=static"
    for pt in p8:8 p16:16 e16:16 pe24:24 all32:32; do
        for s in static dynamic; do echo "${pt%:*} build-gcc ${pt#*:} micro_jr_omp 2048 256 OMP_SCHEDULE=$s"; done
        echo "${pt%:*} build-gcc ${pt#*:} openblas 2048 0"
    done
} > "$cfg"
OUT=results/$(date +%Y%m%d_%H%M%S)_omp_step2 scripts/run/bench_mt.sh "$cfg"
