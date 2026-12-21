#!/usr/bin/env bash
# OpenMP step 1: one pragma on ikj (p1) and on blocked ikj (p2: ii loop, p3: i loop), static and
# dynamic, on every placement. In the same run: the serial versions, the OpenMP versions on one
# thread (does the pragma itself cost anything?), the best flags-only builds (run F) and OpenBLAS.
# Output: results/<date_time>_omp_step1/
#   ROUNDS=5 scripts/run/omp_step1.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export TIMEOUT=${TIMEOUT:-120}

for b in build-gcc build-const-autopar-8 build-const-autopar-rt-{24,32}; do
    cmake --build $b > /dev/null
done
ctest --test-dir build-gcc > /dev/null || { echo "wrong result" >&2; exit 1; }

cfg=$(mktemp)
trap 'rm -f "$cfg"' EXIT
KERNELS=("ikj_omp 2048 0" "blocked_ii_omp 2048 256" "blocked_i_omp 2048 256")
{
    echo "serial build-gcc 1 ikj 2048 0"
    echo "serial build-gcc 1 ikj_blocked 2048 256"
    for k in "${KERNELS[@]}"; do
        echo "serial build-gcc 1 $k OMP_SCHEDULE=static"
        for pt in p8:8 p16:16 e16:16 pe24:24 all32:32; do
            for s in static dynamic; do echo "${pt%:*} build-gcc ${pt#*:} $k OMP_SCHEDULE=$s"; done
        done
    done
    for k in "ikj 2048 0" "ikj_blocked 2048 256"; do
        echo "p8 build-const-autopar-8 8 $k"
        echo "pe24 build-const-autopar-rt-24 24 $k OMP_SCHEDULE=dynamic"
        echo "all32 build-const-autopar-rt-32 32 $k OMP_SCHEDULE=dynamic"
    done
    for pt in p8:8 pe24:24 all32:32; do echo "${pt%:*} build-gcc ${pt#*:} openblas 2048 0"; done
} > "$cfg"
OUT=results/$(date +%Y%m%d_%H%M%S)_omp_step1 scripts/run/bench_mt.sh "$cfg"
