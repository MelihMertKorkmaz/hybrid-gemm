#!/usr/bin/env bash
# p5 (micro_pack_omp) with dynamic: how many rows per row block (MC)?
# MC = 504, 672, 1026, 2052 (multiples of MR = 6) at N = 2048 and 3000, on p8, pe24 and all32.
# Two sizes, so the choice doesn't only suit N = 2048. Smaller MC: omp_sched.sh.
# Output: results/<date_time>_omp_mc/
#   ROUNDS=5 scripts/run/omp_mc.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export TIMEOUT=${TIMEOUT:-120}

MCS=(504 672 1026 2052)
for mc in "${MCS[@]}"; do
    cmake -S . -B build-mc$mc -G Ninja -DCMAKE_C_COMPILER=gcc -DGEMM_EXTRA_FLAGS="-DMC=$mc" > /dev/null
    cmake --build build-mc$mc > /dev/null
    ctest --test-dir build-mc$mc > /dev/null || { echo "wrong result in build-mc$mc" >&2; exit 1; }
done

cfg=$(mktemp)
trap 'rm -f "$cfg"' EXIT
for n in 2048 3000; do
    for pt in p8:8 pe24:24 all32:32; do
        for mc in "${MCS[@]}"; do
            echo "${pt%:*} build-mc$mc ${pt#*:} micro_pack_omp $n 256 OMP_SCHEDULE=dynamic"
        done
        echo "${pt%:*} build-gcc ${pt#*:} openblas $n 0"
    done
done > "$cfg"
OUT=results/$(date +%Y%m%d_%H%M%S)_omp_mc scripts/run/bench_mt.sh "$cfg"
