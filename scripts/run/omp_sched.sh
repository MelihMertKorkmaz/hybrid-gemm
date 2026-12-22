#!/usr/bin/env bash
# p5 (micro_pack_omp): which schedule, and how many rows per row block (MC)?
# Five schedules x MC = 168 and 336, plus MC = 672 with dynamic, on p8, pe24 and all32.
# The schedule applies to all three shared loops: pack B, pack A and jr.
# Output: results/<date_time>_omp_sched/
#   ROUNDS=5 scripts/run/omp_sched.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export TIMEOUT=${TIMEOUT:-120}

for mc in 168 336 672; do
    cmake -S . -B build-mc$mc -G Ninja -DCMAKE_C_COMPILER=gcc -DGEMM_EXTRA_FLAGS="-DMC=$mc" > /dev/null
done
for b in build-gcc build-mc168 build-mc336 build-mc672; do
    cmake --build $b > /dev/null
    ctest --test-dir $b > /dev/null || { echo "wrong result in $b" >&2; exit 1; }
done

cfg=$(mktemp)
trap 'rm -f "$cfg"' EXIT
for pt in p8:8 pe24:24 all32:32; do
    p="${pt%:*}" t="${pt#*:}"
    for b in build-mc168 build-mc336; do
        for s in static dynamic dynamic,2 dynamic,4 guided; do
            echo "$p $b $t micro_pack_omp 2048 256 OMP_SCHEDULE=$s"
        done
    done
    echo "$p build-mc672 $t micro_pack_omp 2048 256 OMP_SCHEDULE=dynamic"
    echo "$p build-gcc $t openblas 2048 0"
done > "$cfg"
OUT=results/$(date +%Y%m%d_%H%M%S)_omp_sched scripts/run/bench_mt.sh "$cfg"
