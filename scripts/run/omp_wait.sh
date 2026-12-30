#!/usr/bin/env bash
# p5 and p6: waiting threads sleep (default) or spin (OMP_WAIT_POLICY=active).
# N = 512 (short work, so waits weigh more) and 2048, on p8, pe24 and all32.
# Output: results/<date_time>_omp_wait/
#   ROUNDS=5 scripts/run/omp_wait.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export TIMEOUT=${TIMEOUT:-120}

cmake --build build-gcc > /dev/null
ctest --test-dir build-gcc > /dev/null || { echo "wrong result" >&2; exit 1; }

cfg=$(mktemp)
trap 'rm -f "$cfg"' EXIT
for n in 512 2048; do
    for pt in p8:8 pe24:24 all32:32; do
        for k in micro_pack_omp micro_pieces_omp; do
            for w in passive active; do
                echo "${pt%:*} build-gcc ${pt#*:} $k $n 256 OMP_SCHEDULE=dynamic OMP_WAIT_POLICY=$w"
            done
        done
    done
done > "$cfg"
OUT=results/$(date +%Y%m%d_%H%M%S)_omp_wait scripts/run/bench_mt.sh "$cfg"
