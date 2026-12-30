#!/usr/bin/env bash
# OpenMP step 4: p6 (shorter pieces) against p5 and OpenBLAS, N = 256 to 4096, on p8, pe24 and
# all32, with serial v5 at every size for the speedup.
# Output: results/<date_time>_omp_step4/
#   ROUNDS=5 scripts/run/omp_step4.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export TIMEOUT=${TIMEOUT:-120}

cmake --build build-gcc > /dev/null
ctest --test-dir build-gcc > /dev/null || { echo "wrong result" >&2; exit 1; }

cfg=$(mktemp)
trap 'rm -f "$cfg"' EXIT
for n in 256 512 1024 1536 2048 3000 4096; do
    echo "serial build-gcc 1 micro $n 256"
    for pt in p8:8 pe24:24 all32:32; do
        for k in micro_pack_omp micro_pieces_omp; do
            echo "${pt%:*} build-gcc ${pt#*:} $k $n 256 OMP_SCHEDULE=dynamic"
        done
        echo "${pt%:*} build-gcc ${pt#*:} openblas $n 0"
    done
done > "$cfg"
OUT=results/$(date +%Y%m%d_%H%M%S)_omp_step4 scripts/run/bench_mt.sh "$cfg"
