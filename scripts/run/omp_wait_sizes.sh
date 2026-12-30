#!/usr/bin/env bash
# p6 with sleeping (default) and spinning (OMP_WAIT_POLICY=active) threads against OpenBLAS,
# N = 256 to 4096, on p8, pe24 and all32. OpenBLAS uses its own threads, so the setting is not for it.
# Output: results/<date_time>_omp_wait_sizes/
#   ROUNDS=5 scripts/run/omp_wait_sizes.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export TIMEOUT=${TIMEOUT:-120}

cmake --build build-gcc > /dev/null
ctest --test-dir build-gcc > /dev/null || { echo "wrong result" >&2; exit 1; }

cfg=$(mktemp)
trap 'rm -f "$cfg"' EXIT
for n in 256 512 1024 1536 2048 3000 4096; do
    for pt in p8:8 pe24:24 all32:32; do
        for w in passive active; do
            echo "${pt%:*} build-gcc ${pt#*:} micro_pieces_omp $n 256 OMP_WAIT_POLICY=$w"
        done
        echo "${pt%:*} build-gcc ${pt#*:} openblas $n 0"
    done
done > "$cfg"
OUT=results/$(date +%Y%m%d_%H%M%S)_omp_wait_sizes scripts/run/bench_mt.sh "$cfg"
