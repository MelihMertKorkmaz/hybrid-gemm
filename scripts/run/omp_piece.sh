#!/usr/bin/env bash
# p6 (micro_pieces_omp): how small can a piece of work be?
# PIECE = 1, 2, 4, 7, 14, 28 tiles (all divide a full strip of 112) at N = 2048, on p8, pe24, all32.
# Smaller pieces: shorter waits at the end of a round, but more trips to the shared counter.
# Output: results/<date_time>_omp_piece/
#   ROUNDS=5 scripts/run/omp_piece.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export TIMEOUT=${TIMEOUT:-120}

PIECES=(1 2 4 7 14 28)
for p in "${PIECES[@]}"; do
    cmake -S . -B build-piece$p -G Ninja -DCMAKE_C_COMPILER=gcc -DGEMM_EXTRA_FLAGS="-DPIECE=$p" > /dev/null
    cmake --build build-piece$p > /dev/null
    ctest --test-dir build-piece$p > /dev/null || { echo "wrong result in build-piece$p" >&2; exit 1; }
done

cfg=$(mktemp)
trap 'rm -f "$cfg"' EXIT
for pt in p8:8 pe24:24 all32:32; do
    for p in "${PIECES[@]}"; do
        echo "${pt%:*} build-piece$p ${pt#*:} micro_pieces_omp 2048 256"
    done
done > "$cfg"
OUT=results/$(date +%Y%m%d_%H%M%S)_omp_piece scripts/run/bench_mt.sh "$cfg"
