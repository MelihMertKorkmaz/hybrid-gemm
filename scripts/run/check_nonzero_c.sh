#!/usr/bin/env bash
# Checks C = C + A*B with a random starting C, on 1, 8, 24 and 32 threads (tests/nonzero_c.c). Nothing is timed.
# Output: results/<date_time>_nonzero_c/threads_<t>.csv and meta.txt
set -euo pipefail
cd "$(dirname "$0")/../.."
out=results/$(date +%Y%m%d_%H%M%S)_nonzero_c
mkdir "$out"
bin=$(mktemp); trap 'rm -f "$bin"' EXIT
gcc -O3 -march=native -falign-loops=64 -fopenmp -Isrc/kernels tests/nonzero_c.c src/kernels/*.c src/ref/openblas.c \
    $(pkg-config --cflags --libs openblas) -lm -o "$bin"
{ date; uname -r; echo "commit $(git rev-parse --short HEAD), changed files: $(git status --porcelain -- src scripts tests CMakeLists.txt | wc -l)"
  gcc --version | head -1; } > "$out/meta.txt"
for t in 1 8 24 32; do
    OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t "$bin" > "$out/threads_$t.csv" && echo "$t threads: as expected" || echo "$t threads: FAIL"
done | tee "$out/summary.txt"
echo "wrote $out"
