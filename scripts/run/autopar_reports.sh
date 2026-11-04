#!/usr/bin/env bash
# What do the compilers auto-parallelize? Compile-only, nothing is run.
# For every kernel: GCC -ftree-parallelize-loops decisions (one line per loop it tried) and
# Clang Polly remarks, plus which OpenMP runtime calls ended up in the object file.
# Output: results/<date_time>_autopar_reports/{gcc,polly}_<kernel>.txt and summary.txt
#   T=8 scripts/run/autopar_reports.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

T=${T:-8}
out=${OUT:-results/$(date +%Y%m%d_%H%M%S)_autopar_reports}
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
{
    echo "date: $(date)"
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)"
    echo "gcc: $(gcc --version | head -1)   flags: -O3 -march=native -fopenmp -ftree-parallelize-loops=$T"
    echo "clang: $(clang --version | head -1)   flags: -O3 -march=native -fopenmp -mllvm -polly -mllvm -polly-parallel"
} > "$out/meta.txt"

for src in src/kernels/v*.c; do
    k=$(basename "$src" .c)
    # GCC: the parloops dump lists every loop tried and the verdict
    gcc -O3 -march=native -fopenmp -ftree-parallelize-loops="$T" -fdump-tree-parloops2-details \
        -fopt-info-loop-optimized -dumpdir "$tmp/$k-" -c -o "$tmp/gcc_$k.o" "$src" 2> "$tmp/gcc_info.txt"
    { grep -hE "Trying loop|is (not )?innermost|FAILED|SUCCESS" "$tmp/$k-"*parloops2 || true
      echo "--- parallelized (source line:column):"; grep parallelizing "$tmp/gcc_info.txt" || echo none
      echo "--- run-time checks (parallel only if iterations - 1 > value):"
      grep -ohE "if \(_[0-9]+ > [0-9]+\)" "$tmp/$k-"*parloops2 | sort | uniq -c || true
    } > "$out/gcc_$k.txt"
    # Polly: remarks say which regions it modelled and why others were rejected
    clang -O3 -march=native -fopenmp -mllvm -polly -mllvm -polly-parallel \
        -Rpass=polly -Rpass-missed=polly -Rpass-analysis=polly -c -o "$tmp/polly_$k.o" "$src" \
        2>&1 | grep remark | sed 's|^.*src/kernels/||' | sort -u > "$out/polly_$k.txt" || true
    printf "%-28s gcc: %-22s polly: %s\n" "$k" \
        "$(nm "$tmp/gcc_$k.o" | grep -qE 'GOMP_parallel' && echo "parallel code" || echo "nothing")" \
        "$(nm "$tmp/polly_$k.o" | grep -qE 'GOMP|kmpc' && echo "parallel code" || echo "nothing")" >> "$out/summary.txt"
done
cat "$out/summary.txt"
echo "wrote $out"
