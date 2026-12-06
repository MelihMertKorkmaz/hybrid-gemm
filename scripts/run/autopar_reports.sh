#!/usr/bin/env bash
# What does GCC auto-parallelize under one flag set? Compile-only, nothing is run.
# For every kernel: the parloops verdict for each loop it tried, the loops it parallelized,
# and the run-time checks (the parallel copy runs only if iterations - 1 > value).
# FLAGS are added to the build's autopar flags; T is the thread count.
# Output: results/<date_time>_autopar_reports/gcc_<kernel>.txt and summary.txt
#   T=8 FLAGS="--param=parloops-min-per-thread=2" scripts/run/autopar_reports.sh
# (The first pass, results/20261104_190017_autopar_reports, also covered Clang Polly.)
set -euo pipefail
cd "$(dirname "$0")/../.."

T=${T:-8}
FLAGS=${FLAGS:-}
out=${OUT:-results/$(date +%Y%m%d_%H%M%S)_autopar_reports}
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# shellcheck disable=SC2206  # FLAGS split into words on purpose
cflags=(-O3 -march=native -falign-loops=64 -fopenmp -ftree-parallelize-loops="$T" $FLAGS)
{
    echo "date: $(date)"
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)"
    echo "gcc: $(gcc --version | head -1)"
    echo "flags: ${cflags[*]}"
} > "$out/meta.txt"

for src in src/kernels/v*.c; do
    k=$(basename "$src" .c)
    # the parloops dump lists every loop tried and the verdict
    gcc "${cflags[@]}" -fdump-tree-parloops2-details -fopt-info-loop-optimized \
        -dumpdir "$tmp/$k-" -c -o "$tmp/$k.o" "$src" 2> "$tmp/info.txt"
    { grep -hE "Trying loop|is (not )?innermost|FAILED|SUCCESS" "$tmp/$k-"*parloops2 || true
      echo "--- parallelized (source line:column):"; grep parallelizing "$tmp/info.txt" || echo none
      echo "--- run-time checks (parallel only if iterations - 1 > value):"
      grep -ohE "if \(_[0-9]+ > [0-9]+\)" "$tmp/$k-"*parloops2 | sort | uniq -c || true
    } > "$out/gcc_$k.txt"
    loops=$(grep -oE "parallelizing (inner|outer) loop" "$tmp/info.txt" | awk '{print $2}' \
            | sort | uniq -c | awk '{printf "%s %s, ", $1, $2}' | sed 's/, $//' || true)
    checks=$(grep -ohE "if \(_[0-9]+ > [1-9][0-9]*\)" "$tmp/$k-"*parloops2 | grep -oE "[0-9]+\)" \
             | tr -d ')' | sort -nu | tr '\n' ' ' || true)
    printf "%-16s %-18s %s\n" "$k" "${loops:-nothing}" "${checks:+run-time check > ${checks% }}" \
        >> "$out/summary.txt"
done
cat "$out/summary.txt"
echo "wrote $out"
