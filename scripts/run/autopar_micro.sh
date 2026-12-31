#!/usr/bin/env bash
# Compile test: which parts of the micro-kernel stop GCC from parallelizing its jr loop?
# Nothing is timed, so clocks don't matter. Output: results/<date_time>_autopar_micro/
#   scripts/run/autopar_micro.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
src=src/const_n/micro_tiles.c
line=$(grep -n 'int jr = 0' $src | cut -d: -f1)
out=results/$(date +%Y%m%d_%H%M%S)_autopar_micro
mkdir -p "$out"
cp $src "$out/"
flags=(-O3 -march=native -falign-loops=64 -fopenmp -ftree-parallelize-loops=8)
{ echo "date: $(date)"; echo "gcc: $(gcc --version | head -1)"; echo "flags: ${flags[*]}"; } > "$out/meta.txt"
for v in "" "-DNO_TILE" "-DSPLIT_IDX" "-DNO_TILE -DSPLIT_IDX" "-DNO_TILE -DSPLIT_IDX -DPACK" "-DSCALARS" "-DSCALARS -DPACK"; do
    # shellcheck disable=SC2086  # $v is several flags
    gcc "${flags[@]}" $v -fopt-info-loop-optimized -fdump-tree-parloops2-details="$out/dump.txt" \
        -c $src -o /dev/null 2> "$out/log.txt"
    echo "[${v:-as in v5}] jr loop: $(grep -q "$line:.*parallelizing outer" "$out/log.txt" && echo PARALLEL || echo serial)"
    grep FAILED "$out/dump.txt" | sort | uniq -c || true
done | tee "$out/summary.txt"
rm "$out/dump.txt" "$out/log.txt"
