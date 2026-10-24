#!/usr/bin/env bash
# 4 KB vs 2 MB pages, blocked vs packed: 6 rounds, each runs all 16 configs in random order.
# Huge pages via glibc's malloc tunable (madvise(MADV_HUGEPAGE) on large allocations; THP is "madvise").
set -euo pipefail
cd /home/mekayevski/Desktop/projects/hpc
out=$1; mkdir -p "$out"
[[ $(powermode status --short) == fixed ]] || { echo "not fixed" >&2; exit 1; }
pkg_temp() { for z in /sys/class/thermal/thermal_zone*; do [[ $(<"$z/type") == x86_pkg_temp ]] && echo $(( $(<"$z/temp") / 1000 )); done; }
EV=cpu_core/cycles/u,cpu_core/fp_arith_inst_retired.256b_packed_single/u,cpu_core/dtlb_load_misses.stlb_hit/u,cpu_core/dtlb_load_misses.walk_completed/u,cpu_core/l2_lines_in.all/u
echo "round,pages,kernel,n,gflops,reps,cycles,fp256,dtlb_stlb_hit,dtlb_walk,l2_lines_in,min_pct" > "$out/runs.csv"
cfgs=$(for p in 4k 2m; do for k in ikj_blocked ikj_packed; do for n in 1000 1024 2000 2048; do echo "$p:$k:$n"; done; done; done)
for r in $(seq 6); do
    for c in $(shuf <<< "$cfgs"); do
        IFS=: read -r p k n <<< "$c"
        t=""; [[ $p == 2m ]] && t=glibc.malloc.hugetlb=1
        while (( $(pkg_temp) > 70 )); do sleep 2; done
        line=$(GLIBC_TUNABLES=$t OMP_NUM_THREADS=1 taskset -c 8 perf stat -x, -o "$out/.perf" -e $EV build-gcc/gemm "$k" "$n" 256 0)
        IFS=, read -r _ _ _ reps _ gf _ <<< "$line"
        v=$(awk -F, '/cpu_core/ {printf "%s,", $1; q=$5+0; if (min=="" || q<min) min=q} END {printf "%.2f", min}' "$out/.perf")
        echo "$r,$p,$k,$n,$gf,$reps,$v" | tee -a "$out/runs.csv"
    done
done
rm -f "$out/.perf"
