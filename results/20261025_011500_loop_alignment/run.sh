#!/usr/bin/env bash
# Same test, every loop aligned to 64 bytes (-falign-loops=64): 6 rounds x 12 configs, random order.
# N=256 on 4 KB pages (matrices too small for 2 MB pages), N=2000 on 2 MB pages (glibc hugetlb tunable).
set -euo pipefail
cd /home/mekayevski/Desktop/projects/hpc
out=$1; bin=$2; mkdir -p "$out"
[[ $(powermode status --short) == fixed ]] || { echo "not fixed" >&2; exit 1; }
pkg_temp() { for z in /sys/class/thermal/thermal_zone*; do [[ $(<"$z/type") == x86_pkg_temp ]] && echo $(( $(<"$z/temp") / 1000 )); done; }
EV=cpu_core/cycles/u,cpu_core/instructions/u,cpu_core/fp_arith_inst_retired.256b_packed_single/u,cpu_core/dtlb_load_misses.stlb_hit/u,cpu_core/l2_lines_in.all/u,cpu_core/ld_blocks.address_alias/u
echo "round,pages,kernel,n,gflops,reps,cycles,instructions,fp256,dtlb_stlb_hit,l2_lines_in,address_alias,min_pct" > "$out/runs.csv"
cfgs=$(for k in ikj_blocked blocked_ivdep tile_ivdep ikj_packed; do echo "4k:$k:256"; echo "2m:$k:2000"; echo "4k:$k:2000"; done)
for r in $(seq 6); do
    for c in $(shuf <<< "$cfgs"); do
        IFS=: read -r p k n <<< "$c"
        t=""; [[ $p == 2m ]] && t=glibc.malloc.hugetlb=1
        while (( $(pkg_temp) > 70 )); do sleep 2; done
        line=$(GLIBC_TUNABLES=$t OMP_NUM_THREADS=1 taskset -c 8 perf stat -x, -o "$out/.perf" -e $EV "$bin" "$k" "$n" 256 0)
        IFS=, read -r _ _ _ reps _ gf _ <<< "$line"
        v=$(awk -F, '/cpu_core/ {printf "%s,", $1; q=$5+0; if (min=="" || q<min) min=q} END {printf "%.2f", min}' "$out/.perf")
        echo "$r,$p,$k,$n,$gf,$reps,$v" | tee -a "$out/runs.csv"
    done
done
rm -f "$out/.perf"
