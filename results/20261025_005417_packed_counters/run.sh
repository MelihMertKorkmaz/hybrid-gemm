#!/usr/bin/env bash
# L2 traffic, blocked vs packed: 10 rounds, each runs 4 configs in random order (+ ikj 2048 in rounds 1-3)
set -euo pipefail
cd /home/mekayevski/Desktop/projects/hpc
out=$1; mkdir -p "$out"
[[ $(powermode status --short) == fixed ]] || { echo "not fixed" >&2; exit 1; }
pkg_temp() { for z in /sys/class/thermal/thermal_zone*; do [[ $(<"$z/type") == x86_pkg_temp ]] && echo $(( $(<"$z/temp") / 1000 )); done; }
EV=cpu_core/fp_arith_inst_retired.256b_packed_single/u,cpu_core/l2_lines_in.all/u,cpu_core/l1d.replacement/u,cpu_core/ld_blocks.address_alias/u,cpu_core/l2_lines_out.useless_hwpf/u
echo "round,kernel,n,gflops,reps,fp256,l2_lines_in,l1d_replacement,address_alias,useless_hwpf,min_pct" > "$out/same_run.csv"
for r in $(seq 10); do
    cfgs="ikj_blocked:2048 ikj_packed:2048 ikj_blocked:2000 ikj_packed:2000 ikj_blocked:1024 ikj_packed:1024 ikj_blocked:1000 ikj_packed:1000"
    (( r <= 3 )) && cfgs="$cfgs ikj:2048"
    for c in $(tr ' ' '\n' <<< "$cfgs" | shuf); do
        IFS=: read -r k n <<< "$c"
        while (( $(pkg_temp) > 70 )); do sleep 2; done
        line=$(OMP_NUM_THREADS=1 taskset -c 8 perf stat -x, -o "$out/.perf" -e $EV build-gcc/gemm "$k" "$n" 256 0)
        IFS=, read -r _ _ _ reps _ gf _ <<< "$line"
        v=$(awk -F, '/cpu_core/ {printf "%s,", $1; p=$5+0; if (min=="" || p<min) min=p} END {printf "%.2f", min}' "$out/.perf")
        echo "$r,$k,$n,$gf,$reps,$v" | tee -a "$out/same_run.csv"
    done
done
rm -f "$out/.perf"
