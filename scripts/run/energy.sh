#!/usr/bin/env bash
# Energy of the CPU package for one GEMM, N = 2048, clocks locked: p6 and OpenBLAS on P-cores, E-cores and all.
# 5 rounds in random order, at least 2 s each. Output: results/<date_time>_energy/ (watts, GFLOP/s per watt)
# Linux lets only root read the energy counter. Allow it until the next reboot with
#   sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj       (undo: the same with a-r)
set -euo pipefail
cd "$(dirname "$0")/../.."
counter=/sys/class/powercap/intel-rapl:0/energy_uj
[[ -r $counter ]] || { echo "can't read $counter; see the top of scripts/run/energy.sh" >&2; exit 1; }
[[ $(powermode status --short) == fixed ]] || { echo "powermode fixed first" >&2; exit 1; }
[[ ${1:-} == check ]] && exit 0
out=results/$(date +%Y%m%d_%H%M%S)_energy; mkdir -p "$out"
{ date; uname -r; git rev-parse --short HEAD; powermode status; } > "$out/meta.txt"
declare -A cpus=([p8]=0,2,4,6,8,10,12,14 [e16]=16-31 [pe24]=0,2,4,6,8,10,12,14,16-31 [all32]=0-31)
echo "round,placement,kernel,gflops,watts,gflops_per_watt,joules_per_gemm" > "$out/times.csv"
for round in 1 2 3 4 5; do
    a=$(<$counter); t0=${EPOCHREALTIME/./}; sleep 3; b=$(<$counter)
    awk -v r=$round -v e=$((b - a)) -v t=$((${EPOCHREALTIME/./} - t0)) \
        'BEGIN {printf "%d,idle,none,0,%.1f,,\n", r, e / t}' >> "$out/times.csv"
    for x in $(shuf -e {p8:8,e16:16,pe24:24,all32:32}:{micro_pieces_omp,openblas}); do
        IFS=: read -r p t k <<< "$x"
        line=$(GEMM_ENERGY=1 GEMM_BLAS_PIN=1 OMP_WAIT_POLICY=active OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t \
               OMP_PLACES=threads OMP_PROC_BIND=close taskset -c "${cpus[$p]}" build-gcc/gemm "$k" 2048 256 0 2>&1)
        joules=$(head -1 <<< "$line")
        tail -1 <<< "$line" | awk -F, -v r=$round -v p=$p -v k=$k -v j="$joules" \
            '{w = j / ($4 * $5); printf "%d,%s,%s,%s,%.1f,%.2f,%.3f\n", r, p, k, $6, w, $6 / w, j / $4}' >> "$out/times.csv"
    done
done
echo "wrote $out"
