#!/usr/bin/env bash
# How much does a small background program slow p6? One process that is busy 0, 10, 30 or 100 % of the time
# on any CPU, while p6 runs at N = 2048. 8 rounds in random order. Output: results/<date_time>_load/
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $(powermode status --short) == fixed ]] || { echo "powermode fixed first" >&2; exit 1; }
. scripts/run/quiet.sh
load=
trap '[[ -n $load ]] && kill $load; screen_back' EXIT
screen_off; sleep 5
out=results/$(date +%Y%m%d_%H%M%S)_load; mkdir -p "$out"
{ date; uname -r; git rev-parse --short HEAD; powermode status; } > "$out/meta.txt"
declare -A cpus=([8]=0,2,4,6,8,10,12,14 [24]=0,2,4,6,8,10,12,14,16-31 [32]=0-31)
echo "round,load_percent,threads,gflops" > "$out/times.csv"
for round in 1 2 3 4 5 6 7 8; do
    for l in $(shuf -e 0 10 30 100); do
        if (( l )); then
            python3 -c "
import time
while True:
    t = time.perf_counter()
    while time.perf_counter() - t < 0.0002 * $l: pass
    time.sleep(0.02 - 0.0002 * $l)" & load=$!
            sleep 0.2
        fi
        for t in $(shuf -e 8 24 32); do
            g=$(OMP_WAIT_POLICY=active OMP_NUM_THREADS=$t OMP_PLACES=threads OMP_PROC_BIND=close \
                taskset -c ${cpus[$t]} build-gcc/gemm micro_pieces_omp 2048 256 0 | cut -d, -f6)
            echo "$round,$l,$t,$g" >> "$out/times.csv"
        done
        if [[ -n $load ]]; then kill $load; wait $load 2>/dev/null || true; load=; fi
    done
done
echo "wrote $out"
