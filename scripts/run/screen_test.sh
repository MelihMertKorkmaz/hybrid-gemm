#!/usr/bin/env bash
# Does the laptop's display slow the benchmark? Same runs with the screen off and on, alternating
# (GNOME on Wayland). The screen returns to its first state at the end. Output: results/<date_time>_screen/
set -euo pipefail
cd "$(dirname "$0")/../.."
M="busctl --user"; D="org.gnome.Mutter.DisplayConfig /org/gnome/Mutter/DisplayConfig org.gnome.Mutter.DisplayConfig PowerSaveMode"
[[ $(powermode status --short) == fixed ]] || { echo "powermode fixed first" >&2; exit 1; }
first=$($M get-property $D | cut -d' ' -f2)
trap '$M set-property $D i $first' EXIT
out=results/$(date +%Y%m%d_%H%M%S)_screen; mkdir -p "$out"
{ date; uname -r; git rev-parse --short HEAD; powermode status; } > "$out/meta.txt"
echo "phase,screen,placement,kernel,n,block,reps,seconds,gflops,error,cpus" > "$out/times.csv"
run() { env OMP_NUM_THREADS=$2 OPENBLAS_NUM_THREADS=$2 OMP_PLACES=threads OMP_PROC_BIND=close GEMM_BLAS_PIN=1 \
        OMP_WAIT_POLICY=active taskset -c "$3" build-gcc/gemm "$4" "$5" "$6" 0 | sed "s/^/$phase,$s,$1,/" >> "$out/times.csv"; }
P=0,2,4,6,8,10,12,14
for phase in 1 2 3 4 5 6; do
    if (( phase % 2 )); then s=off; $M set-property $D i 3; else s=on; $M set-property $D i 0; fi
    sleep 2
    for i in 1 2 3; do
        run p8 8 $P openblas 2048 0
        run p8 8 $P micro_pieces_omp 2048 256
        run pe24 24 $P,16-31 openblas 2048 0
        run pe24 24 $P,16-31 micro_pieces_omp 2048 256
        run all32 32 0-31 micro_pieces_omp 2048 256
        run serial 1 8 ikj_blocked 1024 256
        run serial 1 8 micro 2048 256
    done
done
echo "wrote $out"
