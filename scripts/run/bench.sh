#!/usr/bin/env bash
# Single-core benchmark: every kernel x size, ROUNDS times, pinned to one P-core.
# Each round runs every configuration once in a random order, so slow drift
# (temperature, background load) is spread evenly over all kernels.
# Output: results/<date_time>/times.csv and meta.txt
#
#   KERNELS="ijk ikj ikj_blocked ikj_packed" SIZES="256 512 1024 2048" BLOCKS=256 ROUNDS=5 scripts/run/bench.sh
#   KERNELS=ikj_blocked SIZES=2048 BLOCKS="16 32 64 128 256 512" scripts/run/bench.sh   # block sweep
set -euo pipefail
cd "$(dirname "$0")/../.."

KERNELS=${KERNELS:-"ijk ikj ikj_blocked ikj_packed"}
SIZES=${SIZES:-"256 512 1024 2048"}
BLOCKS=${BLOCKS:-256}   # best in the block sweep, results/20261024_180803
ROUNDS=${ROUNDS:-5}
CPU=${CPU:-8}             # a P-core (CPU map: PERFORMANCE.md)
MAX_TEMP=${MAX_TEMP:-70}  # wait until the CPU package is this cool (°C) before each run

pkg_temp() {
    for z in /sys/class/thermal/thermal_zone*; do
        [[ $(<"$z/type") == x86_pkg_temp ]] && echo $(( $(<"$z/temp") / 1000 ))
    done
}

profile=$(powermode status --short)
[[ $profile == fixed || ${ALLOW_TURBO:-0} == 1 && $profile == bench ]] \
    || { echo "run 'powermode fixed P E U' first (see README.md)" >&2; exit 1; }

out=${OUT:-results/$(date +%Y%m%d_%H%M%S)}
mkdir -p "$out"
{
    echo "date: $(date)"
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)"
    echo "compiler: $(gcc --version | head -1)"
    echo "kernel: $(uname -r)"
    grep GEMM_VARIANT: build-gcc/CMakeCache.txt
    echo "flags: $(cat build-gcc/flags.txt)"
    echo "openblas: $(OPENBLAS_NUM_THREADS=1 build-gcc/blas_sgemm | grep config)"
    echo "libraries: $(dpkg-query -W -f '${Package} ${Version}  ' libgomp1 libopenblas0-pthread 2>/dev/null)"
    echo "cpu: $CPU  rounds: $ROUNDS  max_temp: $MAX_TEMP"
    echo "--- powermode at start"
    powermode status
} > "$out/meta.txt"

# One line per configuration: kernel:n:block
configs=$(for k in $KERNELS; do for n in $SIZES; do
    if [[ $k == ikj_blocked || $k == ikj_packed* || $k == micro* ]]; then for b in $BLOCKS; do echo "$k:$n:$b"; done
    else echo "$k:$n:0"; fi
done; done)

echo "round,kernel,n,block,reps,seconds,gflops,error,cpus" > "$out/times.csv"
for round in $(seq "$ROUNDS"); do
    for c in $(shuf <<< "$configs"); do
        IFS=: read -r k n b <<< "$c"
        while (( $(pkg_temp) > MAX_TEMP )); do sleep 2; done
        line=$(OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c "$CPU" build-gcc/gemm "$k" "$n" "$b")
        echo "$round,$line" | tee -a "$out/times.csv"
    done
done

{ echo "--- powermode at end"; powermode status; } >> "$out/meta.txt"
echo "wrote $out"
