#!/usr/bin/env bash
# Multicore benchmark. Like bench.sh, but every configuration names its own build,
# CPU placement and thread count. Configurations come from a file, one per line:
#     <placement> <build-dir> <threads> <kernel> <n> <block> [VAR=value ...]
# Optional VAR=value words add environment for that run only (e.g. OMP_SCHEDULE=static
# OMP_WAIT_POLICY=active); they are saved in the env column of times.csv.
# Placements (CPU map: PERFORMANCE.md):
#     serial  CPU 8                    p8    P-cores, one thread per core
#     p16     P-cores with SMT         e16   E-cores only
#     pe24    all cores, no SMT        all32 every CPU
# Round 0 checks every configuration once against the double reference (check=1);
# rounds 1..ROUNDS time it (check=0), each round in a new random order.
# TIMEOUT stops a run (warm-up + timed multiply, in round 0 also the check) after that many
# seconds; it is written as "stopped" and not run again in later rounds. 0 = no limit.
# Output: results/<date_time>_mt/times.csv, clocks.csv (every 2 s), meta.txt
#   ROUNDS=5 TIMEOUT=120 scripts/run/bench_mt.sh configs.txt
set -euo pipefail
cd "$(dirname "$0")/../.."

configs=$(grep -v '^#' "$1" | grep .)
ROUNDS=${ROUNDS:-5}
TIMEOUT=${TIMEOUT:-0}
MAX_TEMP=${MAX_TEMP:-70}  # wait until the CPU package is this cool (°C) before each run

declare -A CPUS=([serial]=8 [p8]=0,2,4,6,8,10,12,14 [p16]=0-15 [e16]=16-31
                 [pe24]=0,2,4,6,8,10,12,14,16-31 [all32]=0-31)

pkg_temp() {
    for z in /sys/class/thermal/thermal_zone*; do
        [[ $(<"$z/type") == x86_pkg_temp ]] && echo $(( $(<"$z/temp") / 1000 ))
    done
}
mhz() { for c in $1; do echo $(( $(</sys/devices/system/cpu/cpu$c/cpufreq/cpuinfo_avg_freq) / 1000 )); done \
        | awk '{s += $1} END {printf "%d", s / NR}'; }

profile=$(powermode status --short)
[[ $profile == fixed ]] || { echo "run 'powermode fixed P E U' first (see README.md)" >&2; exit 1; }

out=${OUT:-results/$(date +%Y%m%d_%H%M%S)_mt}
mkdir -p "$out"
cp "$1" "$out/configs.txt"
{
    echo "date: $(date)"
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)"
    echo "kernel: $(uname -r)"
    for b in $(awk '{print $2}' <<< "$configs" | sort -u); do
        echo "build $b: $(grep CMAKE_C_COMPILER: "$b/CMakeCache.txt" | cut -d= -f2) $(cat "$b/flags.txt")"
    done
    echo "gcc: $(gcc --version | head -1)"
    echo "clang: $(clang --version | head -1)"
    echo "openblas: $(OPENBLAS_NUM_THREADS=1 build-gcc/blas_sgemm | grep config)"
    echo "libraries: $(dpkg-query -W -f '${Package} ${Version}  ' libgomp1 libopenblas0-pthread 2>/dev/null)"
    echo "OMP_PLACES=threads OMP_PROC_BIND=close OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=<threads>, run under taskset"
    echo "per-run extra environment: env column of times.csv"
    echo "OpenMP runtime settings without it (OMP_DISPLAY_ENV):"
    OMP_DISPLAY_ENV=verbose OMP_PLACES=threads OMP_PROC_BIND=close build-gcc/omp_hello 2>&1 >/dev/null \
        | grep -E "OMP_SCHEDULE|OMP_WAIT_POLICY|GOMP_SPINCOUNT"
    for p in serial p8 p16 e16 pe24 all32; do echo "placement $p: CPUs ${CPUS[$p]}"; done
    echo "rounds: $ROUNDS  max_temp: $MAX_TEMP  timeout: $TIMEOUT s per run (0 = none)"
    echo "--- powermode at start"
    powermode status
} > "$out/meta.txt"

# Clocks and temperature in the background, so throttling would show up
start=$SECONDS
echo "t,p_mhz,e_mhz,temp" > "$out/clocks.csv"
(while true; do
    echo "$((SECONDS - start)),$(mhz "$(seq 0 15)"),$(mhz "$(seq 16 31)"),$(pkg_temp)" >> "$out/clocks.csv"
    sleep 2
done) &
sampler=$!
trap 'kill $sampler 2>/dev/null' EXIT

echo "round,t,placement,build,threads,kernel,n,block,reps,seconds,gflops,error,cpus,env" > "$out/times.csv"
declare -A stopped=()
for round in $(seq 0 "$ROUNDS"); do
    check=$(( round == 0 ))
    while read -r cfg; do
        [[ -n ${stopped[$cfg]:-} ]] && continue
        read -r place build t k n b env <<< "$cfg"
        while (( $(pkg_temp) > MAX_TEMP )); do sleep 2; done
        # $env unquoted on purpose: one word per VAR=value
        line=$(env OMP_NUM_THREADS=$t OPENBLAS_NUM_THREADS=$t OMP_PLACES=threads OMP_PROC_BIND=close $env \
               timeout "$TIMEOUT" taskset -c "${CPUS[$place]}" "$build/gemm" "$k" "$n" "$b" "$check" < /dev/null) \
            || { rc=$?
                 if (( rc == 124 )); then
                     stopped[$cfg]=1
                     line="$k,$n,$b,,stopped,,,"
                 else
                     echo "FAILED: $cfg" | tee -a "$out/failed.txt"; continue
                 fi; }
        echo "$round,$((SECONDS - start)),$place,$build,$t,$line,\"${env:--}\"" | tee -a "$out/times.csv"
    done < <(shuf <<< "$configs")
done

{ echo "--- powermode at end"; powermode status; } >> "$out/meta.txt"
echo "wrote $out"
