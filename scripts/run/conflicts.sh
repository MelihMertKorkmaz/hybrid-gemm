#!/usr/bin/env bash
# Power-of-two vs nearby sizes, with hardware counters measured in the same process as the timing.
# Each round runs every configuration once in random order; each run is a new process.
# "2m" configurations get 2 MB pages via glibc's malloc tunable (THP must be "madvise" or "always").
# Output: results/<date_time>_conflicts/runs.csv and meta.txt
#
#   ROUNDS=10 scripts/run/conflicts.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

ROUNDS=${ROUNDS:-10}
CPU=${CPU:-8}
MAX_TEMP=${MAX_TEMP:-70}
# pages:kernel:n, every round
CONFIGS=${CONFIGS-"$(for p in 4k 2m; do for k in ikj_blocked ikj_packed; do for n in 1000 1024 2000 2048; do
    echo "$p:$k:$n"; done; done; done) 4k:ijk:1000 4k:ijk:1024"}
# extra configurations in the first 3 rounds only (unblocked reference for B/FLOP)
REFERENCE=${REFERENCE-"4k:ikj:1024 4k:ikj:2048"}
EVENTS="cycles fp_arith_inst_retired.scalar_single fp_arith_inst_retired.128b_packed_single
fp_arith_inst_retired.256b_packed_single l2_lines_in.all l1d.replacement dtlb_load_misses.stlb_hit
dtlb_load_misses.walk_completed"

pkg_temp() {
    for z in /sys/class/thermal/thermal_zone*; do
        [[ $(<"$z/type") == x86_pkg_temp ]] && echo $(( $(<"$z/temp") / 1000 ))
    done
}

[[ $(powermode status --short) == fixed ]] || { echo "run 'powermode fixed P E U' first" >&2; exit 1; }

out=${OUT:-results/$(date +%Y%m%d_%H%M%S)_conflicts}
mkdir -p "$out"
{
    echo "date: $(date)"
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)"
    echo "compiler: $(gcc --version | head -1)"
    echo "kernel: $(uname -r)"
    echo "flags: $(cat build-gcc/flags.txt)"
    echo "cpu: $CPU  rounds: $ROUNDS  max_temp: $MAX_TEMP  block: 256  check: off"
    echo "THP: $(cat /sys/kernel/mm/transparent_hugepage/enabled); 2m runs: GLIBC_TUNABLES=glibc.malloc.hugetlb=1"
    echo "events: cpu_core/<event>/u for" $EVENTS
    echo "--- powermode at start"
    powermode status
} > "$out/meta.txt"

ev=$(for e in $EVENTS; do printf "cpu_core/%s/u," "$e"; done)
echo "round,pages,kernel,n,gflops,reps,$(tr ' \n' ',,' <<< "$EVENTS" | sed 's/,*$//'),min_pct" > "$out/runs.csv"
for round in $(seq "$ROUNDS"); do
    cfgs=$CONFIGS
    (( round <= 3 )) && cfgs="$cfgs $REFERENCE"
    for c in $(tr ' ' '\n' <<< "$cfgs" | shuf); do
        IFS=: read -r p k n <<< "$c"
        tunable=""; [[ $p == 2m ]] && tunable=glibc.malloc.hugetlb=1
        while (( $(pkg_temp) > MAX_TEMP )); do sleep 2; done
        line=$(GLIBC_TUNABLES=$tunable OMP_NUM_THREADS=1 taskset -c "$CPU" \
            perf stat -x, -o "$out/tmp" -e "${ev%,}" build-gcc/gemm "$k" "$n" 256 0)
        IFS=, read -r _ _ _ reps _ gflops _ <<< "$line"
        # one value per event, then the lowest "% of time counted" (100 = no multiplexing)
        counts=$(awk -F, '/cpu_core/ {printf "%s,", $1; if (min == "" || $5 < min) min = $5} END {print min}' "$out/tmp")
        echo "$round,$p,$k,$n,$gflops,$reps,$counts" | tee -a "$out/runs.csv"
    done
done
rm -f "$out/tmp"
{ echo "--- powermode at end"; powermode status; } >> "$out/meta.txt"
echo "wrote $out"
