#!/usr/bin/env bash
# All-core load test: do the clocks hold under full AVX2 load?
# Runs the vectorized ikj kernel on every CPU for DURATION seconds and samples
# P/E-core clocks, package temperature and throttle events every 2 s.
# Output: results/<date_time>_clocks/clocks.csv and a summary of the second half.
#   DURATION=180 scripts/run/clock_test.sh
# The uncore clock is root-only; watch it in another terminal with:
#   sudo turbostat --quiet --show Busy%,Bzy_MHz,UncMHz,PkgWatt,PkgTmp -i 5
set -euo pipefail
cd "$(dirname "$0")/../.."

DURATION=${DURATION:-180}
P_CPUS=$(seq 0 15)
E_CPUS=$(seq 16 31)

profile=$(powermode status --short)
[[ $profile == bench || $profile == fixed ]] || { echo "run 'powermode bench' or 'powermode fixed' first" >&2; exit 1; }

mhz() { for c in $1; do echo $(( $(</sys/devices/system/cpu/cpu$c/cpufreq/cpuinfo_avg_freq) / 1000 )); done; }
avg() { awk '{s += $1} END {printf "%d", s / NR}'; }
low() { sort -n | head -1; }
pkg_temp() {
    for z in /sys/class/thermal/thermal_zone*; do
        [[ $(<"$z/type") == x86_pkg_temp ]] && echo $(( $(<"$z/temp") / 1000 ))
    done
}
throttles() { cat /sys/devices/system/cpu/cpu*/thermal_throttle/core_throttle_count | awk '{s += $1} END {print s}'; }

out=results/$(date +%Y%m%d_%H%M%S)_clocks
mkdir -p "$out"
{ date; echo "kernel: $(uname -r)"; echo "commit: $(git rev-parse --short HEAD)"; powermode status; } > "$out/meta.txt"

# One endless loop of short ikj runs per CPU (both SMT threads of every P-core, every E-core)
trap 'kill $(jobs -p) 2>/dev/null' EXIT
for c in $P_CPUS $E_CPUS; do
    (while true; do taskset -c "$c" build-gcc/gemm ikj 256 0 0 > /dev/null; done) &
done

echo "t,p_avg,p_min,e_avg,e_min,temp,throttles" | tee "$out/clocks.csv"
start=$SECONDS
while (( SECONDS - start < DURATION )); do
    sleep 2
    p=$(mhz "$P_CPUS"); e=$(mhz "$E_CPUS")
    echo "$((SECONDS - start)),$(avg <<< "$p"),$(low <<< "$p"),$(avg <<< "$e"),$(low <<< "$e"),$(pkg_temp),$(throttles)" \
        | tee -a "$out/clocks.csv"
done

# Steady state = second half of the test
awk -F, -v half=$((DURATION / 2)) 'NR > 1 && $1 >= half {
        n++; pa += $2; ea += $4
        if (!pm || $3 < pm) pm = $3; if (!em || $5 < em) em = $5
        if ($6 > tmax) tmax = $6
        if (!t0) t0 = $7; t1 = $7
    } END {
        printf "steady state (last %d s):\n", half
        printf "  P-cores: avg %d MHz, lowest core %d MHz\n", pa / n, pm
        printf "  E-cores: avg %d MHz, lowest core %d MHz\n", ea / n, em
        printf "  max package temp %d C, new throttle events %d\n", tmax, t1 - t0
    }' "$out/clocks.csv" | tee "$out/summary.txt"
