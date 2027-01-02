#!/usr/bin/env bash
# One P-core, N = 2048: speed, energy and bytes moved between the caches, all from the same runs (about 5 minutes).
# 5 rounds in random order; ijk needs 50 s per run and is in rounds 1, 3 and 5. At least 2 s are timed per run.
# The energy is of the whole CPU package. The counters see the whole process: the warm-up multiply counts as one more.
# Needs once per boot:  sudo sysctl kernel.perf_event_paranoid=2
#                       sudo chmod a+r /sys/class/powercap/intel-rapl:0/energy_uj
# Output: results/<date_time>_one_core/ (times.csv, summary.txt, meta.txt). Best on a text console (quiet.sh).
set -euo pipefail
cd "$(dirname "$0")/../.."
counter=/sys/class/powercap/intel-rapl:0/energy_uj
[[ $(powermode status --short) == fixed ]] || { echo "powermode fixed 3400 2800 3600 first" >&2; exit 1; }
[[ -r $counter ]] || { echo "can't read $counter; see the top of this script" >&2; exit 1; }
[[ $(< /proc/sys/kernel/perf_event_paranoid) -le 2 ]] || { echo "counters are locked; see the top of this script" >&2; exit 1; }
[[ -n ${AWAKE:-} ]] || AWAKE=1 exec systemd-inhibit --what=sleep:idle --why=benchmark "$0" "$@"
. scripts/run/quiet.sh
cmake --build build-gcc > /dev/null
EVENTS=cpu_core/l1d.replacement/u,cpu_core/l2_lines_in.all/u,cpu_core/longest_lat_cache.miss/u,cpu_core/dtlb_load_misses.walk_completed/u
tmp=$(mktemp -d)

one() {  # kernel n: prints reps,seconds,gflops,joules,4 counters
    GEMM_ENERGY=1 OPENBLAS_NUM_THREADS=1 taskset -c 8 perf stat -x, -o "$tmp/perf" -e $EVENTS \
        build-gcc/gemm "$1" "$2" 256 0 > "$tmp/out" 2> "$tmp/joules"
    echo "$(cut -d, -f4-6 "$tmp/out"),$(< "$tmp/joules"),$(grep cpu_core "$tmp/perf" | cut -d, -f1 | paste -sd,)"
}
test=$(one micro 512)
[[ $test =~ ^[0-9.e+,-]+$ ]] || { echo "the counters don't work: $test" >&2; exit 1; }
if [[ ${1:-} == check ]]; then echo "ready: $test"; rm -r "$tmp"; exit 0; fi

out=results/$(date +%Y%m%d_%H%M%S)_one_core; mkdir -p "$out"
trap 'rm -r "$tmp"; screen_back' EXIT
{ date; uname -r; echo "commit: $(git rev-parse --short HEAD)"; gcc --version | head -1; cat build-gcc/flags.txt
  echo "terminal: $(tty)"; powermode status; } > "$out/meta.txt"
echo "round,kernel,reps,seconds,gflops,joules,l1_lines_in,l2_lines_in,l3_misses,tlb_walks" > "$out/times.csv"
echo "running, results go to $out; the screen goes off until the end"
sleep 2; screen_off; sleep 3
for round in 1 2 3 4 5; do
    a=$(< $counter); t0=${EPOCHREALTIME/./}; sleep 3; b=$(< $counter)
    awk -v r=$round -v e=$((b - a)) -v t=$((${EPOCHREALTIME/./} - t0)) \
        'BEGIN {printf "%d,idle,1,%.3f,0,%.3f,,,,\n", r, t / 1e6, e / 1e6}' >> "$out/times.csv"
    for k in $(shuf -e $( ((round % 2)) && echo ijk) ikj ikj_blocked ikj_packed micro micro_avx2 openblas); do
        echo "$round,$k,$(one "$k" 2048)" >> "$out/times.csv"
    done
done
{ echo "--- end"; powermode status; } >> "$out/meta.txt"

python3 - "$out" > "$out/summary.txt" <<'PY'
import collections, csv, statistics as st, sys
g = collections.defaultdict(list)
for x in csv.DictReader(open(sys.argv[1] + "/times.csv")): g[x["kernel"]].append(x)
print("medians       runs GFLOP/s  watts  J/multiply   bytes per FLOP: L2->L1   L3->L2     DRAM   TLB walks/kFLOP")
for k in "idle ijk ikj ikj_blocked ikj_packed micro micro_avx2 openblas".split():
    m = lambda f: st.median(f(x) for x in g[k])
    watts = m(lambda x: float(x["joules"]) / (float(x["seconds"]) * int(x["reps"])))
    if k == "idle": print(f"{k:14}{len(g[k]):4}{'':8}{watts:7.1f}"); continue
    per = lambda c, f: m(lambda x: f * float(x[c]) / (2 * 2048**3 * (int(x["reps"]) + 1)))
    print(f"{k:14}{len(g[k]):4}{m(lambda x: float(x['gflops'])):8.2f}{watts:7.1f}{m(lambda x: float(x['joules']) / int(x['reps'])):12.2f}"
          f"{per('l1_lines_in', 64):25.4f}{per('l2_lines_in', 64):9.4f}{per('l3_misses', 64):9.4f}{per('tlb_walks', 1000):10.4f}")
PY
cat "$out/summary.txt"; echo "wrote $out"
