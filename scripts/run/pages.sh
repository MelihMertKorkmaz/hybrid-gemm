#!/usr/bin/env bash
# Why do single trials of the simple loops drop? Every trial is a new process and gets other 4 KB pages from Linux, and
# 5 bits of the page's physical address take part in choosing the L2 set. A 2 MB page fixes all of these bits.
# Each kernel with 4 KB and with 2 MB pages in random order, 30 rounds (about 10 minutes).
# Lines of B per L2 set (16 places), by address arithmetic:       4 KB pages      2 MB pages
#   v0, N = 512   one column of B                                 8 on average    always 8: fast every time
#   v2, N = 1024  one 256 x 256 tile                              8 on average    always 8
#   v2, N = 2048  (p2, p3: the same tile, 8 P-cores)              8 on average    always 16: steady, but full
#   v1, p1      no tiles               p2 on 24 cores  8 pieces for 24 threads, should jump with both
#   v3, p6      packed, for comparison
# GEMM_BIG_PAGES puts each matrix on its own 2 MB pages (Linux setting "madvise", no admin rights); pages.txt shows
# how much was given. The other runs use the normal allocation of the harness.
# Output: results/<date_time>_pages/ (as bench_mt.sh, plus pages.txt and summary.txt). Best on a text console (quiet.sh).
#   ROUNDS=30 scripts/run/pages.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $(powermode status --short) == fixed ]] || { echo "powermode fixed first" >&2; exit 1; }
[[ -n ${AWAKE:-} ]] || AWAKE=1 exec systemd-inhibit --what=sleep:idle --why=benchmark "$0" "$@"
. scripts/run/quiet.sh
cmake --build build-gcc > /dev/null
cmake --build build-p6-static > /dev/null
export OUT=${OUT:-results/$(date +%Y%m%d_%H%M%S)_pages} ROUNDS=${ROUNDS:-30} TIMEOUT=120
big=GEMM_BIG_PAGES=1
mkdir -p "$OUT"
tmp=$(mktemp)
trap 'rm -f "$tmp"; screen_back' EXIT

while read -r cfg; do echo "$cfg"; echo "$cfg $big"; done > "$tmp" <<'CONFIGS'
serial build-gcc 1 ijk 512 0
serial build-gcc 1 ikj 2048 0
serial build-gcc 1 ikj_blocked 1024 256
serial build-gcc 1 ikj_blocked 2048 256
serial build-gcc 1 ikj_packed 2048 256
p8 build-gcc 8 ikj_omp 2048 0 OMP_SCHEDULE=static
p8 build-gcc 8 blocked_ii_omp 2048 256 OMP_SCHEDULE=static
p8 build-gcc 8 blocked_i_omp 2048 256 OMP_SCHEDULE=static
pe24 build-gcc 24 blocked_ii_omp 2048 256 OMP_SCHEDULE=dynamic
p8 build-p6-static 8 micro_pieces_omp 2048 256 OMP_SCHEDULE=static OMP_WAIT_POLICY=active
CONFIGS

# the most memory on 2 MB pages that one process had while it ran
big_pages() {
    local max=0 kb
    env "$1" taskset -c 8 build-gcc/gemm $3 256 0 > /dev/null & local pid=$!
    while kb=$(awk '/^AnonHugePages/ {print $2}' /proc/$pid/smaps_rollup 2>/dev/null) && [[ -n $kb ]]; do
        (( kb <= max )) || max=$kb
        sleep 0.02
    done
    wait $pid
    echo "$2, $3: $((max / 1024)) MB on 2 MB pages"
}
check_pages() {  # all three matrices: 6 MB (N = 512, one page each) and 48 MB (N = 2048)
    for k in "ijk 512" "ikj_blocked 2048"; do big_pages PAGES=4k "4k runs, $1" "$k"; big_pages $big "2m runs, $1" "$k"; done
}

echo "running, results go to $OUT; the screen goes off until the end"
sleep 2; screen_off; sleep 3
check_pages before > "$OUT/pages.txt"
scripts/run/bench_mt.sh "$tmp" > build-gcc/pages.log 2>&1 || { screen_back; tail -3 build-gcc/pages.log; exit 1; }
check_pages after >> "$OUT/pages.txt"

# a drop = more than 10 % below the kernel's fastest trial with either page size
python3 - "$OUT" > "$OUT/summary.txt" <<'PY'
import collections, csv, statistics as st, sys
g = collections.defaultdict(list)
for x in csv.DictReader(open(sys.argv[1] + "/times.csv")):
    if x["round"] != "0":
        g[x["kernel"], int(x["n"]), x["placement"], "2m" if "BIG_PAGES" in x["env"] else "4k"].append(float(x["gflops"]))
print(f"{'kernel':18}{'n':6}{'on':8}pages  median   min   max   CV %  drops")
for k, n, p, size in sorted(g):
    v, best = g[k, n, p, size], max(g[k, n, p, "4k"] + g[k, n, p, "2m"])
    cv = 100 * st.stdev(v) / st.mean(v) if len(v) > 1 else 0
    print(f"{k:18}{n:<6}{p:8}{size:5}{st.median(v):8.1f}{min(v):6.0f}{max(v):6.0f}{cv:7.1f}  {sum(a < .9 * best for a in v)} of {len(v)}")
PY
cat "$OUT/pages.txt" "$OUT/summary.txt"
echo "wrote $OUT"
