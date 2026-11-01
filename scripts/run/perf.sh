#!/usr/bin/env bash
# Hardware counters for every kernel x size (one run each, correctness check off).
# Needs once per boot: sudo sysctl kernel.perf_event_paranoid=2
# Output: results/<date_time>_perf/perf.csv  (kernel,n,value,unit,event,...)
set -euo pipefail
cd "$(dirname "$0")/../.."

KERNELS=${KERNELS:-"ijk ikj ikj_blocked ikj_packed"}
SIZES=${SIZES:-"256 512 1024 2048"}
BLOCK=${BLOCK:-256}
CPU=${CPU:-8}

# Two groups of <= 5 events, so each event is counted the whole time (no multiplexing)
FLOPS="cycles,instructions,fp_arith_inst_retired.scalar_single,fp_arith_inst_retired.128b_packed_single,fp_arith_inst_retired.256b_packed_single"
MEMORY="l1d.replacement,l2_lines_in.all,longest_lat_cache.miss,dtlb_load_misses.walk_completed"

profile=$(powermode status --short)
[[ $profile == fixed || ${ALLOW_TURBO:-0} == 1 && $profile == bench ]] \
    || { echo "run 'powermode fixed P E U' first (see docs/methodology.md)" >&2; exit 1; }

out=results/$(date +%Y%m%d_%H%M%S)_perf
mkdir -p "$out"
{
    echo "date: $(date)"
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)"
    echo "compiler: $(gcc --version | head -1)"
    echo "kernel: $(uname -r)"
    echo "flags: $(cat build-gcc/flags.txt)"
    echo "openblas: $(OPENBLAS_NUM_THREADS=1 build-gcc/blas_sgemm | grep config)"
    echo "cpu: $CPU  block: $BLOCK  perf_event_paranoid: $(cat /proc/sys/kernel/perf_event_paranoid)"
    echo "--- powermode at start"
    powermode status
} > "$out/meta.txt"
echo "kernel,n,value,unit,event,run_time,pct_running,metric,metric_unit" > "$out/perf.csv"
for k in $KERNELS; do
    for n in $SIZES; do
        for events in "$FLOPS" "$MEMORY"; do
            # cpu_core/.../u = P-core counters, user space only
            # perf itself runs on CPU 8, so the program never starts on an E-core
            OPENBLAS_NUM_THREADS=1 taskset -c "$CPU" perf stat -x, -o "$out/tmp" -e "$(sed 's|[^,]*|cpu_core/&/u|g' <<< "$events")" \
                build-gcc/gemm "$k" "$n" "$BLOCK" 0 > /dev/null
            grep -v '^#' "$out/tmp" | grep . | sed "s|^|$k,$n,|" >> "$out/perf.csv"
        done
        echo "$k $n done"
    done
done
rm "$out/tmp"
echo "wrote $out"
