#!/usr/bin/env bash
# Compiler flag study, step 2: what GCC parallelizes under each flag set and thread count.
# Compile-only (autopar_reports.sh), except F6, which needs a training run for its profile.
# Output: results/<date_time>_autopar_screen/<set>_T<T>/ per flag set and thread count,
#         F6_pgo/ and summary.txt
#   scripts/run/autopar_screen.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

out=results/$(date +%Y%m%d_%H%M%S)_autopar_screen
mkdir -p "$out"
declare -A SETS=(
    [F1_default]=""
    [F2_min2]="--param=parloops-min-per-thread=2"
    [F3_runtime]="--param=parloops-schedule=runtime"
    [F4_graphite]="-floop-parallelize-all"
    [F4b_nest]="-floop-nest-optimize"
    [F5_fastmath]="-ffast-math"
)
for set in $(printf '%s\n' "${!SETS[@]}" | sort); do
    for T in 8 16 24 32; do
        T=$T FLAGS="${SETS[$set]}" OUT="$out/${set}_T$T" scripts/run/autopar_reports.sh > /dev/null
        { echo "== $set T=$T: ${SETS[$set]:-(no extra flags)}"; cat "$out/${set}_T$T/summary.txt"; } \
            >> "$out/summary.txt"
    done
done

# F6, profile-guided: an instrumented serial build runs once at each benchmark size (one P-core),
# then the autopar build (T = 8) is compiled with that profile.
b=build-pgo
pgo=$out/F6_pgo
mkdir -p "$pgo"
cmake -S . -B "$b" -G Ninja -DCMAKE_C_COMPILER=gcc -DGEMM_VARIANT=O3 \
    -DGEMM_EXTRA_FLAGS="-fprofile-generate" > /dev/null
cmake --build "$b" > /dev/null
find "$b" -name "*.gcda" -delete
for kn in "ijk 1024" "ijk 1000" "ikj 2048" "ikj_packed 2048" "micro 2048"; do
    # shellcheck disable=SC2086  # kernel and n as two words
    taskset -c 8 "$b/gemm" $kn 256 0 >> "$pgo/training.txt"
done
cmake -S . -B "$b" -DGEMM_VARIANT=O3_autopar -DGEMM_AUTOPAR_THREADS=8 \
    -DGEMM_EXTRA_FLAGS="-fprofile-use -fopt-info-loop-optimized -fdump-tree-parloops2-details" > /dev/null
cmake --build "$b" > "$pgo/build_log.txt" 2>&1
cp "$b/flags.txt" "$pgo/flags.txt"
{
    echo "== F6_pgo T=8: -fprofile-use (profile from serial training at the benchmark sizes)"
    for src in src/kernels/v*.c; do
        k=$(basename "$src" .c)
        loops=$(grep "kernels/$k.c" "$pgo/build_log.txt" | grep -oE "parallelizing (inner|outer) loop" \
                | awk '{print $2}' | sort | uniq -c | awk '{printf "%s %s, ", $1, $2}' | sed 's/, $//' || true)
        checks=$(grep -ohE "if \(_[0-9]+ > [1-9][0-9]*\)" "$b"/CMakeFiles/gemm.dir/src/kernels/"$k".c.*parloops2 \
                 | grep -oE "[0-9]+\)" | tr -d ')' | sort -nu | tr '\n' ' ' || true)
        printf "%-16s %-18s %s\n" "$k" "${loops:-nothing}" "${checks:+run-time check > ${checks% }}"
    done
    grep -ciE "mismatch|missing-profile" "$pgo/build_log.txt" | sed 's/^/profile warnings: /' || true
} >> "$out/summary.txt"
cat "$out/summary.txt"
echo "wrote $out"
