#!/usr/bin/env bash
# Compiler flag study, second compiler: Clang + Polly (LLVM's polyhedral loop optimizer).
# Polly reads the thread count at run time (OMP_NUM_THREADS), so one build serves every placement.
# It uses LLVM's OpenMP runtime (libomp), whose idle threads spin for a while by default,
# unlike GCC's libgomp here.
#   1. compile-only: Polly's remarks per kernel (which loop nests it could model, why others
#      failed) and whether the object calls the OpenMP runtime, with and without
#      -polly-parallel-force (parallelize even where Polly's cost model says no)
#   2. timed (bench_mt.sh): plain clang -O3 vs Polly on one core, Polly on every placement,
#      with the same 2-minute limit per run as autopar_study.sh
#   active: only step 2 for ijk (the one kernel Polly parallelizes), default vs
#      OMP_WAIT_POLICY=active: libomp's idle threads here go to sleep between parallel loops
# Output: results/<date_time>_polly_reports/ and results/<date_time>_polly/ (or _polly_active/)
#   ROUNDS=5 scripts/run/autopar_polly.sh [active]
set -euo pipefail
cd "$(dirname "$0")/../.."
export TIMEOUT=${TIMEOUT:-120}

for b in clang:O3 polly:O3_polly; do
    cmake -S . -B "build-${b%:*}" -G Ninja -DCMAKE_C_COMPILER=clang -DGEMM_VARIANT="${b#*:}" \
        -DGEMM_EXTRA_FLAGS= > /dev/null
    cmake --build "build-${b%:*}" > /dev/null
done

stamp=$(date +%Y%m%d_%H%M%S)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cfg=$tmp/configs.txt

if [[ ${1:-} == active ]]; then
    {
        echo "serial build-clang 1 ijk 1024 0"
        echo "serial build-polly 1 ijk 1024 0"
        for pt in p8:8 p16:16 e16:16 pe24:24 all32:32; do
            echo "${pt%:*} build-polly ${pt#*:} ijk 1024 0"
            echo "${pt%:*} build-polly ${pt#*:} ijk 1024 0 OMP_WAIT_POLICY=active"
        done
    } > "$cfg"
    OUT=results/${stamp}_polly_active scripts/run/bench_mt.sh "$cfg"
    exit
fi

rep=results/${stamp}_polly_reports
mkdir -p "$rep"
POLLY=(-O3 -march=native -falign-loops=64 -fopenmp -mllvm -polly -mllvm -polly-parallel)
{
    echo "date: $(date)"
    echo "commit: $(git rev-parse --short HEAD 2>/dev/null || echo none)"
    echo "clang: $(clang --version | head -1)"
    echo "flags: ${POLLY[*]} [-mllvm -polly-parallel-force]"
} > "$rep/meta.txt"
printf "%-16s %-15s %s\n" kernel polly polly+force > "$rep/summary.txt"
for src in src/kernels/v*.c; do
    k=$(basename "$src" .c)
    verdict=()
    for force in "" "-mllvm -polly-parallel-force"; do
        name=polly${force:+_force}
        # shellcheck disable=SC2086  # $force is two words or none
        clang "${POLLY[@]}" $force -Rpass=polly -Rpass-missed=polly -Rpass-analysis=polly \
            -c -o "$tmp/$k.o" "$src" 2>&1 | grep remark | sed 's|^.*src/kernels/||' | sort -u \
            > "$rep/${name}_$k.txt" || true
        verdict+=("$(nm "$tmp/$k.o" | grep -qE 'GOMP|kmpc' && echo "parallel code" || echo nothing)")
    done
    printf "%-16s %-15s %s\n" "$k" "${verdict[0]}" "${verdict[1]}" >> "$rep/summary.txt"
done
cat "$rep/summary.txt"

{
    for b in build-clang build-polly; do
        echo "serial $b 1 ijk 1024 0"
        for k in "ikj 0" "ikj_packed 256" "micro 256"; do echo "serial $b 1 ${k% *} 2048 ${k#* }"; done
    done
    for pt in p8:8 p16:16 e16:16 pe24:24 all32:32; do
        p=${pt%:*} T=${pt#*:}
        echo "$p build-polly $T ijk 1024 0"
        for k in "ikj 0" "ikj_packed 256" "micro 256"; do echo "$p build-polly $T ${k% *} 2048 ${k#* }"; done
    done
} > "$cfg"
OUT=results/${stamp}_polly scripts/run/bench_mt.sh "$cfg"
