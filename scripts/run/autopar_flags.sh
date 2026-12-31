#!/usr/bin/env bash
# Compiler flag study, last step: every flag set timed on every kernel (FR-13), same size for all, N = 1024.
#   base      -O3, one core                            par       + -ftree-parallelize-loops=T
#   min2      par + lower threshold                     dyn       par + schedule=runtime, run with dynamic
#   graphite  -floop-parallelize-all -floop-nest-optimize
#   fastmath  -ffast-math                               pgo       profile from one serial run of each kernel
# graphite, fastmath and pgo are built twice: for one core, and together with par.
# A run is stopped after TIMEOUT s (warm-up + timed multiply), more than 5x the slowest serial kernel.
# Same conditions as final.sh: screen off, don't touch the laptop.
# Output: results/<date_time>_autopar_flags/ (bench_mt.sh) + parallel_loops.txt: thread functions GCC made per kernel
#   ROUNDS=5 scripts/run/autopar_flags.sh          (PREPARE=1: only build)
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ -n ${PREPARE:-} || $(powermode status --short) == fixed ]] || { echo "powermode fixed first" >&2; exit 1; }
[[ -n ${AWAKE:-} ]] || AWAKE=1 exec systemd-inhibit --what=sleep:idle --why=benchmark "$0" "$@"
. scripts/run/quiet.sh
export TIMEOUT=${TIMEOUT:-40} ROUNDS=${ROUNDS:-5}
kernels="ijk:0 ikj:0 ikj_blocked:256 ikj_packed:256 micro:256"
graphite="-floop-parallelize-all -floop-nest-optimize"

build() { # build <set> <threads: 1 = no parallelization> [extra flags]
    local v="-DGEMM_VARIANT=O3"
    (( $2 == 1 )) || v="-DGEMM_VARIANT=O3_autopar -DGEMM_AUTOPAR_THREADS=$2"
    # shellcheck disable=SC2086  # $v is two words
    cmake -S . -B "build-flags-$1-$2" -G Ninja -DCMAKE_C_COMPILER=gcc $v -DGEMM_EXTRA_FLAGS="${3:-}" > /dev/null
    cmake --build "build-flags-$1-$2" --target gemm > "build-flags-$1-$2/build.log" 2>&1
}
cmake --build build-gcc > /dev/null
build base 1
for T in 1 8 32; do
    if (( T > 1 )); then
        build par $T
        build min2 $T --param=parloops-min-per-thread=2
        build dyn $T --param=parloops-schedule=runtime
    fi
    build graphite $T "$graphite"
    build fastmath $T -ffast-math
done
if [[ ! -f build-flags-pgo-1/profiled || -n $(find src CMakeLists.txt -newer build-flags-pgo-1/profiled) ]]; then
    build pgo 1 -fprofile-generate
    find build-flags-pgo-1 -name '*.gcda' -delete
    for kb in $kernels; do taskset -c 8 build-flags-pgo-1/gemm "${kb%:*}" 1024 "${kb#*:}" 0; done > build-flags-pgo-1/training.txt
    touch build-flags-pgo-1/profiled
fi
for T in 8 32; do  # the profile lies beside the object files
    (cd build-flags-pgo-1 && find . -name '*.gcda' | cpio -pdum --quiet ../build-flags-pgo-$T)
    build pgo $T -fprofile-use
done
build pgo 1 -fprofile-use
! grep -hE 'missing-profile|mismatch' build-flags-pgo-*/build.log || { echo "profile not used" >&2; exit 1; }

list=$(mktemp); loops=$(mktemp)
trap 'rm -f "$list" "$loops"' EXIT
for d in build-flags-*; do
    set=${d#build-flags-} T=${d##*-}; set=${set%-*}
    case $T in 1) p=serial ;; 8) p=p8 ;; 32) p=all32 ;; esac
    for kb in $kernels; do
        echo "$p $d $T ${kb%:*} 1024 ${kb#*:}$([[ $set != dyn ]] || echo ' OMP_SCHEDULE=dynamic')"
        echo "$d ${kb%:*} $(nm "$d/gemm" | grep -cE " gemm_${kb%:*}\._loopfn" || true)" >> "$loops"
    done
done > "$list"
for d in build-flags-*; do "$d/gemm" micro 100 > /dev/null || { echo "wrong result: $d" >&2; exit 1; }; done
echo "$(wc -l < "$list") configurations"
[[ -z ${PREPARE:-} ]] || { cat "$loops"; exit 0; }

out=results/$(date +%Y%m%d_%H%M%S)_autopar_flags
echo "running, messages go to build-gcc/final.log; the screen goes off until the end"
sleep 2; screen_off; sleep 3
OUT=$out scripts/run/bench_mt.sh "$list" > build-gcc/final.log 2>&1 || { screen_back; tail -3 build-gcc/final.log; exit 1; }
screen_back
cp "$loops" "$out/parallel_loops.txt"
grep -E '^wrote|FAILED' build-gcc/final.log
