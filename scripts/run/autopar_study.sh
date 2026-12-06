#!/usr/bin/env bash
# Compiler flag study, step 3: the timed runs. Run D (Graphite) is results/20261206_185845_graphite_check.
#   A  default -ftree-parallelize-loops on every placement, OpenBLAS beside it
#   B  --param=parloops-min-per-thread=2: loops GCC kept serial now run in parallel
#   C  --param=parloops-schedule=runtime with OMP_SCHEDULE static, dynamic, dynamic,8, guided (ijk)
#   E  OMP_WAIT_POLICY=active for the slow cases of A and B (compare with A and B)
# B and E use smaller N where one multiply would otherwise take minutes (~15 us per fork/join);
# every run carries serial references at its own sizes. Builds are refreshed first.
# A run is stopped after TIMEOUT s (warm-up + timed multiply), i.e. about 1 min per multiply:
# ~100x the slowest serial reference (ikj N=2048, 0.66 s). results/20261206_200549_autopar_A
# ran without a limit.
# Output: results/<date_time>_autopar_<run>/ for each run (bench_mt.sh)
#   ROUNDS=5 scripts/run/autopar_study.sh [A B C E]
set -euo pipefail
cd "$(dirname "$0")/../.."
export TIMEOUT=${TIMEOUT:-120}

build() {   # build <dir> <threads> [extra flags]
    cmake -S . -B "$1" -G Ninja -DCMAKE_C_COMPILER=gcc -DGEMM_VARIANT=O3_autopar \
        -DGEMM_AUTOPAR_THREADS="$2" -DGEMM_EXTRA_FLAGS="${3:-}" > /dev/null
    cmake --build "$1" > /dev/null
}
cmake --build build-gcc > /dev/null
for T in 8 16 24 32; do build build-autopar-$T $T; done
for T in 8 32; do build build-autopar-min2-$T $T --param=parloops-min-per-thread=2; done
for T in 8 24 32; do build build-autopar-rt-$T $T --param=parloops-schedule=runtime; done

PLACES="p8:8 p16:16 e16:16 pe24:24 all32:32"

configs_A() {
    echo "serial build-gcc 1 ijk 1024 0"
    for k in "ikj 0" "ikj_packed 256" "micro 256" "openblas 0"; do echo "serial build-gcc 1 ${k% *} 2048 ${k#* }"; done
    for pt in $PLACES; do
        p=${pt%:*} T=${pt#*:}
        echo "$p build-autopar-$T $T ijk 1024 0"
        echo "$p build-autopar-$T $T ikj 2048 0"
        echo "$p build-autopar-$T $T ikj_packed 2048 256"
        echo "$p build-autopar-$T $T micro 2048 256"
        echo "$p build-gcc $T openblas 2048 0"
    done
}

configs_B() {
    echo "serial build-gcc 1 ikj 1024 0"
    echo "serial build-gcc 1 ikj_packed 512 256"
    echo "serial build-gcc 1 micro 256 256"
    echo "serial build-gcc 1 micro 2048 256"
    echo "all32 build-autopar-min2-32 32 ikj 1024 0"
    echo "p8 build-autopar-min2-8 8 ikj_packed 512 256"
    echo "all32 build-autopar-min2-32 32 ikj_packed 512 256"
    echo "p8 build-autopar-min2-8 8 micro 256 256"       # also splits the micro-kernel's 16-wide loop
    echo "all32 build-autopar-min2-32 32 micro 2048 256"  # packing loops only
}

configs_C() {
    echo "serial build-gcc 1 ijk 1000 0"
    for pt in p8:8 pe24:24 all32:32; do
        p=${pt%:*} T=${pt#*:}
        echo "$p build-autopar-$T $T ijk 1000 0"   # compile-time static schedule, for reference
        for s in static dynamic dynamic,8 guided; do
            echo "$p build-autopar-rt-$T $T ijk 1000 0 OMP_SCHEDULE=$s"
        done
    done
}

configs_E() {
    echo "serial build-gcc 1 ikj 2048 0"
    echo "serial build-gcc 1 ikj 1024 0"
    echo "serial build-gcc 1 ikj_packed 512 256"
    echo "serial build-gcc 1 micro 256 256"
    for pt in p8:8 p16:16 e16:16; do
        echo "${pt%:*} build-autopar-${pt#*:} ${pt#*:} ikj 2048 0 OMP_WAIT_POLICY=active"
    done
    echo "all32 build-autopar-min2-32 32 ikj 1024 0 OMP_WAIT_POLICY=active"
    echo "p8 build-autopar-min2-8 8 ikj_packed 512 256 OMP_WAIT_POLICY=active"
    echo "p8 build-autopar-min2-8 8 micro 256 256 OMP_WAIT_POLICY=active"
}

stamp=$(date +%Y%m%d_%H%M%S)
cfg=$(mktemp -d)
trap 'rm -rf "$cfg"' EXIT
runs=${*:-A B C E}
for r in $runs; do
    "configs_$r" > "$cfg/$r.txt"
    OUT=results/${stamp}_autopar_$r scripts/run/bench_mt.sh "$cfg/$r.txt"
done
