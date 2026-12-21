#!/usr/bin/env bash
# Compiler flag study, run F: does GCC parallelize more when it knows the sizes?
# Same loops as v1, v2 and v5, but with a constant N = 2048 (v1, v2 also as 2-D arrays): src/const_n/.
#   1. compile-only: which loops GCC and Polly parallelize, also for ikj with only one of the
#      two changes (constant N, 2-D arrays)
#   2. timed (bench_mt.sh): serial references, then default autopar on every placement, plus a
#      dynamic schedule where the default (static) one may wait for the slower E-cores
# Output: results/<date_time>_autopar_F_reports/ and results/<date_time>_autopar_F/
#   ROUNDS=5 scripts/run/autopar_const.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
export TIMEOUT=${TIMEOUT:-120}
NC=2048

build() {   # build <dir> <variant> <threads> [extra flags]
    cmake -S . -B "$1" -G Ninja -DCMAKE_C_COMPILER=gcc -DGEMM_VARIANT="$2" \
        -DGEMM_AUTOPAR_THREADS="$3" -DGEMM_EXTRA_FLAGS="${4:-}" -DGEMM_CONST_N=$NC > /dev/null
    cmake --build "$1" > /dev/null
}
build build-const O3 1
for T in 8 16 24 32; do build build-const-autopar-$T O3_autopar $T; done
for T in 8 24 32; do build build-const-autopar-rt-$T O3_autopar $T --param=parloops-schedule=runtime; done
for b in build-const build-const-autopar-{8,16,24,32} build-const-autopar-rt-{8,24,32}; do
    ctest --test-dir $b > /dev/null || { echo "wrong result in $b" >&2; exit 1; }
done

stamp=$(date +%Y%m%d_%H%M%S)
rep=results/${stamp}_autopar_F_reports
mkdir -p "$rep"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# ikj with only one of the two changes
sed 's/void gemm_ikj(int n,/enum { n = GEMM_CONST_N };\nvoid gemm_ikj(int n_,/' src/kernels/v1_ikj.c > "$tmp/ikj_only_const.c"
cat > "$tmp/ikj_only_2d.c" <<'C'
void ikj(int n, const float (*restrict A)[n], const float (*restrict B)[n], float (*restrict C)[n])
{
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            float a = A[i][k];
            for (int j = 0; j < n; j++)
                C[i][j] += a * B[k][j];
        }
}
C
base=(-O3 -march=native -falign-loops=64 -fopenmp -DGEMM_CONST_N=$NC -Isrc/kernels -c -o "$tmp/o.o")
{
    echo "date: $(date)"
    echo "commit: $(git rev-parse --short HEAD)"
    echo "gcc: $(gcc --version | head -1)"
    echo "clang: $(clang --version | head -1)"
    echo "flags: ${base[*]:0:5}; T = 8"
} > "$rep/meta.txt"
for src in src/kernels/v1_ikj.c "$tmp/ikj_only_const.c" "$tmp/ikj_only_2d.c" src/const_n/v*.c; do
    echo "== ${src/$tmp/variant}"
    for x in "" --param=parloops-min-per-thread=2 -floop-parallelize-all; do
        echo "gcc ${x:-default}:"
        # shellcheck disable=SC2086  # $x is one flag or none
        gcc "${base[@]}" -ftree-parallelize-loops=8 $x -fopt-info-loop-optimized "$src" 2>&1 \
            | grep paralleliz | sed "s|^.*/|    |" | sort -u || echo "    nothing"
    done
    clang "${base[@]}" -mllvm -polly -mllvm -polly-parallel "$src" 2> /dev/null
    echo "polly: $(nm "$tmp/o.o" | grep -qE 'GOMP|kmpc' && echo "parallel code" || echo nothing)"
done > "$rep/summary.txt"
cp "$tmp"/ikj_only_*.c "$rep/"
cat "$rep/summary.txt"

{
    for k in "ikj 2048 0" "ikj_blocked 2048 256" "micro 2048 256"; do
        echo "serial build-gcc 1 $k"
        echo "serial build-const 1 $k"
        for pt in p8:8 p16:16 e16:16 pe24:24 all32:32; do
            echo "${pt%:*} build-const-autopar-${pt#*:} ${pt#*:} $k"
        done
    done
    echo "p8 build-autopar-8 8 ikj_blocked 2048 256"   # any-size v2, not timed in run A
    for pt in p8:8 pe24:24 all32:32; do
        for k in "ikj 2048 0" "ikj_blocked 2048 256"; do
            echo "${pt%:*} build-const-autopar-rt-${pt#*:} ${pt#*:} $k OMP_SCHEDULE=dynamic"
        done
    done
} > "$tmp/configs.txt"
OUT=results/${stamp}_autopar_F scripts/run/bench_mt.sh "$tmp/configs.txt"
