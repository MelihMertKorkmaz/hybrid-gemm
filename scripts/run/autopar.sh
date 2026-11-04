#!/usr/bin/env bash
# Auto-parallelization experiment: GCC -ftree-parallelize-loops and Clang Polly against
# their serial builds and multithreaded OpenBLAS. Needs the builds
#   build-gcc, build-clang (O3), build-polly (O3_polly), build-autopar-{8,16,24,32} (O3_autopar)
# GCC fixes the thread count at compile time, so each placement uses the build for its count.
# Which loops each compiler parallelized: scripts/run/autopar_reports.sh
#   ROUNDS=5 scripts/run/autopar.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

cfg=$(mktemp)
trap 'rm -f "$cfg"' EXIT
{
    # serial references, same machine state
    for k in ijk ijk_restrict; do
        echo "serial build-gcc 1 $k 1024 0"
        echo "serial build-clang 1 $k 1024 0"
    done
    for n in 1024 2048; do
        echo "serial build-gcc 1 ikj_restrict $n 0"
        echo "serial build-gcc 1 openblas $n 0"
    done
    # every placement: ijk (n = 1024 only: serial ijk is slow), ikj, OpenBLAS
    for p in p8:8 p16:16 e16:16 pe24:24 all32:32; do
        IFS=: read -r place t <<< "$p"
        echo "$place build-autopar-$t $t ijk_restrict 1024 0"
        echo "$place build-polly $t ijk 1024 0"
        echo "$place build-polly $t ijk_restrict 1024 0"
        for n in 1024 2048; do
            echo "$place build-autopar-$t $t ikj_restrict $n 0"
            echo "$place build-gcc $t openblas $n 0"
        done
    done
    # GCC chose loops that its run-time check never runs in parallel: confirm on P-cores
    for k in ikj_packed_restrict micro; do
        echo "serial build-gcc 1 $k 2048 256"
        echo "p8 build-autopar-8 8 $k 2048 256"
    done
    echo "p8 build-autopar-8 8 ijk 1024 0"   # no restrict: nothing parallelized
} > "$cfg"

OUT=results/$(date +%Y%m%d_%H%M%S)_autopar scripts/run/bench_mt.sh "$cfg"
