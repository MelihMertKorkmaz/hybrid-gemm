#!/usr/bin/env bash
# The final run for the report: every kernel under the same conditions in one session.
#   part 1: one core (10 rounds)   part 2: compiler flags   part 3: OpenMP and OpenBLAS, N = 256 to 4096
#   part 4: speed by thread count, and p6 against splits by core speed (p7)   part 5: energy (energy.sh)
# Run it again on another day to see how well the numbers repeat.
# Output: results/<date_time>_final_{1_serial,2_autopar,3_omp,4_scaling}/ and <date_time>_energy/
# The laptop's screen is switched off for the run (it slows the P-cores) and restored at the end:
# don't touch the laptop meanwhile. clocks.csv records whether it stayed off.
# Works on the desktop and, quieter, on a text console (see quiet.sh). Messages go to build-gcc/final.log.
#   ROUNDS=5 scripts/run/final.sh [1_serial 2_autopar 3_omp 4_scaling 5_energy]     (default: parts 1 to 4)
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $(powermode status --short) == fixed ]] || { echo "powermode fixed first" >&2; exit 1; }
# keep the laptop from going to sleep during the run
[[ -n ${AWAKE:-} ]] || AWAKE=1 exec systemd-inhibit --what=sleep:idle --why=benchmark "$0" "$@"
. scripts/run/quiet.sh
export TIMEOUT=${TIMEOUT:-120}

builds="build-gcc build-p6-static build-const $(echo build-autopar-{8,24,32} build-const-autopar-{8,24,32} build-const-autopar-rt-{8,24,32})"
cmake -S . -B build-p6-static -G Ninja -DCMAKE_C_COMPILER=gcc -DGEMM_EXTRA_FLAGS=-DSCHED=static > /dev/null
for b in $builds; do cmake --build $b > /dev/null; done
ctest --test-dir build-gcc > /dev/null && ctest --test-dir build-p6-static > /dev/null \
    || { echo "wrong result" >&2; exit 1; }

PLACES="p8:8 pe24:24 all32:32"
SIZES="256 512 1024 1536 2048 3000 4096"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"; screen_back' EXIT

for n in 256 512 1024 2048; do
    echo "serial build-gcc 1 ijk $n 0"
    echo "serial build-gcc 1 ikj $n 0"
    for k in ikj_blocked ikj_packed micro_avx2; do echo "serial build-gcc 1 $k $n 256"; done
done > "$tmp/1_serial"
for n in $SIZES; do
    echo "serial build-gcc 1 micro $n 256"
    echo "serial build-gcc 1 openblas $n 0"
done >> "$tmp/1_serial"

{
    for k in "ikj 2048 0" "ikj_blocked 2048 256" "micro 2048 256"; do echo "serial build-const 1 $k"; done
    for pt in $PLACES; do
        p=${pt%:*} t=${pt#*:}
        for k in "ijk 1024 0" "ikj 2048 0" "ikj_blocked 2048 256" "ikj_packed 2048 256" "micro 2048 256"; do
            echo "$p build-autopar-$t $t $k"
        done
        for k in "ikj 2048 0" "ikj_blocked 2048 256"; do
            echo "$p build-const-autopar-rt-$t $t $k OMP_SCHEDULE=dynamic"
        done
        echo "$p build-const-autopar-$t $t micro 2048 256"
    done
} > "$tmp/2_autopar"

for pt in $PLACES; do
    p=${pt%:*} t=${pt#*:}
    for k in "ikj_omp 2048 0" "blocked_ii_omp 2048 256" "blocked_i_omp 2048 256"; do
        for s in static dynamic; do echo "$p build-gcc $t $k OMP_SCHEDULE=$s"; done
    done
    for n in $SIZES; do
        echo "$p build-gcc $t micro_jr_omp $n 256 OMP_SCHEDULE=dynamic"
        echo "$p build-gcc $t micro_pack_omp $n 256 OMP_SCHEDULE=dynamic"
        for w in passive active; do
            echo "$p build-gcc $t micro_pieces_omp $n 256 OMP_WAIT_POLICY=$w"
            echo "$p build-p6-static $t micro_pieces_omp $n 256 OMP_SCHEDULE=static OMP_WAIT_POLICY=$w"
        done
        echo "$p build-gcc $t openblas $n 0"
        echo "$p build-gcc $t openblas $n 0 GEMM_BLAS_PIN=1"
    done
done > "$tmp/3_omp"

{
    for n in 512 2048; do
        for pt in serial:1 p2:2 p4:4 p8:8 p16:16 e1:1 e2:2 e4:4 e8:8 e16:16 pe24:24 all32:32; do
            echo "${pt%:*} build-gcc ${pt#*:} micro_pieces_omp $n 256 OMP_WAIT_POLICY=active"
            echo "${pt%:*} build-gcc ${pt#*:} openblas $n 0 GEMM_BLAS_PIN=1"
        done
    done
    for n in 1024 2048; do  # GEMM_P_SPEED = share of a P-core thread; with SMT two threads share a core
        for w in 2.5 2.8 3.1; do echo "pe24 build-gcc 24 micro_weighted_omp $n 256 OMP_WAIT_POLICY=active GEMM_P_SPEED=$w"; done
        for w in 1.3 1.5 1.7; do echo "all32 build-gcc 32 micro_weighted_omp $n 256 OMP_WAIT_POLICY=active GEMM_P_SPEED=$w"; done
        for pt in pe24:24 all32:32; do
            echo "${pt%:*} build-p6-static ${pt#*:} micro_pieces_omp $n 256 OMP_SCHEDULE=static OMP_WAIT_POLICY=active"
        done
    done
    for pt in pe24:24 all32:32; do echo "${pt%:*} build-gcc ${pt#*:} micro_pieces_omp 1024 256 OMP_WAIT_POLICY=active"; done
} > "$tmp/4_scaling"

for part in "$@"; do  # find problems before the screen goes off
    [[ $part == 5_energy || -f $tmp/$part ]] || { echo "no part called $part" >&2; exit 1; }
    [[ $part != 5_energy ]] || scripts/run/energy.sh check
done

log=build-gcc/final.log
echo "running, messages go to $log; the screen goes off until the end"
sleep 2
screen_off
sleep 3
! grep -qx On /sys/class/drm/card*-eDP-1/dpms || echo "note: the screen did not switch off"
stamp=$(date +%Y%m%d_%H%M%S)
for part in "${@:-1_serial}" $([[ $# == 0 ]] && echo 2_autopar 3_omp 4_scaling); do
    if [[ $part == 5_energy ]]; then
        scripts/run/energy.sh > $log 2>&1 || { screen_back; tail -3 $log; exit 1; }
        grep '^wrote' $log
        continue
    fi
    ROUNDS=${ROUNDS:-$([[ $part == 1_serial ]] && echo 10 || echo 5)} \
    OUT=results/${stamp}_final_$part scripts/run/bench_mt.sh "$tmp/$part" > $log 2>&1 \
        || { screen_back; tail -3 $log; exit 1; }
    grep -E '^wrote|FAILED' $log
done
