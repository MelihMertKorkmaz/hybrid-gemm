#!/usr/bin/env bash
# Correctness of every kernel, beyond ctest: many sizes and thread counts, a Clang build, a build that
# detects memory errors, and three broken copies that the check must reject. Nothing is timed.
# Output: results/<date_time>_checks/checks.csv and summary.txt
set -euo pipefail
cd "$(dirname "$0")/../.."
out=results/$(date +%Y%m%d_%H%M%S)_checks; mkdir -p "$out"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
{ date; uname -r; git rev-parse --short HEAD; gcc --version | head -1; clang --version | head -1; } > "$out/meta.txt"

build() { cmake -S "$1" -B "$tmp/$2" -G Ninja "${@:3}" > /dev/null && cmake --build "$tmp/$2" > /dev/null; }
broken() { # broken <name> <file> <old text> <new text>: a copy of the project with one mistake in it
    mkdir "$tmp/src_$1"; cp -r CMakeLists.txt src tests "$tmp/src_$1/"
    f=$tmp/src_$1/src/kernels/$2
    python3 - "$f" "$3" "$4" <<< 'import sys; f, a, b = sys.argv[1:]; s = open(f).read(); assert s.count(a) == 1; open(f, "w").write(s.replace(a, b))'
    diff "src/kernels/$2" "$f" > "$out/$1.diff" || true
    build "$tmp/src_$1" "$1" -DCMAKE_C_COMPILER=gcc
}
build . gcc -DCMAKE_C_COMPILER=gcc
build . clang -DCMAKE_C_COMPILER=clang
build . memcheck -DCMAKE_C_COMPILER=gcc "-DGEMM_EXTRA_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all"
broken broken_race p1_ikj_omp.c $'schedule(runtime) /* OMP_SCHEDULE picks static, dynamic, ... */\n    for (int i = 0; i < n; i++)\n        for' \
    $'if(0)\n    for (int i = 0; i < n; i++)\n#pragma omp parallel for\n        for'
broken broken_nowait p6_micro_pieces_omp.c 'schedule(SCHED, PIECE)' 'schedule(SCHED, PIECE) nowait'
broken broken_edge p6_micro_pieces_omp.c 'min(MR, mc - ir), min(NR, nc - jr)' 'min(MR, mc - ir), min(NR, nc - jr) - (nc - jr < NR)'

one() { # one <build> <kernel> <n> <block> <threads>
    rc=0; line=$(OMP_NUM_THREADS=$5 OPENBLAS_NUM_THREADS=$5 timeout 100 "$tmp/$1/gemm" "$2" "$3" "$4" 1 2> /dev/null) || rc=$?
    echo "$1,$2,$3,$4,$5,$(cut -d, -f7 <<< "$line"),$([[ $rc == 0 ]] && echo pass || echo "FAIL($rc)")"
}
export -f one; export tmp
par="ikj_omp blocked_ii_omp blocked_i_omp micro_jr_omp micro_pack_omp micro_pieces_omp micro_weighted_omp"
ser="ijk ikj ikj_blocked ikj_packed micro micro_avx2"
{
    for k in $par openblas; do for n in 1 5 6 16 17 97 257 673 1000; do for b in 16 256; do for t in 1 2 3 7 8 16 24 31 32; do
        echo gcc $k $n $b $t; done; done; done; done
    for k in $ser; do for n in 1 5 6 16 17 97 257 673 1000; do for b in 16 256; do echo gcc $k $n $b 1; done; done; done
    for k in $par $ser; do for n in 7 97 257 673; do for b in 16 256; do for t in 1 24; do
        echo clang $k $n $b $t; echo memcheck $k $n $b $t; done; done; done; done
    for i in 1 2 3 4 5 6 7 8 9 10; do
        echo broken_race ikj_omp 1000 0 8; echo broken_nowait micro_pieces_omp 1000 256 24; echo broken_edge micro_pieces_omp 1000 256 24
    done
} > "$tmp/list"
echo "build,kernel,n,block,threads,error,result" > "$out/checks.csv"
xargs -P 4 -L 1 bash -c 'one "$@"' _ < "$tmp/list" >> "$out/checks.csv"
awk -F, 'NR > 1 {n[$1]++; if ($7 == "pass") p[$1]++} END {for (b in n) printf "%-14s %4d runs, %4d pass, %4d fail\n", b, n[b], p[b], n[b] - p[b]}' \
    "$out/checks.csv" | sort | tee "$out/summary.txt"
echo "wrote $out"
