#!/usr/bin/env bash
# Correctness of every kernel, beyond ctest: many sizes and thread counts, a Clang build, a build that
# detects memory errors, and three broken copies that the check must reject; ctest in every build variant;
# the command line; and that no runner starts without locked clocks. Nothing is timed.
# Output: results/<date_time>_checks/checks.csv, variants.txt, interface.txt and summary.txt
set -euo pipefail
cd "$(dirname "$0")/../.."
out=results/$(date +%Y%m%d_%H%M%S)_checks; mkdir -p "$out"
tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT
{ date; uname -r; echo "commit $(git rev-parse --short HEAD), changed files: $(git status --porcelain -- src scripts tests CMakeLists.txt | wc -l)"; gcc --version | head -1; clang --version | head -1; } > "$out/meta.txt"

build() { cmake -S "$1" -B "$tmp/$2" -G Ninja "${@:3}" > /dev/null && cmake --build "$tmp/$2" > /dev/null; }
broken() { # broken <name> <file> <old text> <new text>: a copy of the project with one mistake in it
    mkdir "$tmp/src_$1"; cp -r CMakeLists.txt src tests "$tmp/src_$1/"
    f=$tmp/src_$1/src/kernels/$2
    python3 - "$f" "$3" "$4" <<< 'import sys; f, a, b = sys.argv[1:]; s = open(f).read(); assert s.count(a) == 1; open(f, "w").write(s.replace(a, b))'
    diff "src/kernels/$2" "$f" > "$out/$1.diff" || true
    build "$tmp/src_$1" "$1" -DCMAKE_C_COMPILER=gcc
}
( build . O0 -DCMAKE_C_COMPILER=gcc -DGEMM_VARIANT=O0 & build . O3_novec -DCMAKE_C_COMPILER=gcc -DGEMM_VARIANT=O3_novec &
  build . O3_autopar -DCMAKE_C_COMPILER=gcc -DGEMM_VARIANT=O3_autopar & build . O3_polly -DCMAKE_C_COMPILER=clang -DGEMM_VARIANT=O3_polly & wait )
build . gcc -DCMAKE_C_COMPILER=gcc
build . clang -DCMAKE_C_COMPILER=clang
build . memcheck -DCMAKE_C_COMPILER=gcc "-DGEMM_EXTRA_FLAGS=-fsanitize=address,undefined -fno-sanitize-recover=all"
broken broken_race p1_ikj_omp.c $'schedule(runtime) /* OMP_SCHEDULE picks static, dynamic, ... */\n    for (int i = 0; i < n; i++)\n        for' \
    $'if(0)\n    for (int i = 0; i < n; i++)\n#pragma omp parallel for\n        for'
broken broken_nowait p6_micro_pieces_omp.c 'schedule(SCHED, PIECE)' 'schedule(SCHED, PIECE) nowait'
broken broken_edge p6_micro_pieces_omp.c 'min(MR, mc - ir), min(NR, nc - jr)' 'min(MR, mc - ir), min(NR, nc - jr) - (nc - jr < NR)'

for v in gcc O0 O3_novec O3_autopar O3_polly; do
    echo "$v: $(ctest --test-dir "$tmp/$v" -j 4 --timeout 60 2>&1 | grep 'tests passed' || echo 'NOT BUILT')"
done > "$out/variants.txt"

expect() { # expect <0 | error> <what> <command...>
    rc=0; "${@:3}" > /dev/null 2>&1 || rc=$?
    [[ ($1 == 0 && $rc == 0) || ($1 == error && $rc != 0) ]] && r=pass || r=FAIL
    echo "$r: $2 (exit $rc)"
}
{
    expect 0 "correct call" "$tmp/gcc/gemm" micro 100
    expect error "no arguments" "$tmp/gcc/gemm"
    expect error "unknown kernel" "$tmp/gcc/gemm" nokernel 100
    [[ $("$tmp/gcc/gemm" micro 100 | tr ',' '\n' | wc -l) == 8 ]] && echo "pass: output line has 8 fields" || echo "FAIL: output line"
    mkdir "$tmp/fake"; printf '#!/bin/sh\necho daily\n' > "$tmp/fake/powermode"; chmod +x "$tmp/fake/powermode"
    echo "serial build-gcc 1 micro 256 256" > "$tmp/one_config"
    for s in "bench.sh" "bench_mt.sh $tmp/one_config" "final.sh 1_serial" "energy.sh"; do
        # shellcheck disable=SC2086
        expect error "${s%% *} refuses to start when clocks are not locked" env PATH="$tmp/fake:$PATH" scripts/run/$s
    done
} > "$out/interface.txt"

one() { # one <build> <kernel> <n> <block> <threads>
    rc=0; line=$(OMP_NUM_THREADS=$5 OPENBLAS_NUM_THREADS=$5 timeout 100 "$tmp/$1/gemm" "$2" "$3" "$4" 1 2> /dev/null) || rc=$?
    echo "$1,$2,$3,$4,$5,$(cut -d, -f7 <<< "$line"),$([[ $rc == 0 ]] && echo pass || { [[ $rc == 124 ]] && echo TIMEOUT || echo "FAIL($rc)"; })"
}
export -f one; export tmp
par="ikj_omp blocked_ii_omp blocked_i_omp micro_jr_omp micro_pack_omp micro_pieces_omp micro_weighted_omp"
ser="ijk ikj ikj_blocked ikj_packed micro micro_avx2"
{
    for k in $par openblas; do for n in 1 5 6 16 17 97 257 673 1000; do for b in 16 256; do for t in 1 2 3 7 8 16 24 31 32; do
        # p2 and p3 start their threads (n / block)^3 times or so: 40 s for n = 1000 with block 16, so use 100
        [[ $k == blocked_* && $n$b == 100016 ]] && b=100
        echo gcc $k $n $b $t; done; done; done; done
    for k in $par; do for t in $(seq 32); do echo gcc $k 700 256 $t; done; done
    for k in $ser; do for n in 1 5 6 16 17 97 257 673 1000; do for b in 16 256; do echo gcc $k $n $b 1; done; done; done
    for k in $par $ser; do for n in 7 97 257 673; do for b in 16 256; do for t in 1 24; do
        echo clang $k $n $b $t; echo memcheck $k $n $b $t; done; done; done; done
    for i in 1 2 3 4 5 6 7 8 9 10; do
        echo broken_race ikj_omp 1000 0 8; echo broken_nowait micro_pieces_omp 1000 256 24; echo broken_edge micro_pieces_omp 1000 256 24
    done
} > "$tmp/list"
echo "build,kernel,n,block,threads,error,result" > "$out/checks.csv"
xargs -P 6 -L 1 bash -c 'one "$@"' _ < "$tmp/list" >> "$out/checks.csv"
awk -F, 'NR > 1 {n[$1]++; if ($7 == "pass") p[$1]++; if ($7 == "TIMEOUT") t[$1]++}
    END {for (b in n) printf "%-14s %4d runs, %4d pass, %4d wrong, %4d timeout\n", b, n[b], p[b], n[b] - p[b] - t[b], t[b]}' \
    "$out/checks.csv" | sort > "$out/summary.txt"
cat "$out/variants.txt" "$out/interface.txt" >> "$out/summary.txt"
cat "$out/summary.txt"
echo "wrote $out"
