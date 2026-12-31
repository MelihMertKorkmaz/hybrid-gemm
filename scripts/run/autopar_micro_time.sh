#!/usr/bin/env bash
# Speed of the micro-kernel versions of autopar_micro.sh: as in v5 with a pragma, against the rewrites GCC
# can parallelize. Multiplying only, no packing; one core and 8 P-cores; 5 rounds in random order.
# Output: results/<date_time>_autopar_micro_time/      Switch the screen off first.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $(powermode status --short) == fixed ]] || { echo "powermode fixed first" >&2; exit 1; }
out=results/$(date +%Y%m%d_%H%M%S)_autopar_micro_time
mkdir -p "$out"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
base=(-O3 -march=native -falign-loops=64 -fopenmp)
build() { # build <name> <flags for micro_tiles.c...>
    gcc "${base[@]}" "${@:2}" -c src/const_n/micro_tiles.c -o "$tmp/$1.o"
    gcc "${base[@]}" src/const_n/micro_tiles_main.c "$tmp/$1.o" -lm -o "$tmp/$1"
    echo "$1: ${base[*]} ${*:2}" >> "$out/meta.txt"
}
{ date; uname -r; gcc --version | head -1; git rev-parse --short HEAD; powermode status
  echo "screen: $(cat /sys/class/drm/card*-eDP-1/dpms)"; } > "$out/meta.txt"
par=-ftree-parallelize-loops=8
build tile; build tile_flags $par; build tile_pragma -DPRAGMA
build notile -DNO_TILE -DSPLIT_IDX; build notile_flags -DNO_TILE -DSPLIT_IDX $par
build scalars -DSCALARS; build scalars_flags -DSCALARS $par
echo "round,version,cpus,gflops,error" > "$out/times.csv"
for round in 1 2 3 4 5; do
    for v in $(shuf -e tile notile scalars tile_flags tile_pragma notile_flags scalars_flags); do
        cpus=8; t=1
        [[ $v == *_* ]] && { cpus=0,2,4,6,8,10,12,14; t=8; }
        echo "$round,$v,$t,$(OMP_NUM_THREADS=$t OMP_PLACES=threads OMP_PROC_BIND=close OMP_WAIT_POLICY=active \
            taskset -c $cpus "$tmp/$v")" >> "$out/times.csv"
    done
done
echo "wrote $out"
