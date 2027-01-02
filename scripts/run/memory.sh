#!/usr/bin/env bash
# Peak memory of each kernel (largest resident size of the process, from the operating system), beside the
# size of the three matrices. Doesn't depend on clocks. Output: results/<date_time>_memory/memory.csv
set -euo pipefail
cd "$(dirname "$0")/../.."
out=results/$(date +%Y%m%d_%H%M%S)_memory; mkdir -p "$out"
{ date; uname -r; git rev-parse --short HEAD; } > "$out/meta.txt"
python3 - > "$out/memory.csv" <<'P'
import os, subprocess
print("kernel,n,threads,matrices_mib,peak_mib,extra_mib")
runs = [(k, n, 1) for n in (1024, 2048) for k in "ikj ikj_blocked ikj_packed micro micro_avx2 openblas".split()]
runs += [("ijk", 1024, 1), ("ijk", 2048, 1)]
runs += [(k, 2048, t) for t in (8, 24, 32) for k in "ikj_omp micro_jr_omp micro_pack_omp micro_pieces_omp micro_weighted_omp openblas".split()]
runs += [(k, 4096, 24) for k in ("micro_pieces_omp", "openblas")]
for k, n, t in runs:
    env = dict(os.environ, OMP_NUM_THREADS=str(t), OPENBLAS_NUM_THREADS=str(t))
    p = subprocess.Popen(["build-gcc/gemm", k, str(n), "256", "0"], env=env, stdout=subprocess.DEVNULL)
    _, status, used = os.wait4(p.pid, 0)
    assert status == 0
    m, peak = 3 * n * n * 4 / 2**20, used.ru_maxrss / 1024
    print(f"{k},{n},{t},{m:.0f},{peak:.1f},{peak - m:.1f}")
P
echo "wrote $out"
