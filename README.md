# High-performance GEMM on a hybrid CPU

How close can single-precision matrix multiplication (C = C + A·B) written in **portable C** get to
OpenBLAS on an Intel Core i9-13900HX, a hybrid CPU with 8 performance and 16 efficiency cores? And
where does the remaining gap come from: data movement or compute?

This repository holds the kernels, the benchmark harness, the run scripts and every raw measurement.
The single-core study is complete; OpenMP parallelization with a work split matched to P- and E-core
speeds is the next stage.

## Results (one P-core, N = 2048, clocks locked at 3.4 GHz)

| Kernel | Idea | GFLOP/s | vs naive | % of OpenBLAS |
|---|---|---|---|---|
| v0 `ijk` | naive triple loop | 0.68 | 1× | 0.6 % |
| v1 `ikj` | loop interchange: contiguous, vectorized inner loop | 24.8 | 37× | 24 % |
| v2 `ikj_blocked` | 256 × 256 cache blocking | 37.8 | 56× | 36 % |
| v3 `ikj_packed` | blocking + each B tile packed contiguously | 43.6 | 64× | 41 % |
| **v5 `micro`** | **Goto/BLIS loops + 6 × 16 register-blocked micro-kernel, plain C** | **98.5** | **146×** | **93 %** |
| v6 `micro_avx2` | v5 with the micro-kernel in AVX2 intrinsics | 99.1 | 146× | 94 % |
| OpenBLAS 0.3.26 | 1 thread | 105.5 | 156× | 100 % |

v5 reaches **91 % of the core's theoretical peak** (108.8 GFLOP/s) without intrinsics. Medians of
10 one-process trials in random order; every kernel is checked against a double-precision reference.

**[PERFORMANCE.md](PERFORMANCE.md)** explains every step with hardware counters and cache arithmetic:
why a 1024 × 1024 naive multiply runs 4.6× slower than a 1000 × 1000 one, why plain `ikj` loses 41 %
once B leaves L2, why packing fixes the TLB, why the micro-kernel is 6 × 16, and what GCC's automatic
parallelization does (and doesn't do) to these loops.

## Repository layout

```
src/
  harness/bench.c     timing, correctness check against a double reference, CSV output
  kernels/            v0–v6 (v4 was v3 + restrict; restrict is now part of v0, v1 and v3);
                      p1–p3: v1 and v2 with one OpenMP loop; p4: v5 with one;
                      p5: p4 + parallel packing, threads started once, bigger row blocks
  const_n/            v1, v2, v5 for one fixed N, only for autopar_const.sh
  ref/openblas.c      OpenBLAS cblas_sgemm wrapper
scripts/
  run/                benchmark sweeps: bench.sh (single core), bench_mt.sh (thread placements),
                      perf.sh (counters), conflicts.sh (power-of-two sizes, page sizes),
                      autopar.sh (first auto-parallelization pass, GCC and Polly),
                      autopar_reports.sh (what GCC parallelizes under a given flag set),
                      autopar_screen.sh, autopar_study.sh, autopar_polly.sh (compiler flag
                      study: compile screen, timed GCC runs A–E, Clang + Polly),
                      autopar_const.sh (run F: what flags do when the compiler knows N),
                      omp_step1.sh, omp_step2.sh, omp_step3.sh (p1–p3, p4, p5 on every placement),
                      omp_sched.sh, omp_mc.sh (p5: schedules, row block sizes),
                      omp_sizes.sh (p5 against OpenBLAS, N = 256 to 4096),
                      clock_test.sh (all-core clock stability)
  plot/plot.py        summary tables and plots for one results folder
results/<date_time>/  raw data, one folder per run: times.csv + meta.txt (commit, flags, clocks)
tests/smoke/          toolchain checks (OpenMP, OpenBLAS)
tools/stream/         STREAM memory-bandwidth benchmark
```

## Build

Needs GCC or Clang with OpenMP, CMake, Ninja and OpenBLAS (`pkg-config openblas`).

```bash
cmake -S . -B build-gcc -G Ninja -DCMAKE_C_COMPILER=gcc
cmake --build build-gcc
cd build-gcc && ctest      # every kernel against the reference, including partial tiles
```

Build variants (`-DGEMM_VARIANT=...`): `O3` (default, `-O3 -march=native -falign-loops=64`),
`O3_novec`, `O0`, `O3_autopar` (GCC `-ftree-parallelize-loops`, thread count via
`-DGEMM_AUTOPAR_THREADS`), `O3_polly` (Clang + Polly). `-DGEMM_EXTRA_FLAGS="..."` appends flags to
any variant (e.g. `--param=parloops-schedule=runtime`). `-DGEMM_VEC_REPORT=ON` saves the compiler's
vectorization report.

## Run

```bash
OPENBLAS_NUM_THREADS=1 taskset -c 8 build-gcc/gemm micro 2048
# kernel: ijk | ikj | ikj_blocked | ikj_packed | micro | micro_avx2 | openblas
#         ikj_omp | blocked_ii_omp | blocked_i_omp | micro_jr_omp | micro_pack_omp
#         (the _omp kernels need OMP_NUM_THREADS and OMP_SCHEDULE)
# arguments: <kernel> <n> [block = 256 (KC for micro*)] [check = 1]
# output: kernel,n,block,reps,seconds,gflops,max_rel_error,cpus
#   cpus = CPUs busy on average while timed (CPU time / wall time): ~1 serial, up to the thread count
```

Pin to a P-core (CPU 8 here); otherwise the scheduler may place the run on an E-core.

## Benchmarking method

- **Locked clocks:** P-cores 3.4 GHz, E-cores 2.8 GHz, uncore 3.6 GHz, on AC power, so laptop turbo
  and thermal behaviour don't move the results. The run scripts check this through a small local
  helper, `powermode`, which is not part of this repository; adapt that check to your own setup.
- **One process per trial**, a warm-up before timing, rounds in random order, and a temperature gate
  before each run. Results are reported as medians with their spread.
- **`-falign-loops=64`:** without it, whether a tiny hot loop crosses a 64-byte fetch block moved
  results by 5–9 %.
- Every run writes its own `results/<date_time>/` folder with the exact build flags, kernel version
  and clock state; nothing is overwritten.

## Next

- OpenMP parallelization of v5, first on P-cores, then a hybrid-aware split of the work between
  P- and E-cores (OpenBLAS on 8 P + 16 E is currently slower than on 8 P alone: 707 vs 760 GFLOP/s).
- A deeper study of what GCC's flags alone can parallelize.
- Non-square shapes (small K, tall-skinny, small M).
