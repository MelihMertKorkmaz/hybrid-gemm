# Performance analysis

Why each kernel runs at the speed it does, explained with hardware counters and cache arithmetic.
Every number here is measured; the raw data is in `results/`.

## Conditions

- One P-core (CPU 8), clocks locked: P-cores 3.4 GHz, E-cores 2.8 GHz, uncore 3.6 GHz, AC power.
- Linux 7.0, GCC 13.3, `-O3 -march=native -falign-loops=64`, single precision, square N × N.
- One process per trial, configurations in random order, 10 rounds. GFLOP/s = 2N³ / median time.
- Every kernel is checked against a double-precision reference (max relative error ≤ 2.0e-6).

Main data: timing `results/20261026_221219`, `20261101_233746`, `20261103_234521`;
counters `results/20261026_225638_perf`, `20261103_234831_perf`;
power-of-two and page-size experiment `results/20261026_225853_conflicts`;
block-size sweep `results/20261026_222345`; memory bandwidth `results/20261026_230204_stream.txt`.

## Machine: Intel Core i9-13900HX

| | P-core (Raptor Cove) | E-core (Gracemont) |
|---|---|---|
| Count | 8, SMT (CPUs 0–15, siblings (0,1), (2,3), …) | 16, no SMT (CPUs 16–31) |
| L1d | 48 KB, 12-way, 64 sets | 32 KB |
| L2 | 2 MB private, 16-way, 2048 sets | 4 MB shared per 4-core cluster |
| L3 | 36 MB shared by all cores | |
| Peak (float, AVX2 FMA) | 32 FLOP/cycle = **108.8 GFLOP/s** at 3.4 GHz | 16 FLOP/cycle = 44.8 GFLOP/s at 2.8 GHz |

- Memory bandwidth (STREAM Triad): **27.0 GB/s for one core**, 62.8 GB/s for all 32 threads.
  One core cannot saturate the DIMMs: it is limited by how many misses it keeps in flight.
- Ridge point for one core: 108.8 / 27.0 ≈ **4 FLOP per DRAM byte**. GEMM's algorithmic intensity
  is N/6 FLOP/byte (2N³ FLOP over 12N² bytes), so whether a kernel reaches peak depends only on how
  much of that reuse its loop order actually captures.

## Results

Median GFLOP/s, one P-core:

| Kernel | N = 256 | 512 | 1024 | 2048 | vs v0 (2048) | % of OpenBLAS (2048) |
|---|---|---|---|---|---|---|
| v0 `ijk` | 3.21 | 2.95 | 0.69 | 0.68 | 1× | 0.6 % |
| v1 `ikj` | 43.79 | 43.29 | 25.45 | 24.78 | 37× | 23.5 % |
| v2 `ikj_blocked` (bs 256) | 42.85 | 41.71 | 38.57 | 37.84 | 56× | 35.9 % |
| v3 `ikj_packed` (bs 256) | 44.15 | 43.91 | 43.70 | 43.61 | 64× | 41.3 % |
| **v5 `micro` (6 × 16, plain C)** | 91.15 | 97.06 | 99.70 | **98.52** | **146×** | **93.4 %** |
| v6 `micro_avx2` (intrinsics) | 91.84 | 98.07 | 101.36 | 99.06 | 146× | 93.9 % |
| OpenBLAS 0.3.26, 1 thread | 100.01 | 102.64 | 105.00 | 105.50 | 156× | 100 % |

- v0 and v1 were timed before `restrict` became the default. With `restrict`, v0 is unchanged
  (0.685 vs 0.684 GFLOP/s at N = 1024, same run) and v1 measured 27.7 GFLOP/s at N = 2048
  (5 trials, `results/20261104_190245_autopar`); its cause was not checked separately.
- v3 is shown with `restrict` (the current code). Without it, v3 ran 40.9 at N = 2048: `restrict`
  lets GCC unroll-and-jam the k loop by 2, which removes about 40 % of the instructions per FLOP
  but not the 2 bytes per FLOP from L2, so the gain is +6 %.
- v5 reaches **90.6 % of the core's peak**; OpenBLAS 97.0 %.

## Counters (N = 2048 unless noted)

| Kernel | FLOP/cycle | % vector FLOPs | L1 ← L2 B/FLOP | L2 ← L3 B/FLOP | DRAM B/FLOP | TLB walks / kFLOP |
|---|---|---|---|---|---|---|
| ijk | 0.17 | 50 | 32.2 | 44.8 | 0.509 | 111 |
| ikj | 6.27 | 100 | 2.0 | 2.01 | 0.017 | 0.47 |
| blocked | 9.76 | 100 | 2.0 | 0.055 | 0.008 | 0.00 |
| packed | 10.37 | 100 | 2.0 | 0.045 | 0.008 | 0.00 |
| micro (v5) | 20.4 | 100 | 0.150 | 0.027 | | |
| OpenBLAS | 21.5 | 100 | 0.238 | 0.029 | | |

`perf` counts the whole process (initialization included), so counter FLOP/cycle is lower than the
timed value; compare kernels with each other, and use the timing table for speed.

## v0 `ijk`: latency, then set conflicts, then the TLB

```c
for i: for j: sum = C[i][j]; for k: sum += A[i][k] * B[k][j]; C[i][j] = sum;
```

1. **Latency.** Every add depends on the previous one (`sum`), and C fixes the order of float adds,
   so GCC can't split the chain. At N = 256, where everything fits in L2, one k-step takes ~2.4
   cycles: 0.83 FLOP/cycle out of 32.
2. **Wasted lines.** B is walked down a column, so every k-step brings in a new 64-byte line and
   uses 4 bytes of it: **32 bytes from L2 per FLOP** at every size.
3. **Power-of-two strides break the cache.** At N = 1024 a column step is 4096 bytes. The L2 set
   index is address bits 6–16, but bits 0–11 are the offset inside a 4 KB page, so they are the same
   for every element of the column. Only bits 12–16 can vary: 2⁵ = 32 of the 2048 sets are
   reachable, 32 × 16 ways = 512 lines, but the column needs 1024. It never fits.

   | N | GFLOP/s | L2 ← L3 B/FLOP |
   |---|---|---|
   | 1000 (stride 4000 B) | 3.16 | 2.0 |
   | 1024 (stride 4096 B) | 0.69 | 41.8 |

   A 2.4 % larger matrix runs 4.6× slower. (The same arithmetic in L1: bits 6–11 are fixed, so the
   whole column falls into a single L1 set of 12 lines.)
4. **TLB.** At N = 2048 each k-step lands on a new 4 KB page: 111 page walks per 1000 FLOP.

## v1 `ikj`: vectorized, then bound by L3 bandwidth

```c
for i: for k: a = A[i][k]; for j: C[i][j] += a * B[k][j];
```

1. The inner loop walks B and C along rows: **100 % vector FLOPs**, every byte of every line used,
   **2.0 bytes per FLOP** from L2 (one 4-byte B element per FMA). That is a 16× cut over ijk.
2. **The cliff at N ≥ 1024.** All of B (4N² bytes) is re-read for every row i. B is 1 MB at N = 512
   (fits in the 2 MB L2) and 4 MB at N = 1024 (doesn't). L2 ← L3 traffic jumps from 0.009 to
   1.99 B/FLOP and speed drops 43.3 → 25.5 GFLOP/s (−41 %).
3. At N = 2048 B is 16 MB, still inside the 36 MB L3: DRAM traffic is only 0.017 B/FLOP. ikj
   streams about 50 GB/s from L3, which is what limits it.

## v2 blocked and v3 packed: fixing reuse, then the TLB

v2 runs the ikj loops on one 256 × 256 tile at a time, so a 256 KB tile of B is reused from L2.

1. **L3 traffic falls 45×** (N = 1024: 1.99 → 0.044 B/FLOP).
2. **But v2 still loses 10–12 % at N ≥ 1024.** A tile's 256 rows are N floats apart, so they lie
   on ~256 different 4 KB pages, while the first-level data TLB holds about 96 entries for loads.
   With 2 MB pages (no code change, `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`), first-level TLB misses
   per tile row drop from 7.3 to 0.2 and v2 gets +7.1 % at N = 2000.
3. Its tile rows are also 4–8 KB apart, so they all start at the same page offset and reach only
   about a quarter of L2's sets. Whether B and C tiles collide then depends on which physical pages
   the OS hands out (on an earlier kernel version: up to 8 of 10 runs at N = 2048).

v3 first copies each B tile into one contiguous 256 KB buffer (0.4 % extra work):

1. The tile now spans 64 pages instead of 256, and covers all L2 sets evenly: no collisions,
   almost no TLB misses (0.11 vs 7.4 per tile row at N = 2048).
2. It is the only one of the first four kernels that is **flat across N** (< 1 % spread).

**Block size** (N = 2048, GFLOP/s, without `restrict`):

| bs | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| B tile | 1 KB | 4 KB | 16 KB | 64 KB | 256 KB | 1 MB |
| blocked | 12.3 | 19.5 | 24.8 | 31.7 | **38.0** | 33.0 |
| packed | 15.7 | 22.1 | 35.4 | 34.7 | 40.9 | **42.1** |

The tile that has to stay in L2 is B's. A contiguous 1 MB tile still fits in the 2 MB L2, but the
blocked 1 MB tile (512 rows, 8 KB apart) collides and spans 512 pages.

**What still limits v3:** about 12 of 32 FLOP/cycle. The inner loop does 2 loads + 1 store for every
FMA (B and C in, C out), so the load/store ports, not the caches, are now the bottleneck.

## v5 micro-kernel: register blocking

v5 follows the Goto/BLIS structure: five loops around a small micro-kernel that keeps a 6 × 16 block
of C in registers for a whole KC slice.

```
for jc (NC = 4080):              B panel → packed Bp (256 × 4080 × 4 B = 4 MB, L3)
  for pc (KC = 256):
    for ic (MC = 168):           A block → packed Ap (168 × 256 × 4 B = 168 KB, L2)
      for jr (NR = 16):          B micro-panel (256 × 16 × 4 B = 16 KB, L1)
        for ir (MR = 6):         micro-kernel: C block 6 × 16 in 12 ymm registers
          for k in 0..KC: 2 loads of B, 6 broadcasts of A, 12 FMAs
```

**Why 6 × 16.** AVX2 has 16 `ymm` registers of 8 floats. An MR × NR block of C needs MR·NR/8
accumulators, plus NR/8 registers for the row of B and 1 for the broadcast A element. The FMA unit
has a latency of 4 cycles and there are 2 of them, so at least 8 independent accumulators are needed
to keep both busy.

| MR × NR | Accumulators | Registers | FMA per k | Loads per k | FMA / load | Verdict |
|---|---|---|---|---|---|---|
| 4 × 8 | 4 | 6 | 4 | 5 | 0.8 | 4 chains < 8: at most half of peak |
| 8 × 8 | 8 | 10 | 8 | 9 | 0.9 | more loads than FMAs |
| **6 × 16** | **12** | **15** | **12** | **8** | **1.5** | **fits with one register spare** |
| 4 × 24 | 12 | 16 | 12 | 7 | 1.7 | no spare register; 96-byte rows straddle cache lines |
| 8 × 16 | 16 | 19 | 16 | 10 | 1.6 | 19 > 16: spills |

NR = 16 floats is exactly one 64-byte cache line per k-row of the packed B micro-panel.

**What the counters show:**

1. **2.26× faster than v3** at N = 2048 (43.6 → 98.5 GFLOP/s), 20.4 FLOP/cycle in the counters.
2. **L2 → L1 traffic drops 13×** (2.0 → 0.15 B/FLOP), close to the 0.125 B/FLOP of the A
   micro-panel alone (6 floats = 24 B per 12 FMAs = 192 FLOP).
3. **v5 (plain C) ≈ v6 (intrinsics).** With `#pragma omp simd` on the j loop, GCC emits the same hot
   loop as the intrinsics (2 `vmovaps`, 6 `vbroadcastss`, 12 `vfmadd231ps`), and the results are
   bit-identical. Without the pragma, GCC vectorizes along the wrong loop and keeps the
   accumulators on the stack.

**The remaining 7 % to OpenBLAS.** Share of the GEMM's samples spent packing (`perf record`):

| N | v5 packing | OpenBLAS packing |
|---|---|---|
| 256 | 14 % | 7 % |
| 1024 | 7 % | 2 % |
| 2048 | 4 % | 1 % |

v5's `pack_A` is a scalar copy down the columns of A; OpenBLAS's copy routines are vectorized.
Packing is ~2N² copies for 2N³ FLOP, so its share shrinks as 1/N, which is why N = 256 is v5's slowest
size. The rest of the gap is inside the micro-kernel (OpenBLAS also prefetches and unrolls k).

## Multicore so far

`results/20261104_190245_autopar`: N = 2048, median of 5 trials, thread count = cores used, pinned
with `taskset`.

**OpenBLAS across core types** (GFLOP/s):

| 8 P | 8 P + SMT | 16 E | 8 P + 16 E | all 32 threads |
|---|---|---|---|---|
| 760 | 763 | 569 | **707** | 1144 (trials range 595–1147) |

Per core, a P-core delivers about 95 GFLOP/s and an E-core about 36. Adding the 16 E-cores to the
8 P-cores makes OpenBLAS *slower* (707 vs 760). The likely cause, an equal split that leaves the
P-cores waiting for the E-cores, is the subject of the next stage of this project; it has not been
tested yet.

**GCC automatic parallelization** (`-ftree-parallelize-loops=T`, no source changes):

| Kernel | 1 thread | 8 P | 8 P + 16 E | all 32 |
|---|---|---|---|---|
| ijk, N = 1024 | 0.685 | 5.2 | 14.2 | 15.7 |
| ikj, N = 2048 | 27.7 | **1.1** | 24.8 * | 24.4 * |

\* no parallel code ran.

- GCC keeps a serial and a parallel copy of the loop and checks, at run time, whether there are more
  than about 100 iterations per thread. For ijk it parallelizes the outer i loop: one fork per GEMM.
- For ikj its dependence analysis fails on the i loop, so it parallelizes the **inner** j loop instead:
  one fork/join for every (i, k) pair, 2048² ≈ 4.2 million times at ~3.6 µs each. That is about 15 s
  of overhead against 0.62 s for the whole serial multiply.
- At 24 and 32 threads the threshold (≈ 2400 and 3200 iterations) exceeds the 2048-long j loop, so the
  serial copy runs and the speed returns to the serial level.
- For v3 GCC picks the 256-long j loop inside the tile, and for v5 the 256-long k loops of the
  packing routines. Neither passes the threshold at 8 threads (≈ 800), so no parallel code runs at all.

## Method notes

- **Why loops are aligned.** The inner loops are ~25 bytes. Whether the compiler placed one across a
  64-byte instruction-fetch block depended on unrelated nearby code, and that alone moved speed by
  5–9 % (`results/20261025_011259_overlap_check`, `results/20261025_011500_loop_alignment`). Every
  loop now starts on a 64-byte boundary, and differences under ~3–5 % are reported, not explained.
- **Operating-system version.** Moving from Linux 6.17 to 7.0 made the same binary ~35 % faster for
  the vectorized kernels at the same locked clocks. All results above were re-measured on 7.0; the
  older runs are kept in `results/` but are not compared with the new ones.
- **Reproducibility.** Results repeat across separate days: v3 without `restrict` 40.9 / 40.6, and
  OpenBLAS 105.2 / 105.5 GFLOP/s at N = 2048.
