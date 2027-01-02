# Performance analysis

Why each kernel runs at the speed it does, explained with hardware counters and cache arithmetic.
Every number here is measured; the raw data is in `results/`.

**Contents:** [final numbers](#final-numbers-of-semester-1). Single core: [results](#results), [v0](#v0-ijk-latency-then-set-conflicts-then-the-tlb),
[v1](#v1-ikj-vectorized-then-bound-by-l3-bandwidth), [v2 and v3](#v2-blocked-and-v3-packed-fixing-reuse-then-the-tlb),
[v5](#v5-micro-kernel-register-blocking). Multicore: [compiler flags](#what-compiler-flags-do-alone),
[OpenMP](#openmp-pragmas), [against OpenBLAS](#against-openblas-by-size),
[where the rest goes](#where-the-rest-goes-why-24-cores-dont-reach-1300).

## Final numbers of semester 1

From the last runs on 1 January 2027: text console, screen off, clocks locked, 10 rounds, code committed before the run
(`results/20270101_025614_final_1_serial`, `20270101_014459_final_3_omp`). N = 2048, median GFLOP/s, slowest and fastest trial in
parentheses. OpenBLAS threads are pinned, p6's waiting threads stay awake.

| | Ours | OpenBLAS | Ours / OpenBLAS |
|---|---|---|---|
| One P-core (v5) | 98.9 (98.2–100.2) | 105.7 (105.3–105.8) | 93.5 % |
| 8 P-cores, equal split | 766 (764–771) | 829 (828–830) | 92.4 % |
| 8 P-cores, p6 as it is (dynamic) | 743 (741–749) | 829 | 89.6 % |
| 8 P + 16 E | 1188 (1186–1190) | 718 (717–719) | 165 % |
| All 32 threads | 1246 (1158–1249) | 1156 (1153–1157) | 108 % |

Three separate runs on the console (two in the night to 1 January, the third in the evening after a restart,
`20270101_190758_final_1_serial`, `_3_omp`), medians:

| | Run 1 | Run 2 (above) | Run 3 | Largest difference |
|---|---|---|---|---|
| v5, one P-core | 98.7 | 98.9 | 96.8 | 2.1 % |
| OpenBLAS, one P-core | 105.8 | 105.7 | 105.7 | 0.1 % |
| p6 equal split, 8 P-cores | 766 | 766 | 766 | 0.1 % |
| p6, 8 P + 16 E | 1188 | 1188 | 1187 | 0.1 % |
| p6, 32 threads | 1245 | 1246 | 1247 | 0.2 % |
| OpenBLAS, 8 P / 24 cores / 32 threads | 828 / 718 / 1156 | 829 / 718 / 1156 | 829 / 718 / 1156 | 0.1 % |

The simple loops repeat worse: [below](#the-simple-loops-drop-in-single-trials).

With each program at its best setup p6 leads by 8 % at N = 2048. OpenBLAS is faster up to N = 512, and on 8 P-cores at every size.
Correctness: `20270101_013242_checks` (sizes, every thread count, Clang, memory errors, broken copies) and
`20270101_021509_nonzero_c` (random starting C), no wrong result.

**The detailed tables below come from an earlier full run** on 30 December 2026 (`scripts/run/final.sh`, clocks locked, screen off):
`results/20261230_234724_final_1_serial`, `20261230_234724_final_2_autopar`, `20261230_232008_final_3_omp`. Tables that
explore one setting (schedule, block size, piece size, flags) come from earlier sessions, named next to them.
Compare those only within their own table. (`20261230_232008_final_1_serial` and `_2_autopar` are not used: the screen
was on for part of them, see [method notes](#method-notes).) The whole run was repeated a day later, after a reboot, and
twice more on 1 January: see [reproducibility](#reproducibility).

## Conditions (single core)

- One P-core (CPU 8), clocks locked: P-cores 3.4 GHz, E-cores 2.8 GHz, uncore 3.6 GHz, AC power.
- Linux 7.0, GCC 13.3, `-O3 -march=native -falign-loops=64`, single precision, square N × N.
- One process per trial, configurations in random order, 5 rounds (10 in the October and November runs). GFLOP/s = 2N³ / median time.
- Every kernel is checked against a double-precision reference (max relative error ≤ 2.0e-6).

Main data: timing `results/20261230_234724_final_1_serial`;
counters `results/20270102_172821_one_core` (FLOP/cycle and vector share: `20261026_225638_perf`, `20261103_234831_perf`);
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

| Kernel | N = 256 | 512 | 1024 | 2048 | Time (2048) | vs v0 | % of OpenBLAS |
|---|---|---|---|---|---|---|---|
| v0 `ijk` | 3.20 | 2.98 | 0.68 | 0.63 | 27.3 s | 1× | 0.6 % |
| v1 `ikj` | 44.6 | 45.4 | 29.0 | 29.7 | 0.579 s | 47× | 28 % |
| v2 `ikj_blocked` (bs 256) | 42.8 | 41.8 | 35.1 | 38.0 | 0.452 s | 60× | 36 % |
| v3 `ikj_packed` (bs 256) | 44.2 | 44.0 | 43.6 | 43.4 | 0.396 s | 69× | 41 % |
| **v5 `micro` (6 × 16, plain C)** | 91.1 | 96.2 | 98.3 | **98.1** | **0.175 s** | **156×** | **92.9 %** |
| v6 `micro_avx2` (intrinsics) | 91.8 | 97.0 | 99.8 | 99.4 | 0.173 s | 158× | 94.1 % |
| OpenBLAS 0.3.26, 1 thread | 100.2 | 103.0 | 105.2 | 105.6 | 0.163 s | 168× | 100 % |

- v5 reaches **90 % of the core's peak**; OpenBLAS 97 %.
- v2 at N ≥ 1024 varies most between trials (20 to 39 GFLOP/s), because its cache collisions depend on the memory pages
  each process gets ([below](#v2-blocked-and-v3-packed-fixing-reuse-then-the-tlb)).
- `restrict` is in v0, v1 and v3. In November v3 ran 40.9 without it and 43.6 with it at N = 2048: GCC can then
  unroll-and-jam the k loop by 2, which removes about 40 % of the instructions per FLOP but not the 2 bytes per FLOP
  from L2, so the gain is +6 %.
- FLOP/cycle and the vector share below are from October and November (v1 before `restrict` was added to it). The data columns are
  from 2 January (`scripts/run/one_core.sh`), from the same runs as the one-core energy.

## Counters (N = 2048 unless noted)

| Kernel | FLOP/cycle | % vector FLOPs | L1 ← L2 B/FLOP | L2 ← L3 B/FLOP | DRAM B/FLOP | TLB walks / kFLOP |
|---|---|---|---|---|---|---|
| ijk | 0.17 | 50 | 32.2 | 57.8 | 0.153 | 121 |
| ikj | 6.27 | 100 | 2.0 | 2.01 | 0.025 | 0.44 |
| blocked | 9.76 | 100 | 2.0 | 0.171 (0.07 to 0.32) | 0.003 | 0.01 |
| packed | 10.37 | 100 | 2.0 | 0.037 | 0.003 | 0.00 |
| micro (v5) | 20.4 | 100 | 0.146 | 0.025 | 0.002 | 0.00 |
| OpenBLAS | 21.5 | 100 | 0.232 | 0.026 | 0.003 | 0.01 |

`perf` counts the whole process (initialization included), so counter FLOP/cycle is lower than the
timed value; compare kernels with each other, and use the timing table for speed. The data columns are medians of 5 runs (`ijk` 3) with at
least 2 s of multiplies each, so filling the matrices hardly counts. `ijk`'s DRAM value ranged from 0.11 to 0.86 between its three runs.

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
4. **TLB.** At N = 2048 each k-step lands on a new 4 KB page: about 120 page walks per 1000 FLOP.

## v1 `ikj`: vectorized, then bound by L3 bandwidth

```c
for i: for k: a = A[i][k]; for j: C[i][j] += a * B[k][j];
```

1. The inner loop walks B and C along rows: **100 % vector FLOPs**, every byte of every line used,
   **2.0 bytes per FLOP** from L2 (one 4-byte B element per FMA). That is a 16× cut over ijk.
2. **The cliff at N ≥ 1024.** All of B (4N² bytes) is re-read for every row i. B is 1 MB at N = 512
   (fits in the 2 MB L2) and 4 MB at N = 1024 (doesn't). L2 ← L3 traffic jumps from 0.009 to
   1.99 B/FLOP and speed drops 45.4 → 29.0 GFLOP/s (−36 %).
3. At N = 2048 B is 16 MB, still inside the 36 MB L3: DRAM traffic is only 0.017 B/FLOP. ikj
   streams about 60 GB/s from L3, which is what limits it.

## v2 blocked and v3 packed: fixing reuse, then the TLB

v2 runs the ikj loops on one 256 × 256 tile at a time, so a 256 KB tile of B is reused from L2.

1. **L3 traffic falls 45×** (N = 1024: 1.99 → 0.044 B/FLOP).
2. **But v2 still loses speed at N ≥ 1024** (11 % at N = 2048). A tile's 256 rows are N floats apart, so they lie
   on ~256 different 4 KB pages, while the first-level data TLB holds about 96 entries for loads.
   With 2 MB pages (no code change, `GLIBC_TUNABLES=glibc.malloc.hugetlb=1`), first-level TLB misses
   per tile row drop from 7.3 to 0.2 and v2 gets +7.1 % at N = 2000.
3. Its tile rows are also 4–8 KB apart, so they all start at the same page offset and reach only
   about a quarter of L2's sets. Whether B and C tiles collide then depends on which physical pages
   the OS hands out (on an earlier kernel version: up to 8 of 10 runs at N = 2048).

v3 first copies each B tile into one contiguous 256 KB buffer (0.4 % extra work):

1. The tile now spans 64 pages instead of 256, and covers all L2 sets evenly: no collisions,
   almost no TLB misses (0.11 vs 7.4 per tile row at N = 2048).
2. It is the only one of the first four kernels that is **flat across N** (within 2 %).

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

1. **2.26× faster than v3** at N = 2048 (43.4 → 98.1 GFLOP/s), 20.4 FLOP/cycle in the counters.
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

## Multicore: setup

N = 2048 unless noted, medians of 5 one-process trials (9 in the waiting experiments), clocks locked,
threads pinned (`OMP_PLACES=threads OMP_PROC_BIND=close` under `taskset`). Every result is given as
time or GFLOP/s, and as speedup over a serial run from the same session.

| Name | CPUs | One core alone (v5) | All cores at that speed |
|---|---|---|---|
| 8 P | 8 P-cores, one thread each | 98 GFLOP/s | ~780 |
| 16 E | 16 E-cores | 34 GFLOP/s | ~550 |
| 24 cores | 8 P + 16 E | | **~1330** |
| 32 threads | 8 P with SMT + 16 E | | ~1330 (SMT adds threads, not FMA units) |

**Compare numbers within one table only.** The same code moves between sessions, mostly on 32 threads:
p5 measured 955 and 1096 GFLOP/s there on the same day, OpenBLAS 977 to 1140. On 8 P-cores and on
24 cores the December sessions differ by up to about 10 %. Part of this is the laptop's own screen, found on 30 December
([method notes](#method-notes)); whether it was on in the older sessions was not recorded.

## What compiler flags do alone

Question: how far does `-ftree-parallelize-loops=T` get without touching the source?
Data: `results/20261230_234724_final_2_autopar` for the first and last table; for the settings
`20261221_232129_autopar_{A,B,C,E}`, `20261221_234938_graphite_check`,
`20261221_235034_polly`, `20261221_235504_polly_active`, `20261221_230632_autopar_F`.

**The kernels as written** (any N, flat `A[i * n + k]` indexing):

| Kernel | Serial | 8 P | 24 cores | 32 threads | What GCC did |
|---|---|---|---|---|---|
| ijk, N = 1024 | 3.15 s | 0.392 s (8.0×) | 0.161 s (20×) | 0.134 s (24×) | outer i loop, one fork |
| ikj | 0.579 s | **14.0 s (24× slower)** | 0.640 s | 0.640 s | inner j loop, or nothing |
| blocked | 0.452 s | 0.452 s | 0.453 s | 0.453 s | no parallel code ran |
| packed | 0.396 s | 0.397 s | 0.402 s | 0.402 s | no parallel code ran |
| micro (v5) | 0.175 s | 0.173 s | 0.173 s | 0.173 s | no parallel code ran |

- **ijk** is the only kernel that gains, and 24× on the slowest kernel is 16.1 GFLOP/s: one core
  running v5 is 6× faster.
- **ikj** gets worse. GCC can't prove that the i iterations are independent, so it splits the inner
  j loop: one fork/join for every (i, k) pair, 2048² ≈ 4.2 million of them at about 3.5 µs each. At 24
  and 32 threads the loop is below GCC's threshold of ~100 iterations per thread and stays serial.

**More flags and settings** (21 December):

| Setting | Result |
|---|---|
| `--param=parloops-min-per-thread=2` (lower threshold) | more inner loops forked: packed N = 512 0.006 → 1.7 s on 8 P |
| `OMP_WAIT_POLICY=active` (cheaper forks) | ikj on 8 P 15.0 → 3.3 s, still 5.6× slower than serial |
| `--param=parloops-schedule=runtime` + dynamic | ijk N = 1000 on 24 cores 0.081 → 0.049 s; 32 threads 0.046 s = **43.8 GFLOP/s, the best for unchanged code** |
| Graphite (`-floop-parallelize-all`) | micro 2.4× *slower* (99 → 41 GFLOP/s), nothing runs in parallel |
| `-ffast-math`, `-floop-nest-optimize`, PGO | no new useful parallel loop in the reports; timed in the next table |
| Clang + Polly | parallelizes ijk only, best 21.4 GFLOP/s |

**Every flag set on every kernel** (1 January, `results/20270101_031205_autopar_flags`, `scripts/run/autopar_flags.sh`). Speedup over one
core with plain `-O3`, 8 P / 32 threads, N = 1024, medians of 5. Below 1 is slower; "stopped" = over 40 s:

| Flag set | v0 ijk | v1 ikj | v2 blocked | v3 packed | v5 micro |
|---|---|---|---|---|---|
| auto-parallelization, default | 8.2 / 24.7 | 0.021 / 0.88 | 0.99 / 1.00 | 0.99 / 0.96 | 1.00 / 0.86 |
| + lower threshold | 8.1 / 26.9 | 0.021 / 0.006 | 1.00 / 1.00 | 0.004 / stopped | stopped / 0.53 |
| + dynamic schedule | 8.6 / **31.8** | stopped / 0.87 | 0.99 / 0.99 | 0.99 / 0.97 | 1.00 / 0.86 |
| + Graphite, both flags | 8.1 / 27.6 | 0.021 / 0.87 | 1.00 / 1.00 | 0.97 / 0.96 | 0.43 / 0.43 |
| + `-ffast-math` | 8.2 / 21.5 | 0.021 / 0.87 | 1.00 / 1.00 | 0.99 / 0.96 | 1.00 / 0.86 |
| + profile-guided | 8.2 / 26.4 | 0.021 / 0.88 | 0.93 / 0.93 | 1.05 / 1.02 | 1.00 / 0.86 |
| Graphite, one core | 1.01 | 1.00 | 1.00 | 0.98 | 0.43 |
| `-ffast-math`, one core | 1.01 | 1.00 | 1.00 | 1.00 | 1.01 |
| profile-guided, one core | 1.01 | 0.97 | 0.93 | 1.05 | 1.01 |

- **Only v0 gains from threads.** 31.8× is 21.5 GFLOP/s here (43.8 at N = 1000, which has no set conflicts); v5 reaches 99 on one core.
- Profile-guided optimization makes v3 5 % faster, but equally on one core: better serial code, not parallel work.
- Not varied on every kernel: the chunk size (v0 only, `dynamic,8`) and thread binding.

**With the source rewritten for one fixed size** (`src/const_n/`: N is a compile-time constant *and*
arrays are `A[i][k]`; either change alone still gives only the inner loop):

| Kernel | Serial | 8 P | 24 cores | 32 threads |
|---|---|---|---|---|
| ikj | 0.564 s | 0.079 s (219) | 0.049 s (349) | **0.032 s (535 GFLOP/s, 18×)** |
| blocked | 0.421 s | **0.050 s (344)** | **0.041 s (424)** | 0.039 s (443) |
| micro | 0.171 s | not parallel | not parallel | not parallel |

(Dynamic schedule. GFLOP/s in brackets.)

So the compiler is not defeated by "complex loops". **It lacks information.** Told the row length and
that rows can't overlap, GCC splits an outer loop and does well. For the micro-kernel even that is not
enough.

**What stops GCC on the micro-kernel.** We removed the suspects one at a time from a reduced copy with fixed sizes and no
partial tiles (`src/const_n/micro_tiles.c`, `scripts/run/autopar_micro.sh`, `results/20261231_222628_autopar_micro`;
compile reports only):

| Version | `jr` loop (thin columns) |
|---|---|
| Tile in a temporary array `c[6][16]`, C indexed as `C[ir*6 + r][jr*16 + j]` | serial |
| Temporary tile removed | serial |
| C indexed as `C[ir][r][jr][j]` (same memory layout) | serial |
| Both changes | **parallel** |
| Both changes, A packed into the shared buffer `Ap` first | **parallel** |
| Tile in 96 separate `float` variables, nothing else changed (with or without `Ap`) | **parallel** |

1. **The temporary tile is an array.** Every tile uses the same `c`, so the tiles seem to write to the same memory. Each
   thread needs its own copy. GCC makes one for simple variables, but it did not for this array. In OpenMP a variable declared
   inside the parallel loop is private automatically, arrays included.
2. **The index** matters once C is written in loops over r and j: `jr*16 + j` gives different columns only because `j` stays
   below 16. With `jr` as an index of its own there is nothing to work out. The report says only that the dependence
   test failed, so this reading is ours.
3. **`Ap` is not an obstacle for `jr`,** which only reads it. It is one for `ic` (row blocks), where every step overwrites it.

So GCC can be made to parallelize a micro-kernel, but someone has to diagnose the reports and rewrite the kernel first, and
in the versions we tried the rewrite changes the very part that makes it fast: the 6 × 16 tile that GCC turns into 12 vector
registers. One pragma (p4) keeps the kernel as it is. Speed of the reduced kernel, multiplying only, clocks locked
(`scripts/run/autopar_micro_time.sh`, `results/20261231_222651_autopar_micro_time`, GFLOP/s, not comparable with the full kernels):

| Version | One core | 8 P-cores |
|---|---|---|
| Tile array, one OpenMP pragma | **106.5** | **838** |
| Tile array, flags | 106.5 | 106 (serial) |
| No tile, index split, flags | 82.3 (−23 %) | 495 (−41 %) |
| 96 variables, flags | 60.8 (−43 %) | 482 (−43 %) |

The price of the pragma: GCC refuses when it can't prove safety, while a wrong
pragma compiles and gives wrong results.

Intel has dropped this route: its current compiler, icx, lists auto-parallelization (`-parallel`) as
not supported ([Transition from Intel C++ Compiler Classic, March 2022, slide 8](https://indico.cern.ch/event/1106734/sessions/431201/attachments/2401345/4106749/Transition%20from%20Intel%20C++%20Compiler%20Classic%20to%20ICX.pdf)).

## OpenMP pragmas

A pragma supplies the knowledge the compiler was missing: "these iterations are independent". It is
then the programmer's job to be right. Two checks were used for every loop below:

1. **Does each thread write its own part of C?** Loops over rows or columns of C pass. Loops over k
   (`kk`, `pc`) fail: all threads would add into the same elements of C.
2. **Does each thread own every temporary buffer it writes?** Sharing is fine for reading only.

### Simple loops: p1–p3 (`results/20261230_232008_final_3_omp`)

GFLOP/s, better of static and dynamic:

| Kernel | Parallel loop | Forks × pieces | 8 P | 24 cores | 32 threads |
|---|---|---|---|---|---|
| p1 ikj | i | 1 × 2048 | 185 | 285 | **357** |
| p2 blocked | ii | 1 × 8 | **295** | 288 | 134 |
| p3 blocked | i inside the tile | 512 × 256 | 263 | **358** | 357 |
| flags only, fixed size (`final_2_autopar`) | | | 344 | 424 | 535 |

- **Pieces must outnumber threads.** p2 has 8 pieces: best on 8 P-cores, no gain on 24 cores, and less than half
  the speed on 32 threads.
- **Forks must be few.** p3 has enough pieces but its threads meet 512 times.
- **On simple loops one pragma does not beat the fixed-size flag build** (the best pragma version is 14 %
  slower on 8 P, 16 % on 24 cores, 33 % on 32 threads). It does work for any N, where flags alone made ikj 24× slower. Part
  of the gap: GCC moves the loop body into a separate function for the threads and then, according to
  its reports, no longer unrolls the k loop by 2.

### The micro-kernel: p4, p5 and p6

```
omp parallel                        p5 starts the threads once
  for jc   big columns
    for pc   k slices (256)
      pack B      -> omp for        p5
      for ic   row blocks
        pack A    -> omp for        p5
        for jr   thin columns (16)  -> omp for   p4, p5
          for ir   thin rows (6)       (p6: jr and ir together, in pieces of 84 rows)
            micro-kernel: one 6 x 16 tile of C
```

N = 2048, all from the final run:

| Version | 8 P | 24 cores | 32 threads |
|---|---|---|---|
| v5, one core | 98 | | |
| p4: one pragma on `jr` | 575 (5.9×) | 735 (7.5×) | 768 (7.8×) |
| p5: + parallel packing, threads started once, row blocks of 672 | 713 (7.3×) | 1005 (10.3×) | 1194 (12.2×) |
| p6: + pieces of 84 rows | 743 (7.6×) | 1159 (11.8×) | 1209 (12.3×) |
| **p6, waiting threads stay awake** | 747 (7.6×) | **1188 (12.1×)** | **1244 (12.7×)** |
| OpenBLAS, threads pinned | **827** | 716 | 1150 |

(Parallel packing and row blocks were first measured apart, on 22 December: 168-row blocks gave p5 680 / 825 / 865 and
672-row blocks 682 / 986 / 1108.)

- **p4** adds one line to v5 and is already 1.7× faster than the best flags-only build on 8 P and on 24 cores.
- **Amdahl's law shows up at once.** Packing is 3–4 % of v5's serial time. In p4 one thread packs
  while the others wait, and that became about 20 % of the time on 8 P-cores. p5 shares both packing
  loops.
- **Starting the threads once** (`omp parallel` outside, `omp for` inside) instead of at every loop
  gave a further gain of about 10 % on 24 cores in a quick comparison (not saved in `results/`).
- **p6** hands out shorter pieces, so a slow core's last piece holds up the others for less time
  ([below](#where-the-rest-goes-why-24-cores-dont-reach-1300)).

**Schedule** (p5, 168-row blocks, `results/20261222_025752_omp_sched`):

| | static | **dynamic** | dynamic,2 | dynamic,4 | guided |
|---|---|---|---|---|---|
| 8 P | 666 | 639 | 651 | 627 | 659 |
| 24 cores | 664 | **846** | 822 | 819 | 682 |
| 32 threads | 747 | **856** | 737 | 683 | 724 |

Equal cores don't care. On mixed cores, static gives an E-core as many strips as a P-core that is
2.8× faster, so the P-cores finish early and wait. `guided` starts with 128 / 24 ≈ 6 strips per grab,
which is the static share again. `dynamic,4` on 32 threads leaves one piece per thread.

**Row block size** (p5, dynamic, 24 cores; `20261222_025752_omp_sched`, `20261222_030125_omp_mc`):

| Rows (MC) | 168 | 336 | 504 | 672 | 1026 | 2052 |
|---|---|---|---|---|---|---|
| N = 2048, first run | 846 | 881 | | **927** | | |
| N = 2048, second run | | | 916 | **934** | 826 | 867 |
| N = 3000, second run | | | **1021** | 1001 | 871 | 897 |

Every shared loop ends with a wait for all threads. Bigger row blocks mean fewer of them (216 per
multiply at 168 rows, 72 at 672). 672 rows × 256 × 4 B = 672 KB still fits a P-core's 2 MB L2. Why 1026
is worse than 2052 is not known. p5 uses 672; v5 and p4 keep 168.

**Piece size** (p6, N = 2048, `results/20261230_021504_omp_piece`, one tile = 6 rows):

| Tiles per piece | 1 | 2 | 4 | 7 | **14** | 28 |
|---|---|---|---|---|---|---|
| 8 P | 551 | 625 | 653 | 680 | **696** | 687 |
| 24 cores | 788 | 967 | 1067 | 1069 | **1083** | 1066 |
| 32 threads | 755 | 835 | 965 | **1048** | 1007 | 963 |

On 24 cores, 4 to 28 tiles are within the spread of the trials; 2 tiles lose 11 % and 1 tile loses 27 %.
A P-core needs about 0.5 µs per tile, so with tiny pieces the trip to the shared counter costs more than
the shorter wait saves. Tiny pieces also break up the straight walk through A and C; the two effects were
not measured separately. Below 14 tiles there is little left to win: going to 7 shortens an E-core's
last piece by about 10 µs, at most 2 % of the run over 32 row blocks. 7 against 14 on 32 threads is not a
clear win, because the trials overlap. p6 keeps 14.
The 32-thread numbers are lower than on 22 December (1007 against 1184 at 14 tiles, same clock
settings; 24 cores agree, 1083 against 1090). The reason is not known, so compare them only within this table.

### Against OpenBLAS by size

`results/20261230_232008_final_3_omp`, GFLOP/s. p6 runs with `OMP_WAIT_POLICY=active`, OpenBLAS with each thread pinned to
one CPU (`GEMM_BLAS_PIN=1`, the best of the settings we tried, [below](#tuning-openblas)). "Equal" is p6 with the same number of pieces for
every thread (`-DSCHED=static`) and nothing else changed.

| N | 8 P: p6 / equal / OpenBLAS | 24 cores: p6 / equal / OpenBLAS | 32 threads: p6 / equal / OpenBLAS |
|---|---|---|---|
| 256 | 517 / 529 / **650** | 536 / **555** / 201 | 538 / **556** / 530 |
| 512 | 644 / 658 / **751** | **928** / 707 / 397 | 985 / 887 / **1016** |
| 1024 | 721 / 745 / **814** | **1098** / 762 / 647 | **1147** / 988 / 1039 |
| 1536 | 745 / 766 / **832** | **1178** / 787 / 867 | **1221** / 1025 / 1119 |
| 2048 | 747 / 768 / **827** | **1188** / 793 / 716 | **1244** / 1029 / 1150 |
| 3000 | 737 / 773 / **790** | **1184** / 781 / 793 | **1271** / 1023 / 1000 |
| 4096 | 734 / 753 / **840** | **1177** / 769 / 819 | **1253** / 986 / 1140 |

**Each with its best thread count:**

| N | 256 | 512 | 1024 | 1536 | 2048 | 3000 | 4096 |
|---|---|---|---|---|---|---|---|
| p6 | 538 | 985 | **1147** | **1221** | **1244** | **1271** | **1253** |
| OpenBLAS | **650** | **1016** | 1039 | 1119 | 1150 | 1000 | 1142 |
| | OpenBLAS +21 % | OpenBLAS +3 % | p6 +10 % | p6 +9 % | p6 +8 % | p6 +27 % | p6 +10 % |

**Why they differ:**

- **24 cores: the work split.** OpenBLAS 0.3.26 gives every thread an equal share of the rows and columns
  (`driver/level3/level3_thread.c`) and never asks what kind of core it runs on. The E-cores then set the pace: 24 × 36 =
  864 GFLOP/s at most, and it stays at or within 1 % of that. The test: an equal split takes p6 from 1188 to 793 at
  N = 2048, 84 % of its lead over OpenBLAS.
- **8 equal cores: the kernel.** OpenBLAS is 8 % faster on one core (105.6 against 98.1) and 8 % faster than p6 with an
  equal split at N = 2048. Handing out pieces on demand costs p6 another 3 %, since equal cores don't need it. p6 reaches
  90 % of OpenBLAS at N = 2048 (86 to 93 % from 512 up).
- **32 threads** suit an equal split better. Two threads share a P-core, so each is closer to an E-core's speed. This
  fits OpenBLAS doing best there; it was not tested separately.
- **Small matrices** (N ≤ 512) are OpenBLAS's: its single-core kernel is ahead most there (91 against 100 at N = 256), and p6 has only
  about 50 pieces of work for up to 32 threads.

#### Tuning OpenBLAS

`results/20261230_231601_openblas_tune`, one setting changed at a time, N = 512, 2048 and 4096:

| Setting | Effect |
|---|---|
| Threads pinned to CPUs | N = 512: 364 → 687 on 8 P, 800 → 921 on 32 threads. From N = 2048 up at most 1 % |
| Idle threads sleep early (`OPENBLAS_THREAD_TIMEOUT=10`) | 8 P, N = 512: 668; elsewhere within the spread of the trials or slower |
| Idle threads stay awake longer (`=30`) | nothing |
| Zen instead of Haswell version (`OPENBLAS_CORETYPE=Zen`) | same block sizes; no difference beyond the spread of the trials |
| `OPENBLAS_BLOCK_FACTOR` | does not change the block sizes in this build |

By default the operating system moves OpenBLAS's threads around; this is what made its small sizes look unstable in our
earlier comparisons. The screen was on for most of this run, so its 8 P numbers at large N are about 10 % low.

### Sleeping or spinning while waiting

By default, in this setup, a libgomp thread that reaches a barrier early goes to sleep almost at once (`GOMP_SPINCOUNT = 1` in
`meta.txt`) and must be woken. `OMP_WAIT_POLICY=active` keeps it awake (spinning). No code change. p6 in GFLOP/s,
sleeping / spinning, final run:

| N | 8 P | 24 cores | 32 threads |
|---|---|---|---|
| 256 | 362 / 517 | 144 / 536 | 113 / 538 |
| 512 | 593 / 644 | 492 / 928 | 428 / 985 |
| 1024 | 702 / 721 | 824 / 1098 | 776 / 1147 |
| 1536 | 740 / 745 | 1003 / 1178 | 1114 / 1221 |
| 2048 | 743 / 747 | 1159 / 1188 | 1209 / 1244 |
| 3000 | 730 / 737 | 1148 / 1184 | 1239 / 1271 |
| 4096 | 729 / 734 | 1163 / 1177 | 1232 / 1253 |

- **Small matrices were slow mostly because of sleeping and waking:** 3.7× faster on 24 cores at N = 256, +89 % at 512,
  +33 % at 1024, +17 % at 1536, then 1 to 3 %. Waking up costs about the same per barrier, so it weighs most when the
  multiply is short.
- OpenBLAS's idle threads also stay awake by default (about 0.1 s), so spinning is the fair setting for the comparison.
- Spinning keeps waiting cores busy, so it suits a machine with nothing else running, and the threads must be pinned.
- Two earlier runs agree on the pattern (`20261230_024435_omp_wait_sizes`, `20261230_024215_omp_wait`), with lower
  numbers, mostly on 32 threads.

### Where the rest goes: why 24 cores don't reach 1300

**p5, sleeping threads.** `results/20261222_162131_p5_waiting`: p5 with a timer around every shared loop (`timing.diff`), N = 2048,
24 cores, medians of 10 runs.

| Per core, on average | Multiplying | Packing | Waiting | Speed while multiplying |
|---|---|---|---|---|
| P-core | 12.6 ms (73 %) | 0.7 ms (4 %) | **4.0 ms (23 %)** | 95 GFLOP/s (103 alone) |
| E-core | 14.0 ms (81 %) | 0.7 ms (4 %) | 2.7 ms (15 %) | 34 GFLOP/s (36 alone) |

| Step | GFLOP/s |
|---|---|
| Every core multiplies all the time, as fast as it does alone (103 and 36) | 1403 |
| Cores slow each other down a little (95 and 34) | 1307 |
| Packing | −50 |
| **Waiting at the end of the shared loops** | **−260** |
| Measured (17.3 ms) | **992** |

(The steps are medians, so they add up only to within 1 %.)

Memory is not the problem: the cores keep 92–95 % of their speed when all of them run. **The loss is
waiting, and dynamic scheduling can't remove it, because a strip can't be split once it is taken.** One
strip (672 rows × 16 columns) takes a P-core 58 µs and an E-core 162 µs. When an E-core takes one of the
last strips of a round, the P-cores find nothing left and wait up to 160 µs, in a round that lasts about
540 µs.

**Test of this explanation:** cut the strips into shorter pieces (`rows168.diff`: `collapse(2)` over `jr`
and `ir`), everything else unchanged. p6 is the 84-row version as a kernel of its own.

| Rows per piece | 672 (p5) | 336 | 168 | 84 |
|---|---|---|---|---|
| 8 P | 676 | 681 | 681 | 684 |
| **24 cores** | 985 | 1025 | 1052 | **1081 (+10 %)** |
| 32 threads | 1096 | 1059 | 1138 | 1168 |

With 168-row pieces the P-cores wait 2.1 ms instead of 4.0. Equal cores gain nothing at this size, as
expected.

**p6, spinning threads.** `results/20261231_000124_p6_waiting`: the same timers in p6, screen off, medians of 9 runs.

| 24 cores | | Multiplying | Packing | Waiting | Speed while multiplying |
|---|---|---|---|---|---|
| p6 | P-core | 13.0 ms (90 %) | 0.8 ms (5 %) | **0.6 ms (4 %)** | 97 GFLOP/s (103 alone) |
| | E-core | 13.3 ms (92 %) | 0.8 ms (6 %) | 0.3 ms (2 %) | 34 GFLOP/s (36 alone) |
| p6, equal split | P-core | 7.2 ms (33 %) | 0.7 ms (3 %) | **13.7 ms (63 %)** | 101 GFLOP/s |
| | E-core | 20.7 ms (95 %) | 0.8 ms (4 %) | 0.2 ms (1 %) | 34 GFLOP/s |

| Step | GFLOP/s |
|---|---|
| Every core multiplies all the time, as fast as it does alone (103 and 36) | 1402 |
| Cores slow each other down (97 and 34) | −87 |
| Packing | −72 |
| Waiting | −46 |
| Measured (14.4 ms) | **1187** |

(The steps add up to 1197, within 1 %.)

Waiting was p5's biggest loss, and shorter pieces with threads that stay awake remove most of it. What is left is
spread over three smaller losses. The equal split shows the size of the problem: the P-cores would wait 63 % of the time. p6
reaches 75 % of the 24 cores' theoretical peak of 1587 GFLOP/s, and 78 % with 32 threads.

### Speed by thread count

`results/20270101_003703_final_4_scaling`, N = 2048, no desktop, medians of 5. Repeated from
committed code with 10 rounds (`20270101_190758_final_4_scaling`): every N = 2048 value within 0.3 %. Speedup is against the same program on one P-core.

| Cores | p6 | Speedup | OpenBLAS (pinned) | Speedup |
|---|---|---|---|---|
| 1 P | 98.7 | 1 | 105.7 | 1 |
| 2 P | 190 | 1.92 | 210 | 1.98 |
| 4 P | 377 | 3.82 | 419 | 3.96 |
| 8 P | 741 | 7.51 (94 %) | 829 | 7.84 (98 %) |
| 8 P, 16 threads | 798 | 8.09 | 848 | 8.02 |
| 1 E | 35.4 | 0.36 | 37.7 | 0.36 |
| 4 E | 137 | 1.38 | 145 | 1.37 |
| 8 E | 270 | 2.74 | 291 | 2.76 |
| 16 E | 525 | 5.32 | 571 | 5.40 |
| 8 P + 16 E | **1188** | 12.0 | 718 | 6.8 |
| 32 threads | **1247** | 12.6 | 1157 | 10.9 |

- On equal cores both scale well: 16 E-cores give p6 93 % of 16 times one E-core. OpenBLAS keeps its better kernel's lead.
- On mixed cores "24 threads" is the wrong yardstick, because an E-core has 36 % of a P-core's speed. Against the sum of what the
  cores reach alone, p6 gets 88 % on 24 cores and OpenBLAS 50 %.
- A second thread per P-core adds 8 % to p6 and 2 % to OpenBLAS.

### Can a fixed split by core speed beat dynamic scheduling?

p7 (an experiment) is p6 with one fixed share per thread, where a P-core thread gets `GEMM_P_SPEED` times an E-core thread's share.
Same run, GFLOP/s:

| | p6, equal split | p6, dynamic | p7: P share too small | **p7: best share** | p7: too large |
|---|---|---|---|---|---|
| 24 cores, share | 1 | | 2.5 | **2.8** | 3.1 |
| N = 1024 | 766 | 1106 | 1121 | **1182 (+7 %)** | 1163 |
| N = 2048 | 795 | 1188 | 1168 | **1236 (+4 %)** | 1212 |
| 32 threads, share | 1 | | 1.3 | **1.5** | 1.7 |
| N = 1024 | 994 | 1150 | 1139 | **1226 (+7 %)** | 1191 |
| N = 2048 | 1037 | 1247 | 1193 | **1286 (+3 %)** | 1243 |

A good plan wins by 3 to 7 %. It must be told the core speeds, though: 2.8 is the measured ratio of the two core types, and a share
about 11 to 13 % too small already falls behind p6 in three of four cases. Dynamic scheduling gets 93 to 97 % of the best plan
without knowing anything about the CPU.

### Energy

CPU package energy from the processor's own counter (`scripts/run/energy.sh`, `results/20270101_005802_energy`), N = 2048, locked
clocks, medians of 5 runs of at least 2 s. Idle: 5.2 W.

| | p6: watts | GFLOP/s per watt | Joules per multiply | OpenBLAS: watts | GFLOP/s per watt | Joules per multiply |
|---|---|---|---|---|---|---|
| 8 P | 77 | 9.8 | 1.75 | 83 | **10.0** | **1.72** |
| 16 E | 58 | 9.1 | 1.90 | 63 | 9.0 | 1.90 |
| 8 P + 16 E | 124 | **9.7** | **1.78** | 123 | 5.9 | 2.93 |
| 32 threads | 132 | **9.5** | **1.81** | 140 | 8.3 | 2.07 |

On 24 mixed cores p6 needs **39 % less energy** than OpenBLAS: about the same power for a shorter time. At these clocks the
E-cores are not more efficient than the P-cores. Other clock speeds were not tested.

One P-core (`scripts/run/one_core.sh`, `results/20270102_172821_one_core`, medians of 5 runs, `ijk` 3; idle 4.9 W):

| | v0 | v1 | v2 | v3 | v5 | v6 | OpenBLAS |
|---|---|---|---|---|---|---|---|
| Watts | 18.9 | 21.5 | 22.4 | 21.5 | 20.1 | 20.2 | 21.1 |
| Joules per multiply | 478 | 13.3 | 10.5 | 8.4 | 3.5 | 3.5 | **3.4** |

Every kernel draws about 20 W, so on one core energy follows run time. Eight P-cores need half the energy of one (1.75 against 3.5 J):
77 W instead of 20, but 7.5 times faster.

### Memory

Peak memory of the whole process (`scripts/run/memory.sh`, `results/20270102_172148_memory`), N = 2048, where the three matrices take
48 MB: `ijk` 51.8, `ikj` 51.6, v5 54.2, OpenBLAS 54.8 on one thread; p6 55.3 and OpenBLAS 53.9 on 24. The packing buffers cost v5 about
3 MB more than `ikj`, and they don't grow with N once N reaches 4080: p6 needs 9 MB beyond the matrices at N = 4096.

## Method notes

- **Correctness beyond ctest** (`scripts/run/check_all.sh`, `results/20270101_002349_checks`): 1820 of 1820 checks passed, over sizes 1 to
  1000 and 1 to 32 threads, with GCC, Clang and a build that detects memory errors. Three broken copies, two of them with a wrong
  pragma, were rejected 10 times out of 10.

- **The laptop's own screen slows the P-cores.** Switched off and on three times during the same test
  (`results/20261230_234612_screen`, `scripts/run/screen_test.sh`, N = 2048), speeds followed every time: OpenBLAS on 8 P
  828 → 746 (−10 %), p6 on 8 P 746 → 724 (−3 %), p6 on 24 cores 1187 → 1162 (−2 %), p6 on 32 threads 1244 → 1190 (−4 %).
  OpenBLAS on 24 cores and v5 on one core did not change. Why is not known. The final run switches the screen off, and
  `clocks.csv` now records its state.

- **Why loops are aligned.** The inner loops are ~25 bytes. Whether the compiler placed one across a
  64-byte instruction-fetch block depended on unrelated nearby code, and that alone moved speed by
  5–9 % (`results/20261025_011259_overlap_check`, `results/20261025_011500_loop_alignment`). Every
  loop now starts on a 64-byte boundary, and differences under ~3–5 % are reported, not explained.
- **Operating-system version.** Moving from Linux 6.17 to 7.0 made the same binary ~35 % faster for
  the vectorized kernels at the same locked clocks. All results above were re-measured on 7.0; the
  older runs are kept in `results/` but are not compared with the new ones.
- **A slow system state.** During one long session on Linux 7.0.0-42, starting and joining threads was
  several times slower (autopar ikj on 8 P-cores: 62 s instead of 15 s). It was gone after a reboot into
  7.0.0-44; whether the kernel or that session caused it is unknown. All multicore results above were
  measured on 7.0.0-44. The December 6 runs in `results/` come from the slow state.
- **Starting the threads once** (p5, p6) instead of at every parallel loop, measured on p6 (`results/20261231_222657_p6_forks`, the
  change is in `forks.diff`). At N = 2048 with spinning threads: 0 % on 8 P, +1 % on 24 cores, +5 % on 32 threads. With sleeping
  threads, which must be woken for every loop: +1, +4 and +12 %. It matters most for small matrices with sleeping threads (N = 512,
  24 cores: 378 → 492, +30 %). Several of the smaller gains are within the spread between trials.

### Reproducibility

The complete final run was repeated on 31 December after a reboot: same binaries, versions, clocks and screen state
(`results/20261231_222723_final_1_serial`, `_2_autopar`, `_3_omp`). The tables above keep the first run; both are given here.

| Second run against the first, 247 configurations | within 3 % | within 5 % |
|---|---|---|
| Median of 5 trials | 173 (70 %) | 200 (81 %) |
| Best of 5 trials | 215 (87 %) | 230 (93 %) |

| N = 2048, GFLOP/s | First run | Second run | Short recheck after it |
|---|---|---|---|
| v5, one core | 98.1 | 96.1 | 98.5 |
| OpenBLAS, one core | 105.6 | 105.5 | |
| p6, 8 P | 747 | 740 | |
| p6, 24 cores | 1188 | 1171 | 1188 |
| p6, 32 threads | 1244 | **1148 (−8 %)** | 1231 |
| p6 equal split, 24 cores | 793 | 774 | |
| OpenBLAS pinned, 24 cores | 716 | 717 | |

p6's lead over OpenBLAS, each at its best thread count and setting:

| N | 256 | 512 | 1024 | 1536 | 2048 | 3000 | 4096 |
|---|---|---|---|---|---|---|---|
| First run | −17 % | −3 % | +10 % | +9 % | +8 % | +27 % | +10 % |
| Second run | −17 % | −4 % | +20 % | +7 % | +3 % | +22 % | +4 % |
| Quiet run (below) | −17 % | −3 % | +10 % | +10 % | +8 % | +27 % | +10 % |

**1 January, last runs** (console, 10 rounds, `20270101_014459_final_3_omp`): p6 743 / 1188 / 1246 on 8 P, 24 cores and 32 threads. Lead
of p6, best against best, by size: −18, −3, +10, +10, +8, +27, +10 %. One core: 98.7 and 98.9 in the two console runs
(`20270101_003703_final_1_serial`, `20270101_025614_final_1_serial`). A run between them on the desktop, with the screen on for most of it,
gave 96.5 (`20270101_023003_final_1_serial`).

#### The simple loops drop in single trials

N = 2048, GFLOP/s, median (slowest–fastest trial) in the three console runs. Runs 2 and 3 have 10 trials each:

| Kernel | Run 1 | Run 2 | Run 3 |
|---|---|---|---|
| v1, one core | 28.7 (21–31) | 29.9 (27–31) | 28.5 (22–31) |
| v2, one core | 38.0 (34–38) | 38.0 (33–38) | 34.0 (30–38) |
| p1 static, 8 P | 182 (115–184) | 185 (109–185) | 183 (123–186) |
| p2 static, 8 P | 295 (243–300) | 297 (246–301) | 259 (229–299) |
| p3 static, 8 P | 269 (230–273) | 262 (235–279) | 251 (192–278) |
| p2 dynamic, 24 cores | 98 (98–241) | 113 (98–299) | 183 (98–292) |
| v3, one core (packed) | 43.6 (43–44) | 43.7 (43–44) | 43.7 (43–44) |

Other programs used almost no CPU time in the slow trials.

**Cause for the loops over data with gaps: where Linux puts the 4 KB pages.** Five bits of a page's physical address take part in choosing
the L2 set. With unlucky pages too many lines of B need the same sets, and every process gets other pages. Inside a 2 MB page these bits are
fixed. `scripts/run/pages.sh` runs the same programs with both page sizes (`results/20270101_215745_pages`, 30 trials each, console, GFLOP/s;
a drop is more than 10 % below the kernel's fastest trial):

| Kernel | 4 KB pages: median (slowest) | Drops | 2 MB pages: median (slowest) | Drops |
|---|---|---|---|---|
| v0, N = 512 | 2.9 (1.3) | 7 | 3.2 (3.0) | **0** |
| v2, N = 1024 | 38.8 (32) | 12 | 40.9 (40) | **0** |
| v2, N = 2048 | 38.0 (34) | 4 | 40.3 (40) | **0** |
| p2 static, 8 P | 300 (280) | 2 | 314 (312) | **0** |
| p3 static, 8 P | 277 (247) | 1 | 286 (284) | **0** |
| p2 dynamic, 24 cores | 289 (98) | 14 | 97 (97) | 21 |
| v1, one core | 30.3 (28) | 1 | 31.3 (26) | 1 |
| p1 static, 8 P | 185 (166) | 1 | 188 (187) | 0 |
| v3, one core (packed) | 43.5 (43) | 0 | 43.6 (43) | 0 |
| p6 equal split, 8 P (packed) | 767 (763) | 0 | 774 (770) | 0 |

- v0, v2, p2 and p3 on 8 P: 26 drops in 150 trials with 4 KB pages, none in 150 with 2 MB pages. Cache misses were not counted in
  these runs; the next point does that for v2. The higher medians are probably fewer TLB misses; those follow from the virtual addresses
  and are the same in every process, so they don't explain the drops.
- **Counted on 2 January** (`results/20270102_172821_one_core`, 4 KB pages, 5 trials): the more lines v2 had to fetch from L3, the slower it
  was, in every trial: 0.07, 0.15, 0.17, 0.29 and 0.32 bytes per FLOP gave 37.6, 37.0, 36.8, 35.9 and 35.8 GFLOP/s. v3 stayed at 0.04.
  v1 shows the same order one level further out: 0.009, 0.011, 0.025, 0.073 and 0.101 bytes per FLOP from DRAM gave 28.7, 28.6, 27.8,
  25.9 and 25.0 GFLOP/s. So v1's slow trials miss more in L3; why they do is not known. Five trials each, none of them a large drop.
- **Packing gives the same steadiness with normal pages**, because it spreads the tile over all L2 sets, and it is faster.
- p2 on 24 cores jumps with both page sizes. Likely cause: it has 8 pieces, and some go to E-cores.
- p1 dropped only once in 30 trials here (2 of 10 before), too rarely to say anything. v1 drops once with either page size. What starts them stays open.

**An earlier quiet run** of the multicore part, same evening, on a text console without a desktop
(`results/20261231_235307_final_3_omp`). Other programs used a median of 1 % of a CPU. 62 configurations per column:

| | 8 P | 24 cores | 32 threads |
|---|---|---|---|
| Spread between the 5 trials: first / second / quiet run | 2.3 / 4.9 / 2.1 % | 1.5 / 6.0 / 1.2 % | 3.5 / 11.5 / **1.1 %** |
| Median difference from the first run: second / quiet | −1.0 / −0.1 % | −0.4 / +0.2 % | −2.2 / +0.5 % |
| p6, N = 2048: first / second / quiet | 747 / 740 / 740 | 1188 / 1171 / 1188 | 1244 / 1148 / 1245 |

- **The conclusions repeat:** OpenBLAS leads up to N = 512 and p6 from 1024 up; an equal split removes 84 and 87 % of p6's lead on
  24 cores; v5 reaches 92.9 and 91.1 % of OpenBLAS on one core. **The size of the lead** was lower on the second day
  (from +3 %); the first and the quiet run agree within 1 point at every size (+8 to +27 % from N = 1024 up).
- **32 threads repeat worst,** typically 4 % lower in the second run and spread over all five rounds, against about 1 % on 8 P and
  24 cores. A few minutes later most of it was back (`results/20261231_225311_recheck`). In the quiet run it was all back and the
  spread fell to 1 %. The likely cause is other programs in the background; what ran during the second run was not recorded.
- **What still differs by more than 5 % in the quiet run** (33 of 186): small matrices with sleeping threads, 5 to 17 % faster
  without the desktop (why was not tested); p1 to p3; and OpenBLAS without pinning, which jumps between two speeds.
- **p6 on 8 P against pinned OpenBLAS** at N = 2048: 90.3, 93.6 and 89.3 % in the three runs, so "about 90 %".
- **A small background program is enough to do that.** p6 at N = 2048 with one extra process that is busy part of the time
  (`scripts/run/load_test.sh`, `results/20261231_234404_load`, medians of 8):

  | Extra load, % of one CPU | 0 | 10 | 30 | 100 |
  |---|---|---|---|---|
  | 8 P | 750 | 746 | 741 | 716 (−5 %) |
  | 24 cores | 1171 | 1171 | 1165 | 1162 (−1 %) |
  | 32 threads | 1168 | 1099 (−6 %) | 995 (−15 %) | 698 (−40 %) |

  With 8 or 24 threads some CPUs are free for the other program. With 32 it has to interrupt one of ours, and the rest wait for
  that thread at the end of the loop. The desktop alone uses about 10 % of a CPU with the screen off. New runs record this
  load (`other_cpu` in `times.csv`), and `final.sh` can also run on a text console without a desktop (`scripts/run/quiet.sh`).
- **Blocked loops vary from process to process.** v2 at N = 2048 ran anywhere from 20 to 38 GFLOP/s in both runs, so its
  median moves with luck (38.0, 30.3, and 26.2 in `results/20261231_225359_recheck_blocked`). The packed kernels don't do this.
  Unpinned OpenBLAS on 8 P at N = 1024 also jumps, between about 400 and 800.
