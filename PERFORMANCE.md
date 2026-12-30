# Performance analysis

Why each kernel runs at the speed it does, explained with hardware counters and cache arithmetic.
Every number here is measured; the raw data is in `results/`.

**Contents:** single core: [results](#results), [v0](#v0-ijk-latency-then-set-conflicts-then-the-tlb),
[v1](#v1-ikj-vectorized-then-bound-by-l3-bandwidth), [v2 and v3](#v2-blocked-and-v3-packed-fixing-reuse-then-the-tlb),
[v5](#v5-micro-kernel-register-blocking). Multicore: [compiler flags](#what-compiler-flags-do-alone),
[OpenMP](#openmp-pragmas), [against OpenBLAS](#against-openblas-by-size),
[where the rest goes](#where-the-rest-goes-why-24-cores-dont-reach-1300).

## Conditions (single core)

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

## Multicore: setup

N = 2048 unless noted, medians of 5 one-process trials (9 in the waiting experiment), clocks locked,
threads pinned (`OMP_PLACES=threads OMP_PROC_BIND=close` under `taskset`). Every result is given as
time or GFLOP/s, and as speedup over a serial run from the same session.

| Name | CPUs | One core alone (v5) | All cores at that speed |
|---|---|---|---|
| 8 P | 8 P-cores, one thread each | 97 GFLOP/s | ~780 |
| 16 E | 16 E-cores | 34 GFLOP/s | ~550 |
| 24 cores | 8 P + 16 E | | **~1330** |
| 32 threads | 8 P with SMT + 16 E | | ~1330 (SMT adds threads, not FMA units) |

**Compare numbers within one table only.** The same code moves between sessions, mostly on 32 threads:
p5 measured 955 and 1096 GFLOP/s there on the same day, OpenBLAS 977 to 1140. On 8 P-cores and on
24 cores sessions differ by up to about 6 %.

## What compiler flags do alone

Question: how far does `-ftree-parallelize-loops=T` get without touching the source?
Data: `results/20261221_232129_autopar_{A,B,C,E}`, `20261221_234938_graphite_check`,
`20261221_235034_polly`, `20261221_235504_polly_active`, `20261221_230632_autopar_F`.

**The kernels as written** (any N, flat `A[i * n + k]` indexing):

| Kernel | Serial | 8 P | 24 cores | 32 threads | What GCC did |
|---|---|---|---|---|---|
| ijk, N = 1024 | 3.15 s | 0.411 s (7.6×) | 0.157 s (20×) | 0.139 s (23×) | outer i loop, one fork |
| ikj | 0.579 s | **15.0 s (26× slower)** | 0.688 s | 0.681 s | inner j loop, or nothing |
| packed | 0.393 s | 0.429 s | 0.433 s | 0.431 s | no parallel code ran |
| micro (v5) | 0.173 s | 0.184 s | 0.185 s | 0.183 s | no parallel code ran |

- **ijk** is the only kernel that gains, and 23× on the slowest kernel is 15.5 GFLOP/s: one core
  running v5 is 6× faster.
- **ikj** gets worse. GCC can't prove that the i iterations are independent, so it splits the inner
  j loop: one fork/join for every (i, k) pair, 2048² ≈ 4.2 million of them at about 3.5 µs each. At 24
  and 32 threads the loop is below GCC's threshold of ~100 iterations per thread and stays serial.

**More flags and settings:**

| Setting | Result |
|---|---|
| `--param=parloops-min-per-thread=2` (lower threshold) | more inner loops forked: packed N = 512 0.006 → 1.7 s on 8 P |
| `OMP_WAIT_POLICY=active` (cheaper forks) | ikj on 8 P 15.0 → 3.3 s, still 5.6× slower than serial |
| `--param=parloops-schedule=runtime` + dynamic | ijk N = 1000 on 24 cores 0.081 → 0.049 s; 32 threads 0.046 s = **43.8 GFLOP/s, the best for unchanged code** |
| Graphite (`-floop-parallelize-all`) | micro 2.4× *slower* (99 → 41 GFLOP/s), nothing runs in parallel |
| `-ffast-math`, `-floop-nest-optimize`, PGO | no new useful parallel loop (compile reports only) |
| Clang + Polly | parallelizes ijk only, best 21.4 GFLOP/s |

**With the source rewritten for one fixed size** (`src/const_n/`: N is a compile-time constant *and*
arrays are `A[i][k]`; either change alone still gives only the inner loop):

| Kernel | Serial | 8 P | 24 cores, dynamic | 32 threads, dynamic |
|---|---|---|---|---|
| ikj | 0.600 s | 0.079 s (217, dynamic) | 0.050 s (346) | **0.037 s (468 GFLOP/s, 16×)** |
| blocked | 0.450 s | **0.056 s (308)** | **0.045 s (381)** | 0.052 s (331) |
| micro | 0.174 s | 0.184 s | not parallel | not parallel |

So the compiler is not defeated by "complex loops". **It lacks information.** Told the row length and
that rows can't overlap, GCC splits an outer loop and does well. For the micro-kernel even that is not
enough: every `ic` step reuses the packing buffer `Ap`, so the steps look dependent. The programmer
knows that the old contents don't matter; the compiler has to prove it.

Intel has dropped this route: its current compiler, icx, lists auto-parallelization (`-parallel`) as
not supported ([Transition from Intel C++ Compiler Classic, March 2022, slide 8](https://indico.cern.ch/event/1106734/sessions/431201/attachments/2401345/4106749/Transition%20from%20Intel%20C++%20Compiler%20Classic%20to%20ICX.pdf)).

## OpenMP pragmas

A pragma supplies the knowledge the compiler was missing: "these iterations are independent". It is
then the programmer's job to be right. Two checks were used for every loop below:

1. **Does each thread write its own part of C?** Loops over rows or columns of C pass. Loops over k
   (`kk`, `pc`) fail: all threads would add into the same elements of C.
2. **Does each thread own every temporary buffer it writes?** Sharing is fine for reading only.

### Simple loops: p1–p3 (`results/20261222_013943_omp_step1`)

GFLOP/s, better of static and dynamic:

| Kernel | Parallel loop | Forks × pieces | 8 P | 24 cores | 32 threads |
|---|---|---|---|---|---|
| p1 ikj | i | 1 × 2048 | 190 | **308** | **364** |
| p2 blocked | ii | 1 × 8 | **287** | 268 | 145 |
| p3 blocked | i inside the tile | 512 × 256 | 256 | 282 | 332 |
| flags only, fixed size (same run) | | | 305 | 381 | 494 |

- **Pieces must outnumber threads.** p2 has 8 pieces: best on 8 P-cores, and useless beyond that.
- **Forks must be few.** p3 has enough pieces but its threads meet 512 times.
- **On simple loops one pragma does not beat the fixed-size flag build** (6 % slower on 8 P, 19 % on
  24 cores, 26 % on 32 threads). It does work for any N, where flags alone made ikj 26× slower. Part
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

| Version | 8 P | 24 cores | 32 threads | Data |
|---|---|---|---|---|
| v5, one core | 97 | | | |
| p4: one pragma on `jr` | 539 (5.6×) | 627 (6.5×) | 626 (6.4×) | `20261222_022202_omp_step2` |
| p5: + parallel packing, threads started once | 680 (7.0×) | 825 (8.5×) | 865 (8.9×) | `20261222_025015_omp_step3` |
| p5: + row blocks of 672 instead of 168 | 682 (6.9×) | 986 (9.9×) | 1108 (11.1×) | `20261222_202022_omp_step4` |
| **p6: + pieces of 84 rows** | 689 (6.9×) | **1090 (11.0×)** | **1184 (11.9×)** | same run |
| OpenBLAS | **764** | 707 | 1137 | same run |

(v5 reached 99.5 in the last run, and its speedups use that. An earlier run, `20261222_142351_omp_sizes`,
gave p5 662 / 940 / 955 and OpenBLAS 752 / 708 / 1000. Sessions differ most on 32 threads, so only
numbers from the same run are compared.)

- **p4** adds one line to v5 and is already 1.8× (8 P) and 1.6× (24 cores) faster than the best
  flags-only build.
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

`results/20261222_202022_omp_step4`, GFLOP/s, p5 / p6 / OpenBLAS:

| N | 8 P | 24 cores | 32 threads | p6 speedup, 24 cores / 32 threads |
|---|---|---|---|---|
| 256 | 333 / 331 / 333 | 124 / 136 / **195** | 93 / 105 / **389** | 1.5× / 1.2× |
| 512 | **591** / 554 / 363 * | 425 / **457** / 388 | 349 / 378 / **786** * | 4.7× / 3.9× |
| 1024 | 676 / **683** / 383 * | 710 / **785** / 635 | 618 / 709 / **859** * | 7.9× / 7.1× |
| 1536 | 663 / 720 / **780** | 878 / **977** / 864 | 961 / **1118** / 1079 | 9.9× / 11.3× |
| 2048 | 682 / 689 / **764** | 986 / **1090** / 707 | 1108 / **1184** / 1137 | 11.0× / 11.9× |
| 3000 | 651 / **714** / 700 | 1042 / **1081** / 791 | 1081 / **1099** / 996 | 11.1× / 11.3× |
| 4096 | 652 / 683 / **759** | 862 / **1114** / 819 | 947 / **1174** / 1135 | 11.7× / 12.4× |

\* OpenBLAS was unstable here: single trials differ by up to 2× (8 P, N = 1024: 380 to 762).

- **p6 against p5:** +4 to +29 % on 24 cores and +2 to +24 % on 32 threads. On 8 P-cores it is between
  −6 and +10 %; why equal cores gain at N = 1536 and 3000 was not investigated.
- **24 cores:** p6 beats OpenBLAS at every size from 512 up, by 13 to 54 %. Part of the 54 % at N = 2048
  is OpenBLAS dropping from 864 to 707.
- **Each with its best thread count:** p6 leads from N = 1536 up, by 3 to 10 %. That is a small lead: at
  N = 4096 the trials overlap. Up to N = 1024, OpenBLAS leads by 9 to 42 %.
- **8 P-cores:** p6 reaches 90–92 % of OpenBLAS at N = 1536, 2048 and 4096, and is level at 3000.
- **Small matrices are the weak spot** with sleeping threads ([spinning fixes most of it](#sleeping-or-spinning-while-waiting)). At N = 256 there are 16 strips for 24 threads, and the waits
  cost more than the work: 8 P-cores are 2.4× faster than 24 cores. p5 and p6 always use all the threads
  they are given.
- **32 threads beat 24 from N = 1536 up** (p6: +2 to +14 %), although a second thread per P-core gives
  p5 nothing on the P-cores alone (680 and 687). The reason was not measured.
- **N = 4096** is just above NC = 4080, so a second pass packs all of A again for the last 16 columns, one
  strip. p5 can give that strip to one thread only; p6 shares it. Going from N = 4080 to 4096 costs p5
  8 ms and p6 2 ms (`leftover_columns.csv`). This explains only part of p6's gain there, which also
  varied between three tests: +16, +24 and +29 %.

A likely reason for OpenBLAS on 24 cores: with an equal split, the E-cores set the pace, which caps 24
threads at 24 × 36 = 864 GFLOP/s. This fits the numbers but was not checked in its source.

### Sleeping or spinning while waiting

All runs above use libgomp's behaviour in this setup: a thread that reaches a barrier early goes to sleep almost at
once (`GOMP_SPINCOUNT = 1` in `meta.txt`) and must be woken. `OMP_WAIT_POLICY=active` keeps it awake
(spinning). No code change. `results/20261230_024435_omp_wait_sizes`, medians of 5, GFLOP/s,
p6 sleeping / p6 spinning / OpenBLAS:

| N | 8 P | 24 cores | 32 threads |
|---|---|---|---|
| 256 | 263 / 454 / 330 | 115 / 477 / 181 | 104 / 418 / 451 |
| 512 | 556 / 607 / 430 | 425 / 799 / 361 | 312 / 749 / 717 |
| 1024 | 647 / 690 / 677 | 737 / 1007 / 623 | 621 / 905 / 902 |
| 1536 | 694 / 713 / 736 | 915 / 1107 / 858 | 936 / 919 / 938 |
| 2048 | 689 / 700 / 730 | 1095 / 1124 / 707 | 997 / 1041 / 1027 |
| 3000 | 690 / 704 / 693 | 1064 / 1130 / 788 | 1013 / 1031 / 951 |
| 4096 | 686 / 702 / 739 | 1001 / 1112 / 816 | 902 / 1085 / 1098 |

- **24 cores gain at every size:** 4.2× at N = 256, +88 % at 512, +36 % at 1024, +21 % at 1536, then +3 to
  +11 %. Waking up costs about the same per barrier, so it weighs most when the multiply is short.
- **Small matrices were slow mostly because of sleeping and waking,** not because of the work split.
- **32 threads** gain a lot up to N = 1024 and little or nothing from 1536 to 3000. A spinning thread shares its
  P-core with a working one there; that this is the reason was not checked. 24 cores are now p6's best
  placement at every size.
- **Each with its best thread count,** p6 has the higher median at every size. The trials are clearly apart at
  N = 1024 (+12 %), 1536 (+18 %) and 3000 (+19 %). They overlap at 256, 512, 2048 and 4096.
- **8 P-cores:** OpenBLAS stays 3–5 % ahead at N = 1536, 2048 and 4096.
- A separate run (`20261230_024215_omp_wait`, 8 trials) agrees: p6 on 24 cores 437 → 850 at N = 512 and
  1090 → 1136 at N = 2048; p5 403 → 820 and 970 → 990.

Limits: 32-thread results were low for both libraries that day (OpenBLAS 1026 at N = 2048, against 1137 on
22 December, reason unknown), so p6's lead over OpenBLAS's best would be gone at 2048 with the older number.
OpenBLAS ran with its default settings. Spinning keeps waiting cores busy, so it suits a machine with
nothing else running, and the threads must be pinned.

### Where the rest goes: why 24 cores don't reach 1300

`results/20261222_162131_p5_waiting`: p5 with a timer around every shared loop (`timing.diff`), N = 2048,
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
expected. The
remaining distance to 1300 is packing (4–5 %) and the waits that are left (about 12 %).

## Method notes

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
- **Reproducibility.** Results repeat across separate days: v3 without `restrict` 40.9 / 40.6, and
  OpenBLAS 105.2 / 105.5 GFLOP/s at N = 2048.
