/* p7: p6 with a fixed split that follows core speed, instead of handing out pieces on demand.
 * Every thread gets one share of the tiles, and a P-core thread's share is P_SPEED times an E-core
 * thread's (environment variable GEMM_P_SPEED). Only an experiment: is a perfect plan better than
 * dynamic scheduling? Knows this CPU: logical CPUs 0-15 are the P-cores (docs/topology.md). */
#define _GNU_SOURCE
#include <omp.h>
#include <sched.h>
#include <stdlib.h>
#include "kernels.h"

#define MR 6  /* rows of a C block: 6 rows x 2 vectors = 12 accumulators */
#define NR 16 /* columns of a C block: 2 vectors of 8 floats */
#ifndef MC
#define MC 672 /* rows of an A block (multiple of MR): 672 x 256 x 4 B = 672 KB, lives in L2.
                * v5 uses 168; bigger blocks mean fewer waits (scripts/run/omp_mc.sh) */
#endif
#ifndef NC
#define NC 4080 /* columns of a B panel (multiple of NR): 256 x 4080 x 4 B = 4 MB, lives in L3 */
#endif

#define P_CPUS 16   /* logical CPUs below this one are P-cores */
#define MAX_THREADS 256

static int min(int a, int b) { return a < b ? a : b; }

/* A block (mc x kc) -> Ap as strips of MR rows, shared by the threads.
 * The strip that begins at row i goes to Ap + i*kc, so each thread knows where to write. */
static void pack_A(int mc, int kc, const float *A, int n, float *Ap)
{
#pragma omp for schedule(runtime)
    for (int i = 0; i < mc; i += MR) {
        float *strip = Ap + i * kc;
        for (int k = 0; k < kc; k++)
            for (int r = 0; r < MR; r++)
                *strip++ = i + r < mc ? A[(i + r) * n + k] : 0.0f; /* 0 = padding */
    }
}

/* B panel (kc x nc) -> Bp as strips of NR columns, shared by the threads.
 * The strip that begins at column j goes to Bp + j*kc. */
static void pack_B(int kc, int nc, const float *B, int n, float *Bp)
{
#pragma omp for schedule(runtime)
    for (int j = 0; j < nc; j += NR) {
        float *strip = Bp + j * kc;
        for (int k = 0; k < kc; k++)
            for (int c = 0; c < NR; c++)
                *strip++ = j + c < nc ? B[k * n + j + c] : 0.0f;
    }
}

/* C[0..mr-1][0..nr-1] += (one A micro-panel) * (one B micro-panel).
 * Always computes a full 6 x 16 block (padding is 0), then adds only the
 * valid mr x nr part to C. ldc = distance between rows of C. */
static void microkernel(int kc, const float *restrict Ap, const float *restrict Bp,
                        float *restrict C, int ldc, int mr, int nr)
{
    float c[MR][NR] = {{0}}; /* the accumulators: we want these in 12 ymm registers */

    /* Without the pragma GCC unrolls the j loop and vectorizes along r instead
     * (a 4- and a 2-wide vector plus shuffles; accumulators on the stack). The
     * pragma says: vectorize j, so each row of c becomes 2 ymm registers. */
    for (int k = 0; k < kc; k++) /* one outer product per k */
        for (int r = 0; r < MR; r++)
#pragma omp simd
            for (int j = 0; j < NR; j++)
                c[r][j] += Ap[k * MR + r] * Bp[k * NR + j];

    for (int r = 0; r < mr; r++) /* the only time C is touched */
        for (int j = 0; j < nr; j++)
            C[r * ldc + j] += c[r][j];
}

void gemm_micro_weighted_omp(int n, int kc_max, const float *A, const float *B, float *C)
{
    float *Ap = aligned_alloc(64, ((size_t)MC * kc_max * sizeof(float) + 63) / 64 * 64);
    float *Bp = aligned_alloc(64, ((size_t)NC * kc_max * sizeof(float) + 63) / 64 * 64);

    const char *env = getenv("GEMM_P_SPEED");
    double p_speed = env ? atof(env) : 2.8; /* one P-core against one E-core: 103 / 36 GFLOP/s */
    double before[MAX_THREADS + 1] = {0};   /* before[t] = speed of threads 0..t-1 together */

#pragma omp parallel /* start the threads once */
    {
    int t = omp_get_thread_num();
    before[t + 1] = sched_getcpu() < P_CPUS ? p_speed : 1.0;
#pragma omp barrier
#pragma omp single
    for (int i = 0; i < omp_get_num_threads(); i++)
        before[i + 1] += before[i];
    double all = before[omp_get_num_threads()];

    for (int jc = 0; jc < n; jc += NC) {                /* big columns */
        int nc = min(NC, n - jc);
        for (int pc = 0; pc < n; pc += kc_max) {        /* k slices */
            int kc = min(kc_max, n - pc);
            pack_B(kc, nc, &B[pc * n + jc], n, Bp);     /* shared */
            for (int ic = 0; ic < n; ic += MC) {        /* row blocks */
                int mc = min(MC, n - ic);
                pack_A(mc, kc, &A[ic * n + pc], n, Ap); /* shared */
                int tiles = (mc + MR - 1) / MR;         /* per thin column */
                int total = (nc + NR - 1) / NR * tiles;
                int first = total * (before[t] / all), last = total * (before[t + 1] / all);
                for (int x = first; x < last; x++) {    /* this thread's share */
                    int jr = x / tiles * NR, ir = x % tiles * MR;
                    microkernel(kc, &Ap[ir * kc], &Bp[jr * kc],
                                &C[(ic + ir) * n + jc + jr], n,
                                min(MR, mc - ir), min(NR, nc - jr));
                }
#pragma omp barrier /* Ap is overwritten next */
            }
        }
    }
    }

    free(Ap);
    free(Bp);
}
