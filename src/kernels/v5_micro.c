/* v5: register-blocked GEMM in plain C (Goto / BLIS loop structure).
 * C is computed in 6 x 16 blocks that stay in registers for a whole KC slice;
 * A and B are packed so the micro-kernel reads both as one forward stream.
 * Lesson: docs/explained/microkernel.md, sections 4-7. */
#include <stdlib.h>
#include "kernels.h"

#define MR 6  /* rows of a C block: 6 rows x 2 vectors = 12 accumulators */
#define NR 16 /* columns of a C block: 2 vectors of 8 floats */
#ifndef MC
#define MC 168 /* rows of an A block (multiple of MR): 168 x 256 x 4 B = 168 KB, lives in L2 */
#endif
#ifndef NC
#define NC 4080 /* columns of a B panel (multiple of NR): 256 x 4080 x 4 B = 4 MB, lives in L3 */
#endif

static int min(int a, int b) { return a < b ? a : b; }

/* A block (mc x kc, rows n floats apart) -> Ap as MR-tall micro-panels.
 * Micro-panel p starts at Ap + p*MR*kc; inside it, step k holds the MR values
 * of column k next to each other. Rows past mc are filled with 0. */
static void pack_A(int mc, int kc, const float *A, int n, float *Ap)
{
    for (int i = 0; i < mc; i += MR)
        for (int k = 0; k < kc; k++)
            for (int r = 0; r < MR; r++)
                *Ap++ = i + r < mc ? A[(i + r) * n + k] : 0.0f;
}

/* B panel (kc x nc, rows n floats apart) -> Bp as NR-wide micro-panels.
 * Micro-panel p starts at Bp + p*NR*kc; inside it, step k holds NR values of
 * row k. Columns past nc are filled with 0. */
static void pack_B(int kc, int nc, const float *B, int n, float *Bp)
{
    for (int j = 0; j < nc; j += NR)
        for (int k = 0; k < kc; k++)
            for (int c = 0; c < NR; c++)
                *Bp++ = j + c < nc ? B[k * n + j + c] : 0.0f;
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

void gemm_micro(int n, int kc_max, const float *A, const float *B, float *C)
{
    float *Ap = aligned_alloc(64, ((size_t)MC * kc_max * sizeof(float) + 63) / 64 * 64);
    float *Bp = aligned_alloc(64, ((size_t)NC * kc_max * sizeof(float) + 63) / 64 * 64);

    for (int jc = 0; jc < n; jc += NC) {                /* loop 5: column panel of B and C */
        int nc = min(NC, n - jc);
        for (int pc = 0; pc < n; pc += kc_max) {        /* loop 4: KC-deep slice of k */
            int kc = min(kc_max, n - pc);
            pack_B(kc, nc, &B[pc * n + jc], n, Bp);
            for (int ic = 0; ic < n; ic += MC) {        /* loop 3: block of rows */
                int mc = min(MC, n - ic);
                pack_A(mc, kc, &A[ic * n + pc], n, Ap);
                for (int jr = 0; jr < nc; jr += NR)     /* loop 2: B micro-panel (L1) */
                    for (int ir = 0; ir < mc; ir += MR) /* loop 1: A micro-panel */
                        microkernel(kc, &Ap[ir * kc], &Bp[jr * kc],
                                    &C[(ic + ir) * n + jc + jr], n,
                                    min(MR, mc - ir), min(NR, nc - jr));
            }
        }
    }

    free(Ap);
    free(Bp);
}
