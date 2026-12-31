/* p6: p5 with shorter pieces of work, for cores of different speed.
 * In p5 one piece is a whole strip: 672 rows x 16 columns. An E-core needs ~160 us for it, and
 * the P-cores wait whenever an E-core takes one of the last strips.
 * Here one piece is 14 tiles: 84 rows x 16 columns, 1/8 of a strip. */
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

#ifndef PIECE
#define PIECE 14 /* tiles per piece: 14 x MR = 84 rows; divides a full strip (112 tiles) evenly */
#endif

#ifndef SCHED
#define SCHED dynamic /* -DSCHED=static gives every thread the same number of pieces (comparison only) */
#endif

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

void gemm_micro_pieces_omp(int n, int kc_max, const float *A, const float *B, float *C)
{
    float *Ap = aligned_alloc(64, ((size_t)MC * kc_max * sizeof(float) + 63) / 64 * 64);
    float *Bp = aligned_alloc(64, ((size_t)NC * kc_max * sizeof(float) + 63) / 64 * 64);

#pragma omp parallel /* start the threads once */
    for (int jc = 0; jc < n; jc += NC) {                /* big columns */
        int nc = min(NC, n - jc);
        for (int pc = 0; pc < n; pc += kc_max) {        /* k slices */
            int kc = min(kc_max, n - pc);
            pack_B(kc, nc, &B[pc * n + jc], n, Bp);     /* shared */
            for (int ic = 0; ic < n; ic += MC) {        /* row blocks */
                int mc = min(MC, n - ic);
                pack_A(mc, kc, &A[ic * n + pc], n, Ap); /* shared */
/* collapse(2): treat jr and ir as one long list of tiles, handed out PIECE at a time */
#pragma omp for collapse(2) schedule(SCHED, PIECE)
                for (int jr = 0; jr < nc; jr += NR)     /* thin columns */
                    for (int ir = 0; ir < mc; ir += MR) /* thin rows */
                        microkernel(kc, &Ap[ir * kc], &Bp[jr * kc],
                                    &C[(ic + ir) * n + jc + jr], n,
                                    min(MR, mc - ir), min(NR, nc - jr));
            }
        }
    }

    free(Ap);
    free(Bp);
}
