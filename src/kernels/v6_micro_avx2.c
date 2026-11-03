/* v6: v5 with the micro-kernel written in AVX2 intrinsics. Packing and the five
 * loops around it are copied unchanged from v5, so v5 vs v6 compares only how
 * the 6 x 16 block is computed. Needs AVX2 + FMA (-march=native here).
 * Lesson: docs/explained/microkernel.md, section 8. */
#include <immintrin.h>
#include <stdlib.h>
#include "kernels.h"

#define MR 6
#define NR 16
#ifndef MC
#define MC 168
#endif
#ifndef NC
#define NC 4080
#endif

static int min(int a, int b) { return a < b ? a : b; }

static void pack_A(int mc, int kc, const float *A, int n, float *Ap)
{
    for (int i = 0; i < mc; i += MR)
        for (int k = 0; k < kc; k++)
            for (int r = 0; r < MR; r++)
                *Ap++ = i + r < mc ? A[(i + r) * n + k] : 0.0f;
}

static void pack_B(int kc, int nc, const float *B, int n, float *Bp)
{
    for (int j = 0; j < nc; j += NR)
        for (int k = 0; k < kc; k++)
            for (int c = 0; c < NR; c++)
                *Bp++ = j + c < nc ? B[k * n + j + c] : 0.0f;
}

/* row of C (16 floats at p) += lo, hi. loadu/storeu: rows of C are n floats
 * apart, so they are not 32-byte aligned in general (n = 1000: 4000 bytes) */
static void add_row(float *p, __m256 lo, __m256 hi)
{
    _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), lo));
    _mm256_storeu_ps(p + 8, _mm256_add_ps(_mm256_loadu_ps(p + 8), hi));
}

static void microkernel(int kc, const float *restrict Ap, const float *restrict Bp,
                        float *restrict C, int ldc, int mr, int nr)
{
    /* 12 accumulators: cR0 = row R, columns 0-7; cR1 = row R, columns 8-15 */
    __m256 c00 = _mm256_setzero_ps(), c01 = _mm256_setzero_ps();
    __m256 c10 = _mm256_setzero_ps(), c11 = _mm256_setzero_ps();
    __m256 c20 = _mm256_setzero_ps(), c21 = _mm256_setzero_ps();
    __m256 c30 = _mm256_setzero_ps(), c31 = _mm256_setzero_ps();
    __m256 c40 = _mm256_setzero_ps(), c41 = _mm256_setzero_ps();
    __m256 c50 = _mm256_setzero_ps(), c51 = _mm256_setzero_ps();

    for (int k = 0; k < kc; k++) {
        /* row k of the B micro-panel; aligned: Bp is 64-byte aligned, steps of 64 B */
        __m256 b0 = _mm256_load_ps(Bp + k * NR);
        __m256 b1 = _mm256_load_ps(Bp + k * NR + 8);
        __m256 a;
        /* column k of the A micro-panel, one value at a time, times the B row */
        a = _mm256_broadcast_ss(Ap + k * MR + 0);
        c00 = _mm256_fmadd_ps(a, b0, c00);
        c01 = _mm256_fmadd_ps(a, b1, c01);
        a = _mm256_broadcast_ss(Ap + k * MR + 1);
        c10 = _mm256_fmadd_ps(a, b0, c10);
        c11 = _mm256_fmadd_ps(a, b1, c11);
        a = _mm256_broadcast_ss(Ap + k * MR + 2);
        c20 = _mm256_fmadd_ps(a, b0, c20);
        c21 = _mm256_fmadd_ps(a, b1, c21);
        a = _mm256_broadcast_ss(Ap + k * MR + 3);
        c30 = _mm256_fmadd_ps(a, b0, c30);
        c31 = _mm256_fmadd_ps(a, b1, c31);
        a = _mm256_broadcast_ss(Ap + k * MR + 4);
        c40 = _mm256_fmadd_ps(a, b0, c40);
        c41 = _mm256_fmadd_ps(a, b1, c41);
        a = _mm256_broadcast_ss(Ap + k * MR + 5);
        c50 = _mm256_fmadd_ps(a, b0, c50);
        c51 = _mm256_fmadd_ps(a, b1, c51);
    }

    if (mr == MR && nr == NR) { /* full block: straight into C */
        add_row(C + 0 * ldc, c00, c01);
        add_row(C + 1 * ldc, c10, c11);
        add_row(C + 2 * ldc, c20, c21);
        add_row(C + 3 * ldc, c30, c31);
        add_row(C + 4 * ldc, c40, c41);
        add_row(C + 5 * ldc, c50, c51);
    } else { /* edge block: via a temporary, then only the valid mr x nr part */
        float t[MR][NR];
        _mm256_storeu_ps(t[0], c00), _mm256_storeu_ps(t[0] + 8, c01);
        _mm256_storeu_ps(t[1], c10), _mm256_storeu_ps(t[1] + 8, c11);
        _mm256_storeu_ps(t[2], c20), _mm256_storeu_ps(t[2] + 8, c21);
        _mm256_storeu_ps(t[3], c30), _mm256_storeu_ps(t[3] + 8, c31);
        _mm256_storeu_ps(t[4], c40), _mm256_storeu_ps(t[4] + 8, c41);
        _mm256_storeu_ps(t[5], c50), _mm256_storeu_ps(t[5] + 8, c51);
        for (int r = 0; r < mr; r++)
            for (int j = 0; j < nr; j++)
                C[r * ldc + j] += t[r][j];
    }
}

void gemm_micro_avx2(int n, int kc_max, const float *A, const float *B, float *C)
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
