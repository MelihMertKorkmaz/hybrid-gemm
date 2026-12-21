/* v1 for the auto-parallelization study: same loops as src/kernels/v1_ikj.c, but the size is a
 * compile-time constant and the matrices are 2-D arrays. The compiler then knows that rows of C
 * never overlap, which it cannot prove for C[i * n + j] with an unknown n. */
#include <stdlib.h>

#include "../kernels/kernels.h"

#define N GEMM_CONST_N

static void ikj(const float A[restrict N][N], const float B[restrict N][N], float C[restrict N][N])
{
    for (int i = 0; i < N; i++)
        for (int k = 0; k < N; k++) {
            float a = A[i][k];
            for (int j = 0; j < N; j++)
                C[i][j] += a * B[k][j];
        }
}

void gemm_ikj(int n, const float *restrict A, const float *restrict B, float *restrict C)
{
    if (n != N)
        abort();
    ikj((const float (*)[N])A, (const float (*)[N])B, (float (*)[N])C);
}
