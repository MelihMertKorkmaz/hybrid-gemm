/* v1: i-k-j. Row i of C += A[i][k] * row k of B. */
#include "kernels.h"

enum { n = GEMM_CONST_N };
void gemm_ikj(int n_, const float *restrict A, const float *restrict B, float *restrict C)
{
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            float a = A[i * n + k];
            for (int j = 0; j < n; j++)
                C[i * n + j] += a * B[k * n + j];   /* B and C walk along rows */
        }
}
