/* v1 with restrict, for the auto-parallelization experiment only (see
 * v0_ijk_restrict.c). The loops are unchanged from v1. */
#include "kernels.h"

void gemm_ikj_restrict(int n, const float *restrict A, const float *restrict B, float *restrict C)
{
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            float a = A[i * n + k];
            for (int j = 0; j < n; j++)
                C[i * n + j] += a * B[k * n + j];   /* B and C walk along rows */
        }
}
