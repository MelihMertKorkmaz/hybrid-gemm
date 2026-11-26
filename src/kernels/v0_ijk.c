/* v0: naive i-j-k. One dot product per element of C.
 * restrict: A, B and C never overlap, so a store to C cannot change A or B.
 * Without it GCC auto-parallelizes nothing. */
#include "kernels.h"

void gemm_ijk(int n, const float *restrict A, const float *restrict B, float *restrict C)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            float sum = C[i * n + j];
            for (int k = 0; k < n; k++)
                sum += A[i * n + k] * B[k * n + j];   /* B walks down a column */
            C[i * n + j] = sum;
        }
}
