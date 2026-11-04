/* v0 with restrict, for the auto-parallelization experiment only: without
 * restrict the compiler cannot rule out that C overlaps A or B, so it
 * parallelizes nothing. The loops are unchanged from v0. */
#include "kernels.h"

void gemm_ijk_restrict(int n, const float *restrict A, const float *restrict B, float *restrict C)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            float sum = C[i * n + j];
            for (int k = 0; k < n; k++)
                sum += A[i * n + k] * B[k * n + j];   /* B walks down a column */
            C[i * n + j] = sum;
        }
}
