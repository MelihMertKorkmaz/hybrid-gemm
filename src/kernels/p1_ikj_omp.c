/* p1: v1 ikj with the i loop shared between threads.
 * Safe: each i writes only row i of C. Never k: every k adds to the same row. */
#include "kernels.h"

void gemm_ikj_omp(int n, const float *restrict A, const float *restrict B, float *restrict C)
{
#pragma omp parallel for schedule(runtime) /* OMP_SCHEDULE picks static, dynamic, ... */
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            float a = A[i * n + k];
            for (int j = 0; j < n; j++)
                C[i * n + j] += a * B[k * n + j];
        }
}
