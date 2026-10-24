/* v0: naive i-j-k. One dot product per element of C. */
#include "kernels.h"

void gemm_ijk(int n, const float *A, const float *B, float *C)
{
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
            float sum = C[i * n + j];
            for (int k = 0; k < n; k++)
                sum += A[i * n + k] * B[k * n + j];   /* B walks down a column */
            C[i * n + j] = sum;
        }
}
