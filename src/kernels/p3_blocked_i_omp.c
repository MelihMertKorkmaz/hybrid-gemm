/* p3: v2 blocked with the rows of each tile shared: bs pieces, enough for every core, but one
 * fork per tile ((n / bs)^3 = 512 for n = 2048, bs = 256). */
#include "kernels.h"

static int min(int a, int b) { return a < b ? a : b; }

void gemm_blocked_i_omp(int n, int bs, const float *A, const float *B, float *C)
{
    for (int ii = 0; ii < n; ii += bs)
        for (int kk = 0; kk < n; kk += bs)
            for (int jj = 0; jj < n; jj += bs)
#pragma omp parallel for schedule(runtime)
                for (int i = ii; i < min(ii + bs, n); i++)
                    for (int k = kk; k < min(kk + bs, n); k++) {
                        float a = A[i * n + k];
                        for (int j = jj; j < min(jj + bs, n); j++)
                            C[i * n + j] += a * B[k * n + j];
                    }
}
