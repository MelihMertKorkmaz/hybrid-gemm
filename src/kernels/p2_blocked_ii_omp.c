/* p2: v2 blocked with the outermost loop shared: one fork, but only n / bs pieces
 * (bands of bs rows of C). With n = 2048 and bs = 256 at most 8 threads get work. */
#include "kernels.h"

static int min(int a, int b) { return a < b ? a : b; }

void gemm_blocked_ii_omp(int n, int bs, const float *A, const float *B, float *C)
{
#pragma omp parallel for schedule(runtime)
    for (int ii = 0; ii < n; ii += bs)
        for (int kk = 0; kk < n; kk += bs)
            for (int jj = 0; jj < n; jj += bs)
                for (int i = ii; i < min(ii + bs, n); i++)
                    for (int k = kk; k < min(kk + bs, n); k++) {
                        float a = A[i * n + k];
                        for (int j = jj; j < min(jj + bs, n); j++)
                            C[i * n + j] += a * B[k * n + j];
                    }
}
