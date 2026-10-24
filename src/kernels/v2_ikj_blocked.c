/* v2: blocked i-k-j. Same loops as v1, one bs x bs tile at a time,
 * so a tile of B is reused while it is still in cache. */
#include "kernels.h"

static int min(int a, int b) { return a < b ? a : b; }

void gemm_ikj_blocked(int n, int bs, const float *A, const float *B, float *C)
{
    for (int ii = 0; ii < n; ii += bs)
        for (int kk = 0; kk < n; kk += bs)
            for (int jj = 0; jj < n; jj += bs)
                /* one tile; min() handles the last tile when bs does not divide n */
                for (int i = ii; i < min(ii + bs, n); i++)
                    for (int k = kk; k < min(kk + bs, n); k++) {
                        float a = A[i * n + k];
                        for (int j = jj; j < min(jj + bs, n); j++)
                            C[i * n + j] += a * B[k * n + j];
                    }
}
