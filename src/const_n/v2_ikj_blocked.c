/* v2 for the auto-parallelization study: same loops as src/kernels/v2_ikj_blocked.c with constant
 * sizes and 2-D arrays (see v1_ikj.c here). BS must divide N, so no min() in the loop bounds. */
#include <stdlib.h>

#include "../kernels/kernels.h"

#define N GEMM_CONST_N
#define BS 256
_Static_assert(N % BS == 0, "BS must divide N");

static void blocked(const float A[restrict N][N], const float B[restrict N][N],
                    float C[restrict N][N])
{
    for (int ii = 0; ii < N; ii += BS)
        for (int kk = 0; kk < N; kk += BS)
            for (int jj = 0; jj < N; jj += BS)
                for (int i = ii; i < ii + BS; i++)
                    for (int k = kk; k < kk + BS; k++) {
                        float a = A[i][k];
                        for (int j = jj; j < jj + BS; j++)
                            C[i][j] += a * B[k][j];
                    }
}

void gemm_ikj_blocked(int n, int bs, const float *A, const float *B, float *C)
{
    if (n != N || bs != BS)
        abort();
    blocked((const float (*)[N])A, (const float (*)[N])B, (float (*)[N])C);
}
