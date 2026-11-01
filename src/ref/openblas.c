/* Reference: OpenBLAS sgemm, C = C + A*B (beta = 1), same contract as the kernels.
 * The thread count comes from the caller (the harness sets 1 for single-core runs). */
#include <cblas.h>
#include "../kernels/kernels.h"

void gemm_openblas(int n, const float *A, const float *B, float *C)
{
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0f, A, n, B, n, 1.0f, C, n);
}
