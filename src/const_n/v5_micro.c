/* v5 for the auto-parallelization study: src/kernels/v5_micro.c itself, compiled with constant
 * sizes and restrict pointers. flatten inlines all of it here, so the constants reach every loop. */
#include <stdlib.h>

#define gemm_micro micro_any_n
#include "../kernels/v5_micro.c"
#undef gemm_micro

#define N GEMM_CONST_N
#define KC 256

void gemm_micro(int n, int kc, const float *A, const float *B, float *C);

__attribute__((flatten)) static void micro(const float *restrict A, const float *restrict B,
                                           float *restrict C)
{
    micro_any_n(N, KC, A, B, C);
}

void gemm_micro(int n, int kc, const float *A, const float *B, float *C)
{
    if (n != N || kc != KC)
        abort();
    micro(A, B, C);
}
