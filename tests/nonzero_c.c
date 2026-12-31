/* C = C + A*B with a random starting C: a kernel that overwrites C must fail here
 * (the harness starts from C = 0 and can't see that). Built by scripts/run/check_nonzero_c.sh. */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "kernels.h"

#define K0(f) static void t_##f(int n, int b, const float *A, const float *B, float *C) { (void)b; gemm_##f(n, A, B, C); }
K0(ijk) K0(ikj) K0(ikj_omp) K0(openblas)
/* must fail: clears C first */
static void t_overwrite(int n, int b, const float *A, const float *B, float *C)
{
    for (int i = 0; i < n * n; i++) C[i] = 0;
    gemm_micro(n, b, A, B, C);
}
static const struct { const char *name; void (*f)(int, int, const float *, const float *, float *); } K[] = {
    {"ijk", t_ijk}, {"ikj", t_ikj}, {"ikj_blocked", gemm_ikj_blocked}, {"ikj_packed", gemm_ikj_packed},
    {"micro", gemm_micro}, {"micro_avx2", gemm_micro_avx2}, {"openblas", t_openblas}, {"ikj_omp", t_ikj_omp},
    {"blocked_ii_omp", gemm_blocked_ii_omp}, {"blocked_i_omp", gemm_blocked_i_omp}, {"micro_jr_omp", gemm_micro_jr_omp},
    {"micro_pack_omp", gemm_micro_pack_omp}, {"micro_pieces_omp", gemm_micro_pieces_omp},
    {"micro_weighted_omp", gemm_micro_weighted_omp}, {"overwrite (must fail)", t_overwrite}};

int main(void)
{
    const int sizes[] = {7, 97, 257, 700};
    int bad = 0;
    puts("kernel,n,error,result");
    for (unsigned s = 0; s < 4; s++) {
        int n = sizes[s];
        size_t len = (size_t)n * n, bytes = (len * sizeof(float) + 63) / 64 * 64;
        float *A = aligned_alloc(64, bytes), *B = aligned_alloc(64, bytes), *C0 = aligned_alloc(64, bytes), *C = aligned_alloc(64, bytes);
        double *R = malloc(len * sizeof *R), max = 0;
        for (size_t i = 0; i < len; i++) {
            A[i] = rand() / (float)RAND_MAX; B[i] = rand() / (float)RAND_MAX;
            C0[i] = n * (rand() / (float)RAND_MAX); R[i] = C0[i];
        }
        for (int i = 0; i < n; i++) for (int k = 0; k < n; k++) for (int j = 0; j < n; j++)
            R[i * n + j] += (double)A[i * n + k] * B[k * n + j];
        for (size_t i = 0; i < len; i++) max = fmax(max, fabs(R[i]));
        for (unsigned k = 0; k < sizeof K / sizeof *K; k++) {
            double err = 0;
            for (size_t i = 0; i < len; i++) C[i] = C0[i];
            K[k].f(n, 256, A, B, C);
            for (size_t i = 0; i < len; i++) err = fmax(err, fabs(C[i] - R[i]) / max);
            int ok = err <= n * FLT_EPSILON, want = k + 1 < sizeof K / sizeof *K;
            bad += ok != want;
            printf("%s,%d,%.2e,%s\n", K[k].name, n, err, ok ? "correct" : "wrong");
        }
        free(A); free(B); free(C0); free(C); free(R);
    }
    return bad != 0;
}
