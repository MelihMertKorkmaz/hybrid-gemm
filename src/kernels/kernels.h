/* GEMM kernels: n x n float matrices, row-major (element (r, c) is X[r*n + c]).
 * Every kernel computes C = C + A*B; the caller zeroes C first. */
#ifndef KERNELS_H
#define KERNELS_H

void gemm_ijk(int n, const float *A, const float *B, float *C);
void gemm_ikj(int n, const float *A, const float *B, float *C);
/* v0/v1 with restrict: auto-parallelization experiment only */
void gemm_ijk_restrict(int n, const float *restrict A, const float *restrict B, float *restrict C);
void gemm_ikj_restrict(int n, const float *restrict A, const float *restrict B, float *restrict C);
void gemm_ikj_blocked(int n, int bs, const float *A, const float *B, float *C);
void gemm_ikj_packed(int n, int bs, const float *A, const float *B, float *C);
void gemm_ikj_packed_restrict(int n, int bs, const float *restrict A, const float *restrict B,
                              float *restrict C);
/* v5/v6: register-blocked (6 x 16 micro-kernel); kc = depth of a k slice (KC) */
void gemm_micro(int n, int kc, const float *A, const float *B, float *C);
void gemm_micro_avx2(int n, int kc, const float *A, const float *B, float *C);

/* reference, src/ref/openblas.c */
void gemm_openblas(int n, const float *A, const float *B, float *C);

#endif
