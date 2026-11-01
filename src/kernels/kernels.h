/* GEMM kernels: n x n float matrices, row-major (element (r, c) is X[r*n + c]).
 * Every kernel computes C = C + A*B; the caller zeroes C first. */
#ifndef KERNELS_H
#define KERNELS_H

void gemm_ijk(int n, const float *A, const float *B, float *C);
void gemm_ikj(int n, const float *A, const float *B, float *C);
void gemm_ikj_blocked(int n, int bs, const float *A, const float *B, float *C);
void gemm_ikj_packed(int n, int bs, const float *A, const float *B, float *C);
void gemm_ikj_packed_restrict(int n, int bs, const float *restrict A, const float *restrict B,
                              float *restrict C);

/* reference, src/ref/openblas.c */
void gemm_openblas(int n, const float *A, const float *B, float *C);

#endif
