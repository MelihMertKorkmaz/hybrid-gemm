/* GEMM kernels: n x n float matrices, row-major (element (r, c) is X[r*n + c]).
 * Every kernel computes C = C + A*B; the caller zeroes C first.
 * restrict (v0, v1, v3): A, B and C never overlap. */
#ifndef KERNELS_H
#define KERNELS_H

void gemm_ijk(int n, const float *restrict A, const float *restrict B, float *restrict C);
void gemm_ikj(int n, const float *restrict A, const float *restrict B, float *restrict C);
void gemm_ikj_blocked(int n, int bs, const float *A, const float *B, float *C);
void gemm_ikj_packed(int n, int bs, const float *restrict A, const float *restrict B, float *restrict C);
/* v5/v6: register-blocked (6 x 16 micro-kernel); kc = depth of a k slice (KC).
 * No v4: it was v3 + restrict, and v3 now has restrict itself. */
void gemm_micro(int n, int kc, const float *A, const float *B, float *C);
void gemm_micro_avx2(int n, int kc, const float *A, const float *B, float *C);

/* p1-p3: v1 and v2 with one OpenMP loop. Schedule from OMP_SCHEDULE, threads from OMP_NUM_THREADS. */
void gemm_ikj_omp(int n, const float *restrict A, const float *restrict B, float *restrict C);
void gemm_blocked_ii_omp(int n, int bs, const float *A, const float *B, float *C);
void gemm_blocked_i_omp(int n, int bs, const float *A, const float *B, float *C);
/* p4: v5 (micro-kernel) with the pragma on jr */
void gemm_micro_jr_omp(int n, int kc, const float *A, const float *B, float *C);
/* p5: p4 + parallel packing, threads started once */
void gemm_micro_pack_omp(int n, int kc, const float *A, const float *B, float *C);
/* p6: p5 + shorter pieces of work for mixed P- and E-cores */
void gemm_micro_pieces_omp(int n, int kc, const float *A, const float *B, float *C);
/* p7: experiment, p6 with a fixed split by core speed instead of dynamic scheduling */
void gemm_micro_weighted_omp(int n, int kc, const float *A, const float *B, float *C);

/* reference, src/ref/openblas.c */
void gemm_openblas(int n, const float *A, const float *B, float *C);

#endif
