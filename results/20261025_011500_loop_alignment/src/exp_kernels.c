/* Experiment-only variants (not part of src/): isolate v2's runtime overlap check. */
#include "kernels.h"

static int min(int a, int b) { return a < b ? a : b; }

/* v2 exactly, plus ivdep: GCC may assume C and B don't overlap, so no runtime check */
void gemm_ikj_blocked_ivdep(int n, int bs, const float *A, const float *B, float *C)
{
    for (int ii = 0; ii < n; ii += bs)
        for (int kk = 0; kk < n; kk += bs)
            for (int jj = 0; jj < n; jj += bs)
                for (int i = ii; i < min(ii + bs, n); i++)
                    for (int k = kk; k < min(kk + bs, n); k++) {
                        float a = A[i * n + k];
#pragma GCC ivdep
                        for (int j = jj; j < min(jj + bs, n); j++)
                            C[i * n + j] += a * B[k * n + j];
                    }
}

/* v3's loop shape (kb, jb, tile-relative indices) but B read in place: v3 minus the packing */
void gemm_ikj_tile_ivdep(int n, int bs, const float *A, const float *B, float *C)
{
    for (int ii = 0; ii < n; ii += bs)
        for (int kk = 0; kk < n; kk += bs)
            for (int jj = 0; jj < n; jj += bs) {
                int kb = min(bs, n - kk);
                int jb = min(bs, n - jj);
                const float *Bt = B + kk * n + jj; /* top-left of the tile, rows n apart */
                for (int i = ii; i < min(ii + bs, n); i++)
                    for (int k = 0; k < kb; k++) {
                        float a = A[i * n + kk + k];
#pragma GCC ivdep
                        for (int j = 0; j < jb; j++)
                            C[i * n + jj + j] += a * Bt[k * n + j];
                    }
            }
}
