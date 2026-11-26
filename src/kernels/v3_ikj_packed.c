/* v3: blocked i-k-j with B packed. Same loops as v2, but each bs x bs tile of B
 * is first copied into one contiguous buffer, so the tile's rows are no longer
 * n floats apart in memory. */
#include <stdlib.h>
#include "kernels.h"

static int min(int a, int b) { return a < b ? a : b; }

void gemm_ikj_packed(int n, int bs, const float *restrict A, const float *restrict B, float *restrict C)
{
    /* room for one full tile, rounded up to whole 64-byte cache lines */
    size_t bytes = ((size_t)bs * bs * sizeof(float) + 63) / 64 * 64;
    float *Bp = aligned_alloc(64, bytes);

    for (int ii = 0; ii < n; ii += bs)
        for (int kk = 0; kk < n; kk += bs)
            for (int jj = 0; jj < n; jj += bs) {
                int kb = min(bs, n - kk); /* tile height (smaller at the edge) */
                int jb = min(bs, n - jj); /* tile width */

                /* pack: tile row k goes to Bp[k*jb ...], right after row k-1 */
                for (int k = 0; k < kb; k++)
                    for (int j = 0; j < jb; j++)
                        Bp[k * jb + j] = B[(kk + k) * n + jj + j];

                /* same tile multiply as v2, reading B from the packed copy */
                for (int i = ii; i < min(ii + bs, n); i++)
                    for (int k = 0; k < kb; k++) {
                        float a = A[i * n + kk + k];
                        for (int j = 0; j < jb; j++)
                            C[i * n + jj + j] += a * Bp[k * jb + j];
                    }
            }

    free(Bp);
}
