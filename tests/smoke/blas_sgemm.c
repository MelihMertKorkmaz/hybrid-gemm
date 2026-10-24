/* Smoke test: link OpenBLAS and check cblas_sgemm on a tiny known product. */
#include <cblas.h>
#include <math.h>
#include <stdio.h>

int main(void)
{
    /* A (2x3) * B (3x2) = C (2x2), row-major */
    float A[] = {1, 2, 3, 4, 5, 6};
    float B[] = {7, 8, 9, 10, 11, 12};
    float C[4] = {0};
    const float expect[] = {58, 64, 139, 154};

    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, 2, 2, 3,
                1.0f, A, 3, B, 2, 0.0f, C, 2);

    int ok = 1;
    for (int i = 0; i < 4; i++)
        ok &= fabsf(C[i] - expect[i]) < 1e-5f;
    printf("cblas_sgemm: [%g %g; %g %g] -> %s\n", C[0], C[1], C[2], C[3],
           ok ? "OK" : "FAIL");
    printf("OpenBLAS config: %s\n", openblas_get_config());
    return ok ? 0 : 1;
}
