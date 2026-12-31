/* Times micro_tiles.c: median of 60 calls. Prints GFLOP/s and the largest relative error of the first call. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define ROWS 168
#define COLS 2048
#define KC 256
#define CALLS 60
void micro_tiles(const void *A, void *Ap, const void *Bp, void *C);

static int cmp(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(void)
{
    float *Ap = aligned_alloc(64, ROWS * KC * sizeof(float));
    float *Bp = aligned_alloc(64, COLS * KC * sizeof(float));
    float *C = aligned_alloc(64, ROWS * COLS * sizeof(float));
    srand(1);
    for (int i = 0; i < ROWS * KC; i++) Ap[i] = 2.0f * rand() / RAND_MAX - 1;
    for (int i = 0; i < COLS * KC; i++) Bp[i] = 2.0f * rand() / RAND_MAX - 1;
    memset(C, 0, ROWS * COLS * sizeof(float));

    micro_tiles(NULL, Ap, Bp, C); /* warm-up, checked */
    double err = 0, big = 0;
    for (int i = 0; i < ROWS; i++)
        for (int j = 0; j < COLS; j++) {
            double sum = 0;
            for (int k = 0; k < KC; k++)
                sum += (double)Ap[(i / 6 * KC + k) * 6 + i % 6] * Bp[(j / 16 * KC + k) * 16 + j % 16];
            err = fmax(err, fabs(C[i * COLS + j] - sum));
            big = fmax(big, fabs(sum));
        }

    double t[CALLS];
    for (int c = 0; c < CALLS; c++) {
        struct timespec a, b;
        clock_gettime(CLOCK_MONOTONIC, &a);
        micro_tiles(NULL, Ap, Bp, C);
        clock_gettime(CLOCK_MONOTONIC, &b);
        t[c] = b.tv_sec - a.tv_sec + (b.tv_nsec - a.tv_nsec) * 1e-9;
    }
    qsort(t, CALLS, sizeof *t, cmp);
    printf("%.1f,%.2g\n", 2.0 * ROWS * COLS * KC / t[CALLS / 2] * 1e-9, err / big);
    return err / big < 1e-5 ? 0 : 1;
}
