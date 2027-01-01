/* Time one kernel at one size and print one CSV line:
 *     kernel,n,block,reps,seconds,gflops,error,cpus
 * usage: gemm <ijk|ikj|ikj_blocked|ikj_packed|micro|micro_avx2|openblas
 *              |ikj_omp|blocked_ii_omp|blocked_i_omp|micro_jr_omp|micro_pack_omp|micro_pieces_omp|micro_weighted_omp> <n> [block=256] [check=1]
 * One process = one trial; scripts/run/bench.sh repeats it.
 * GEMM_ENERGY=1: time at least 2 s and also print the CPU package's energy to stderr (energy.sh). */
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>

#include "../kernels/kernels.h"

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* CPU time used so far by all threads of this process */
static double cpu_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

/* Energy used so far by the whole CPU package, in joules (NAN if not readable) */
static double joules(void)
{
    double uj = NAN;
    FILE *f = fopen("/sys/class/powercap/intel-rapl:0/energy_uj", "r");
    if (f) {
        if (fscanf(f, "%lf", &uj) != 1)
            uj = NAN;
        fclose(f);
    }
    return uj * 1e-6;
}

static void run(const char *kernel, int n, int bs, const float *A, const float *B, float *C)
{
    if (strcmp(kernel, "ijk") == 0)
        gemm_ijk(n, A, B, C);
    else if (strcmp(kernel, "ikj") == 0)
        gemm_ikj(n, A, B, C);
    else if (strcmp(kernel, "ikj_blocked") == 0)
        gemm_ikj_blocked(n, bs, A, B, C);
    else if (strcmp(kernel, "ikj_packed") == 0)
        gemm_ikj_packed(n, bs, A, B, C);
    else if (strcmp(kernel, "micro") == 0)
        gemm_micro(n, bs, A, B, C);
    else if (strcmp(kernel, "micro_avx2") == 0)
        gemm_micro_avx2(n, bs, A, B, C);
    else if (strcmp(kernel, "ikj_omp") == 0)
        gemm_ikj_omp(n, A, B, C);
    else if (strcmp(kernel, "blocked_ii_omp") == 0)
        gemm_blocked_ii_omp(n, bs, A, B, C);
    else if (strcmp(kernel, "blocked_i_omp") == 0)
        gemm_blocked_i_omp(n, bs, A, B, C);
    else if (strcmp(kernel, "micro_jr_omp") == 0)
        gemm_micro_jr_omp(n, bs, A, B, C);
    else if (strcmp(kernel, "micro_pack_omp") == 0)
        gemm_micro_pack_omp(n, bs, A, B, C);
    else if (strcmp(kernel, "micro_pieces_omp") == 0)
        gemm_micro_pieces_omp(n, bs, A, B, C);
    else if (strcmp(kernel, "micro_weighted_omp") == 0)
        gemm_micro_weighted_omp(n, bs, A, B, C);
    else
        gemm_openblas(n, A, B, C);
}

/* max |C - exact| / max |exact|, where "exact" is A*B computed in double,
 * one row at a time. Shared by the threads because it is slow; it only runs with check=1,
 * and the scripts never use the times of those runs. */
static double rel_error(int n, const float *A, const float *B, const float *C)
{
    double err = 0, biggest = 0;
#pragma omp parallel for schedule(dynamic) reduction(max : err, biggest)
    for (int i = 0; i < n; i++) {
        double *row = malloc(n * sizeof(double));
        for (int j = 0; j < n; j++)
            row[j] = 0;
        for (int k = 0; k < n; k++)
            for (int j = 0; j < n; j++)
                row[j] += (double)A[i * n + k] * B[k * n + j];
        for (int j = 0; j < n; j++) {
            err = fmax(err, fabs(C[i * n + j] - row[j]));
            biggest = fmax(biggest, fabs(row[j]));
        }
        free(row);
    }
    return err / biggest;
}

/* 64-byte aligned so rows start on a cache line (size must be a multiple of 64).
 * With GEMM_BIG_PAGES set, each matrix starts on its own 2 MB page (scripts/run/pages.sh). */
static float *matrix(size_t bytes)
{
    if (getenv("GEMM_BIG_PAGES") == NULL)
        return aligned_alloc(64, bytes);
    size_t big = 2 * 1024 * 1024;
    bytes = (bytes + big - 1) / big * big;
    float *p = aligned_alloc(big, bytes);
    madvise(p, bytes, MADV_HUGEPAGE);
    return p;
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s <ijk|ikj|ikj_blocked|ikj_packed|micro|micro_avx2|openblas"
                "|ikj_omp|blocked_ii_omp|blocked_i_omp|micro_jr_omp|micro_pack_omp|micro_pieces_omp|micro_weighted_omp> <n> [block=256] [check=1]\n",
                argv[0]);
        return 1;
    }
    const char *kernel = argv[1];
    int n = atoi(argv[2]);
    int bs = argc > 3 ? atoi(argv[3]) : 256;
    int check = argc > 4 ? atoi(argv[4]) : 1;
    int blocked = strcmp(kernel, "ikj_blocked") == 0 || strcmp(kernel, "ikj_packed") == 0
                  || strcmp(kernel, "blocked_ii_omp") == 0 || strcmp(kernel, "blocked_i_omp") == 0
                  || strcmp(kernel, "micro") == 0 || strcmp(kernel, "micro_jr_omp") == 0
                  || strcmp(kernel, "micro_pack_omp") == 0 || strcmp(kernel, "micro_pieces_omp") == 0
                  || strcmp(kernel, "micro_weighted_omp") == 0
                  || strcmp(kernel, "micro_avx2") == 0; /* block = KC for micro* */
    if (!blocked && strcmp(kernel, "ijk") != 0 && strcmp(kernel, "ikj") != 0
        && strcmp(kernel, "ikj_omp") != 0
        && strcmp(kernel, "openblas") != 0) {
        fprintf(stderr, "unknown kernel '%s'\n", kernel);
        return 1;
    }

    size_t bytes = ((size_t)n * n * sizeof(float) + 63) / 64 * 64;
    float *A = matrix(bytes);
    float *B = matrix(bytes);
    float *C = matrix(bytes);

    /* Fixed seed: identical inputs in every run. Writing every element also
     * makes the OS map all pages now, not during the timed run. */
    srand(1);
    for (int i = 0; i < n * n; i++) {
        A[i] = 2.0f * rand() / RAND_MAX - 1.0f;
        B[i] = 2.0f * rand() / RAND_MAX - 1.0f;
    }

    /* Warm-up: untimed, loads caches/TLB; its result is the one we check */
    memset(C, 0, bytes);
    double t0 = now();
    run(kernel, n, bs, A, B, C);
    double t_warm = now() - t0;
    double err = check ? rel_error(n, A, B, C) : NAN;

    /* Very short runs are repeated so the timed part lasts >= 50 ms */
    int energy = getenv("GEMM_ENERGY") != NULL;
    double least = energy ? 2.0 : 0.05;
    int reps = t_warm < least ? (int)(least / t_warm) + 1 : 1;

    memset(C, 0, bytes);
    double c0 = cpu_now(), j0 = energy ? joules() : 0;
    t0 = now();
    for (int r = 0; r < reps; r++)
        run(kernel, n, bs, A, B, C);
    double t = (now() - t0) / reps;
    if (energy)
        fprintf(stderr, "%.3f\n", joules() - j0);
    /* CPUs busy on average during the timed part: ~1 serial, up to the thread count in
     * parallel. Threads that spin while waiting count as busy, sleeping ones don't. */
    double cpus = (cpu_now() - c0) / (t * reps);

    printf("%s,%d,%d,%d,%.6g,%.3f,%.3g,%.2f\n", kernel, n, blocked ? bs : 0, reps, t,
           2.0 * n * n * n / t * 1e-9, err, cpus);

    free(A);
    free(B);
    free(C);
    /* float rounding error grows with n; more than n * epsilon means a bug */
    return check && !(err <= n * FLT_EPSILON) ? 3 : 0;
}
