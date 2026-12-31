/* Reference: OpenBLAS sgemm, C = C + A*B (beta = 1), same contract as the kernels.
 * The thread count comes from the caller (the harness sets 1 for single-core runs).
 * GEMM_BLAS_PIN=1 ties each OpenBLAS thread to one CPU, as OMP_PROC_BIND does for our kernels;
 * by default OpenBLAS lets the operating system move its threads. */
#define _GNU_SOURCE
#include <cblas.h>
#include <sched.h>
#include <stdlib.h>
#include "../kernels/kernels.h"

/* Worker threads are 0..T-2; the calling thread does the remaining share. */
static void pin_threads(void)
{
    static int done = 0;
    int workers = openblas_get_num_threads() - 1;
    if (done || workers < 1 || !getenv("GEMM_BLAS_PIN"))
        return;
    done = 1;
    cpu_set_t all, one;
    openblas_getaffinity(0, sizeof all, &all); /* the CPUs given by taskset */
    int id = -1;                               /* -1 = the calling thread */
    for (int cpu = 0; cpu < CPU_SETSIZE && id < workers; cpu++) {
        if (!CPU_ISSET(cpu, &all))
            continue;
        CPU_ZERO(&one);
        CPU_SET(cpu, &one);
        if (id < 0)
            sched_setaffinity(0, sizeof one, &one);
        else
            openblas_setaffinity(id, sizeof one, &one);
        id++;
    }
}

void gemm_openblas(int n, const float *A, const float *B, float *C)
{
    pin_threads();
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, n, n, n, 1.0f, A, n, B, n, 1.0f, C, n);
}
