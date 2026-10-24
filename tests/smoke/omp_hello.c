/* Smoke test: OpenMP runtime works and reports thread placement. */
#define _GNU_SOURCE
#include <omp.h>
#include <sched.h>
#include <stdio.h>

int main(void)
{
    printf("OpenMP spec %d, max threads %d\n", _OPENMP, omp_get_max_threads());
#pragma omp parallel
    {
#pragma omp critical
        printf("  thread %2d/%d on cpu %2d\n", omp_get_thread_num(),
               omp_get_num_threads(), sched_getcpu());
    }
    return 0;
}
