/* What stops GCC from parallelizing the micro-kernel's jr loop? A reduced v5 with fixed sizes and no
 * partial tiles, where each suspect can be removed alone (scripts/run/autopar_micro.sh):
 *   -DNO_TILE    no temporary tile c[6][16]: every k step updates C directly
 *   -DSCALARS    the tile as 96 separate float variables instead of an array
 *   -DSPLIT_IDX  C[ir][r][jr][j] instead of C[ir*6 + r][jr*16 + j]; same memory layout
 *   -DPRAGMA     split the jr loop with OpenMP
 *   -DPACK       pack A into the shared buffer Ap first, as v5 does */
#define NI 28  /* tiles down: 28 x 6 = 168 rows */
#define NJ 128 /* tiles across: 128 x 16 = 2048 columns */
#define KC 256

#ifdef SPLIT_IDX
typedef float Crow[6][NJ][16];
#define CC(ir, r, jr, j) C[ir][r][jr][j]
#else
typedef float Crow[NJ * 16];
#define CC(ir, r, jr, j) C[(ir) * 6 + (r)][(jr) * 16 + (j)]
#endif

#ifdef SCALARS /* x(r, j) for every place in the tile */
#define ROW(x, r) x(r, 0) x(r, 1) x(r, 2) x(r, 3) x(r, 4) x(r, 5) x(r, 6) x(r, 7) x(r, 8) x(r, 9) \
                  x(r, 10) x(r, 11) x(r, 12) x(r, 13) x(r, 14) x(r, 15)
#define TILE(x) ROW(x, 0) ROW(x, 1) ROW(x, 2) ROW(x, 3) ROW(x, 4) ROW(x, 5)
#define DECLARE(r, j) float c##r##_##j = 0;
#define ADD(r, j) c##r##_##j += Ap[ir][k][r] * Bp[jr][k][j];
#define STORE(r, j) CC(ir, r, jr, j) += c##r##_##j;
#endif

void micro_tiles(const float (*restrict A)[6][KC], float (*restrict Ap)[KC][6],
                 const float (*restrict Bp)[KC][16], Crow *restrict C)
{
#ifdef PACK
    for (int ir = 0; ir < NI; ir++)
        for (int k = 0; k < KC; k++)
            for (int r = 0; r < 6; r++)
                Ap[ir][k][r] = A[ir][r][k];
#else
    (void)A;
#endif
#ifdef PRAGMA
#pragma omp parallel for
#endif
    for (int jr = 0; jr < NJ; jr++) /* thin columns: the loop we want in parallel */
        for (int ir = 0; ir < NI; ir++) {
#ifdef NO_TILE
            for (int k = 0; k < KC; k++)
                for (int r = 0; r < 6; r++)
#pragma omp simd
                    for (int j = 0; j < 16; j++)
                        CC(ir, r, jr, j) += Ap[ir][k][r] * Bp[jr][k][j];
#elif defined SCALARS
            TILE(DECLARE)
            for (int k = 0; k < KC; k++) {
                TILE(ADD)
            }
            TILE(STORE)
#else
            float c[6][16] = {{0}};
            for (int k = 0; k < KC; k++)
                for (int r = 0; r < 6; r++)
#pragma omp simd /* as in v5 */
                    for (int j = 0; j < 16; j++)
                        c[r][j] += Ap[ir][k][r] * Bp[jr][k][j];
            for (int r = 0; r < 6; r++)
                for (int j = 0; j < 16; j++)
                    CC(ir, r, jr, j) += c[r][j];
#endif
        }
}
