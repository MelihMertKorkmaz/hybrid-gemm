void ikj(int n, const float (*restrict A)[n], const float (*restrict B)[n], float (*restrict C)[n])
{
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            float a = A[i][k];
            for (int j = 0; j < n; j++)
                C[i][j] += a * B[k][j];
        }
}
