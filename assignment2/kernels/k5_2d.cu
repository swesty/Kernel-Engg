// Kernel 5: 2D tiling (Lecture 9). Each thread owns a TM x TN patch of the BM x BN tile and builds it from outer
// products: TM values of A's chunk and TN values of B's chunk into registers at each step k.
// Sizes: -DBM -DBN -DBK -DTM -DTN. Launch (fixed by a2.py): grid (N/BN, M/BM), block ((BM/TM) * (BN/TN)).
// Before you write it: Problem 3.
#define NT ((BM / TM) * (BN / TN))
extern "C" __global__ void __launch_bounds__(NT) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[BM * BK];                 // A's chunk, row after row: A[m][k] at m * BK + k
    __shared__ float Bs[BK * BN];                 // B's chunk, row after row: B[k][n] at k * BN + n
    const int tid = threadIdx.x;
    const int trow = (tid / (BN / TN)) * TM;      // thread t owns rows (t / (BN/TN)) * TM to + TM - 1
    const int tcol = (tid % (BN / TN)) * TN;      // and columns (t mod (BN/TN)) * TN to + TN - 1
    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float acc[TM][TN] = {{0.0f}};
    float a[TM], b[TN];
    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = tid; i < BM * BK; i += NT)
            As[i] = A[(i / BK) * K + k0 + i % BK];
#pragma unroll
        for (int i = tid; i < BK * BN; i += NT)
            Bs[i] = B[(k0 + i / BN) * N + i % BN];
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; ++i) a[i] = As[(trow + i) * BK + k];   // column k of A's chunk
#pragma unroll
            for (int j = 0; j < TN; ++j) b[j] = Bs[k * BN + tcol + j];     // row k of B's chunk
#pragma unroll
            for (int i = 0; i < TM; ++i)                                    // their outer product
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
            C[(trow + i) * N + tcol + j] = acc[i][j];
}
