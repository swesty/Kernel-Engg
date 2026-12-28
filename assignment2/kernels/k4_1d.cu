// Kernel 4: 1D tiling (Lecture 7). A block computes a BM x BN tile of C with BM * BN / TM threads; each thread owns TM
// elements of one column of the tile. The sizes arrive as -D flags: -DBM=64 -DBN=64 -DBK=8 -DTM=8, for example.
// Launch (fixed by a2.py): grid (N/BN, M/BM), block (BM * BN / TM). M % BM == N % BN == K % BK == 0.
// Before you write it: Problem 2.
#define NT (BM * BN / TM)            // threads in a block
extern "C" __global__ void __launch_bounds__(NT) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[BM * BK];                 // A's chunk, row after row: A[m][k] at m * BK + k
    __shared__ float Bs[BK * BN];                 // B's chunk, row after row: B[k][n] at k * BN + n
    const int tid = threadIdx.x;
    const int tcol = tid % BN;                    // thread t owns column t mod BN of the tile
    const int trow = (tid / BN) * TM;             // and rows (t / BN) * TM to + TM - 1
    A += blockIdx.y * BM * K;                     // the block's rows of A
    B += blockIdx.x * BN;                         // the block's columns of B
    C += blockIdx.y * BM * N + blockIdx.x * BN;   // the block's tile of C

    float acc[TM] = {0.0f};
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
            float b = Bs[k * BN + tcol];          // one value of B, reused for TM sums
#pragma unroll
            for (int i = 0; i < TM; ++i)
                acc[i] += As[(trow + i) * BK + k] * b;
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
        C[(trow + i) * N + tcol] = acc[i];
}
