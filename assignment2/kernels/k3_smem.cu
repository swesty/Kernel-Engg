// Kernel 3: 32 x 32 chunks of A and B in shared memory; one element of C for each thread (Lecture 7).
// Launch (fixed by a2.py): grid (N/32, M/32), block (32, 32). M, N and K are multiples of 32.
// Before you write it: Problem 1(c).
extern "C" __global__ void __launch_bounds__(1024) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ float As[32][32];                  // A's chunk: rows of the block, 32 columns of K
    __shared__ float Bs[32][32];                  // B's chunk: 32 rows of K, columns of the block
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * 32 + ty;
    int col = blockIdx.x * 32 + tx;
    float sum = 0.0f;
    for (int k0 = 0; k0 < K; k0 += 32) {
        As[ty][tx] = A[row * K + k0 + tx];        // a warp reads 32 neighbours of one row of A
        Bs[ty][tx] = B[(k0 + ty) * N + col];      // and 32 neighbours of one row of B
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 32; ++k)
            sum += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[row * N + col] = sum;
}
