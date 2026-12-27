// Kernel 6: kernel 5 with 16-byte moves (Lecture 9): float4 loads from global memory, A's chunk stored in shared
// memory turned on its side so that a thread's TM values of A sit side by side, and float4 reads from shared memory.
// Sizes: -DBM -DBN -DBK -DTM -DTN; a2.py only sends sizes where TM, TN, BK, BM and BN are multiples of 4.
// Launch (fixed by a2.py): grid (N/BN, M/BM), block ((BM/TM) * (BN/TN)).
// Before you write it: Problem 4.
#define NT ((BM / TM) * (BN / TN))
extern "C" __global__ void __launch_bounds__(NT) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float As[BK * BM];   // A's chunk turned on its side: A[m][k] at k * BM + m
    __shared__ __align__(16) float Bs[BK * BN];   // B's chunk, row after row: B[k][n] at k * BN + n
    const int tid = threadIdx.x;
    const int trow = (tid / (BN / TN)) * TM;
    const int tcol = (tid % (BN / TN)) * TN;
    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    float acc[TM][TN] = {{0.0f}};
    float a[TM], b[TN];
    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = tid; i < BM * BK / 4; i += NT) {        // thread i: row i / (BK/4), columns (i mod (BK/4)) * 4 to +3
            int r = i / (BK / 4), c = (i % (BK / 4)) * 4;
            float4 v = *reinterpret_cast<const float4*>(&A[r * K + k0 + c]);
            As[(c + 0) * BM + r] = v.x;                       // stored one by one down a column of the turned chunk
            As[(c + 1) * BM + r] = v.y;
            As[(c + 2) * BM + r] = v.z;
            As[(c + 3) * BM + r] = v.w;
        }
#pragma unroll
        for (int i = tid; i < BK * BN / 4; i += NT) {
            int r = i / (BN / 4), c = (i % (BN / 4)) * 4;
            *reinterpret_cast<float4*>(&Bs[r * BN + c]) = *reinterpret_cast<const float4*>(&B[(k0 + r) * N + c]);
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < BK; ++k) {
#pragma unroll
            for (int i = 0; i < TM; i += 4) {                 // the thread's TM values of A sit side by side
                float4 v = *reinterpret_cast<const float4*>(&As[k * BM + trow + i]);
                a[i] = v.x; a[i + 1] = v.y; a[i + 2] = v.z; a[i + 3] = v.w;
            }
#pragma unroll
            for (int j = 0; j < TN; j += 4) {
                float4 v = *reinterpret_cast<const float4*>(&Bs[k * BN + tcol + j]);
                b[j] = v.x; b[j + 1] = v.y; b[j + 2] = v.z; b[j + 3] = v.w;
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; j += 4)
            *reinterpret_cast<float4*>(&C[(trow + i) * N + tcol + j]) =
                make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
}
