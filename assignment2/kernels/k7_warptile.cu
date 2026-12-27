// Kernel 7: warp tiling on top of kernel 6 (Lecture 9, Boehm's kernel 10). The BM x BN tile is split into WM x WN
// warp tiles, one for each warp. A warp tile is covered in WMITER x WNITER steps by sub-tiles of WSUBM x WSUBN; inside
// a sub-tile each of the warp's 32 threads owns a TM x TN patch, so each thread owns WMITER x WNITER patches.
// Sizes: -DBM -DBN -DBK -DWM -DWN -DWNITER -DTM -DTN; a2.py only sends sizes where every sub-tile is exactly 32
// patches and TN, BK, BM and BN are multiples of 4 (TM need not be).
// Launch (fixed by a2.py): grid (N/BN, M/BM), block (32 * (BM/WM) * (BN/WN)).
// Before you write it: Problem 5.
#define NT (32 * (BM / WM) * (BN / WN))
#define WMITER ((WM * WN) / (32 * TM * TN * WNITER))
#define WSUBM (WM / WMITER)
#define WSUBN (WN / WNITER)
extern "C" __global__ void __launch_bounds__(NT) sgemm(const float* A, const float* B, float* C, int M, int N, int K) {
    __shared__ __align__(16) float As[BK * BM];   // A's chunk turned on its side: A[m][k] at k * BM + m
    __shared__ __align__(16) float Bs[BK * BN];   // B's chunk, row after row: B[k][n] at k * BN + n
    const int tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    const int wrow = (warp / (BN / WN)) * WM;     // warp tiles numbered across, then down
    const int wcol = (warp % (BN / WN)) * WN;
    const int lrow = (lane / (WSUBN / TN)) * TM;  // inside a sub-tile, lanes numbered across, then down, by patch
    const int lcol = (lane % (WSUBN / TN)) * TN;
    A += blockIdx.y * BM * K;
    B += blockIdx.x * BN;
    C += blockIdx.y * BM * N + blockIdx.x * BN;

    // acc[wm * TM + i][wn * TN + j]: row wrow + wm * WSUBM + lrow + i, column wcol + wn * WSUBN + lcol + j of the tile
    float acc[WMITER * TM][WNITER * TN] = {{0.0f}};
    float a[WMITER * TM], b[WNITER * TN];
    for (int k0 = 0; k0 < K; k0 += BK) {
#pragma unroll
        for (int i = tid; i < BM * BK / 4; i += NT) {
            int r = i / (BK / 4), c = (i % (BK / 4)) * 4;
            float4 v = *reinterpret_cast<const float4*>(&A[r * K + k0 + c]);
            As[(c + 0) * BM + r] = v.x;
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
            for (int wm = 0; wm < WMITER; ++wm) {
                const float* src = &As[k * BM + wrow + wm * WSUBM + lrow];
#if TM % 4 == 0
#pragma unroll
                for (int i = 0; i < TM; i += 4) {
                    float4 v = *reinterpret_cast<const float4*>(src + i);
                    a[wm * TM + i] = v.x; a[wm * TM + i + 1] = v.y; a[wm * TM + i + 2] = v.z; a[wm * TM + i + 3] = v.w;
                }
#else
#pragma unroll
                for (int i = 0; i < TM; ++i) a[wm * TM + i] = src[i];
#endif
            }
#pragma unroll
            for (int wn = 0; wn < WNITER; ++wn) {
#pragma unroll
                for (int j = 0; j < TN; j += 4) {
                    float4 v = *reinterpret_cast<const float4*>(&Bs[k * BN + wcol + wn * WSUBN + lcol + j]);
                    b[wn * TN + j] = v.x; b[wn * TN + j + 1] = v.y; b[wn * TN + j + 2] = v.z; b[wn * TN + j + 3] = v.w;
                }
            }
#pragma unroll
            for (int i = 0; i < WMITER * TM; ++i)
#pragma unroll
                for (int j = 0; j < WNITER * TN; ++j)
                    acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
#pragma unroll
    for (int wm = 0; wm < WMITER; ++wm)
#pragma unroll
        for (int i = 0; i < TM; ++i)
#pragma unroll
            for (int wn = 0; wn < WNITER; ++wn)
#pragma unroll
                for (int j = 0; j < TN; j += 4) {
                    int r = wrow + wm * WSUBM + lrow + i, c = wcol + wn * WSUBN + lcol + j;
                    *reinterpret_cast<float4*>(&C[r * N + c]) =
                        make_float4(acc[wm * TM + i][wn * TN + j], acc[wm * TM + i][wn * TN + j + 1],
                                    acc[wm * TM + i][wn * TN + j + 2], acc[wm * TM + i][wn * TN + j + 3]);
                }
}
