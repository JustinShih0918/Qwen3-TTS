// SPDX-License-Identifier: Apache-2.0
// BF16-weight batch-1 GEMV with the same structure as quant_lab/cp_gemv.cu (one warp per output row, each lane
// reads 8 adjacent weights + 8 activations per iteration, FP32 accumulate, warp-shuffle reduction, 4 rows / block).
// Only the weight format differs (8 x BF16 = one uint4 instead of 8 x int8 / 8 x int4), so comparing it with the
// cuBLAS BF16 baseline isolates the effect of the custom kernel, and comparing it with W8/W4 isolates the bytes.
extern "C" __global__ void gemv16(const uint4* __restrict__ x,
                                 const uint4* __restrict__ w,
                                 unsigned short* __restrict__ y, int rows) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    float acc = 0.f;
    #pragma unroll
    for (int i = 0; i < K / 8; i += 32) {
        uint4 q = w[(size_t)row * (K / 8) + i + lane];
        uint4 v = x[i + lane];
        unsigned int a[] = {v.x, v.y, v.z, v.w};
        unsigned int b[] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc += __uint_as_float(a[j] << 16) * __uint_as_float(b[j] << 16);
            acc += __uint_as_float(a[j] & 0xffff0000u) * __uint_as_float(b[j] & 0xffff0000u);
        }
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, d);
    if (lane == 0) {
        unsigned short out;
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(acc));
        y[row] = out;
    }
}
