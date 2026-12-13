// SPDX-License-Identifier: Apache-2.0
// NVRTC specializes K. One warp owns one output row. Each lane reads 8
// adjacent weights and the corresponding BF16 activations per iteration.
// W8 uses one scale per row. W4 groups split the row, so each lane
// scales its local partial sum before the warp reduction.
#if GROUP
using Pack = unsigned int;
#else
using Pack = int2;
#endif
extern "C" __global__ void cp_gemv(const uint4* __restrict__ x,
                                  const Pack* __restrict__ w,
                                  const float* __restrict__ scale,
                                  unsigned short* __restrict__ y, int rows) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    float acc = 0.f;
    #pragma unroll
    for (int i = 0; i < K / 8; i += 32) {
        Pack q = load_weight(w + row * (K / 8) + i + lane);
        uint4 v = x[i + lane];
#if GROUP
        float partial = 0.f;
        float s = load_scale(scale + row * (K / GROUP) + (i + lane) / (GROUP / 8));
#endif
        // Each BF16 is the high 16 bits of a float.
        unsigned int a[] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float lo = __uint_as_float(a[j] << 16);
            float hi = __uint_as_float(a[j] & 0xffff0000u);
#if GROUP
            // Lift 0..15 into the FP32 mantissa at 2^23, then remove the bias.
            float l = __uint_as_float(0x4b000000u | ((q >> (8*j)) & 15u)) - 8388616.f;
            float h = __uint_as_float(0x4b000000u | ((q >> (8*j+4)) & 15u)) - 8388616.f;
            partial += lo * l;
            partial += hi * h;
#else
            int packed = j < 2 ? q.x : q.y;
            int shift = (j & 1) * 16;
            acc += lo * float((signed char)(packed >> shift));
            acc += hi * float((signed char)(packed >> (shift + 8)));
#endif
        }
#if GROUP
        acc += partial * s;
#endif
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1)
        acc += __shfl_down_sync(0xffffffff, acc, d);
    if (lane == 0) {
        unsigned short out;
#if !GROUP
        acc *= scale[row];
#endif
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(acc));
        y[row] = out;
    }
}
