// Feasibility spike (throwaway): CP decode GEMV chain on real shapes, random weights, CUDA Graph replay.
// Measures: graph-node floor, GEMV body variants (128-bit interleaved loads, register blocking over rows, split-K, block size),
// PDL (programmatic dependent launch) inside a captured graph, grid-barrier cost and a persistent (single-kernel) chain.
// Build: nvcc -O3 -std=c++17 -arch=sm_120 chain.cu -o chain   (also compiles with -arch=sm_89; PDL becomes a no-op there)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <functional>
#include <cuda_runtime.h>
#ifndef LOADONLY
#define LOADONLY 0
#endif

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1);} } while (0)
typedef unsigned short bf16_t;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ unsigned short f2bf(float f) { unsigned short o; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(f)); return o; }

__device__ __forceinline__ float dot8_w4(unsigned q, uint4 v) {
#if LOADONLY
    return __uint_as_float((q ^ v.x ^ v.y ^ v.z ^ v.w) & 0x3effffffu);   // keeps loads live, ~no ALU: bounds the dequant+FMA cost
#endif
    unsigned a[4] = {v.x, v.y, v.z, v.w}; float p = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float lo = __uint_as_float(a[j] << 16), hi = __uint_as_float(a[j] & 0xffff0000u);
        float l = __uint_as_float(0x4b000000u | ((q >> (8 * j)) & 15u)) - 8388616.f;
        float h = __uint_as_float(0x4b000000u | ((q >> (8 * j + 4)) & 15u)) - 8388616.f;
        p += lo * l; p += hi * h;
    }
    return p;
}
__device__ __forceinline__ float dot8_w8(int qx, int qy, uint4 v, float acc) {
#if LOADONLY
    return acc + __uint_as_float(((unsigned)qx ^ (unsigned)qy ^ v.x ^ v.y ^ v.z ^ v.w) & 0x3effffffu);
#endif
    unsigned a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float lo = __uint_as_float(a[j] << 16), hi = __uint_as_float(a[j] & 0xffff0000u);
        int packed = j < 2 ? qx : qy; int shift = (j & 1) * 16;
        acc += lo * float((signed char)(packed >> shift));
        acc += hi * float((signed char)(packed >> (shift + 8)));
    }
    return acc;
}

// ------------------------------------------------------------------------------------------------ baseline (= cp_gemv_p PRO=0)
template <int K, int BITS>
__global__ void __launch_bounds__(128) gemv_base(const uint4* __restrict__ x, const void* __restrict__ wv, const float* __restrict__ scale,
                                                  bf16_t* __restrict__ y, int rows) {
    __shared__ uint4 hs[K / 8];
    const int t = threadIdx.x;
    for (int i = t; i < K / 8; i += 128) hs[i] = x[i];
    __syncthreads();
    int row = (blockIdx.x * 128 + t) >> 5, lane = t & 31;
    if (row >= rows) return;
    float acc = 0.f;
    if constexpr (BITS == 4) {
        const unsigned* w = (const unsigned*)wv;
#pragma unroll
        for (int i = 0; i < K / 8; i += 32) {
            unsigned q = w[(size_t)row * (K / 8) + i + lane];
            float s = scale[row * (K / 64) + (i + lane) / 8];
            acc += dot8_w4(q, hs[i + lane]) * s;
        }
    } else {
        const int2* w = (const int2*)wv;
#pragma unroll
        for (int i = 0; i < K / 8; i += 32) {
            int2 q = w[(size_t)row * (K / 8) + i + lane];
            acc = dot8_w8(q.x, q.y, hs[i + lane], acc);
        }
    }
#pragma unroll
    for (int d = 16; d; d >>= 1) acc += __shfl_down_sync(0xffffffff, acc, d);
    if (lane == 0) { if (BITS == 8) acc *= scale[row]; y[row] = f2bf(acc); }
}

// ------------------------------------------------------------------------------------------------ vectorized / register-blocked / split-K
// Interleaved layout: row r, chunk (it, lane) = one uint4 at w[(r*ITS + it)*32 + lane].
//   W4: chunk holds original 32-bit words  lane + 32*(4*it + j), j = 0..3   (8 nibbles each)
//   W8: chunk holds original int2 units     lane + 32*(2*it + j), j = 0..1   (8 int8 each)
// so activation reads hs[lane + 32*m] stay conflict-free and every weight load is 128-bit and fully coalesced (512 B / warp).
template <int K, int BITS, int RPW, int S, int NW, bool PDL, bool EARLY>
__global__ void __launch_bounds__(NW * 32) gemv_v(const uint4* __restrict__ x, const uint4* __restrict__ w, const float* __restrict__ scale,
                                                 bf16_t* __restrict__ y, int rows) {
    constexpr int ITS = BITS == 4 ? K / 1024 : K / 512;
    static_assert(ITS % S == 0, "split must divide chunks");
    constexpr int IPS = ITS / S, RG = NW / S, NJ = BITS == 4 ? 4 : 2;
    __shared__ uint4 hs[K / 8];
    __shared__ float red[NW * RPW];
    const int t = threadIdx.x, lane = t & 31, wi = t >> 5, s = wi % S, rg = wi / S;
    const int row0 = (blockIdx.x * RG + rg) * RPW;
    uint4 q[RPW][IPS];
    float sc[RPW][IPS][NJ];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int row = min(row0 + r, rows - 1);
#pragma unroll
        for (int i = 0; i < IPS; ++i) {
            const int it = s * IPS + i;
            q[r][i] = w[((size_t)row * ITS + it) * 32 + lane];
            if constexpr (BITS == 4) {
#pragma unroll
                for (int j = 0; j < 4; ++j) sc[r][i][j] = scale[row * (K / 64) + (lane + 32 * (4 * it + j)) / 8];
            }
        }
    }
    if (PDL && EARLY) pdl_trigger();
    if (PDL) pdl_wait();
    for (int i = t; i < K / 8; i += NW * 32) hs[i] = x[i];
    __syncthreads();
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) acc[r] = 0.f;
#pragma unroll
    for (int i = 0; i < IPS; ++i) {
        const int it = s * IPS + i;
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const uint4 v = hs[lane + 32 * (NJ * it + j)];          // loaded once, reused for RPW rows (register blocking)
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint4 qq = q[r][i];
                if constexpr (BITS == 4) {
                    const unsigned word = j == 0 ? qq.x : j == 1 ? qq.y : j == 2 ? qq.z : qq.w;
                    acc[r] += dot8_w4(word, v) * sc[r][i][j];
                } else {
                    acc[r] = j == 0 ? dot8_w8(qq.x, qq.y, v, acc[r]) : dot8_w8(qq.z, qq.w, v, acc[r]);
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int d = 16; d; d >>= 1) acc[r] += __shfl_xor_sync(0xffffffff, acc[r], d);
    if constexpr (S == 1) {
        if (lane < RPW) {
            float a = acc[0];
#pragma unroll
            for (int r = 1; r < RPW; ++r) if (lane == r) a = acc[r];
            const int row = row0 + lane;
            if (row < rows) { if (BITS == 8) a *= scale[row]; y[row] = f2bf(a); }
        }
    } else {
        if (lane == 0) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) red[(rg * RPW + r) * S + s] = acc[r];
        }
        __syncthreads();
        if (s == 0 && lane < RPW) {
            float a = 0.f;
#pragma unroll
            for (int k = 0; k < S; ++k) a += red[(rg * RPW + lane) * S + k];
            const int row = row0 + lane;
            if (row < rows) { if (BITS == 8) a *= scale[row]; y[row] = f2bf(a); }
        }
    }
    if (PDL && !EARLY) pdl_trigger();
}

// ------------------------------------------------------------------------------------------------ floors
template <bool PDL>
__global__ void k_empty(int* p) { if (PDL) { pdl_trigger(); pdl_wait(); } if (p && threadIdx.x == 1000) *p = 1; }

__global__ void k_readall(const uint4* __restrict__ a, size_t n, unsigned* out) {
    unsigned acc = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = a[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x12345678u) out[0] = acc;
}

// ------------------------------------------------------------------------------------------------ persistent chain
struct Ph { const uint4* w; const float* sc; const uint4* x; bf16_t* y; int rows; int kind; };   // kind: 0 W4K1024 1 W4K2048 2 W4K3072 3 W8K1024
__device__ unsigned g_bar_count, g_bar_gen;

__device__ __forceinline__ void grid_sync(unsigned nblk) {
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned gen, old;
        __threadfence();
        asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(gen) : "l"(&g_bar_gen) : "memory");
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], 1;" : "=r"(old) : "l"(&g_bar_count) : "memory");
        if (old == nblk - 1) {
            asm volatile("st.relaxed.gpu.u32 [%0], %1;" :: "l"(&g_bar_count), "r"(0u) : "memory");
            asm volatile("st.release.gpu.u32 [%0], %1;" :: "l"(&g_bar_gen), "r"(gen + 1) : "memory");
        } else {
            unsigned cur;
            do { asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(cur) : "l"(&g_bar_gen) : "memory"); } while (cur == gen);
        }
        __threadfence();
    }
    __syncthreads();
}

template <int K, int BITS>
__device__ __forceinline__ void prefetch_row(const Ph& p, int row, uint4* pre, int lane) {
    constexpr int ITS = BITS == 4 ? K / 1024 : K / 512;
    if (row < p.rows) {
#pragma unroll
        for (int i = 0; i < ITS; ++i) pre[i] = __ldg(p.w + ((size_t)row * ITS + i) * 32 + lane);
    }
}

template <int K, int BITS>
__device__ __forceinline__ void run_phase(const Ph& p, uint4* hs, uint4* pre, int gw, int TW, int lane) {
    constexpr int ITS = BITS == 4 ? K / 1024 : K / 512, NJ = BITS == 4 ? 4 : 2;
    for (int i = threadIdx.x; i < K / 8; i += blockDim.x) hs[i] = __ldcg(p.x + i);      // L2-coherent: written by other SMs
    __syncthreads();
    bool first = true;
    for (int row = gw; row < p.rows; row += TW) {
        uint4 q[ITS];
#pragma unroll
        for (int i = 0; i < ITS; ++i) q[i] = first ? pre[i] : __ldg(p.w + ((size_t)row * ITS + i) * 32 + lane);
        first = false;
        float acc = 0.f;
#pragma unroll
        for (int i = 0; i < ITS; ++i)
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const uint4 v = hs[lane + 32 * (NJ * i + j)];
                if constexpr (BITS == 4) {
                    const unsigned word = j == 0 ? q[i].x : j == 1 ? q[i].y : j == 2 ? q[i].z : q[i].w;
                    acc += dot8_w4(word, v) * __ldg(p.sc + row * (K / 64) + (lane + 32 * (4 * i + j)) / 8);
                } else {
                    acc = j == 0 ? dot8_w8(q[i].x, q[i].y, v, acc) : dot8_w8(q[i].z, q[i].w, v, acc);
                }
            }
#pragma unroll
        for (int d = 16; d; d >>= 1) acc += __shfl_xor_sync(0xffffffff, acc, d);
        if (lane == 0) { if (BITS == 8) acc *= __ldg(p.sc + row); p.y[row] = f2bf(acc); }
    }
}

__device__ __forceinline__ void prefetch_any(const Ph& p, int gw, uint4* pre, int lane) {
    switch (p.kind) {
        case 0: prefetch_row<1024, 4>(p, gw, pre, lane); break;
        case 1: prefetch_row<2048, 4>(p, gw, pre, lane); break;
        case 2: prefetch_row<3072, 4>(p, gw, pre, lane); break;
        default: prefetch_row<1024, 8>(p, gw, pre, lane); break;
    }
}

template <bool PREFETCH, bool WORK>
__global__ void __launch_bounds__(256) k_persist(const Ph* __restrict__ phs, int nph) {
    __shared__ uint4 hs[3072 / 8];
    const int lane = threadIdx.x & 31, gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, TW = (gridDim.x * blockDim.x) >> 5;
    uint4 pre[3];
    if (WORK && PREFETCH) prefetch_any(phs[0], gw, pre, lane);
    for (int p = 0; p < nph; ++p) {
        if (p) grid_sync(gridDim.x);
        if (!WORK) continue;
        const Ph ph = phs[p];
        if (!PREFETCH) prefetch_any(ph, gw, pre, lane);
        switch (ph.kind) {
            case 0: run_phase<1024, 4>(ph, hs, pre, gw, TW, lane); break;
            case 1: run_phase<2048, 4>(ph, hs, pre, gw, TW, lane); break;
            case 2: run_phase<3072, 4>(ph, hs, pre, gw, TW, lane); break;
            default: run_phase<1024, 8>(ph, hs, pre, gw, TW, lane); break;
        }
        if (PREFETCH && p + 1 < nph) prefetch_any(phs[p + 1], gw, pre, lane);
    }
}


// ------------------------------------------------------------------------------------------------ persistent chain v2
// All rows of a warp issued at once (memory-level parallelism), next phase's weights+scales prefetched into registers
// before the barrier, contention-light barriers (fire-and-forget red.add + acquire polling; counters reset by a memset node).
__device__ unsigned g_cnt2[256];

template <int MODE>
__device__ __forceinline__ void grid_sync2(unsigned& epoch) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        const unsigned nblk = gridDim.x;
        unsigned cur;
        if (MODE == 0) {
            asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(g_cnt2) : "memory");
            epoch += nblk;
            do { asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(cur) : "l"(g_cnt2) : "memory"); } while ((int)(cur - epoch) < 0);
        } else {
            constexpr int NG = 8;
            const int g = blockIdx.x % NG; const unsigned gsz = (nblk - g + NG - 1) / NG;
            unsigned* gc = g_cnt2 + 32 + g * 16;
            epoch += 1;
            asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(gc) : "memory");
            if (blockIdx.x < NG) {
                do { asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(cur) : "l"(gc) : "memory"); } while ((int)(cur - epoch * gsz) < 0);
                asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(g_cnt2) : "memory");
            }
            do { asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(cur) : "l"(g_cnt2) : "memory"); } while ((int)(cur - epoch * NG) < 0);
        }
        __threadfence();
    }
    __syncthreads();
}

template <int K, int BITS, int RM>
__device__ __forceinline__ void prefetch2(const Ph& p, int gw, int TW, int lane, uint4* pre, float* psc) {
    constexpr int ITS = BITS == 4 ? K / 1024 : K / 512;
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        const int row = gw + r * TW;
        if (row < p.rows) {
#pragma unroll
            for (int i = 0; i < ITS; ++i) {
                pre[r * ITS + i] = __ldg(p.w + ((size_t)row * ITS + i) * 32 + lane);
                if constexpr (BITS == 4) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) psc[(r * ITS + i) * 4 + j] = __ldg(p.sc + row * (K / 64) + (lane + 32 * (4 * i + j)) / 8);
                }
            }
        }
    }
}

template <int K, int BITS, int RM>
__device__ __forceinline__ void run2(const Ph& p, uint4* hs, const uint4* pre, const float* psc, int gw, int TW, int lane) {
    constexpr int ITS = BITS == 4 ? K / 1024 : K / 512, NJ = BITS == 4 ? 4 : 2;
    for (int i = threadIdx.x; i < K / 8; i += blockDim.x) hs[i] = __ldcg(p.x + i);
    __syncthreads();
    float acc[RM];
#pragma unroll
    for (int r = 0; r < RM; ++r) acc[r] = 0.f;
#pragma unroll
    for (int i = 0; i < ITS; ++i)
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const uint4 v = hs[lane + 32 * (NJ * i + j)];
#pragma unroll
            for (int r = 0; r < RM; ++r) {
                const uint4 q = pre[r * ITS + i];
                if constexpr (BITS == 4) {
                    const unsigned word = j == 0 ? q.x : j == 1 ? q.y : j == 2 ? q.z : q.w;
                    acc[r] += dot8_w4(word, v) * psc[(r * ITS + i) * 4 + j];
                } else {
                    acc[r] = j == 0 ? dot8_w8(q.x, q.y, v, acc[r]) : dot8_w8(q.z, q.w, v, acc[r]);
                }
            }
        }
#pragma unroll
    for (int r = 0; r < RM; ++r) {
        float a = acc[r];
#pragma unroll
        for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(0xffffffff, a, d);
        const int row = gw + r * TW;
        if (lane == 0 && row < p.rows) { if (BITS == 8) a *= __ldg(p.sc + row); p.y[row] = f2bf(a); }
    }
}

__device__ __forceinline__ void prefetch2_any(const Ph& p, int gw, int TW, int lane, uint4* pre, float* psc) {
    switch (p.kind) {
        case 0: prefetch2<1024, 4, 6>(p, gw, TW, lane, pre, psc); break;
        case 1: prefetch2<2048, 4, 1>(p, gw, TW, lane, pre, psc); break;
        case 2: prefetch2<3072, 4, 1>(p, gw, TW, lane, pre, psc); break;
        default: prefetch2<1024, 8, 2>(p, gw, TW, lane, pre, psc); break;
    }
}

template <int MODE, bool WORK>
__global__ void __launch_bounds__(256) k_persist2(const Ph* __restrict__ phs, int nph) {
    __shared__ uint4 hs[3072 / 8];
    const int lane = threadIdx.x & 31, gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, TW = (gridDim.x * blockDim.x) >> 5;
    uint4 pre[6]; float psc[24];
    unsigned epoch = 0;
    if (WORK) prefetch2_any(phs[0], gw, TW, lane, pre, psc);
    for (int p = 0; p < nph; ++p) {
        if (p) grid_sync2<MODE>(epoch);
        if (!WORK) continue;
        const Ph ph = phs[p];
        switch (ph.kind) {
            case 0: run2<1024, 4, 6>(ph, hs, pre, psc, gw, TW, lane); break;
            case 1: run2<2048, 4, 1>(ph, hs, pre, psc, gw, TW, lane); break;
            case 2: run2<3072, 4, 1>(ph, hs, pre, psc, gw, TW, lane); break;
            default: run2<1024, 8, 2>(ph, hs, pre, psc, gw, TW, lane); break;
        }
        if (p + 1 < nph) prefetch2_any(phs[p + 1], gw, TW, lane, pre, psc);
    }
}

// split-phase barrier: arrive (fence + red.add) ... issue next-phase prefetch ... wait (acquire polling). The fence in arrive
// would otherwise also wait for the prefetch loads, serialising prefetch latency with the barrier.
template <int MODE>
__device__ __forceinline__ void arrive2(unsigned& epoch) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        unsigned* c = MODE == 0 ? g_cnt2 : g_cnt2 + 32 + (blockIdx.x % 8) * 16;
        asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(c) : "memory");
    }
    epoch += MODE == 0 ? gridDim.x : 1;
}
template <int MODE>
__device__ __forceinline__ void wait2(unsigned epoch) {
    if (threadIdx.x == 0) {
        unsigned cur;
        if (MODE == 1) {
            constexpr int NG = 8;
            const int g = blockIdx.x % NG; const unsigned gsz = (gridDim.x - g + NG - 1) / NG;
            if (blockIdx.x < NG) {
                unsigned* gc = g_cnt2 + 32 + g * 16;
                do { asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(cur) : "l"(gc) : "memory"); } while ((int)(cur - epoch * gsz) < 0);
                asm volatile("red.release.gpu.global.add.u32 [%0], 1;" :: "l"(g_cnt2) : "memory");
            }
            epoch *= NG;
        }
        do { asm volatile("ld.acquire.gpu.u32 %0, [%1];" : "=r"(cur) : "l"(g_cnt2) : "memory"); } while ((int)(cur - epoch) < 0);
    }
    __syncthreads();
}

template <int MODE, bool WORK>
__global__ void __launch_bounds__(256) k_persist3(const Ph* __restrict__ phs, int nph) {
    __shared__ uint4 hs[3072 / 8];
    const int lane = threadIdx.x & 31, gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, TW = (gridDim.x * blockDim.x) >> 5;
    uint4 pre[6]; float psc[24];
    unsigned epoch = 0;
    if (WORK) prefetch2_any(phs[0], gw, TW, lane, pre, psc);
    for (int p = 0; p < nph; ++p) {
        if (p) wait2<MODE>(epoch);
        if (WORK) {
            const Ph ph = phs[p];
            switch (ph.kind) {
                case 0: run2<1024, 4, 6>(ph, hs, pre, psc, gw, TW, lane); break;
                case 1: run2<2048, 4, 1>(ph, hs, pre, psc, gw, TW, lane); break;
                case 2: run2<3072, 4, 1>(ph, hs, pre, psc, gw, TW, lane); break;
                default: run2<1024, 8, 2>(ph, hs, pre, psc, gw, TW, lane); break;
            }
        }
        if (p + 1 < nph) {
            arrive2<MODE>(epoch);
            if (WORK) prefetch2_any(phs[p + 1], gw, TW, lane, pre, psc);
        }
    }
}

// ================================================================================================= host
struct Mat { int rows, K, bits; uint4* w; float* sc; };
static cudaStream_t g_stream;

static float time_graph(const std::function<void()>& body, int reps = 40) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(g_stream, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(ge, g_stream));
    CK(cudaStreamSynchronize(g_stream));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    std::vector<float> ts;
    for (int r = 0; r < 5; ++r) {
        CK(cudaEventRecord(a, g_stream));
        for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(ge, g_stream));
        CK(cudaEventRecord(b, g_stream)); CK(cudaEventSynchronize(b));
        float ms; CK(cudaEventElapsedTime(&ms, a, b)); ts.push_back(ms * 1000.f / reps);
    }
    std::sort(ts.begin(), ts.end());
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    return ts[ts.size() / 2];   // us per graph replay (median of 5 batches)
}

template <typename... Args>
static void launch(void (*k)(Args...), int grid, int block, bool pdl, bool coop, Args... args) {
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(grid); cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = 0; cfg.stream = g_stream;
    cudaLaunchAttribute at[2]; int n = 0;
    if (pdl) { at[n].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[n].val.programmaticStreamSerializationAllowed = 1; ++n; }
    if (coop) { at[n].id = cudaLaunchAttributeCooperative; at[n].val.cooperative = 1; ++n; }
    cfg.attrs = at; cfg.numAttrs = n;
    CK(cudaLaunchKernelEx(&cfg, k, args...));
}

// dispatch tables -------------------------------------------------------------------------------
typedef void (*GemvFn)(const uint4*, const uint4*, const float*, bf16_t*, int);
struct Variant { const char* name; int rpw, s, nw; bool pdl, early, base; };

template <int K, int BITS, int RPW, int S, int NW, bool PDL, bool EARLY>
static GemvFn pick_v() { return (GemvFn)gemv_v<K, BITS, RPW, S, NW, PDL, EARLY>; }

template <int K, int BITS>
static GemvFn pick(const Variant& v) {
#define C(R, SS, N, P, E) if (v.rpw == R && v.s == SS && v.nw == N && v.pdl == P && v.early == E) return pick_v<K, BITS, R, SS, N, P, E>();
    C(1, 1, 4, false, false) C(2, 1, 4, false, false) C(4, 1, 4, false, false) C(1, 1, 8, false, false) C(2, 1, 8, false, false)
    C(1, 1, 2, false, false)
    C(1, 1, 4, true, false) C(2, 1, 4, true, false) C(1, 1, 4, true, true) C(2, 1, 4, true, true) C(2, 1, 8, true, true) C(1, 1, 8, true, true)
    if constexpr ((BITS == 4 ? K / 1024 : K / 512) % 2 == 0) { C(1, 2, 4, false, false) C(1, 2, 8, false, false) C(1, 2, 4, true, true) C(2, 2, 8, true, true) C(1, 2, 8, true, true) }
    if constexpr ((BITS == 4 ? K / 1024 : K / 512) % 3 == 0) { C(1, 3, 6, false, false) C(1, 3, 6, true, true) }
#undef C
    return nullptr;
}

// best legal split for a variant that asks for split-K: S = requested if it divides chunks else 1
static GemvFn get_fn(const Mat& m, Variant v, int* grid, int* block) {
    const int its = m.bits == 4 ? m.K / 1024 : m.K / 512;
    if (v.s > 1 && its % v.s) { v.s = its % 3 == 0 ? 3 : (its % 2 == 0 ? 2 : 1); if (v.s == 3) v.nw = 6; }
    GemvFn f = nullptr;
    if (m.bits == 4 && m.K == 1024) f = pick<1024, 4>(v);
    else if (m.bits == 4 && m.K == 2048) f = pick<2048, 4>(v);
    else if (m.bits == 4 && m.K == 3072) f = pick<3072, 4>(v);
    else if (m.bits == 8 && m.K == 1024) f = pick<1024, 8>(v);
    else if (m.bits == 8 && m.K == 2048) f = pick<2048, 8>(v);
    else if (m.bits == 8 && m.K == 3072) f = pick<3072, 8>(v);
    if (!f) { printf("no instance %s for K=%d bits=%d s=%d\n", v.name, m.K, m.bits, v.s); exit(1); }
    const int rows_per_block = (v.nw / v.s) * v.rpw;
    *grid = (m.rows + rows_per_block - 1) / rows_per_block; *block = v.nw * 32;
    return f;
}

static void launch_gemv(const Mat& m, const Variant& v, const uint4* x, bf16_t* y) {
    if (v.base) {
        const int grid = (m.rows + 3) / 4;
        if (m.bits == 4 && m.K == 1024) gemv_base<1024, 4><<<grid, 128, 0, g_stream>>>(x, m.w, m.sc, y, m.rows);
        else if (m.bits == 4 && m.K == 2048) gemv_base<2048, 4><<<grid, 128, 0, g_stream>>>(x, m.w, m.sc, y, m.rows);
        else if (m.bits == 4 && m.K == 3072) gemv_base<3072, 4><<<grid, 128, 0, g_stream>>>(x, m.w, m.sc, y, m.rows);
        else if (m.bits == 8 && m.K == 1024) gemv_base<1024, 8><<<grid, 128, 0, g_stream>>>(x, m.w, m.sc, y, m.rows);
        else if (m.bits == 8 && m.K == 2048) gemv_base<2048, 8><<<grid, 128, 0, g_stream>>>(x, m.w, m.sc, y, m.rows);
        else gemv_base<3072, 8><<<grid, 128, 0, g_stream>>>(x, m.w, m.sc, y, m.rows);
        CK(cudaGetLastError());
        return;
    }
    int grid, block; GemvFn f = get_fn(m, v, &grid, &block);
    launch(f, grid, block, v.pdl, false, x, (const uint4*)m.w, (const float*)m.sc, y, m.rows);
}

static Mat make_mat(int rows, int K, int bits) {
    Mat m{rows, K, bits, nullptr, nullptr};
    size_t wb = (size_t)rows * K * bits / 8, sb = bits == 4 ? (size_t)rows * (K / 64) * 4 : (size_t)rows * 4;
    CK(cudaMalloc(&m.w, wb)); CK(cudaMalloc(&m.sc, sb));
    std::vector<unsigned> hw(wb / 4); for (auto& u : hw) u = (unsigned)rand() * 2654435761u;
    CK(cudaMemcpy(m.w, hw.data(), wb, cudaMemcpyHostToDevice));
    std::vector<float> hs(sb / 4, 1e-3f); CK(cudaMemcpy(m.sc, hs.data(), sb, cudaMemcpyHostToDevice));
    return m;
}

int main(int argc, char** argv) {
    const bool only_gemv = argc > 1 && !strcmp(argv[1], "gemv");
    int dev = 0; CK(cudaSetDevice(dev));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, dev));
    printf("device %s sm_%d%d SMs=%d L2=%d MB\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize >> 20);
    CK(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking));
    const bool pdl_ok = prop.major >= 9;
    srand(1);
    // CP stack: 5 layers x (qkv 4096x1024, o 1024x2048, gu 6144x1024, down 1024x3072) W4 g64; 14 heads 2048x1024 W8
    std::vector<Mat> layer[5]; std::vector<Mat> heads;
    for (int l = 0; l < 5; ++l) layer[l] = {make_mat(4096, 1024, 4), make_mat(1024, 2048, 4), make_mat(6144, 1024, 4), make_mat(1024, 3072, 4)};
    for (int h = 0; h < 14; ++h) heads.push_back(make_mat(2048, 1024, 8));
    // Talker W8 layer shapes (for the DRAM-streaming case): 28 distinct layers
    std::vector<Mat> tl;
    for (int l = 0; l < 28; ++l) { tl.push_back(make_mat(4096, 1024, 8)); tl.push_back(make_mat(1024, 2048, 8)); tl.push_back(make_mat(6144, 1024, 8)); tl.push_back(make_mat(1024, 3072, 8)); }
    uint4 *xa, *xb; CK(cudaMalloc(&xa, 6144 * 2)); CK(cudaMalloc(&xb, 6144 * 2)); CK(cudaMemset(xa, 0, 6144 * 2)); CK(cudaMemset(xb, 0, 6144 * 2));
    const int STEPS = 14;

    auto cp_chain = [&](const Variant& v) {
        // dependency chain: every GEMV reads the previous GEMV's output buffer (ping-pong)
        uint4* in = xa; uint4* out = xb;
        for (int s = 0; s < STEPS; ++s) {
            for (int l = 0; l < 5; ++l) for (auto& m : layer[l]) { launch_gemv(m, v, in, (bf16_t*)out); std::swap(in, out); }
            launch_gemv(heads[s], v, in, (bf16_t*)out); std::swap(in, out);
        }
    };
    auto talker_chain = [&](const Variant& v) {
        uint4* in = xa; uint4* out = xb;
        for (auto& m : tl) { launch_gemv(m, v, in, (bf16_t*)out); std::swap(in, out); }
    };
    const int NG = STEPS * 21;

    // ---- floors
    int* dummy; CK(cudaMalloc(&dummy, 4));
    {
        float t0 = time_graph([&] { for (int i = 0; i < NG; ++i) k_empty<false><<<256, 128, 0, g_stream>>>(dummy); });
        printf("floor  empty kernel x%d (grid 256)           : %8.1f us  -> %.2f us/node\n", NG, t0, t0 / NG);
        if (pdl_ok) {
            float t1 = time_graph([&] { for (int i = 0; i < NG; ++i) launch(k_empty<true>, 256, 128, true, false, dummy); });
            printf("floor  empty kernel x%d + PDL                : %8.1f us  -> %.2f us/node\n", NG, t1, t1 / NG);
        }
        float t2 = time_graph([&] { for (int i = 0; i < NG; ++i) k_empty<false><<<1024, 128, 0, g_stream>>>(dummy); });
        printf("floor  empty kernel x%d (grid 1024)          : %8.1f us  -> %.2f us/node\n", NG, t2, t2 / NG);
        // bytes streamed by one CP step (stack + one head) and by the 14-step chain if read once each
        size_t stack_b = 0; for (int l = 0; l < 5; ++l) for (auto& m : layer[l]) stack_b += (size_t)m.rows * m.K / 2;
        printf("CP stack W4 bytes %.1f MB, head W8 %.1f MB\n", stack_b / 1e6, 2048.0 * 1024 / 1e6);
        unsigned* o; CK(cudaMalloc(&o, 4));
        for (int l = 0; l < 5; ++l) {
            // L2-warm read bandwidth of one layer (reread in a loop of 14 graph nodes)
        }
        float tr = time_graph([&] { for (int s = 0; s < STEPS; ++s) for (int l = 0; l < 5; ++l) for (auto& m : layer[l])
                                        k_readall<<<prop.multiProcessorCount * 8, 256, 0, g_stream>>>(m.w, (size_t)m.rows * m.K / 2 / 16, o); });
        printf("floor  readall per-matrix x%d (stack only)    : %8.1f us  -> %.1f GB/s eff\n", STEPS * 20, tr, STEPS * stack_b / tr / 1e3);
    }

    // ---- GEMV variants on the CP chain and the Talker chain
    std::vector<Variant> vs = {
        {"base(cp_gemv_p)", 1, 1, 4, false, false, true},
        {"v128 r1 nw4", 1, 1, 4, false, false, false},
        {"v128 r1 nw2", 1, 1, 2, false, false, false},
        {"v128 r1 nw8", 1, 1, 8, false, false, false},
        {"v128 r2 nw4", 2, 1, 4, false, false, false},
        {"v128 r4 nw4", 4, 1, 4, false, false, false},
        {"v128 r2 nw8", 2, 1, 8, false, false, false},
        {"v128 r1 splitK nw4", 1, 2, 4, false, false, false},
        {"v128 r1 splitK nw8", 1, 2, 8, false, false, false},
    };
    if (pdl_ok) {
        vs.push_back({"PDL v128 r1 nw4 trig-end", 1, 1, 4, true, false, false});
        vs.push_back({"PDL v128 r1 nw4 trig-early", 1, 1, 4, true, true, false});
        vs.push_back({"PDL v128 r2 nw4 trig-early", 2, 1, 4, true, true, false});
        vs.push_back({"PDL v128 r2 nw8 trig-early", 2, 1, 8, true, true, false});
        vs.push_back({"PDL v128 r1 nw8 trig-early", 1, 1, 8, true, true, false});
        vs.push_back({"PDL v128 r1 splitK nw4 early", 1, 2, 4, true, true, false});
        vs.push_back({"PDL v128 r1 splitK nw8 early", 1, 2, 8, true, true, false});
    }
    printf("\n%-32s %12s %10s %12s %10s\n", "variant", "CP chain us", "us/GEMV", "Talker us", "us/GEMV");
    float base_cp = 0, base_t = 0;
    for (auto& v : vs) {
        float tc = time_graph([&] { cp_chain(v); });
        float tt = time_graph([&] { talker_chain(v); }, 20);
        if (v.base) { base_cp = tc; base_t = tt; }
        printf("%-32s %12.1f %10.2f %12.1f %10.2f   (%+.1f%% / %+.1f%%)\n", v.name, tc, tc / NG, tt, tt / tl.size(),
               100.f * (tc - base_cp) / base_cp, 100.f * (tt - base_t) / base_t);
    }

    if (only_gemv) return 0;
    // ---- persistent single kernel over the same CP chain
    std::vector<Ph> hph;
    {
        uint4* in = xa; uint4* out = xb;
        for (int s = 0; s < STEPS; ++s) {
            for (int l = 0; l < 5; ++l) for (auto& m : layer[l]) {
                hph.push_back({m.w, m.sc, in, (bf16_t*)out, m.rows, m.K == 1024 ? 0 : m.K == 2048 ? 1 : 2}); std::swap(in, out);
            }
            hph.push_back({heads[s].w, heads[s].sc, in, (bf16_t*)out, heads[s].rows, 3}); std::swap(in, out);
        }
    }
    Ph* dph; CK(cudaMalloc(&dph, hph.size() * sizeof(Ph))); CK(cudaMemcpy(dph, hph.data(), hph.size() * sizeof(Ph), cudaMemcpyHostToDevice));
    int occ = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_persist<true, true>, 256, 0));
    printf("\npersistent kernel: %zu phases, max %d blocks/SM of 256 threads\n", hph.size(), occ);
    for (int bps : {2}) {
        if (bps > occ) break;
        const int grid = prop.multiProcessorCount * bps;
        float tb = time_graph([&] { launch(k_persist<false, false>, grid, 256, false, true, (const Ph*)dph, (int)hph.size()); });
        float tn = time_graph([&] { launch(k_persist<false, true>, grid, 256, false, true, (const Ph*)dph, (int)hph.size()); });
        float tp = time_graph([&] { launch(k_persist<true, true>, grid, 256, false, true, (const Ph*)dph, (int)hph.size()); });
        printf("grid %3d (%d/SM): barriers only %7.1f us (%.2f us/barrier) | work no-prefetch %7.1f us | work+prefetch %7.1f us (%.2f us/phase, %+.1f%% vs base chain)\n",
               grid, bps, tb, tb / (hph.size() - 1), tn, tp, tp / hph.size(), 100.f * (tp - base_cp) / base_cp);
    }

    {
        unsigned* cnt; CK(cudaGetSymbolAddress((void**)&cnt, g_cnt2));
        int occ2 = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ2, k_persist2<0, true>, 256, 0));
        printf("persistent v2 (all rows in flight, reg prefetch incl. scales, red.add barriers): max %d blocks/SM\n", occ2);
        for (int bps : {2, 3, 4}) {
            if (bps > occ2) break;
            const int grid = prop.multiProcessorCount * bps;
            for (int mode = 0; mode < 2; ++mode) {
                auto kb = mode ? k_persist2<1, false> : k_persist2<0, false>;
                auto kw = mode ? k_persist2<1, true> : k_persist2<0, true>;
                auto kb3 = mode ? k_persist3<1, false> : k_persist3<0, false>;
                auto kw3 = mode ? k_persist3<1, true> : k_persist3<0, true>;
                float tb = time_graph([&] { CK(cudaMemsetAsync(cnt, 0, 1024, g_stream)); launch(kb, grid, 256, false, true, (const Ph*)dph, (int)hph.size()); });
                float tw = time_graph([&] { CK(cudaMemsetAsync(cnt, 0, 1024, g_stream)); launch(kw, grid, 256, false, true, (const Ph*)dph, (int)hph.size()); });
                printf("grid %3d (%d/SM) barrier=%s: barriers only %7.1f us (%.2f us/barrier) | work %7.1f us (%.2f us/phase, %+.1f%% vs base chain)\n",
                       grid, bps, mode ? "hier8" : "flat ", tb, tb / (hph.size() - 1), tw, tw / hph.size(), 100.f * (tw - base_cp) / base_cp);
                float tb3 = time_graph([&] { CK(cudaMemsetAsync(cnt, 0, 1024, g_stream)); launch(kb3, grid, 256, false, true, (const Ph*)dph, (int)hph.size()); });
                float tw3 = time_graph([&] { CK(cudaMemsetAsync(cnt, 0, 1024, g_stream)); launch(kw3, grid, 256, false, true, (const Ph*)dph, (int)hph.size()); });
                printf("   split-phase arrive/prefetch/wait  : barriers only %7.1f us (%.2f us/barrier) | work %7.1f us (%.2f us/phase, %+.1f%% vs base chain)\n",
                       tb3, tb3 / (hph.size() - 1), tw3, tw3 / hph.size(), 100.f * (tw3 - base_cp) / base_cp);
            }
        }
    }
    CK(cudaDeviceSynchronize());
    printf("done\n");
    return 0;
}
