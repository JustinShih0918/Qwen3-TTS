// P6 microbenchmark: W4 g64 GEMV at M = 1 with CUDA cores (FMA, = kopt kv_gemv PRO0) vs Tensor Cores (mma.sync m16n8k16 bf16).
// Real CP stack shapes (5 layers x qkv 4096x1024, o 1024x2048, gu 6144x1024, down 1024x3072), random weights, chain of
// 14 steps x 20 GEMVs in one CUDA Graph, optionally with PDL. Also checks both kernels against a double-precision host reference.
// Build: nvcc -O3 -std=c++17 -arch=sm_120 tc.cu -o tc   (sm_89: also compiles; PDL is a no-op there)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <functional>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)
typedef unsigned short bf16_t;

__device__ __forceinline__ void pdl_wait() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}
__device__ __forceinline__ unsigned short f2bf(float f) { unsigned short o; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(f)); return o; }

// ---------------------------------------------------------------- FMA (copy of kv_gemv PRO=0, NW=8, SK=1, GROUP=64)
template <int K, bool PDL>
__global__ void __launch_bounds__(256) fma_gemv(const uint4* __restrict__ x, const uint4* __restrict__ w, const float* __restrict__ scale,
                                                bf16_t* __restrict__ y, int rows) {
    constexpr int ITS = K / 8 / 32 / 4, UPC = 4;
    __shared__ uint4 hs[K / 8];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, row = blockIdx.x * 8 + warp;
    uint4 qv[ITS]; float sv[ITS * UPC];
    const uint4* wr = w + (size_t)row * ITS * 32 + lane;
    #pragma unroll
    for (int c = 0; c < ITS; ++c) qv[c] = wr[c * 32];
    #pragma unroll
    for (int c = 0; c < ITS; ++c)
        #pragma unroll
        for (int u = 0; u < UPC; ++u) sv[c * UPC + u] = scale[row * (K / 64) + (32 * (UPC * c + u) + lane) / 8];
    if (PDL) { pdl_trigger(); pdl_wait(); }
    for (int i = t; i < K / 8; i += 256) hs[i] = x[i];
    __syncthreads();
    float acc = 0.f;
    #pragma unroll
    for (int c = 0; c < ITS; ++c) {
        unsigned qa[4] = {qv[c].x, qv[c].y, qv[c].z, qv[c].w};
        #pragma unroll
        for (int u = 0; u < UPC; ++u) {
            const int unit = 32 * (UPC * c + u) + lane;
            uint4 v = hs[unit];
            unsigned a[] = {v.x, v.y, v.z, v.w};
            float partial = 0.f; unsigned q = qa[u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float lo = __uint_as_float(a[j] << 16), hi = __uint_as_float(a[j] & 0xffff0000u);
                partial += lo * (__uint_as_float(0x4b000000u | ((q >> (8 * j)) & 15u)) - 8388616.f);
                partial += hi * (__uint_as_float(0x4b000000u | ((q >> (8 * j + 4)) & 15u)) - 8388616.f);
            }
            acc += partial * sv[c * UPC + u];
        }
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) acc += __shfl_down_sync(0xffffffff, acc, d);
    if (lane == 0 && row < rows) y[row] = f2bf(acc);
}

// ---------------------------------------------------------------- Tensor Core: one warp = 16-row tile x (K / KS) slice.
// Fragment layout (host-packed): tile T, k-step s (16 k), lane l -> one 32-bit word; nibble r (bits 4r..4r+3) and nibble 4+r
// (bits 16+4r..) are the two bf16 of A register r of m16n8k16:  r0 = A[g][c..c+1], r1 = A[g+8][c..c+1], r2 = A[g][c+8..c+9],
// r3 = A[g+8][c+8..c+9]  (g = l/4, c = 2*(l%4)). 4 consecutive k-steps (= one 64-wide scale group) form one uint4:
// w[(T * (K/64) + grp) * 32 + l]. Dequant: (word >> 4r) & 0x000F000F | 0x43004300 = bf16x2(128+n), minus bf16x2(136) = n - 8 (exact).
// B = activation column 0 (lanes 0..3 hold it, the other 7 columns are zero); C column 0 lives in lanes with l%4 == 0.
template <int K, int KS, bool PDL>
__global__ void __launch_bounds__(256) tc_gemv(const uint4* __restrict__ x, const uint4* __restrict__ w, const float* __restrict__ scale,
                                               bf16_t* __restrict__ y, int rows) {
    constexpr int NT = 8 / KS, NG = K / 64, GPW = NG / KS;          // tiles per block, groups per row, groups per warp
    __shared__ uint4 hs[K / 8];
    __shared__ float part[8][16];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2;
    const int tile = blockIdx.x * NT + warp / KS, g0 = (warp % KS) * GPW;
    uint4 qv[GPW]; float s0[GPW], s1[GPW];
    #pragma unroll
    for (int i = 0; i < GPW; ++i) {
        qv[i] = w[((size_t)tile * NG + g0 + i) * 32 + lane];
        s0[i] = scale[(tile * 16 + g) * NG + g0 + i]; s1[i] = scale[(tile * 16 + g + 8) * NG + g0 + i];
    }
    if (PDL) { pdl_trigger(); pdl_wait(); }
    for (int i = t; i < K / 8; i += 256) hs[i] = x[i];
    __syncthreads();
    const unsigned* h32 = reinterpret_cast<const unsigned*>(hs);
    float acc0 = 0.f, acc1 = 0.f;
    #pragma unroll
    for (int i = 0; i < GPW; ++i) {
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        unsigned qa[4] = {qv[i].x, qv[i].y, qv[i].z, qv[i].w};
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int ks = (g0 + i) * 4 + kk;
            unsigned a[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                unsigned v = ((qa[kk] >> (4 * r)) & 0x000F000Fu) | 0x43004300u;
                asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(a[r]) : "r"(v), "r"(0x3F803F80u), "r"(0xC308C308u));   // (128+n)*1 - 136, sm_80+
            }
            unsigned b0 = lane < 4 ? h32[ks * 8 + lane] : 0u, b1 = lane < 4 ? h32[ks * 8 + 4 + lane] : 0u;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
        }
        acc0 += c0 * s0[i]; acc1 += c2 * s1[i];
    }
    if ((lane & 3) == 0) { part[warp][g] = acc0; part[warp][g + 8] = acc1; }
    __syncthreads();
    if (t < NT * 16) {
        const int tl = t >> 4, r = t & 15;
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < KS; ++k) s += part[tl * KS + k][r];
        const int row = (blockIdx.x * NT + tl) * 16 + r;
        if (row < rows) y[row] = f2bf(s);
    }
}

// ================================================================ host
static cudaStream_t g_stream;
struct Mat { int rows, K; uint4 *wf, *wt; float* sc; std::vector<unsigned char> nib; std::vector<float> hsc; };

static float time_graph(const std::function<void()>& body, int reps = 40) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(g_stream, cudaStreamCaptureModeGlobal)); body(); CK(cudaStreamEndCapture(g_stream, &g));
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
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
    return ts[2];
}

template <typename... A>
static void launch(void (*k)(A...), int grid, bool pdl, A... args) {
    cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3(grid); cfg.blockDim = dim3(256); cfg.stream = g_stream;
    cudaLaunchAttribute at; at.id = cudaLaunchAttributeProgrammaticStreamSerialization; at.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &at; cfg.numAttrs = pdl ? 1 : 0;
    CK(cudaLaunchKernelEx(&cfg, k, args...));
}

static Mat make_mat(int rows, int K) {
    Mat m; m.rows = rows; m.K = K; m.nib.resize((size_t)rows * K); m.hsc.resize((size_t)rows * (K / 64));
    for (auto& n : m.nib) n = rand() & 15;
    for (auto& s : m.hsc) s = 1e-3f * (0.5f + (rand() & 1023) / 1024.f);
    // FMA interleaved layout: word u of a row = weights 8u..8u+7 (byte b: lo nibble 2b, hi 2b+1); chunk (it, lane) = words 32*(4it+j)+lane
    const int W = K / 8, ITS = K / 1024;
    std::vector<unsigned> f((size_t)rows * W);
    for (int r = 0; r < rows; ++r)
        for (int it = 0; it < ITS; ++it)
            for (int l = 0; l < 32; ++l)
                for (int j = 0; j < 4; ++j) {
                    int u = 32 * (4 * it + j) + l; unsigned word = 0;
                    for (int e = 0; e < 8; ++e) word |= (unsigned)m.nib[(size_t)r * K + 8 * u + e] << (4 * e);
                    f[(((size_t)r * ITS + it) * 32 + l) * 4 + j] = word;
                }
    // Tensor Core fragment layout
    const int NG = K / 64; std::vector<unsigned> tc((size_t)rows * W);
    for (int T = 0; T < rows / 16; ++T)
        for (int grp = 0; grp < NG; ++grp)
            for (int l = 0; l < 32; ++l)
                for (int kk = 0; kk < 4; ++kk) {
                    const int g = l >> 2, c = 2 * (l & 3), k0 = (grp * 4 + kk) * 16; unsigned word = 0;
                    const int rr[4] = {g, g + 8, g, g + 8}, cc[4] = {c, c, c + 8, c + 8};
                    for (int r = 0; r < 4; ++r) {
                        unsigned e0 = m.nib[(size_t)(T * 16 + rr[r]) * K + k0 + cc[r]], e1 = m.nib[(size_t)(T * 16 + rr[r]) * K + k0 + cc[r] + 1];
                        word |= e0 << (4 * r); word |= e1 << (16 + 4 * r);
                    }
                    tc[(((size_t)T * NG + grp) * 32 + l) * 4 + kk] = word;
                }
    CK(cudaMalloc(&m.wf, f.size() * 4)); CK(cudaMemcpy(m.wf, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&m.wt, tc.size() * 4)); CK(cudaMemcpy(m.wt, tc.data(), tc.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&m.sc, m.hsc.size() * 4)); CK(cudaMemcpy(m.sc, m.hsc.data(), m.hsc.size() * 4, cudaMemcpyHostToDevice));
    return m;
}

enum Kind { FMA, TC1, TC2, TC4, TC8 };
static const char* kname[] = {"FMA (kv_gemv, 8 rows/block)", "TC  K-split 1 (8 tiles/block)", "TC  K-split 2", "TC  K-split 4", "TC  K-split 8 (1 tile/block)"};

template <int K>
static void run_k(Kind kd, const Mat& m, const uint4* x, bf16_t* y, bool pdl) {
    switch (kd) {
        case FMA: pdl ? launch(fma_gemv<K, true>, m.rows / 8, true, x, (const uint4*)m.wf, (const float*)m.sc, y, m.rows)
                      : launch(fma_gemv<K, false>, m.rows / 8, false, x, (const uint4*)m.wf, (const float*)m.sc, y, m.rows); break;
#define T(KS) pdl ? launch(tc_gemv<K, KS, true>, m.rows / 16 / (8 / KS), true, x, (const uint4*)m.wt, (const float*)m.sc, y, m.rows) \
                  : launch(tc_gemv<K, KS, false>, m.rows / 16 / (8 / KS), false, x, (const uint4*)m.wt, (const float*)m.sc, y, m.rows)
        case TC1: T(1); break;
        case TC2: T(2); break;
        case TC4: T(4); break;
        case TC8: T(8); break;
#undef T
    }
}
static void run(Kind kd, const Mat& m, const uint4* x, bf16_t* y, bool pdl) {
    if (m.K == 1024) run_k<1024>(kd, m, x, y, pdl); else if (m.K == 2048) run_k<2048>(kd, m, x, y, pdl); else run_k<3072>(kd, m, x, y, pdl);
}

int main() {
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("device %s sm_%d%d SMs=%d\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    const bool pdl_ok = prop.major >= 9;
    CK(cudaStreamCreateWithFlags(&g_stream, cudaStreamNonBlocking));
    srand(1);
    std::vector<Mat> L[5];
    for (int i = 0; i < 5; ++i) { L[i].push_back(make_mat(4096, 1024)); L[i].push_back(make_mat(1024, 2048)); L[i].push_back(make_mat(6144, 1024)); L[i].push_back(make_mat(1024, 3072)); }
    // activation: bf16 in [-1, 1]
    std::vector<bf16_t> hx(6144); std::vector<float> fx(6144);
    for (int i = 0; i < 6144; ++i) { float v = (rand() & 2047) / 1024.f - 1.f; __nv_bfloat16 b = __float2bfloat16(v); hx[i] = *(bf16_t*)&b; fx[i] = __bfloat162float(b); }
    uint4* x; bf16_t* y; CK(cudaMalloc(&x, 6144 * 2)); CK(cudaMalloc(&y, 6144 * 2)); CK(cudaMemcpy(x, hx.data(), 6144 * 2, cudaMemcpyHostToDevice));
    // correctness vs double reference (layer 0, all four shapes)
    printf("correctness vs fp64 reference (cosine, max |err| / max |ref|):\n");
    for (int mi = 0; mi < 4; ++mi) {
        const Mat& m = L[0][mi];
        std::vector<double> ref(m.rows);
        for (int r = 0; r < m.rows; ++r) {
            double s = 0;
            for (int k = 0; k < m.K; ++k) s += (double)((int)m.nib[(size_t)r * m.K + k] - 8) * m.hsc[(size_t)r * (m.K / 64) + k / 64] * fx[k];
            ref[r] = s;
        }
        for (Kind kd : {FMA, TC1, TC8}) {
            run(kd, m, x, y, false); CK(cudaDeviceSynchronize());
            std::vector<bf16_t> hy(m.rows); CK(cudaMemcpy(hy.data(), y, m.rows * 2, cudaMemcpyDeviceToHost));
            double dot = 0, na = 0, nb = 0, me = 0, mr = 0;
            for (int r = 0; r < m.rows; ++r) {
                __nv_bfloat16 b = *(__nv_bfloat16*)&hy[r]; double v = __bfloat162float(b);
                dot += v * ref[r]; na += v * v; nb += ref[r] * ref[r]; me = std::max(me, std::fabs(v - ref[r])); mr = std::max(mr, std::fabs(ref[r]));
            }
            printf("  %4dx%-4d %-30s cos %.7f  err %.2e\n", m.rows, m.K, kname[kd], dot / std::sqrt(na * nb), me / mr);
        }
    }
    // chain: 14 steps x 5 layers x 4 GEMV
    printf("CP W4 chain, 14 x 20 = 280 GEMV per graph (us per graph / us per GEMV):\n");
    float base = 0;
    for (int pdl = 0; pdl <= (pdl_ok ? 1 : 0); ++pdl)
        for (Kind kd : {FMA, TC1, TC2, TC4, TC8}) {
            float us = time_graph([&] { for (int s = 0; s < 14; ++s) for (int i = 0; i < 5; ++i) for (auto& m : L[i]) run(kd, m, x, y, pdl); });
            if (!base) base = us;
            printf("  %-4s %-30s %8.1f us  %5.2f us/GEMV  (%+.1f%%)\n", pdl ? "PDL" : "", kname[kd], us, us / 280, 100 * (us - base) / base);
        }
    // per shape (PDL if available): 100 back-to-back of one matrix
    printf("per shape, 70 back-to-back GEMVs of one layer's matrix (us/GEMV):\n");
    for (int mi = 0; mi < 4; ++mi) {
        printf("  %4dx%-4d", L[0][mi].rows, L[0][mi].K);
        for (Kind kd : {FMA, TC1, TC2, TC4, TC8}) {
            float us = time_graph([&] { for (int s = 0; s < 14; ++s) for (int i = 0; i < 5; ++i) run(kd, L[i][mi], x, y, pdl_ok); });
            printf("  %s %.2f", kd == FMA ? "FMA" : (kd == TC1 ? "TC1" : kd == TC2 ? "TC2" : kd == TC4 ? "TC4" : "TC8"), us / 70);
        }
        printf("\n");
    }
    return 0;
}
