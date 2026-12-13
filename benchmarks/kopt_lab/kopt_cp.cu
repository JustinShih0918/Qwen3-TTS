// SPDX-License-Identifier: Apache-2.0
// Fused batch-1 CP decode kernels (portable C++/PTX: sm_80+ incl. sm_89 / sm_120; no arch-specific instructions).
//  cp_gemv_p : packed GEMV whose prologue computes the activation in shared memory
//     PRO=0 plain copy | PRO=1 (optional residual add) + RMSNorm  (K==1024) | PRO=2 silu(g)*u over a [2K] gate/up vector
//  cp_attn   : q/k RMSNorm + RoPE + KV-cache append + softmax attention for one decode token (16 q heads, 8 kv heads, hd 128)
// BF16 rounding points follow fast_kernels.py (Triton) so results match the unfused path up to fp32 summation order.
#if GROUP
using Pack = unsigned int;
#else
using Pack = int2;
#endif
__device__ __forceinline__ float bf2f(unsigned v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ unsigned short f2bf(float f) { unsigned short o; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(o) : "f"(f)); return o; }
__device__ __forceinline__ float rbf(float f) { return bf2f(f2bf(f)); }
__device__ __forceinline__ unsigned pk(float a, float b) { return (unsigned)f2bf(a) | ((unsigned)f2bf(b) << 16); }

#ifndef PRO
#define PRO 0
#endif
#ifndef PDL
#define PDL 0
#endif
// P2 (KOPT_PDL=1): programmatic dependent launch. wait = block until the previous grid in the stream has completed and its
// writes are visible; trigger = allow the next grid to be scheduled. Before wait a kernel may only read frame-invariant data.
__device__ __forceinline__ void pdl_wait() {
#if PDL && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ void pdl_trigger() {
#if PDL && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" :::);
#endif
}

extern "C" __global__ void cp_gemv_p(const uint4* __restrict__ x, const uint4* __restrict__ r,
                                    const unsigned short* __restrict__ nw, uint4* __restrict__ xout,
                                    const Pack* __restrict__ w, const float* __restrict__ scale,
                                    unsigned short* __restrict__ y, int rows, float eps) {
    __shared__ uint4 hs[K / 8];
    __shared__ float red[4];
    const int t = threadIdx.x;
#if PRO == 0
    for (int i = t; i < K / 8; i += 128) hs[i] = x[i];
#elif PRO == 1
    {   // K == 1024: one uint4 (8 bf16) per thread
        uint4 xv = x[t];
        unsigned xa[4] = {xv.x, xv.y, xv.z, xv.w};
        unsigned ra[4] = {0, 0, 0, 0};
        if (r) { uint4 rv = r[t]; ra[0] = rv.x; ra[1] = rv.y; ra[2] = rv.z; ra[3] = rv.w; }
        float s[8]; float ss = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = bf2f(xa[j] & 0xffffu), b = bf2f(xa[j] >> 16);
            if (r) { a = rbf(a + bf2f(ra[j] & 0xffffu)); b = rbf(b + bf2f(ra[j] >> 16)); }
            s[2 * j] = a; s[2 * j + 1] = b; ss += a * a + b * b;
        }
        if (xout && blockIdx.x == 0 && r) xout[t] = make_uint4(pk(s[0], s[1]), pk(s[2], s[3]), pk(s[4], s[5]), pk(s[6], s[7]));
        #pragma unroll
        for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, d);
        if ((t & 31) == 0) red[t >> 5] = ss;
        __syncthreads();
        float tot = (red[0] + red[1]) + (red[2] + red[3]);
        float rstd = 1.0f / sqrtf(tot / (float)K + eps);
        uint4 wv = reinterpret_cast<const uint4*>(nw)[t];
        unsigned wa[4] = {wv.x, wv.y, wv.z, wv.w};
        unsigned o[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            o[j] = pk(rbf(s[2 * j] * rstd) * bf2f(wa[j] & 0xffffu), rbf(s[2 * j + 1] * rstd) * bf2f(wa[j] >> 16));
        hs[t] = make_uint4(o[0], o[1], o[2], o[3]);
    }
#else
    for (int i = t; i < K / 8; i += 128) {
        uint4 g = x[i], u = x[K / 8 + i];
        unsigned ga[4] = {g.x, g.y, g.z, g.w}, ua[4] = {u.x, u.y, u.z, u.w}, o[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g0 = bf2f(ga[j] & 0xffffu), g1 = bf2f(ga[j] >> 16);
            float s0 = rbf(g0 / (1.0f + expf(-g0))), s1 = rbf(g1 / (1.0f + expf(-g1)));
            o[j] = pk(s0 * bf2f(ua[j] & 0xffffu), s1 * bf2f(ua[j] >> 16));
        }
        hs[i] = make_uint4(o[0], o[1], o[2], o[3]);
    }
#endif
    __syncthreads();
    int row = (blockIdx.x * blockDim.x + t) >> 5;
    int lane = t & 31;
    if (row >= rows) return;
    float acc = 0.f;
    #pragma unroll
    for (int i = 0; i < K / 8; i += 32) {
        Pack q = load_weight(w + row * (K / 8) + i + lane);
        uint4 v = hs[i + lane];
#if GROUP
        float partial = 0.f;
        float s = load_scale(scale + row * (K / GROUP) + (i + lane) / (GROUP / 8));
#endif
        unsigned a[] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float lo = __uint_as_float(a[j] << 16);
            float hi = __uint_as_float(a[j] & 0xffff0000u);
#if GROUP
            float l = __uint_as_float(0x4b000000u | ((q >> (8 * j)) & 15u)) - 8388616.f;
            float h = __uint_as_float(0x4b000000u | ((q >> (8 * j + 4)) & 15u)) - 8388616.f;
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
    for (int d = 16; d; d >>= 1) acc += __shfl_down_sync(0xffffffff, acc, d);
    if (lane == 0) {
#if !GROUP
        acc *= scale[row];
#endif
        y[row] = f2bf(acc);
    }
}

// ---------------------------------------------------------------------------------------------------------------
__device__ __forceinline__ float block_sum128(float v, float* red) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) v += __shfl_xor_sync(0xffffffff, v, d);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    return (red[0] + red[1]) + (red[2] + red[3]);
}

// grid = 16 q heads, block = 128 threads (thread = head dim). KV cache [1, max_len, 8, 128] bf16. seqlen = tokens already cached.
extern "C" __global__ void cp_attn(const unsigned short* __restrict__ qkv, const unsigned short* __restrict__ qn,
                                  const unsigned short* __restrict__ kn, const unsigned short* __restrict__ cosT,
                                  const unsigned short* __restrict__ sinT, unsigned short* kc, unsigned short* vc,
                                  const int* __restrict__ seqlen, unsigned short* __restrict__ out, float eps, float scale) {
    pdl_trigger(); pdl_wait();
    const int h = blockIdx.x, kvh = h >> 1, d = threadIdx.x, n = *seqlen;
    __shared__ float qs[128], ks[128], qo[128], ko[128], vn[128], red[4], sc[32];
    float qx = bf2f(qkv[h * 128 + d]), kx = bf2f(qkv[2048 + kvh * 128 + d]);
    float qss = block_sum128(qx * qx, red);
    float kss = block_sum128(kx * kx, red);
    float qr = 1.0f / sqrtf(qss / 128.f + eps), kr = 1.0f / sqrtf(kss / 128.f + eps);
    qs[d] = rbf(rbf(qx * qr) * bf2f(qn[d]));
    ks[d] = rbf(rbf(kx * kr) * bf2f(kn[d]));
    vn[d] = bf2f(qkv[3072 + kvh * 128 + d]);
    __syncthreads();
    float c = bf2f(cosT[n * 128 + d]), s = bf2f(sinT[n * 128 + d]);
    if (d < 64) { qo[d] = rbf(rbf(qs[d] * c) + rbf(-qs[d + 64] * s)); ko[d] = rbf(rbf(ks[d] * c) + rbf(-ks[d + 64] * s)); }
    else        { qo[d] = rbf(rbf(qs[d] * c) + rbf(qs[d - 64] * s));  ko[d] = rbf(rbf(ks[d] * c) + rbf(ks[d - 64] * s)); }
    __syncthreads();
    if (!(h & 1)) { kc[(n * 8 + kvh) * 128 + d] = f2bf(ko[d]); vc[(n * 8 + kvh) * 128 + d] = f2bf(vn[d]); }
    const int warp = d >> 5, lane = d & 31;
    for (int j = warp; j <= n; j += 4) {
        float a = 0.f;
        if (j < n) {
            uint2 kv = *reinterpret_cast<const uint2*>(kc + (j * 8 + kvh) * 128 + lane * 4);
            a = qo[lane * 4] * bf2f(kv.x & 0xffffu) + qo[lane * 4 + 1] * bf2f(kv.x >> 16) + qo[lane * 4 + 2] * bf2f(kv.y & 0xffffu) + qo[lane * 4 + 3] * bf2f(kv.y >> 16);
        } else {
            a = qo[lane * 4] * ko[lane * 4] + qo[lane * 4 + 1] * ko[lane * 4 + 1] + qo[lane * 4 + 2] * ko[lane * 4 + 2] + qo[lane * 4 + 3] * ko[lane * 4 + 3];
        }
        #pragma unroll
        for (int dd = 16; dd; dd >>= 1) a += __shfl_xor_sync(0xffffffff, a, dd);
        if (lane == 0) sc[j] = a * scale;
    }
    __syncthreads();
    float m = -1e30f;
    for (int j = 0; j <= n; ++j) m = fmaxf(m, sc[j]);
    float den = 0.f, acc = 0.f;
    for (int j = 0; j <= n; ++j) {
        float p = expf(sc[j] - m);
        den += p;
        float v = (j < n) ? bf2f(vc[(j * 8 + kvh) * 128 + d]) : vn[d];
        acc += p * v;
    }
    out[h * 128 + d] = f2bf(acc / den);
}

// ---------------------------------------------------------------------------------------------------------------
// Long-context decode attention (Talker): q/k RMSNorm + RoPE + KV append + split-KV softmax attention + in-kernel combine
// (last block to finish a kv head merges the NSPLIT partial results; counters self-reset, so it is CUDA-graph safe).
// grid = (NSPLIT, 8 kv heads), block = 128 (thread = head dim). Each block serves both q heads that share the kv head.
// ws: float [8][NSPLIT][2][130] = acc[128], m, l.  Requires (n+1) <= NSPLIT * MAXCH.
#ifndef NSPLIT
#define NSPLIT 8
#endif
#ifndef MAXCH
#define MAXCH 512
#endif
__device__ __forceinline__ void block_sum3(float& a, float& b, float& c, float* red) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) { a += __shfl_xor_sync(0xffffffff, a, d); b += __shfl_xor_sync(0xffffffff, b, d); c += __shfl_xor_sync(0xffffffff, c, d); }
    __syncthreads();
    if ((threadIdx.x & 31) == 0) { red[(threadIdx.x >> 5) * 3] = a; red[(threadIdx.x >> 5) * 3 + 1] = b; red[(threadIdx.x >> 5) * 3 + 2] = c; }
    __syncthreads();
    a = (red[0] + red[3]) + (red[6] + red[9]); b = (red[1] + red[4]) + (red[7] + red[10]); c = (red[2] + red[5]) + (red[8] + red[11]);
}

extern "C" __global__ void attn_split(const unsigned short* __restrict__ qkv, const unsigned short* __restrict__ qn,
                                     const unsigned short* __restrict__ kn, const unsigned short* __restrict__ cosT,
                                     const unsigned short* __restrict__ sinT, unsigned short* kc, unsigned short* vc,
                                     const int* __restrict__ seqlen, unsigned short* __restrict__ out, float* ws, int* counters,
                                     float eps, float scale) {
    pdl_trigger(); pdl_wait();
    const int sp = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x, n = *seqlen;
    __shared__ float qo[2][128], ko[128], vn[128], qs[2][128], ks[128], red[12], sc[2][MAXCH];
    __shared__ int last;
    float q0 = bf2f(qkv[(2 * kvh) * 128 + d]), q1 = bf2f(qkv[(2 * kvh + 1) * 128 + d]), kx = bf2f(qkv[2048 + kvh * 128 + d]);
    float s0 = q0 * q0, s1 = q1 * q1, s2 = kx * kx;
    block_sum3(s0, s1, s2, red);
    float r0 = 1.0f / sqrtf(s0 / 128.f + eps), r1 = 1.0f / sqrtf(s1 / 128.f + eps), r2 = 1.0f / sqrtf(s2 / 128.f + eps);
    float wq = bf2f(qn[d]);
    qs[0][d] = rbf(rbf(q0 * r0) * wq); qs[1][d] = rbf(rbf(q1 * r1) * wq); ks[d] = rbf(rbf(kx * r2) * bf2f(kn[d]));
    vn[d] = bf2f(qkv[3072 + kvh * 128 + d]);
    __syncthreads();
    float c = bf2f(cosT[n * 128 + d]), s = bf2f(sinT[n * 128 + d]);
    if (d < 64) {
        qo[0][d] = rbf(rbf(qs[0][d] * c) + rbf(-qs[0][d + 64] * s)); qo[1][d] = rbf(rbf(qs[1][d] * c) + rbf(-qs[1][d + 64] * s));
        ko[d] = rbf(rbf(ks[d] * c) + rbf(-ks[d + 64] * s));
    } else {
        qo[0][d] = rbf(rbf(qs[0][d] * c) + rbf(qs[0][d - 64] * s)); qo[1][d] = rbf(rbf(qs[1][d] * c) + rbf(qs[1][d - 64] * s));
        ko[d] = rbf(rbf(ks[d] * c) + rbf(ks[d - 64] * s));
    }
    __syncthreads();
    if (sp == 0) { kc[(n * 8 + kvh) * 128 + d] = f2bf(ko[d]); vc[(n * 8 + kvh) * 128 + d] = f2bf(vn[d]); }
    const int total = n + 1, chunk = (total + NSPLIT - 1) / NSPLIT, lo = sp * chunk, hi = min(lo + chunk, total);
    const int warp = d >> 5, lane = d & 31;
    for (int j = lo + warp; j < hi; j += 4) {
        float a0, a1;
        if (j < n) {
            uint2 kv = *reinterpret_cast<const uint2*>(kc + (j * 8 + kvh) * 128 + lane * 4);
            float k0 = bf2f(kv.x & 0xffffu), k1 = bf2f(kv.x >> 16), k2 = bf2f(kv.y & 0xffffu), k3 = bf2f(kv.y >> 16);
            a0 = qo[0][lane * 4] * k0 + qo[0][lane * 4 + 1] * k1 + qo[0][lane * 4 + 2] * k2 + qo[0][lane * 4 + 3] * k3;
            a1 = qo[1][lane * 4] * k0 + qo[1][lane * 4 + 1] * k1 + qo[1][lane * 4 + 2] * k2 + qo[1][lane * 4 + 3] * k3;
        } else {
            a0 = qo[0][lane * 4] * ko[lane * 4] + qo[0][lane * 4 + 1] * ko[lane * 4 + 1] + qo[0][lane * 4 + 2] * ko[lane * 4 + 2] + qo[0][lane * 4 + 3] * ko[lane * 4 + 3];
            a1 = qo[1][lane * 4] * ko[lane * 4] + qo[1][lane * 4 + 1] * ko[lane * 4 + 1] + qo[1][lane * 4 + 2] * ko[lane * 4 + 2] + qo[1][lane * 4 + 3] * ko[lane * 4 + 3];
        }
        #pragma unroll
        for (int dd = 16; dd; dd >>= 1) { a0 += __shfl_xor_sync(0xffffffff, a0, dd); a1 += __shfl_xor_sync(0xffffffff, a1, dd); }
        if (lane == 0) { sc[0][j - lo] = a0 * scale; sc[1][j - lo] = a1 * scale; }
    }
    __syncthreads();
    const int cnt = hi - lo;
    float m0 = -1e30f, m1 = -1e30f;
    for (int j = 0; j < cnt; ++j) { m0 = fmaxf(m0, sc[0][j]); m1 = fmaxf(m1, sc[1][j]); }
    __syncthreads();
    if (d < cnt) { sc[0][d] = expf(sc[0][d] - m0); sc[1][d] = expf(sc[1][d] - m1); }
    for (int j = d + 128; j < cnt; j += 128) { sc[0][j] = expf(sc[0][j] - m0); sc[1][j] = expf(sc[1][j] - m1); }
    __syncthreads();
    float l0 = 0.f, l1 = 0.f, acc0 = 0.f, acc1 = 0.f;
    for (int j = 0; j < cnt; ++j) {
        float v = (lo + j < n) ? bf2f(vc[((lo + j) * 8 + kvh) * 128 + d]) : vn[d];
        float p0 = sc[0][j], p1 = sc[1][j];
        l0 += p0; l1 += p1; acc0 += p0 * v; acc1 += p1 * v;
    }
    float* w0 = ws + ((kvh * NSPLIT + sp) * 2) * 130;
    w0[d] = acc0; w0[130 + d] = acc1;
    if (d == 0) { w0[128] = m0; w0[129] = l0; w0[130 + 128] = m1; w0[130 + 129] = l1; }
    __threadfence();
    __syncthreads();
    if (d == 0) last = (atomicAdd(&counters[kvh], 1) == NSPLIT - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const float* base = ws + (kvh * NSPLIT * 2 + hh) * 130;
        float M = -1e30f;
        for (int t = 0; t < NSPLIT; ++t) M = fmaxf(M, __ldcg(base + t * 260 + 128));
        float L = 0.f, A = 0.f;
        for (int t = 0; t < NSPLIT; ++t) {
            float e = expf(__ldcg(base + t * 260 + 128) - M);
            L += __ldcg(base + t * 260 + 129) * e; A += __ldcg(base + t * 260 + d) * e;
        }
        out[(2 * kvh + hh) * 128 + d] = f2bf(A / L);
    }
    if (d == 0) counters[kvh] = 0;
}

// ---------------------------------------------------------------------------------------------------------------
// Standalone CUDA ports of the Triton kernels in fast_kernels.py (same bf16 rounding points; batch = rows).
// k_add_rmsnorm / k_rmsnorm : N = 1024, grid = rows, block = 128 (one uint4 = 8 bf16 per thread).
extern "C" __global__ void k_add_rmsnorm(const uint4* __restrict__ x, const uint4* __restrict__ r, const unsigned short* __restrict__ w,
                                        uint4* __restrict__ s_out, uint4* __restrict__ y, float eps) {
    __shared__ float red[4];
    pdl_trigger(); pdl_wait();
    const int t = threadIdx.x, row = blockIdx.x;
    uint4 xv = x[row * 128 + t];
    unsigned xa[4] = {xv.x, xv.y, xv.z, xv.w}, ra[4] = {0, 0, 0, 0};
    if (r) { uint4 rv = r[row * 128 + t]; ra[0] = rv.x; ra[1] = rv.y; ra[2] = rv.z; ra[3] = rv.w; }
    float s[8], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float a = bf2f(xa[j] & 0xffffu), b = bf2f(xa[j] >> 16);
        if (r) { a = rbf(a + bf2f(ra[j] & 0xffffu)); b = rbf(b + bf2f(ra[j] >> 16)); }
        s[2 * j] = a; s[2 * j + 1] = b; ss += a * a + b * b;
    }
    if (s_out) s_out[row * 128 + t] = make_uint4(pk(s[0], s[1]), pk(s[2], s[3]), pk(s[4], s[5]), pk(s[6], s[7]));
    #pragma unroll
    for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, d);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    float rstd = 1.0f / sqrtf(((red[0] + red[1]) + (red[2] + red[3])) / 1024.f + eps);
    uint4 wv = reinterpret_cast<const uint4*>(w)[t];
    unsigned wa[4] = {wv.x, wv.y, wv.z, wv.w}, o[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = pk(rbf(s[2 * j] * rstd) * bf2f(wa[j] & 0xffffu), rbf(s[2 * j + 1] * rstd) * bf2f(wa[j] >> 16));
    y[row * 128 + t] = make_uint4(o[0], o[1], o[2], o[3]);
}

// silu(gate) * up, gu row = [gate(N) | up(N)], N multiple of 8. grid = (rows, ceil(N/8/128)), block = 128.
extern "C" __global__ void k_silu_mul(const uint4* __restrict__ gu, uint4* __restrict__ out, int N) {
    const int i = blockIdx.y * 128 + threadIdx.x, n8 = N >> 3;
    if (i >= n8) return;
    uint4 g = gu[blockIdx.x * 2 * n8 + i], u = gu[blockIdx.x * 2 * n8 + n8 + i];
    unsigned ga[4] = {g.x, g.y, g.z, g.w}, ua[4] = {u.x, u.y, u.z, u.w}, o[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float g0 = bf2f(ga[j] & 0xffffu), g1 = bf2f(ga[j] >> 16);
        o[j] = pk(rbf(g0 / (1.0f + expf(-g0))) * bf2f(ua[j] & 0xffffu), rbf(g1 / (1.0f + expf(-g1))) * bf2f(ua[j] >> 16));
    }
    out[blockIdx.x * n8 + i] = make_uint4(o[0], o[1], o[2], o[3]);
}

// In-place q/k RMSNorm + RoPE on a [rows, (nq+nkv)*128 + ...] qkv buffer; cos/sin are the full tables, positions is int64 per row
// (fuses the cos[positions] gather). grid = (rows, nq + nkv), block = 64 (thread = pair (d, d+64)).
extern "C" __global__ void k_qk_norm_rope(unsigned short* __restrict__ qkv, const unsigned short* __restrict__ qn, const unsigned short* __restrict__ kn,
                                         const unsigned short* __restrict__ cosT, const unsigned short* __restrict__ sinT,
                                         const long long* __restrict__ pos, int row_stride, int nq, float eps) {
    __shared__ float red[2];
    const int row = blockIdx.x, head = blockIdx.y, d = threadIdx.x;
    unsigned short* base = qkv + (long long)row * row_stride + head * 128;
    float x1 = bf2f(base[d]), x2 = bf2f(base[d + 64]);
    float ss = x1 * x1 + x2 * x2;
    #pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, o);
    __syncthreads();
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    float rstd = 1.0f / sqrtf((red[0] + red[1]) / 128.f + eps);
    const unsigned short* w = head < nq ? qn : kn;
    float n1 = rbf(rbf(x1 * rstd) * bf2f(w[d])), n2 = rbf(rbf(x2 * rstd) * bf2f(w[d + 64]));
    long long p = pos[row];
    float c1 = bf2f(cosT[p * 128 + d]), c2 = bf2f(cosT[p * 128 + 64 + d]), s1 = bf2f(sinT[p * 128 + d]), s2 = bf2f(sinT[p * 128 + 64 + d]);
    base[d] = f2bf(rbf(n1 * c1) + rbf(-n2 * s1));
    base[d + 64] = f2bf(rbf(n2 * c2) + rbf(n1 * s2));
}

// ---------------------------------------------------------------------------------------------------------------
// P1 (KOPT_GEMV=v128): packed GEMV with 128-bit interleaved weight loads, NW warps per block, optional in-block split-K.
// Interleaved layout (built once on the host): row r, chunk (it, lane) = one uint4 at w[(r*ITS + it)*32 + lane] holding the
// original Pack units  32*(UPC*it + u) + lane, u = 0..UPC-1   (W4: UPC = 4 32-bit words, W8: UPC = 2 int2 units).
// Each lane still owns the same units in the same order as cp_gemv_p, so SK = 1 is bit-exact with it.
// SK > 1: the SK warps of a row take contiguous chunk ranges; partials are summed in a fixed order (not bit-exact).
#ifndef NW
#define NW 4
#endif
#ifndef SK
#define SK 1
#endif
#if GROUP
#define UPC 4
#else
#define UPC 2
#endif
#define ITS (K / 8 / 32 / UPC)

extern "C" __global__ void __launch_bounds__(NW * 32) kv_gemv(const uint4* __restrict__ x, const uint4* __restrict__ r,
                                    const unsigned short* __restrict__ nw, uint4* __restrict__ xout,
                                    const uint4* __restrict__ w, const float* __restrict__ scale,
                                    unsigned short* __restrict__ y, int rows, float eps) {
    __shared__ uint4 hs[K / 8];
    __shared__ float red[4];
#if SK > 1
    __shared__ float pr[NW];
#endif
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int row = blockIdx.x * (NW / SK) + warp / SK, part = warp % SK;
    const bool live = row < rows;
    // frame-invariant data first: this lane's weight chunks and group scales (all loads in flight before the activation is ready)
    uint4 qv[ITS / SK];
#if GROUP
    float sv[ITS / SK * UPC];
#endif
    if (live) {
        const uint4* wr = w + (size_t)row * ITS * 32 + lane;
        #pragma unroll
        for (int c = 0; c < ITS / SK; ++c) qv[c] = wr[(part * (ITS / SK) + c) * 32];
#if GROUP
        #pragma unroll
        for (int c = 0; c < ITS / SK; ++c)
            #pragma unroll
            for (int u = 0; u < UPC; ++u) sv[c * UPC + u] = scale[row * (K / GROUP) + (32 * (UPC * (part * (ITS / SK) + c) + u) + lane) / (GROUP / 8)];
#endif
    }
    pdl_trigger(); pdl_wait();
#if PRO == 0
    for (int i = t; i < K / 8; i += NW * 32) hs[i] = x[i];
#elif PRO == 1
    {   // K == 1024: threads 0..127 each own one uint4 (same arithmetic and reduction order as cp_gemv_p)
        float s[8]; float ss = 0.f;
        if (t < 128) {
            uint4 xv = x[t];
            unsigned xa[4] = {xv.x, xv.y, xv.z, xv.w};
            unsigned ra[4] = {0, 0, 0, 0};
            if (r) { uint4 rv = r[t]; ra[0] = rv.x; ra[1] = rv.y; ra[2] = rv.z; ra[3] = rv.w; }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a = bf2f(xa[j] & 0xffffu), b = bf2f(xa[j] >> 16);
                if (r) { a = rbf(a + bf2f(ra[j] & 0xffffu)); b = rbf(b + bf2f(ra[j] >> 16)); }
                s[2 * j] = a; s[2 * j + 1] = b; ss += a * a + b * b;
            }
            if (xout && blockIdx.x == 0 && r) xout[t] = make_uint4(pk(s[0], s[1]), pk(s[2], s[3]), pk(s[4], s[5]), pk(s[6], s[7]));
            #pragma unroll
            for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, d);
            if ((t & 31) == 0) red[t >> 5] = ss;
        }
        __syncthreads();
        if (t < 128) {
            float tot = (red[0] + red[1]) + (red[2] + red[3]);
            float rstd = 1.0f / sqrtf(tot / (float)K + eps);
            uint4 wv = reinterpret_cast<const uint4*>(nw)[t];
            unsigned wa[4] = {wv.x, wv.y, wv.z, wv.w};
            unsigned o[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                o[j] = pk(rbf(s[2 * j] * rstd) * bf2f(wa[j] & 0xffffu), rbf(s[2 * j + 1] * rstd) * bf2f(wa[j] >> 16));
            hs[t] = make_uint4(o[0], o[1], o[2], o[3]);
        }
    }
#else
    for (int i = t; i < K / 8; i += NW * 32) {
        uint4 g = x[i], u = x[K / 8 + i];
        unsigned ga[4] = {g.x, g.y, g.z, g.w}, ua[4] = {u.x, u.y, u.z, u.w}, o[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g0 = bf2f(ga[j] & 0xffffu), g1 = bf2f(ga[j] >> 16);
            float s0 = rbf(g0 / (1.0f + expf(-g0))), s1 = rbf(g1 / (1.0f + expf(-g1)));
            o[j] = pk(s0 * bf2f(ua[j] & 0xffffu), s1 * bf2f(ua[j] >> 16));
        }
        hs[i] = make_uint4(o[0], o[1], o[2], o[3]);
    }
#endif
    __syncthreads();
    float acc = 0.f;
    if (live) {
        #pragma unroll
        for (int c = 0; c < ITS / SK; ++c) {
            const int it = part * (ITS / SK) + c;
            unsigned qa[4] = {qv[c].x, qv[c].y, qv[c].z, qv[c].w};
            #pragma unroll
            for (int u = 0; u < UPC; ++u) {
                const int unit = 32 * (UPC * it + u) + lane;
                uint4 v = hs[unit];
                unsigned a[] = {v.x, v.y, v.z, v.w};
#if GROUP
                float partial = 0.f;
                float s = sv[c * UPC + u];
                unsigned q = qa[u];
#else
                int2 q = make_int2((int)qa[2 * u], (int)qa[2 * u + 1]);
#endif
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float lo = __uint_as_float(a[j] << 16);
                    float hi = __uint_as_float(a[j] & 0xffff0000u);
#if GROUP
                    float l = __uint_as_float(0x4b000000u | ((q >> (8 * j)) & 15u)) - 8388616.f;
                    float h = __uint_as_float(0x4b000000u | ((q >> (8 * j + 4)) & 15u)) - 8388616.f;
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
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) acc += __shfl_down_sync(0xffffffff, acc, d);
    }
#if SK > 1
    if (lane == 0) pr[warp] = acc;
    __syncthreads();
    if (!live || part || lane) return;
    acc = pr[warp];
    #pragma unroll
    for (int p = 1; p < SK; ++p) acc += pr[warp + p];
#else
    if (!live || lane) return;
#endif
#if !GROUP
    acc *= scale[row];
#endif
    y[row] = f2bf(acc);
}

// ---------------------------------------------------------------------------------------------------------------
// P3 (KOPT_ATTN=2) CP decode attention: same math and summation order as cp_attn (bit-exact), but the cached K/V of this kv head
// (n <= CPMAXN tokens) are loaded into shared memory up front by all 128 threads, so the score and PV loops no longer wait on one
// global load per token.
#ifndef CPMAXN
#define CPMAXN 16
#endif
extern "C" __global__ void cp_attn2(const unsigned short* __restrict__ qkv, const unsigned short* __restrict__ qn,
                                   const unsigned short* __restrict__ kn, const unsigned short* __restrict__ cosT,
                                   const unsigned short* __restrict__ sinT, unsigned short* kc, unsigned short* vc,
                                   const int* __restrict__ seqlen, unsigned short* __restrict__ out, float eps, float scale) {
    pdl_trigger();
    const int h = blockIdx.x, kvh = h >> 1, d = threadIdx.x;
    __shared__ float qs[128], ks[128], qo[128], ko[128], vn[128], red[4], sc[32];
    __shared__ uint2 Ks[CPMAXN][32];
    __shared__ unsigned Vs[CPMAXN][64];
    const float wq = bf2f(qn[d]), wk = bf2f(kn[d]);           // frame-invariant
    pdl_wait();
    const int n = *seqlen;
    for (int i = d; i < n * 32; i += 128) Ks[i >> 5][i & 31] = *reinterpret_cast<const uint2*>(kc + ((i >> 5) * 8 + kvh) * 128 + (i & 31) * 4);
    for (int i = d; i < n * 64; i += 128) Vs[i >> 6][i & 63] = *reinterpret_cast<const unsigned*>(vc + ((i >> 6) * 8 + kvh) * 128 + (i & 63) * 2);
    float qx = bf2f(qkv[h * 128 + d]), kx = bf2f(qkv[2048 + kvh * 128 + d]);
    float c = bf2f(cosT[n * 128 + d]), s = bf2f(sinT[n * 128 + d]);
    float qss = block_sum128(qx * qx, red);
    float kss = block_sum128(kx * kx, red);
    float qr = 1.0f / sqrtf(qss / 128.f + eps), kr = 1.0f / sqrtf(kss / 128.f + eps);
    qs[d] = rbf(rbf(qx * qr) * wq);
    ks[d] = rbf(rbf(kx * kr) * wk);
    vn[d] = bf2f(qkv[3072 + kvh * 128 + d]);
    __syncthreads();
    if (d < 64) { qo[d] = rbf(rbf(qs[d] * c) + rbf(-qs[d + 64] * s)); ko[d] = rbf(rbf(ks[d] * c) + rbf(-ks[d + 64] * s)); }
    else        { qo[d] = rbf(rbf(qs[d] * c) + rbf(qs[d - 64] * s));  ko[d] = rbf(rbf(ks[d] * c) + rbf(ks[d - 64] * s)); }
    __syncthreads();
    if (!(h & 1)) { kc[(n * 8 + kvh) * 128 + d] = f2bf(ko[d]); vc[(n * 8 + kvh) * 128 + d] = f2bf(vn[d]); }
    const int warp = d >> 5, lane = d & 31;
    for (int j = warp; j <= n; j += 4) {
        float a = 0.f;
        if (j < n) {
            uint2 kv = Ks[j][lane];
            a = qo[lane * 4] * bf2f(kv.x & 0xffffu) + qo[lane * 4 + 1] * bf2f(kv.x >> 16) + qo[lane * 4 + 2] * bf2f(kv.y & 0xffffu) + qo[lane * 4 + 3] * bf2f(kv.y >> 16);
        } else {
            a = qo[lane * 4] * ko[lane * 4] + qo[lane * 4 + 1] * ko[lane * 4 + 1] + qo[lane * 4 + 2] * ko[lane * 4 + 2] + qo[lane * 4 + 3] * ko[lane * 4 + 3];
        }
        #pragma unroll
        for (int dd = 16; dd; dd >>= 1) a += __shfl_xor_sync(0xffffffff, a, dd);
        if (lane == 0) sc[j] = a * scale;
    }
    __syncthreads();
    float m = -1e30f;
    for (int j = 0; j <= n; ++j) m = fmaxf(m, sc[j]);
    float den = 0.f, acc = 0.f;
    const unsigned short* vsh = reinterpret_cast<const unsigned short*>(&Vs[0][0]);
    for (int j = 0; j <= n; ++j) {
        float p = expf(sc[j] - m);
        den += p;
        float v = (j < n) ? bf2f(vsh[j * 128 + d]) : vn[d];
        acc += p * v;
    }
    out[h * 128 + d] = f2bf(acc / den);
}

// ---------------------------------------------------------------------------------------------------------------
// P3 Talker decode attention with fixed-size KV chunks: grid = (ceil(capacity / CH), 8 kv heads); block sp serves tokens
// [sp*CH, (sp+1)*CH) of the n+1 total, blocks past the end exit at once, so the number of working blocks follows the length
// without re-recording the graph. The chunk's K/V are staged in shared memory; the last block of a kv head merges the
// active partials (same combine as attn_split; counters self-reset). ws: float [8][MAXSP][2][130].
#ifndef CH
#define CH 64
#endif
#ifndef MAXSP
#define MAXSP 128
#endif
extern "C" __global__ void attn_chunk(const unsigned short* __restrict__ qkv, const unsigned short* __restrict__ qn,
                                     const unsigned short* __restrict__ kn, const unsigned short* __restrict__ cosT,
                                     const unsigned short* __restrict__ sinT, unsigned short* kc, unsigned short* vc,
                                     const int* __restrict__ seqlen, unsigned short* __restrict__ out, float* ws, int* counters,
                                     float eps, float scale) {
    pdl_trigger();
    const int sp = blockIdx.x, kvh = blockIdx.y, d = threadIdx.x;
    __shared__ float qo[2][128], ko[128], vn[128], qs[2][128], ks[128], red[12], sc[2][CH];
    __shared__ uint2 Ks[CH][32];
    __shared__ unsigned Vs[CH][64];
    __shared__ int last;
    const float wq = bf2f(qn[d]), wk = bf2f(kn[d]);
    pdl_wait();
    const int n = *seqlen, total = n + 1, nsp = (total + CH - 1) / CH;
    if (sp >= nsp) return;
    const int lo = sp * CH, hi = min(lo + CH, total), cnt = hi - lo, cached = max(0, min(hi, n) - lo);
    for (int i = d; i < cached * 32; i += 128) Ks[i >> 5][i & 31] = *reinterpret_cast<const uint2*>(kc + ((lo + (i >> 5)) * 8 + kvh) * 128 + (i & 31) * 4);
    for (int i = d; i < cached * 64; i += 128) Vs[i >> 6][i & 63] = *reinterpret_cast<const unsigned*>(vc + ((lo + (i >> 6)) * 8 + kvh) * 128 + (i & 63) * 2);
    float q0 = bf2f(qkv[(2 * kvh) * 128 + d]), q1 = bf2f(qkv[(2 * kvh + 1) * 128 + d]), kx = bf2f(qkv[2048 + kvh * 128 + d]);
    float c = bf2f(cosT[n * 128 + d]), s = bf2f(sinT[n * 128 + d]);
    float s0 = q0 * q0, s1 = q1 * q1, s2 = kx * kx;
    block_sum3(s0, s1, s2, red);
    float r0 = 1.0f / sqrtf(s0 / 128.f + eps), r1 = 1.0f / sqrtf(s1 / 128.f + eps), r2 = 1.0f / sqrtf(s2 / 128.f + eps);
    qs[0][d] = rbf(rbf(q0 * r0) * wq); qs[1][d] = rbf(rbf(q1 * r1) * wq); ks[d] = rbf(rbf(kx * r2) * wk);
    vn[d] = bf2f(qkv[3072 + kvh * 128 + d]);
    __syncthreads();
    if (d < 64) {
        qo[0][d] = rbf(rbf(qs[0][d] * c) + rbf(-qs[0][d + 64] * s)); qo[1][d] = rbf(rbf(qs[1][d] * c) + rbf(-qs[1][d + 64] * s));
        ko[d] = rbf(rbf(ks[d] * c) + rbf(-ks[d + 64] * s));
    } else {
        qo[0][d] = rbf(rbf(qs[0][d] * c) + rbf(qs[0][d - 64] * s)); qo[1][d] = rbf(rbf(qs[1][d] * c) + rbf(qs[1][d - 64] * s));
        ko[d] = rbf(rbf(ks[d] * c) + rbf(ks[d - 64] * s));
    }
    __syncthreads();
    if (sp == nsp - 1) { kc[(n * 8 + kvh) * 128 + d] = f2bf(ko[d]); vc[(n * 8 + kvh) * 128 + d] = f2bf(vn[d]); }
    const int warp = d >> 5, lane = d & 31;
    for (int j = warp; j < cnt; j += 4) {
        float a0, a1;
        if (j < cached) {
            uint2 kv = Ks[j][lane];
            float k0 = bf2f(kv.x & 0xffffu), k1 = bf2f(kv.x >> 16), k2 = bf2f(kv.y & 0xffffu), k3 = bf2f(kv.y >> 16);
            a0 = qo[0][lane * 4] * k0 + qo[0][lane * 4 + 1] * k1 + qo[0][lane * 4 + 2] * k2 + qo[0][lane * 4 + 3] * k3;
            a1 = qo[1][lane * 4] * k0 + qo[1][lane * 4 + 1] * k1 + qo[1][lane * 4 + 2] * k2 + qo[1][lane * 4 + 3] * k3;
        } else {
            a0 = qo[0][lane * 4] * ko[lane * 4] + qo[0][lane * 4 + 1] * ko[lane * 4 + 1] + qo[0][lane * 4 + 2] * ko[lane * 4 + 2] + qo[0][lane * 4 + 3] * ko[lane * 4 + 3];
            a1 = qo[1][lane * 4] * ko[lane * 4] + qo[1][lane * 4 + 1] * ko[lane * 4 + 1] + qo[1][lane * 4 + 2] * ko[lane * 4 + 2] + qo[1][lane * 4 + 3] * ko[lane * 4 + 3];
        }
        #pragma unroll
        for (int dd = 16; dd; dd >>= 1) { a0 += __shfl_xor_sync(0xffffffff, a0, dd); a1 += __shfl_xor_sync(0xffffffff, a1, dd); }
        if (lane == 0) { sc[0][j] = a0 * scale; sc[1][j] = a1 * scale; }
    }
    __syncthreads();
    float m0 = -1e30f, m1 = -1e30f;
    for (int j = 0; j < cnt; ++j) { m0 = fmaxf(m0, sc[0][j]); m1 = fmaxf(m1, sc[1][j]); }
    __syncthreads();
    if (d < cnt) { sc[0][d] = expf(sc[0][d] - m0); sc[1][d] = expf(sc[1][d] - m1); }
    __syncthreads();
    float l0 = 0.f, l1 = 0.f, acc0 = 0.f, acc1 = 0.f;
    const unsigned short* vsh = reinterpret_cast<const unsigned short*>(&Vs[0][0]);
    #pragma unroll 4
    for (int j = 0; j < cnt; ++j) {
        float v = (j < cached) ? bf2f(vsh[j * 128 + d]) : vn[d];
        float p0 = sc[0][j], p1 = sc[1][j];
        l0 += p0; l1 += p1; acc0 += p0 * v; acc1 += p1 * v;
    }
    float* w0 = ws + ((kvh * MAXSP + sp) * 2) * 130;
    w0[d] = acc0; w0[130 + d] = acc1;
    if (d == 0) { w0[128] = m0; w0[129] = l0; w0[130 + 128] = m1; w0[130 + 129] = l1; }
    __threadfence();
    __syncthreads();
    if (d == 0) last = (atomicAdd(&counters[kvh], 1) == nsp - 1);
    __syncthreads();
    if (!last) return;
    __threadfence();
    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const float* base = ws + (kvh * MAXSP * 2 + hh) * 130;
        float M = -1e30f;
        for (int t = 0; t < nsp; ++t) M = fmaxf(M, __ldcg(base + t * 260 + 128));
        float L = 0.f, A = 0.f;
        for (int t = 0; t < nsp; ++t) {
            float e = expf(__ldcg(base + t * 260 + 128) - M);
            L += __ldcg(base + t * 260 + 129) * e; A += __ldcg(base + t * 260 + d) * e;
        }
        out[(2 * kvh + hh) * 128 + d] = f2bf(A / L);
    }
    if (d == 0) counters[kvh] = 0;
}

// ---------------------------------------------------------------------------------------------------------------
// P4 (KOPT_SAMPLE=cuda): top-k + Gumbel-max sampler for one row of V = SV logits (CP heads: 2048), reproducing
// fast_kernels._sample_topk_kernel (Triton) exactly: same order-preserving key, same k-th-largest threshold (computed with
// 4 rounds of 8-bit histograms instead of 32 one-bit rounds), same Philox4x32-10 counter layout as tl.rand
// (offset = (call_id*4096 + row)*BLOCK + col, key = seed lo/hi), same uint->float mapping, argmax ties -> lowest index.
// Epilogue: writes the code, and gathers its embedding row (bf16 [1024]) into emb_out and, if given, into x_out
// (the next CP step's input), replacing the embedding / cat / copy kernels between CP steps.
// grid = 1, block = 256 (8 logits per thread).
#ifndef SV
#define SV 2048
#endif
#ifndef LOGMODE
#define LOGMODE 0
#endif
__device__ __forceinline__ float slog(float x) {
#if LOGMODE == 1
    return __logf(x);
#elif LOGMODE == 2
    float y; asm("lg2.approx.f32 %0, %1;" : "=f"(y) : "f"(x)); return y * 0.69314718055994530942f;
#else
    return logf(x);
#endif
}
__device__ __forceinline__ unsigned philox_c0(unsigned c0, unsigned k0, unsigned k1) {
    unsigned c1 = 0, c2 = 0, c3 = 0;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const unsigned A = 0xD2511F53u, B = 0xCD9E8D57u;
        unsigned _c0 = c0, _c2 = c2;
        c0 = __umulhi(B, _c2) ^ c1 ^ k0;
        c2 = __umulhi(A, _c0) ^ c3 ^ k1;
        c1 = B * _c2;
        c3 = A * _c0;
        k0 += 0x9E3779B9u; k1 += 0xBB67AE85u;
    }
    return c0;
}
extern "C" __global__ void __launch_bounds__(256) k_sample(const unsigned short* __restrict__ logits, const long long* __restrict__ seedp,
                                                           int call_id, float inv_temp, int top_k,
                                                           const unsigned short* __restrict__ table, unsigned short* __restrict__ emb_out,
                                                           unsigned short* __restrict__ x_out, long long* __restrict__ code_out) {
    constexpr int PER = SV / 256;
    __shared__ unsigned hist[256];
    __shared__ unsigned sh_prefix, sh_rem;
    __shared__ float wbest[8]; __shared__ int widx[8]; __shared__ int sh_code;
    pdl_trigger(); pdl_wait();
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float x[PER]; unsigned key[PER];
    #pragma unroll
    for (int e = 0; e < PER; ++e) {
        x[e] = bf2f(logits[t * PER + e]) * inv_temp;
        unsigned b = __float_as_uint(x[e]);
        key[e] = (b >> 31) ? ~b : (b | 0x80000000u);
    }
    // k-th largest key: 4 rounds of 8-bit histogram over the keys that match the prefix found so far
    unsigned prefix = 0, mask = 0, rem = top_k;
    #pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < PER; ++e) if ((key[e] & mask) == prefix) atomicAdd(&hist[(key[e] >> shift) & 255u], 1u);
        __syncthreads();
        if (warp == 0) {                       // lane l owns bins 255-8l .. 248-8l (descending)
            unsigned c[8], s = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { c[i] = hist[255 - 8 * lane - i]; s += c[i]; }
            unsigned incl = s;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) { unsigned v = __shfl_up_sync(0xffffffff, incl, d); if (lane >= d) incl += v; }
            unsigned excl = incl - s;          // count of keys in bins above this lane's group
            bool hit = excl < rem && incl >= rem;
            unsigned ball = __ballot_sync(0xffffffff, hit);
            if (lane == __ffs(ball) - 1) {
                unsigned cum = excl; int bin = 255 - 8 * lane;
                #pragma unroll
                for (int i = 0; i < 8; ++i) { if (cum + c[i] >= rem) { bin = 255 - 8 * lane - i; break; } cum += c[i]; }
                sh_prefix = prefix | ((unsigned)bin << shift); sh_rem = rem - cum;
            }
        }
        __syncthreads();
        prefix = sh_prefix; rem = sh_rem; mask |= 255u << shift;
        __syncthreads();
    }
    const unsigned thr = prefix;
    const long long seed = *seedp;
    const unsigned k0 = (unsigned)(seed & 0xffffffffll), k1 = (unsigned)((seed >> 32) & 0xffffffffll);
    float best = -__int_as_float(0x7f800000); int bidx = 0x7fffffff;
    #pragma unroll
    for (int e = 0; e < PER; ++e) {
        const int col = t * PER + e;
        int r = (int)philox_c0((unsigned)((call_id * 4096) * SV + col), k0, k1);
        r = r < 0 ? -r - 1 : r;
        float u = fmaxf((float)r * 4.6566127342e-10f, 1e-20f);
        float g = -slog(-slog(u));
        float sc = key[e] >= thr ? x[e] + g : -__int_as_float(0x7f800000);
        if (sc > best || (sc == best && col < bidx)) { best = sc; bidx = col; }
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) {
        float ob = __shfl_xor_sync(0xffffffff, best, d); int oi = __shfl_xor_sync(0xffffffff, bidx, d);
        if (ob > best || (ob == best && oi < bidx)) { best = ob; bidx = oi; }
    }
    if (lane == 0) { wbest[warp] = best; widx[warp] = bidx; }
    __syncthreads();
    if (t == 0) {
        float b = wbest[0]; int bi = widx[0];
        for (int w = 1; w < 8; ++w) if (wbest[w] > b || (wbest[w] == b && widx[w] < bi)) { b = wbest[w]; bi = widx[w]; }
        sh_code = bi; *code_out = bi;
    }
    __syncthreads();
    const int code = sh_code;
    const uint2 v = reinterpret_cast<const uint2*>(table + (size_t)code * 1024)[t];      // 256 threads x 4 bf16 = 1024
    reinterpret_cast<uint2*>(emb_out)[t] = v;
    if (x_out) reinterpret_cast<uint2*>(x_out)[t] = v;
}

// ---------------------------------------------------------------------------------------------------------------
// P5 (KOPT_STEP0=1): CP step 0 (2-token prefill) as kopt kernels.
//  kv_gemv2 : M = 2 version of kv_gemv (NW = 8, interleaved weights read once for both tokens). x, r, xout, y are [2][...].
//             PRO=1 runs one RMSNorm per token (threads 0..127 token 0, 128..255 token 1) with the same arithmetic as kv_gemv.
//  cp_attn_pre : q/k RMSNorm + RoPE (positions 0, 1) + KV write (slots 0, 1) + causal attention of the two tokens.
extern "C" __global__ void __launch_bounds__(256) kv_gemv2(const uint4* __restrict__ x, const uint4* __restrict__ r,
                                    const unsigned short* __restrict__ nw, uint4* __restrict__ xout,
                                    const uint4* __restrict__ w, const float* __restrict__ scale,
                                    unsigned short* __restrict__ y, int rows, float eps) {
    __shared__ uint4 hs[2][K / 8];
    __shared__ float red[2][4];
    const int t = threadIdx.x;
    const int warp = t >> 5, lane = t & 31;
    const int row = blockIdx.x * 8 + warp;
    const bool live = row < rows;
    uint4 qv[ITS];
#if GROUP
    float sv[ITS * UPC];
#endif
    if (live) {
        const uint4* wr = w + (size_t)row * ITS * 32 + lane;
        #pragma unroll
        for (int c = 0; c < ITS; ++c) qv[c] = wr[c * 32];
#if GROUP
        #pragma unroll
        for (int c = 0; c < ITS; ++c)
            #pragma unroll
            for (int u = 0; u < UPC; ++u) sv[c * UPC + u] = scale[row * (K / GROUP) + (32 * (UPC * c + u) + lane) / (GROUP / 8)];
#endif
    }
    pdl_trigger(); pdl_wait();
#if PRO == 0
    for (int i = t; i < 2 * (K / 8); i += 256) hs[i / (K / 8)][i % (K / 8)] = x[i];
#elif PRO == 1
    {
        const int m = t >> 7, tt = t & 127;
        float s[8]; float ss = 0.f;
        uint4 xv = x[m * 128 + tt];
        unsigned xa[4] = {xv.x, xv.y, xv.z, xv.w};
        unsigned ra[4] = {0, 0, 0, 0};
        if (r) { uint4 rv = r[m * 128 + tt]; ra[0] = rv.x; ra[1] = rv.y; ra[2] = rv.z; ra[3] = rv.w; }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = bf2f(xa[j] & 0xffffu), b = bf2f(xa[j] >> 16);
            if (r) { a = rbf(a + bf2f(ra[j] & 0xffffu)); b = rbf(b + bf2f(ra[j] >> 16)); }
            s[2 * j] = a; s[2 * j + 1] = b; ss += a * a + b * b;
        }
        if (xout && blockIdx.x == 0 && r) xout[m * 128 + tt] = make_uint4(pk(s[0], s[1]), pk(s[2], s[3]), pk(s[4], s[5]), pk(s[6], s[7]));
        #pragma unroll
        for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, d);
        if ((t & 31) == 0) red[m][(t >> 5) & 3] = ss;
        __syncthreads();
        float tot = (red[m][0] + red[m][1]) + (red[m][2] + red[m][3]);
        float rstd = 1.0f / sqrtf(tot / (float)K + eps);
        uint4 wv = reinterpret_cast<const uint4*>(nw)[tt];
        unsigned wa[4] = {wv.x, wv.y, wv.z, wv.w};
        unsigned o[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            o[j] = pk(rbf(s[2 * j] * rstd) * bf2f(wa[j] & 0xffffu), rbf(s[2 * j + 1] * rstd) * bf2f(wa[j] >> 16));
        hs[m][tt] = make_uint4(o[0], o[1], o[2], o[3]);
    }
#else
    for (int i = t; i < 2 * (K / 8); i += 256) {
        const int m = i / (K / 8), ii = i % (K / 8);
        uint4 g = x[m * (K / 4) + ii], u = x[m * (K / 4) + K / 8 + ii];
        unsigned ga[4] = {g.x, g.y, g.z, g.w}, ua[4] = {u.x, u.y, u.z, u.w}, o[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g0 = bf2f(ga[j] & 0xffffu), g1 = bf2f(ga[j] >> 16);
            float s0 = rbf(g0 / (1.0f + expf(-g0))), s1 = rbf(g1 / (1.0f + expf(-g1)));
            o[j] = pk(s0 * bf2f(ua[j] & 0xffffu), s1 * bf2f(ua[j] >> 16));
        }
        hs[m][ii] = make_uint4(o[0], o[1], o[2], o[3]);
    }
#endif
    __syncthreads();
    if (!live) return;
    float acc0 = 0.f, acc1 = 0.f;
    #pragma unroll
    for (int c = 0; c < ITS; ++c) {
        unsigned qa[4] = {qv[c].x, qv[c].y, qv[c].z, qv[c].w};
        #pragma unroll
        for (int u = 0; u < UPC; ++u) {
            const int unit = 32 * (UPC * c + u) + lane;
            uint4 v0 = hs[0][unit], v1 = hs[1][unit];
            unsigned a0[] = {v0.x, v0.y, v0.z, v0.w}, a1[] = {v1.x, v1.y, v1.z, v1.w};
#if GROUP
            float p0 = 0.f, p1 = 0.f;
            unsigned q = qa[u];
#else
            int2 q = make_int2((int)qa[2 * u], (int)qa[2 * u + 1]);
#endif
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
#if GROUP
                float l = __uint_as_float(0x4b000000u | ((q >> (8 * j)) & 15u)) - 8388616.f;
                float h = __uint_as_float(0x4b000000u | ((q >> (8 * j + 4)) & 15u)) - 8388616.f;
                p0 += __uint_as_float(a0[j] << 16) * l; p0 += __uint_as_float(a0[j] & 0xffff0000u) * h;
                p1 += __uint_as_float(a1[j] << 16) * l; p1 += __uint_as_float(a1[j] & 0xffff0000u) * h;
#else
                int packed = j < 2 ? q.x : q.y;
                int shift = (j & 1) * 16;
                float wl = float((signed char)(packed >> shift)), wh = float((signed char)(packed >> (shift + 8)));
                acc0 += __uint_as_float(a0[j] << 16) * wl; acc0 += __uint_as_float(a0[j] & 0xffff0000u) * wh;
                acc1 += __uint_as_float(a1[j] << 16) * wl; acc1 += __uint_as_float(a1[j] & 0xffff0000u) * wh;
#endif
            }
#if GROUP
            acc0 += p0 * sv[c * UPC + u]; acc1 += p1 * sv[c * UPC + u];
#endif
        }
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) { acc0 += __shfl_down_sync(0xffffffff, acc0, d); acc1 += __shfl_down_sync(0xffffffff, acc1, d); }
    if (lane) return;
#if !GROUP
    acc0 *= scale[row]; acc1 *= scale[row];
#endif
    y[row] = f2bf(acc0); y[rows + row] = f2bf(acc1);
}

extern "C" __global__ void cp_attn_pre(const unsigned short* __restrict__ qkv, const unsigned short* __restrict__ qn,
                                      const unsigned short* __restrict__ kn, const unsigned short* __restrict__ cosT,
                                      const unsigned short* __restrict__ sinT, unsigned short* kc, unsigned short* vc,
                                      unsigned short* __restrict__ out, float eps, float scale) {
    pdl_trigger();
    const int h = blockIdx.x, kvh = h >> 1, d = threadIdx.x;
    __shared__ float qs[2][128], ks[2][128], red[4];
    const float wq = bf2f(qn[d]), wk = bf2f(kn[d]);
    pdl_wait();
    float qo[2], ko[2], vv[2];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const unsigned short* b = qkv + m * 4096;
        float qx = bf2f(b[h * 128 + d]), kx = bf2f(b[2048 + kvh * 128 + d]);
        vv[m] = bf2f(b[3072 + kvh * 128 + d]);
        float qss = block_sum128(qx * qx, red);
        float kss = block_sum128(kx * kx, red);
        qs[m][d] = rbf(rbf(qx * (1.0f / sqrtf(qss / 128.f + eps))) * wq);
        ks[m][d] = rbf(rbf(kx * (1.0f / sqrtf(kss / 128.f + eps))) * wk);
    }
    __syncthreads();
    #pragma unroll
    for (int m = 0; m < 2; ++m) {          // position m
        float c = bf2f(cosT[m * 128 + d]), s = bf2f(sinT[m * 128 + d]);
        if (d < 64) { qo[m] = rbf(rbf(qs[m][d] * c) + rbf(-qs[m][d + 64] * s)); ko[m] = rbf(rbf(ks[m][d] * c) + rbf(-ks[m][d + 64] * s)); }
        else        { qo[m] = rbf(rbf(qs[m][d] * c) + rbf(qs[m][d - 64] * s));  ko[m] = rbf(rbf(ks[m][d] * c) + rbf(ks[m][d - 64] * s)); }
        if (!(h & 1)) { kc[(m * 8 + kvh) * 128 + d] = f2bf(ko[m]); vc[(m * 8 + kvh) * 128 + d] = f2bf(vv[m]); }
    }
    out[h * 128 + d] = f2bf(vv[0]);                                       // token 0 attends only to itself
    float s0 = block_sum128(qo[1] * ko[0], red) * scale, s1 = block_sum128(qo[1] * ko[1], red) * scale;
    float mx = fmaxf(s0, s1), p0 = expf(s0 - mx), p1 = expf(s1 - mx);
    out[2048 + h * 128 + d] = f2bf((p0 * vv[0] + p1 * vv[1]) / (p0 + p1));
}

// ---------------------------------------------------------------------------------------------------------------
// P6 (KOPT_TC=1): W4 g64 GEMV on Tensor Cores, mma.sync m16n8k16 (bf16 in, fp32 accumulate), M = MT tokens (1 or 2).
// Block = 8 warps = one 16-row tile, the warps split K (K/8 each) and are summed in a fixed order through shared memory.
// Fragment layout (host-packed, see _tc_pack): tile T, scale group grp (64 k = 4 k-steps), lane l -> uint4 at
// w[(T*(K/64) + grp)*32 + l], component kk = k-step 4*grp+kk; in each 32-bit word nibble r (bits 4r..) and nibble at bits 16+4r
// are the two bf16 of A register r (r0 = A[g][c..c+1], r1 = A[g+8][c..c+1], r2 = A[g][c+8..], r3 = A[g+8][c+8..], g = l/4, c = 2(l%4)).
// Dequant: ((w >> 4r) & 0x000F000F) | 0x43004300 = bf16x2(128 + n), fma(.,1,-136) = n - 8 exactly. B column n = token n (lanes 4n..4n+3).
// Not bit-exact with kv_gemv (different summation order); same prologues (PRO 0/1/2) and output rounding.
#ifndef MT
#define MT 1
#endif
extern "C" __global__ void __launch_bounds__(256) tc_gemv(const uint4* __restrict__ x, const uint4* __restrict__ r,
                                    const unsigned short* __restrict__ nw, uint4* __restrict__ xout,
                                    const uint4* __restrict__ w, const float* __restrict__ scale,
                                    unsigned short* __restrict__ y, int rows, float eps) {
    constexpr int NG = K / 64, GPW = NG / 8;
    static_assert(NG % 8 == 0, "tc_gemv: 8 warps split K/64 scale groups evenly; K must be a multiple of 512");
    __shared__ uint4 hs[MT][K / 8];
    __shared__ float red[2][4];
    __shared__ float part[8][MT][16];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2;
    const int tile = blockIdx.x, g0 = warp * GPW;
    uint4 qv[GPW]; float s0[GPW], s1[GPW];
    #pragma unroll
    for (int i = 0; i < GPW; ++i) {
        qv[i] = w[((size_t)tile * NG + g0 + i) * 32 + lane];
        s0[i] = scale[(tile * 16 + g) * NG + g0 + i]; s1[i] = scale[(tile * 16 + g + 8) * NG + g0 + i];
    }
    pdl_trigger(); pdl_wait();
#if PRO == 0
    for (int i = t; i < MT * (K / 8); i += 256) hs[i / (K / 8)][i % (K / 8)] = x[i];
#elif PRO == 1
    {   // MT = 1: threads 128..255 redo token 0 (identical values, benign duplicate stores) so every barrier is uniform
        const int m = (t >> 7) % MT, tt = t & 127;
        float s[8]; float ss = 0.f;
        uint4 xv = x[m * 128 + tt];
        unsigned xa[4] = {xv.x, xv.y, xv.z, xv.w};
        unsigned ra[4] = {0, 0, 0, 0};
        if (r) { uint4 rv = r[m * 128 + tt]; ra[0] = rv.x; ra[1] = rv.y; ra[2] = rv.z; ra[3] = rv.w; }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float a = bf2f(xa[j] & 0xffffu), b = bf2f(xa[j] >> 16);
            if (r) { a = rbf(a + bf2f(ra[j] & 0xffffu)); b = rbf(b + bf2f(ra[j] >> 16)); }
            s[2 * j] = a; s[2 * j + 1] = b; ss += a * a + b * b;
        }
        if (xout && blockIdx.x == 0 && r) xout[m * 128 + tt] = make_uint4(pk(s[0], s[1]), pk(s[2], s[3]), pk(s[4], s[5]), pk(s[6], s[7]));
        #pragma unroll
        for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, d);
        if ((t & 31) == 0) red[m][(t >> 5) & 3] = ss;
        __syncthreads();
        float tot = (red[m][0] + red[m][1]) + (red[m][2] + red[m][3]);
        float rstd = 1.0f / sqrtf(tot / (float)K + eps);
        uint4 wv = reinterpret_cast<const uint4*>(nw)[tt];
        unsigned wa[4] = {wv.x, wv.y, wv.z, wv.w};
        unsigned o[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            o[j] = pk(rbf(s[2 * j] * rstd) * bf2f(wa[j] & 0xffffu), rbf(s[2 * j + 1] * rstd) * bf2f(wa[j] >> 16));
        hs[m][tt] = make_uint4(o[0], o[1], o[2], o[3]);
    }
#else
    for (int i = t; i < MT * (K / 8); i += 256) {
        const int m = i / (K / 8), ii = i % (K / 8);
        uint4 gg = x[m * (K / 4) + ii], u = x[m * (K / 4) + K / 8 + ii];
        unsigned ga[4] = {gg.x, gg.y, gg.z, gg.w}, ua[4] = {u.x, u.y, u.z, u.w}, o[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g0f = bf2f(ga[j] & 0xffffu), g1f = bf2f(ga[j] >> 16);
            float sa = rbf(g0f / (1.0f + expf(-g0f))), sb = rbf(g1f / (1.0f + expf(-g1f)));
            o[j] = pk(sa * bf2f(ua[j] & 0xffffu), sb * bf2f(ua[j] >> 16));
        }
        hs[m][ii] = make_uint4(o[0], o[1], o[2], o[3]);
    }
#endif
    __syncthreads();
    const int n = lane >> 2;
    const unsigned* h32 = reinterpret_cast<const unsigned*>(hs[n < MT ? n : 0]);
    float a00 = 0.f, a01 = 0.f, a10 = 0.f, a11 = 0.f;          // [row g / g+8][token 0 / 1]
    #pragma unroll
    for (int i = 0; i < GPW; ++i) {
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        unsigned qa[4] = {qv[i].x, qv[i].y, qv[i].z, qv[i].w};
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int ks = (g0 + i) * 4 + kk;
            unsigned a[4];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                unsigned v = ((qa[kk] >> (4 * rr)) & 0x000F000Fu) | 0x43004300u;
                asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(a[rr]) : "r"(v), "r"(0x3F803F80u), "r"(0xC308C308u));
            }
            unsigned b0 = n < MT ? h32[ks * 8 + (lane & 3)] : 0u, b1 = n < MT ? h32[ks * 8 + 4 + (lane & 3)] : 0u;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
        }
        a00 += c0 * s0[i]; a10 += c2 * s1[i]; a01 += c1 * s0[i]; a11 += c3 * s1[i];
    }
    if ((lane & 3) == 0) {
        part[warp][0][g] = a00; part[warp][0][g + 8] = a10;
#if MT == 2
        part[warp][1][g] = a01; part[warp][1][g + 8] = a11;
#endif
    }
    __syncthreads();
    if (t < MT * 16) {
        const int m = t >> 4, rr = t & 15;
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s += part[k][m][rr];
        y[m * rows + tile * 16 + rr] = f2bf(s);
    }
}
