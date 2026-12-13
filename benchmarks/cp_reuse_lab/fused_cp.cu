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
