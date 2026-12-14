// SPDX-License-Identifier: Apache-2.0
// batch_lab: multi-token (batch <= 16) decode kernels for Qwen3-TTS serving with B concurrent requests.
// Compiled after quant_lab/cp_load.cuh + kopt_lab/kopt_cp.cu in the same NVRTC program (reuses bf2f / f2bf / rbf / pk,
// pdl_wait / pdl_trigger, block_sum128 / block_sum3, philox_c0 / slog). Own batch macro BM (kopt's MT stays 1).
//
//  tcb_gemv   : W4 g64 GEMV on Tensor Cores for BM tokens (1..16, NT = ceil(BM/8) n-tiles of mma.m16n8k16). Same fragment
//               layout as kopt tc_gemv (host packing kopt_cp._tc_pack); token m is B column (m % 8) of n-tile m / 8.
//               Column results of an mma do not interact, so token m's result does not depend on BM or on the other tokens:
//               BM = 1 reproduces kopt tc_gemv MT = 1 bit for bit (same per-warp k split, same scale fma order, same
//               fixed-order warp reduction).
//  tc8b_gemv  : W8 per-row GEMV on Tensor Cores. Each int8 weight v is split exactly as v = 16 * (h - 8) + l with
//               u = v ^ 0x80 (unsigned byte), h = u >> 4, l = u & 15; the two nibble planes use the tc_gemv fragment layout
//               (host packing batch_lab/bserve_ref.tc8_pack) and run as two bf16 mma's into separate fp32 accumulators:
//               y = (16 * acc_hi + acc_lo) * scale[row]. Not bit-exact with the CUDA-core kv_gemv (different summation order).
//  kvb_gemv   : CUDA-core alternative (generalised kopt kv_gemv2) for any format, BM tokens, NW = 8 warps = 8 rows / block.
//  cpb_attn / cpb_attn_pre / talkb_attn : batched versions of kopt cp_attn / cp_attn_pre / attn_split (blockIdx.y|z = row b,
//               per-row KV cache base b * cap * 1024 and per-row seqlen). Per row the arithmetic is identical (bit-exact).
//  kb_sample  : batched kopt k_sample (grid = B); row b uses the Philox offset (call_id * 4096 + b) * SV + col, the same as the
//               Triton sample_topk on a [B, V] logits tensor, so tokens match the Triton sampler row by row.
//
// Activation layout: x, r, xout are [BM][K] bf16 (PRO 1: K = 1024), PRO 2 input is [BM][2K] (gate | up), y is [BM][rows].
// Shared memory: per-token rows padded by 16 bytes (row stride K/2 + 4 words) so the 8 tokens of an n-tile hit 32 distinct
// banks in the B-fragment loads. Dynamic shared memory: bytes = BM * (K/8 + 1) * 16 (host sets the opt-in attribute).
#ifndef BM
#define BM 1
#endif
#define BNT ((BM + 7) / 8)
#define HROW (K / 8 + 1)              // uint4 per token row in shared memory (16 B pad)

// ---- prologue: activation tile hs[BM][HROW] (uint4) from x (PRO 0 copy, 1 [add +] RMSNorm, 2 silu(g)*u) --------------------
__device__ __forceinline__ void b_prologue(uint4* hs, const uint4* __restrict__ x, const uint4* __restrict__ r,
                                           const unsigned short* __restrict__ nw, uint4* __restrict__ xout, float eps, float* red) {
    const int t = threadIdx.x;
#if PRO == 0
    for (int i = t; i < BM * (K / 8); i += 256) hs[(i / (K / 8)) * HROW + i % (K / 8)] = x[i];
#elif PRO == 1
    // K == 1024: 128 threads per token (one uint4 each), two tokens per pass; arithmetic and reduction order of kv_gemv / tc_gemv
    #pragma unroll 1
    for (int m0 = 0; m0 < BM; m0 += 2) {
        const int m = m0 + (t >> 7), tt = t & 127;
        const bool ok = m < BM;
        float s[8]; float ss = 0.f;
        if (ok) {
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
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, d);
        if ((t & 31) == 0) red[(t >> 7) * 4 + ((t >> 5) & 3)] = ss;
        __syncthreads();
        if (ok) {
            const float* rr = red + (t >> 7) * 4;
            float tot = (rr[0] + rr[1]) + (rr[2] + rr[3]);
            float rstd = 1.0f / sqrtf(tot / (float)K + eps);
            uint4 wv = reinterpret_cast<const uint4*>(nw)[tt];
            unsigned wa[4] = {wv.x, wv.y, wv.z, wv.w};
            unsigned o[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                o[j] = pk(rbf(s[2 * j] * rstd) * bf2f(wa[j] & 0xffffu), rbf(s[2 * j + 1] * rstd) * bf2f(wa[j] >> 16));
            hs[m * HROW + tt] = make_uint4(o[0], o[1], o[2], o[3]);
        }
        __syncthreads();                       // red is reused by the next pair
    }
#else
    for (int i = t; i < BM * (K / 8); i += 256) {
        const int m = i / (K / 8), ii = i % (K / 8);
        uint4 gg = x[m * (K / 4) + ii], u = x[m * (K / 4) + K / 8 + ii];
        unsigned ga[4] = {gg.x, gg.y, gg.z, gg.w}, ua[4] = {u.x, u.y, u.z, u.w}, o[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float g0f = bf2f(ga[j] & 0xffffu), g1f = bf2f(ga[j] >> 16);
            float sa = rbf(g0f / (1.0f + expf(-g0f))), sb = rbf(g1f / (1.0f + expf(-g1f)));
            o[j] = pk(sa * bf2f(ua[j] & 0xffffu), sb * bf2f(ua[j] >> 16));
        }
        hs[m * HROW + ii] = make_uint4(o[0], o[1], o[2], o[3]);
    }
#endif
}

__device__ __forceinline__ void mma16816(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 4 nibbles of a fragment word -> 4 bf16x2 A registers holding (n - off) exactly (off_bits = bf16x2 of -(128 + off))
__device__ __forceinline__ void deq4(unsigned w, unsigned off_bits, unsigned* a) {
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        unsigned v = ((w >> (4 * rr)) & 0x000F000Fu) | 0x43004300u;
        asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(a[rr]) : "r"(v), "r"(0x3F803F80u), "r"(off_bits));
    }
}

// B fragment of token column n (= lane / 4) of n-tile nt, k-step ks; 0 for padding columns
__device__ __forceinline__ void bfrag(const unsigned* h32, int nt, int lane, int ks, unsigned& b0, unsigned& b1) {
    const int m = nt * 8 + (lane >> 2);
    if (m < BM) {
        const unsigned* p = h32 + m * (HROW * 4) + ks * 8 + (lane & 3);
        b0 = p[0]; b1 = p[4];
    } else { b0 = 0u; b1 = 0u; }
}

// fixed-order reduction of the 8 warps' partials (aliased onto the activation tile after a barrier) and bf16 store
__device__ __forceinline__ void tile_store(float* part, unsigned short* __restrict__ y, int rows, int tile, const float* rscale) {
    __syncthreads();
    const int t = threadIdx.x;
    for (int i = t; i < BM * 16; i += 256) {
        const int m = i >> 4, rr = i & 15;
        float s = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) s += part[(k * BM + m) * 16 + rr];
        if (rscale) s *= rscale[tile * 16 + rr];
        y[m * rows + tile * 16 + rr] = f2bf(s);
    }
}

// write this lane's accumulators c[nt][0..3] = rows (g, g, g+8, g+8) x tokens (2q, 2q+1, 2q, 2q+1) of n-tile nt
__device__ __forceinline__ void lane_part(float* part, int warp, int lane, const float (*acc)[4]) {
    const int g = lane >> 2, q = lane & 3;
    #pragma unroll
    for (int nt = 0; nt < BNT; ++nt) {
        const int m0 = nt * 8 + 2 * q, m1 = m0 + 1;
        if (m0 < BM) { part[(warp * BM + m0) * 16 + g] = acc[nt][0]; part[(warp * BM + m0) * 16 + g + 8] = acc[nt][2]; }
        if (m1 < BM) { part[(warp * BM + m1) * 16 + g] = acc[nt][1]; part[(warp * BM + m1) * 16 + g + 8] = acc[nt][3]; }
    }
}

extern "C" __global__ void __launch_bounds__(256) tcb_gemv(const uint4* __restrict__ x, const uint4* __restrict__ r,
                                    const unsigned short* __restrict__ nw, uint4* __restrict__ xout,
                                    const uint4* __restrict__ w, const float* __restrict__ scale,
                                    unsigned short* __restrict__ y, int rows, float eps) {
    constexpr int NG = K / 64, GPW = NG / 8;
    extern __shared__ uint4 hs[];
    __shared__ float red[8];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31, g = lane >> 2;
    const int tile = blockIdx.x, g0 = warp * GPW;
    uint4 qv[GPW]; float s0[GPW], s1[GPW];
    #pragma unroll
    for (int i = 0; i < GPW; ++i) {                    // frame-invariant: weights + group scales before the PDL wait
        qv[i] = w[((size_t)tile * NG + g0 + i) * 32 + lane];
        s0[i] = scale[(tile * 16 + g) * NG + g0 + i]; s1[i] = scale[(tile * 16 + g + 8) * NG + g0 + i];
    }
    pdl_trigger(); pdl_wait();
    b_prologue(hs, x, r, nw, xout, eps, red);
    __syncthreads();
    const unsigned* h32 = reinterpret_cast<const unsigned*>(hs);
    float acc[BNT][4];
    #pragma unroll
    for (int nt = 0; nt < BNT; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    #pragma unroll
    for (int i = 0; i < GPW; ++i) {
        float c[BNT][4];
        #pragma unroll
        for (int nt = 0; nt < BNT; ++nt) c[nt][0] = c[nt][1] = c[nt][2] = c[nt][3] = 0.f;
        unsigned qa[4] = {qv[i].x, qv[i].y, qv[i].z, qv[i].w};
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int ks = (g0 + i) * 4 + kk;
            unsigned a[4];
            deq4(qa[kk], 0xC308C308u, a);              // n - 8
            #pragma unroll
            for (int nt = 0; nt < BNT; ++nt) { unsigned b0, b1; bfrag(h32, nt, lane, ks, b0, b1); mma16816(c[nt], a, b0, b1); }
        }
        #pragma unroll
        for (int nt = 0; nt < BNT; ++nt) {             // same statement order as tc_gemv: a00 (c0 s0), a10 (c2 s1), a01, a11
            acc[nt][0] += c[nt][0] * s0[i]; acc[nt][2] += c[nt][2] * s1[i];
            acc[nt][1] += c[nt][1] * s0[i]; acc[nt][3] += c[nt][3] * s1[i];
        }
    }
    __syncthreads();                                   // every warp is done reading hs -> reuse it for the partials
    float* part = reinterpret_cast<float*>(hs);
    lane_part(part, warp, lane, acc);
    tile_store(part, y, rows, tile, nullptr);
}

// W8 per-row: w = fragment words, 2 uint4 per (tile, 64-k group, lane): [0] = high nibble plane, [1] = low nibble plane
extern "C" __global__ void __launch_bounds__(256) tc8b_gemv(const uint4* __restrict__ x, const uint4* __restrict__ r,
                                    const unsigned short* __restrict__ nw, uint4* __restrict__ xout,
                                    const uint4* __restrict__ w, const float* __restrict__ scale,
                                    unsigned short* __restrict__ y, int rows, float eps) {
    constexpr int NG = K / 64, GPW = NG / 8;
    extern __shared__ uint4 hs[];
    __shared__ float red[8];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int tile = blockIdx.x, g0 = warp * GPW;
    uint4 qh[GPW], ql[GPW];
    #pragma unroll
    for (int i = 0; i < GPW; ++i) {
        const uint4* p = w + (((size_t)tile * NG + g0 + i) * 2) * 32 + lane;
        qh[i] = p[0]; ql[i] = p[32];
    }
    pdl_trigger(); pdl_wait();
    b_prologue(hs, x, r, nw, xout, eps, red);
    __syncthreads();
    const unsigned* h32 = reinterpret_cast<const unsigned*>(hs);
    float ch[BNT][4], cl[BNT][4];
    #pragma unroll
    for (int nt = 0; nt < BNT; ++nt) {
        ch[nt][0] = ch[nt][1] = ch[nt][2] = ch[nt][3] = 0.f;
        cl[nt][0] = cl[nt][1] = cl[nt][2] = cl[nt][3] = 0.f;
    }
    #pragma unroll
    for (int i = 0; i < GPW; ++i) {
        unsigned ha[4] = {qh[i].x, qh[i].y, qh[i].z, qh[i].w}, la[4] = {ql[i].x, ql[i].y, ql[i].z, ql[i].w};
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int ks = (g0 + i) * 4 + kk;
            unsigned ah[4], al[4];
            deq4(ha[kk], 0xC308C308u, ah);             // h - 8 in [-8, 7]
            deq4(la[kk], 0xC300C300u, al);             // l in [0, 15]
            #pragma unroll
            for (int nt = 0; nt < BNT; ++nt) {
                unsigned b0, b1; bfrag(h32, nt, lane, ks, b0, b1);
                mma16816(ch[nt], ah, b0, b1); mma16816(cl[nt], al, b0, b1);
            }
        }
    }
    float acc[BNT][4];
    #pragma unroll
    for (int nt = 0; nt < BNT; ++nt)
        #pragma unroll
        for (int e = 0; e < 4; ++e) acc[nt][e] = fmaf(16.f, ch[nt][e], cl[nt][e]);
    __syncthreads();
    float* part = reinterpret_cast<float*>(hs);
    lane_part(part, warp, lane, acc);
    tile_store(part, y, rows, tile, scale);
}

// ---------------------------------------------------------------------------------------------------------------
// kvb_gemv: CUDA-core GEMV for BM tokens on the kopt P1 interleaved layout (NW = 8 warps, one row per warp, no split-K).
// For BM = 1 the per-lane arithmetic equals kv_gemv (SK = 1), so it is bit-exact with it; for BM = 2 with kv_gemv2.
extern "C" __global__ void __launch_bounds__(256) kvb_gemv(const uint4* __restrict__ x, const uint4* __restrict__ r,
                                    const unsigned short* __restrict__ nw, uint4* __restrict__ xout,
                                    const uint4* __restrict__ w, const float* __restrict__ scale,
                                    unsigned short* __restrict__ y, int rows, float eps) {
    extern __shared__ uint4 hs[];
    __shared__ float red[8];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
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
    b_prologue(hs, x, r, nw, xout, eps, red);
    __syncthreads();
    if (!live) return;
    float acc[BM];
    #pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.f;
    #pragma unroll
    for (int c = 0; c < ITS; ++c) {
        unsigned qa[4] = {qv[c].x, qv[c].y, qv[c].z, qv[c].w};
        #pragma unroll
        for (int u = 0; u < UPC; ++u) {
            const int unit = 32 * (UPC * c + u) + lane;
#if GROUP
            unsigned q = qa[u];
            float wl[4], wh[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                wl[j] = __uint_as_float(0x4b000000u | ((q >> (8 * j)) & 15u)) - 8388616.f;
                wh[j] = __uint_as_float(0x4b000000u | ((q >> (8 * j + 4)) & 15u)) - 8388616.f;
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                uint4 v = hs[m * HROW + unit];
                unsigned a[] = {v.x, v.y, v.z, v.w};
                float p = 0.f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) { p += __uint_as_float(a[j] << 16) * wl[j]; p += __uint_as_float(a[j] & 0xffff0000u) * wh[j]; }
                acc[m] += p * sv[c * UPC + u];
            }
#else
            int2 q = make_int2((int)qa[2 * u], (int)qa[2 * u + 1]);
            float wl[4], wh[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int packed = j < 2 ? q.x : q.y;
                int shift = (j & 1) * 16;
                wl[j] = float((signed char)(packed >> shift)); wh[j] = float((signed char)(packed >> (shift + 8)));
            }
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                uint4 v = hs[m * HROW + unit];
                unsigned a[] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int j = 0; j < 4; ++j) { acc[m] += __uint_as_float(a[j] << 16) * wl[j]; acc[m] += __uint_as_float(a[j] & 0xffff0000u) * wh[j]; }
            }
#endif
        }
    }
    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        float a = acc[m];
        #pragma unroll
        for (int d = 16; d; d >>= 1) a += __shfl_down_sync(0xffffffff, a, d);
#if !GROUP
        a *= scale[row];
#endif
        if (lane == 0) y[m * rows + row] = f2bf(a);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// cpb_attn: grid = (16 q heads, B rows), block = 128. Row b: qkv [B][4096], cache base b * cap * 1024, seqlen[b], out [B][2048].
extern "C" __global__ void cpb_attn(const unsigned short* __restrict__ qkv_, const unsigned short* __restrict__ qn,
                                   const unsigned short* __restrict__ kn, const unsigned short* __restrict__ cosT,
                                   const unsigned short* __restrict__ sinT, unsigned short* kc_, unsigned short* vc_,
                                   const int* __restrict__ seqlen, unsigned short* __restrict__ out_, int cap, float eps, float scale) {
    pdl_trigger(); pdl_wait();
    const int h = blockIdx.x, b = blockIdx.y, kvh = h >> 1, d = threadIdx.x, n = seqlen[b];
    const unsigned short* qkv = qkv_ + b * 4096;
    unsigned short* kc = kc_ + (size_t)b * cap * 1024;
    unsigned short* vc = vc_ + (size_t)b * cap * 1024;
    unsigned short* out = out_ + b * 2048;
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

// cpb_attn_pre: CP step 0 (2-token prefill) for B rows. Token layout [2][B]: token t of row b is activation row t * B + b
// (so the head GEMV reads the second tokens as one contiguous [B][1024] block). qkv [2B][4096], out [2B][2048].
extern "C" __global__ void cpb_attn_pre(const unsigned short* __restrict__ qkv, const unsigned short* __restrict__ qn,
                                       const unsigned short* __restrict__ kn, const unsigned short* __restrict__ cosT,
                                       const unsigned short* __restrict__ sinT, unsigned short* kc_, unsigned short* vc_,
                                       unsigned short* __restrict__ out, int nb, int cap, float eps, float scale) {
    pdl_trigger();
    const int h = blockIdx.x, b = blockIdx.y, kvh = h >> 1, d = threadIdx.x;
    __shared__ float qs[2][128], ks[2][128], red[4];
    unsigned short* kc = kc_ + (size_t)b * cap * 1024;
    unsigned short* vc = vc_ + (size_t)b * cap * 1024;
    const float wq = bf2f(qn[d]), wk = bf2f(kn[d]);
    pdl_wait();
    float qo[2], ko[2], vv[2];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const unsigned short* bq = qkv + (m * nb + b) * 4096;
        float qx = bf2f(bq[h * 128 + d]), kx = bf2f(bq[2048 + kvh * 128 + d]);
        vv[m] = bf2f(bq[3072 + kvh * 128 + d]);
        float qss = block_sum128(qx * qx, red);
        float kss = block_sum128(kx * kx, red);
        qs[m][d] = rbf(rbf(qx * (1.0f / sqrtf(qss / 128.f + eps))) * wq);
        ks[m][d] = rbf(rbf(kx * (1.0f / sqrtf(kss / 128.f + eps))) * wk);
    }
    __syncthreads();
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        float c = bf2f(cosT[m * 128 + d]), s = bf2f(sinT[m * 128 + d]);
        if (d < 64) { qo[m] = rbf(rbf(qs[m][d] * c) + rbf(-qs[m][d + 64] * s)); ko[m] = rbf(rbf(ks[m][d] * c) + rbf(-ks[m][d + 64] * s)); }
        else        { qo[m] = rbf(rbf(qs[m][d] * c) + rbf(qs[m][d - 64] * s));  ko[m] = rbf(rbf(ks[m][d] * c) + rbf(ks[m][d - 64] * s)); }
        if (!(h & 1)) { kc[(m * 8 + kvh) * 128 + d] = f2bf(ko[m]); vc[(m * 8 + kvh) * 128 + d] = f2bf(vv[m]); }
    }
    out[b * 2048 + h * 128 + d] = f2bf(vv[0]);
    float s0 = block_sum128(qo[1] * ko[0], red) * scale, s1 = block_sum128(qo[1] * ko[1], red) * scale;
    float mx = fmaxf(s0, s1), p0 = expf(s0 - mx), p1 = expf(s1 - mx);
    out[(nb + b) * 2048 + h * 128 + d] = f2bf((p0 * vv[0] + p1 * vv[1]) / (p0 + p1));
}

// talkb_attn: Talker decode attention for B rows = kopt attn_split with grid (NSPLIT, 8 kv heads, B). Row b: qkv [B][4096],
// cache base b * cap * 1024, seqlen[b] (rows may differ), out [B][2048], ws [B][8][NSPLIT][2][130], counters [B][8].
extern "C" __global__ void talkb_attn(const unsigned short* __restrict__ qkv_, const unsigned short* __restrict__ qn,
                                     const unsigned short* __restrict__ kn, const unsigned short* __restrict__ cosT,
                                     const unsigned short* __restrict__ sinT, unsigned short* kc_, unsigned short* vc_,
                                     const int* __restrict__ seqlen, unsigned short* __restrict__ out_, float* ws_, int* counters_,
                                     int cap, float eps, float scale) {
    pdl_trigger(); pdl_wait();
    const int sp = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z, d = threadIdx.x, n = seqlen[b];
    const unsigned short* qkv = qkv_ + b * 4096;
    unsigned short* kc = kc_ + (size_t)b * cap * 1024;
    unsigned short* vc = vc_ + (size_t)b * cap * 1024;
    unsigned short* out = out_ + b * 2048;
    float* ws = ws_ + (size_t)b * 8 * NSPLIT * 2 * 130;
    int* counters = counters_ + b * 8;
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
        for (int tt = 0; tt < NSPLIT; ++tt) M = fmaxf(M, __ldcg(base + tt * 260 + 128));
        float L = 0.f, A = 0.f;
        for (int tt = 0; tt < NSPLIT; ++tt) {
            float e = expf(__ldcg(base + tt * 260 + 128) - M);
            L += __ldcg(base + tt * 260 + 129) * e; A += __ldcg(base + tt * 260 + d) * e;
        }
        out[(2 * kvh + hh) * 128 + d] = f2bf(A / L);
    }
    if (d == 0) counters[kvh] = 0;
}

// ---------------------------------------------------------------------------------------------------------------
// kb_sample: kopt k_sample for B rows (grid = B, block = 256). Row b: logits + b * lstride, code -> code_out[b * cstride],
// embedding row -> emb_out + b * estride and (if given) x_out + b * 1024 (next CP step input).
extern "C" __global__ void __launch_bounds__(256) kb_sample(const unsigned short* __restrict__ logits_, int lstride,
                                                            const long long* __restrict__ seedp, int call_id, float inv_temp, int top_k,
                                                            const unsigned short* __restrict__ table, unsigned short* __restrict__ emb_out,
                                                            int estride, unsigned short* __restrict__ x_out,
                                                            long long* __restrict__ code_out, int cstride) {
    constexpr int PER = SV / 256;
    __shared__ unsigned hist[256];
    __shared__ unsigned sh_prefix, sh_rem;
    __shared__ float wbest[8]; __shared__ int widx[8]; __shared__ int sh_code;
    pdl_trigger(); pdl_wait();
    const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const unsigned short* logits = logits_ + (size_t)b * lstride;
    float x[PER]; unsigned key[PER];
    #pragma unroll
    for (int e = 0; e < PER; ++e) {
        x[e] = bf2f(logits[t * PER + e]) * inv_temp;
        unsigned bb = __float_as_uint(x[e]);
        key[e] = (bb >> 31) ? ~bb : (bb | 0x80000000u);
    }
    unsigned prefix = 0, mask = 0, rem = top_k;
    #pragma unroll 1
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[t] = 0;
        __syncthreads();
        #pragma unroll
        for (int e = 0; e < PER; ++e) if ((key[e] & mask) == prefix) atomicAdd(&hist[(key[e] >> shift) & 255u], 1u);
        __syncthreads();
        if (warp == 0) {
            unsigned c[8], s = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { c[i] = hist[255 - 8 * lane - i]; s += c[i]; }
            unsigned incl = s;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) { unsigned v = __shfl_up_sync(0xffffffff, incl, d); if (lane >= d) incl += v; }
            unsigned excl = incl - s;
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
        int rv = (int)philox_c0((unsigned)((call_id * 4096 + b) * SV + col), k0, k1);
        rv = rv < 0 ? -rv - 1 : rv;
        float u = fmaxf((float)rv * 4.6566127342e-10f, 1e-20f);
        float gmb = -slog(-slog(u));
        float sc = key[e] >= thr ? x[e] + gmb : -__int_as_float(0x7f800000);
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
        float bb = wbest[0]; int bi = widx[0];
        for (int ww = 1; ww < 8; ++ww) if (wbest[ww] > bb || (wbest[ww] == bb && widx[ww] < bi)) { bb = wbest[ww]; bi = widx[ww]; }
        sh_code = bi; code_out[(size_t)b * cstride] = bi;
    }
    __syncthreads();
    const int code = sh_code;
    const uint2 v = reinterpret_cast<const uint2*>(table + (size_t)code * 1024)[t];
    reinterpret_cast<uint2*>(emb_out + (size_t)b * estride)[t] = v;
    if (x_out) reinterpret_cast<uint2*>(x_out + (size_t)b * 1024)[t] = v;
}
