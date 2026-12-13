// SPDX-License-Identifier: Apache-2.0
// L2 eviction priority hints for packed weight loads. No context-wide cache changes.
#if HINT
__device__ __forceinline__ unsigned long long l2_policy() {
    unsigned long long policy;
#if HINT == 2
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
#else
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
#endif
    return policy;
}
#endif

__device__ __forceinline__ int2 load_weight(const int2 *ptr) {
#if HINT
    int2 q;
    const auto policy = l2_policy();
    asm("ld.global.L2::cache_hint.v2.s32 {%0, %1}, [%2], %3;"
        : "=r"(q.x), "=r"(q.y) : "l"(ptr), "l"(policy));
    return q;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ unsigned load_weight(const unsigned *ptr) {
#if HINT
    unsigned q;
    const auto policy = l2_policy();
    asm("ld.global.L2::cache_hint.b32 %0, [%1], %2;"
        : "=r"(q) : "l"(ptr), "l"(policy));
    return q;
#else
    return *ptr;
#endif
}

__device__ __forceinline__ float load_scale(const float *ptr) {
#if HINT
    return __uint_as_float(load_weight(reinterpret_cast<const unsigned *>(ptr)));
#else
    return *ptr;
#endif
}
