#ifndef DAIE_H
#define DAIE_H

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#include <stdint.h>

typedef float32x4_t __m512;
typedef uint32x4_t __m512i;
typedef uint8_t __mmask16;

#define _CMP_EQ_OQ 0
#define _CMP_LT_OQ 1
#define _CMP_LE_OQ 2
#define _CMP_GT_OQ 3
#define _CMP_GE_OQ 4
#define _MM_FROUND_TO_NEAREST_INT 0
#define _MM_FROUND_TO_NEG_INF 1
#define _MM_FROUND_TO_POS_INF 2
#define _MM_FROUND_NO_EXC 0

static inline uint32x4_t daie_neon_mask_vec(__mmask16 mask) {
    const uint32_t lane_mask[4] = {
        (mask & 1u) ? UINT32_MAX : 0u,
        (mask & 2u) ? UINT32_MAX : 0u,
        (mask & 4u) ? UINT32_MAX : 0u,
        (mask & 8u) ? UINT32_MAX : 0u,
    };
    return vld1q_u32(lane_mask);
}

static inline __mmask16 daie_neon_movemask_u32(uint32x4_t v) {
    uint32_t lanes[4];
    vst1q_u32(lanes, v);
    return (__mmask16)((lanes[0] ? 1u : 0u) |
                       (lanes[1] ? 2u : 0u) |
                       (lanes[2] ? 4u : 0u) |
                       (lanes[3] ? 8u : 0u));
}

static inline __m512 _mm512_set1_ps(float x) { return vdupq_n_f32(x); }
static inline __m512 _mm512_setzero_ps(void) { return vdupq_n_f32(0.0f); }
static inline __m512i _mm512_set1_epi32(int x) { return vdupq_n_u32((uint32_t)x); }
static inline __m512i _mm512_setzero_si512(void) { return vdupq_n_u32(0u); }
static inline __m512i _mm512_castps_si512(__m512 x) { return vreinterpretq_u32_f32(x); }
static inline __m512 _mm512_castsi512_ps(__m512i x) { return vreinterpretq_f32_u32(x); }
static inline __m512i _mm512_and_si512(__m512i a, __m512i b) { return vandq_u32(a, b); }
static inline __m512i _mm512_or_si512(__m512i a, __m512i b) { return vorrq_u32(a, b); }
static inline __m512i _mm512_xor_si512(__m512i a, __m512i b) { return veorq_u32(a, b); }
static inline __m512i _mm512_add_epi32(__m512i a, __m512i b) { return vaddq_u32(a, b); }
static inline __m512i _mm512_sub_epi32(__m512i a, __m512i b) { return vsubq_u32(a, b); }
static inline __m512 _mm512_add_ps(__m512 a, __m512 b) { return vaddq_f32(a, b); }
static inline __m512 _mm512_sub_ps(__m512 a, __m512 b) { return vsubq_f32(a, b); }
static inline __m512 _mm512_mul_ps(__m512 a, __m512 b) { return vmulq_f32(a, b); }
static inline __m512 _mm512_fmadd_ps(__m512 a, __m512 b, __m512 c) { return vfmaq_f32(c, a, b); }
static inline __m512i _mm512_srli_epi32(__m512i a, int imm) { return vshlq_u32(a, vdupq_n_s32(-imm)); }
static inline __m512i _mm512_slli_epi32(__m512i a, int imm) { return vshlq_u32(a, vdupq_n_s32(imm)); }
static inline __m512i _mm512_srlv_epi32(__m512i a, __m512i shift) {
    return vshlq_u32(a, vnegq_s32(vreinterpretq_s32_u32(shift)));
}
static inline __m512 _mm512_cvtepi32_ps(__m512i a) { return vcvtq_f32_s32(vreinterpretq_s32_u32(a)); }
static inline __m512i _mm512_cvt_roundps_epi32(__m512 a, int rounding) {
    (void)rounding;
    return vreinterpretq_u32_s32(vcvtnq_s32_f32(a));
}
static inline __m512 _mm512_roundscale_ps(__m512 a, int rounding) {
    switch (rounding & 3) {
    case _MM_FROUND_TO_NEG_INF: return vrndmq_f32(a);
    case _MM_FROUND_TO_POS_INF: return vrndpq_f32(a);
    default: return vrndnq_f32(a);
    }
}
static inline __mmask16 _mm512_cmpeq_epi32_mask(__m512i a, __m512i b) {
    return daie_neon_movemask_u32(vceqq_u32(a, b));
}
static inline __mmask16 _mm512_cmpneq_epi32_mask(__m512i a, __m512i b) {
    return (__mmask16)(~_mm512_cmpeq_epi32_mask(a, b) & 0x0fu);
}
static inline __mmask16 _mm512_cmpge_epu32_mask(__m512i a, __m512i b) {
    return daie_neon_movemask_u32(vcgeq_u32(a, b));
}
static inline __mmask16 _mm512_cmp_ps_mask(__m512 a, __m512 b, int cmp) {
    switch (cmp) {
    case _CMP_EQ_OQ: return daie_neon_movemask_u32(vceqq_f32(a, b));
    case _CMP_LT_OQ: return daie_neon_movemask_u32(vcltq_f32(a, b));
    case _CMP_LE_OQ: return daie_neon_movemask_u32(vcleq_f32(a, b));
    case _CMP_GT_OQ: return daie_neon_movemask_u32(vcgtq_f32(a, b));
    case _CMP_GE_OQ: return daie_neon_movemask_u32(vcgeq_f32(a, b));
    default: return 0;
    }
}
static inline __m512 _mm512_mask_mov_ps(__m512 src, __mmask16 mask, __m512 a) {
    return vbslq_f32(daie_neon_mask_vec(mask), a, src);
}
static inline __m512i _mm512_mask_mov_epi32(__m512i src, __mmask16 mask, __m512i a) {
    return vbslq_u32(daie_neon_mask_vec(mask), a, src);
}
static inline __m512i _mm512_mask_set1_epi32(__m512i src, __mmask16 mask, int a) {
    return _mm512_mask_mov_epi32(src, mask, _mm512_set1_epi32(a));
}
static inline __m512 _mm512_mask_mul_ps(__m512 src, __mmask16 mask, __m512 a, __m512 b) {
    return _mm512_mask_mov_ps(src, mask, vmulq_f32(a, b));
}
static inline __m512 _mm512_mask_add_ps(__m512 src, __mmask16 mask, __m512 a, __m512 b) {
    return _mm512_mask_mov_ps(src, mask, vaddq_f32(a, b));
}
static inline __m512 _mm512_mask_sub_ps(__m512 src, __mmask16 mask, __m512 a, __m512 b) {
    return _mm512_mask_mov_ps(src, mask, vsubq_f32(a, b));
}
static inline __m512 _mm512_mask_blend_ps(__mmask16 mask, __m512 a, __m512 b) {
    return vbslq_f32(daie_neon_mask_vec(mask), b, a);
}
static inline __m512 _mm512_loadu_ps(const float *p) { return vld1q_f32(p); }
static inline void _mm512_storeu_ps(float *p, __m512 a) { vst1q_f32(p, a); }

#define DAIE_VECTOR_SIZE 4u
#else
#include <immintrin.h>
#define DAIE_VECTOR_SIZE 16u
#endif

#define LOG2_E 1.4426950408889634f
#define LOG2_10 3.321928094887362f

__m512 floor_avx512(__m512 x);
__m512 ceil_avx512(__m512 x);
__m512 round_avx512(__m512 x);

__m512 inv_avx512(__m512 x);
__m512 inv_avx512_unsafe(__m512 x);
__m512 div_avx512_unsafe(__m512 a, __m512 b);
__m512 div_avx512(__m512 a, __m512 b);

__m512 log2_avx512_unsafe(__m512 x);
__m512 log2_avx512(__m512 x);
__m512 ln_avx512(__m512 x);
__m512 log10_avx512(__m512 x);

__m512 exp2_finite_core_avx512(__m512 x);
__m512 exp2_avx512_unsafe(__m512 x);
__m512 exp2_avx512(__m512 x);
__m512 exp_avx512_unsafe(__m512 x);
__m512 exp_avx512(__m512 x);
__m512 exp10_avx512(__m512 x);
__m512 pow_avx512(__m512 base, __m512 exp);

__m512 sigmoid_avx512_unsafe(__m512 x);
__m512 softplus_avx512_unsafe(__m512 x);
__m512 elu_avx512_unsafe(__m512 x);
__m512 selu_avx512_unsafe(__m512 x);

#endif
