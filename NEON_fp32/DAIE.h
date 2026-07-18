#ifndef DAIE_H
#define DAIE_H

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#include <stdint.h>

typedef float32x4_t daie_vec_f32;
typedef uint32x4_t daie_vec_u32;
typedef daie_vec_f32 __m512;   /* Compatibility for shared harnesses. */
typedef daie_vec_u32 __m512i;

#define _MM_FROUND_TO_NEAREST_INT 0
#define _MM_FROUND_TO_NEG_INF 1
#define _MM_FROUND_TO_POS_INF 2
#define _MM_FROUND_NO_EXC 0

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
static inline __m512 _mm512_loadu_ps(const float *p) { return vld1q_f32(p); }
static inline void _mm512_storeu_ps(float *p, __m512 a) { vst1q_f32(p, a); }

#define DAIE_VECTOR_SIZE 4u
#else
#include <immintrin.h>
typedef __m512 daie_vec_f32;
typedef __m512i daie_vec_u32;
#define DAIE_VECTOR_SIZE 16u
#endif

#define LOG2_E 1.4426950408889634f
#define LOG2_10 3.321928094887362f

daie_vec_f32 daie_floor(daie_vec_f32 x);
daie_vec_f32 daie_ceil(daie_vec_f32 x);
daie_vec_f32 daie_round(daie_vec_f32 x);

daie_vec_f32 daie_inv(daie_vec_f32 x);
daie_vec_f32 daie_inv_unsafe(daie_vec_f32 x);
daie_vec_f32 daie_div_unsafe(daie_vec_f32 a, daie_vec_f32 b);
daie_vec_f32 daie_div(daie_vec_f32 a, daie_vec_f32 b);

daie_vec_f32 daie_log2_unsafe(daie_vec_f32 x);
daie_vec_f32 daie_log2(daie_vec_f32 x);
daie_vec_f32 daie_log2_sleef_root_deg4(daie_vec_f32 x);
daie_vec_f32 daie_ln(daie_vec_f32 x);
daie_vec_f32 daie_log10(daie_vec_f32 x);

daie_vec_f32 daie_exp2_finite_core(daie_vec_f32 x);
daie_vec_f32 daie_exp2_unsafe(daie_vec_f32 x);
daie_vec_f32 daie_exp2(daie_vec_f32 x);
daie_vec_f32 daie_exp_unsafe(daie_vec_f32 x);
daie_vec_f32 daie_exp(daie_vec_f32 x);
daie_vec_f32 daie_exp10(daie_vec_f32 x);
daie_vec_f32 daie_pow(daie_vec_f32 base, daie_vec_f32 exp);

daie_vec_f32 daie_sigmoid_unsafe(daie_vec_f32 x);
daie_vec_f32 daie_softplus_unsafe(daie_vec_f32 x);
daie_vec_f32 daie_elu_unsafe(daie_vec_f32 x);
daie_vec_f32 sdaie_elu_unsafe(daie_vec_f32 x);

#endif
