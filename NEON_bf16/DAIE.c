#include "DAIE.h"

static inline bfloat16x4_t bf16_set1(float x) {
    return vcvt_bf16_f32(vdupq_n_f32(x));
}

static inline bfloat16x4_t bf16_from_bits_u16(uint16x4_t bits) {
    return vreinterpret_bf16_u16(bits);
}

static inline bfloat16x4_t bf16_from_bits(uint16_t bits) {
    return bf16_from_bits_u16(vdup_n_u16(bits));
}

static inline uint16x4_t bf16_to_bits_u16(bfloat16x4_t x) {
    return vreinterpret_u16_bf16(x);
}

static inline bfloat16x4_t bf16_sub(bfloat16x4_t a, bfloat16x4_t b) {
    return vcvt_bf16_f32(vsubq_f32(vcvt_f32_bf16(a), vcvt_f32_bf16(b)));
}

static inline bfloat16x4_t bf16_mul(bfloat16x4_t a, bfloat16x4_t b) {
    return vcvt_bf16_f32(vmulq_f32(vcvt_f32_bf16(a), vcvt_f32_bf16(b)));
}

static inline float32x4_t f32_horner_degree2(float32x4_t x,
                                             float c0,
                                             float c1,
                                             float c2) {
    float32x4_t y = vfmaq_f32(vdupq_n_f32(c1), x, vdupq_n_f32(c2));
    return vfmaq_f32(vdupq_n_f32(c0), x, y);
}

static inline bfloat16x4_t bf16_select_bits(uint16x4_t false_value,
                                            uint16x4_t true_value,
                                            uint16x4_t mask) {
    return bf16_from_bits_u16(vbsl_u16(mask, true_value, false_value));
}

static inline bfloat16x4_t bf16_select(bfloat16x4_t false_value,
                                       bfloat16x4_t true_value,
                                       uint16x4_t mask) {
    return bf16_select_bits(bf16_to_bits_u16(false_value),
                            bf16_to_bits_u16(true_value),
                            mask);
}

static inline uint16x4_t mask_not_u16(uint16x4_t mask) {
    return vmvn_u16(mask);
}

static inline uint16x4_t mask_and_u16(uint16x4_t a, uint16x4_t b) {
    return vand_u16(a, b);
}

static inline uint16x4_t mask_or_u16(uint16x4_t a, uint16x4_t b) {
    return vorr_u16(a, b);
}

static inline uint16x4_t mask_from_f32(uint32x4_t mask) {
    return vmovn_u32(mask);
}

static inline uint32x4_t mask_to_f32_bits(uint16x4_t mask) {
    uint32x4_t wide = vmovl_u16(mask);
    return vorrq_u32(wide, vshlq_n_u32(wide, 16));
}

static inline float32x4_t f32_select(float32x4_t false_value,
                                     float32x4_t true_value,
                                     uint16x4_t mask) {
    return vbslq_f32(mask_to_f32_bits(mask), true_value, false_value);
}

static inline uint16x4_t exp_bits_u16(uint16x4_t x) {
    return vshr_n_u16(vand_u16(x, vdup_n_u16(DAIE_BF16_EXP_MASK)), 7);
}

static inline int16x4_t exp_i16(uint16x4_t x) {
    return vsub_s16(vreinterpret_s16_u16(exp_bits_u16(x)), vdup_n_s16(127));
}

static inline bfloat16x4_t mant_bf16(uint16x4_t x) {
    uint16x4_t bits = vorr_u16(vand_u16(x, vdup_n_u16(DAIE_BF16_MANT_MASK)),
                               vdup_n_u16(0x3F80u));
    return bf16_from_bits_u16(bits);
}

static inline uint16x4_t abs_bits_u16(uint16x4_t x) {
    return vand_u16(x, vdup_n_u16(0x7FFFu));
}

static inline uint16x4_t mant_bits_u16(uint16x4_t x) {
    return vand_u16(x, vdup_n_u16(DAIE_BF16_MANT_MASK));
}

static inline uint16x4_t is_zero_u16(uint16x4_t x) {
    return vceq_u16(abs_bits_u16(x), vdup_n_u16(0u));
}

static inline uint16x4_t is_nan_u16(uint16x4_t x) {
    uint16x4_t exp_is_ff = vceq_u16(exp_bits_u16(x), vdup_n_u16(0x00FFu));
    uint16x4_t mant_nonzero = vcgt_u16(mant_bits_u16(x), vdup_n_u16(0u));
    return mask_and_u16(exp_is_ff, mant_nonzero);
}

static inline uint16x4_t is_inf_u16(uint16x4_t x) {
    return vceq_u16(abs_bits_u16(x), vdup_n_u16(DAIE_BF16_INF));
}

static inline uint16x4_t is_pos_inf_u16(uint16x4_t x) {
    return vceq_u16(x, vdup_n_u16(DAIE_BF16_INF));
}

static inline uint16x4_t is_neg_inf_u16(uint16x4_t x) {
    return vceq_u16(x, vdup_n_u16(DAIE_BF16_NEG_INF));
}

static inline uint16x4_t is_subnormal_u16(uint16x4_t x) {
    uint16x4_t exp_zero = vceq_u16(exp_bits_u16(x), vdup_n_u16(0u));
    uint16x4_t mant_nonzero = vcgt_u16(mant_bits_u16(x), vdup_n_u16(0u));
    return mask_and_u16(exp_zero, mant_nonzero);
}

static inline uint16x4_t sign_mask_u16(uint16x4_t x) {
    return vand_u16(x, vdup_n_u16(DAIE_BF16_SIGN_MASK));
}

static inline uint16x4_t is_negative_nonzero_u16(uint16x4_t x) {
    uint16x4_t sign_nonzero = vcgt_u16(sign_mask_u16(x), vdup_n_u16(0u));
    return mask_and_u16(sign_nonzero, mask_not_u16(is_zero_u16(x)));
}

static inline float32x4_t two_to_i32_f32(int32x4_t n) {
    uint32x4_t exp = vreinterpretq_u32_s32(vaddq_s32(n, vdupq_n_s32(127)));
    return vreinterpretq_f32_u32(vshlq_n_u32(exp, 23));
}

bfloat16x4_t daie_bf16_load_f32(const float *p) {
    return vcvt_bf16_f32(vld1q_f32(p));
}

void daie_bf16_store_f32(float *p, bfloat16x4_t x) {
    vst1q_f32(p, vcvt_f32_bf16(x));
}

void daie_bf16_store_bits(uint16_t *p, bfloat16x4_t x) {
    vst1_u16(p, bf16_to_bits_u16(x));
}

bfloat16x4_t inv_neon_bf16_unsafe(bfloat16x4_t x) {
    uint16x4_t xi = bf16_to_bits_u16(x);
    uint16x4_t sign = vand_u16(xi, vdup_n_u16(DAIE_BF16_SIGN_MASK));
    uint16x4_t recip_exp = vsub_u16(vdup_n_u16(254), exp_bits_u16(xi));
    uint16x4_t recip_bits = veor_u16(vshl_n_u16(recip_exp, 7), sign);
    float32x4_t recip_scale = vcvt_f32_bf16(bf16_from_bits_u16(recip_bits));

    float32x4_t z = vsubq_f32(vcvt_f32_bf16(mant_bf16(xi)), vdupq_n_f32(1.5f));
    float32x4_t y = f32_horner_degree2(z,
                                       0.6642146345163362f,
                                       -0.4852723651554719f,
                                       0.34313509114629925f);
    return vcvt_bf16_f32(vmulq_f32(y, recip_scale));
}

bfloat16x4_t log2_neon_bf16_unsafe(bfloat16x4_t x) {
    /* Highway-style bit-trick range reduction onto [0.75, 1.5).
     * For bf16 the offset is one bit: 0x0040 = bits(1.0) - bits(0.75).
     * Adding it makes the top mantissa bit (the 1.5 threshold bit)
     * carry into the exponent field exactly when the unreduced
     * mantissa is in [1.5, 2.0); the reduced mantissa is recovered
     * by additive reattach with bits(0.75) = 0x3F40. This avoids the
     * bf16 -> fp32 -> *0.5 -> bf16 round trip the old path performed. */
    uint16x4_t xi = bf16_to_bits_u16(x);
    uint16x4_t mant_bits_raw = vorr_u16(vand_u16(xi, vdup_n_u16(DAIE_BF16_MANT_MASK)),
                                        vdup_n_u16(0x3F80u));
    uint16x4_t mant_shifted = vadd_u16(mant_bits_raw, vdup_n_u16(0x0040u));
    int16x4_t de = vsub_s16(vreinterpret_s16_u16(vshr_n_u16(mant_shifted, 7)),
                            vdup_n_s16(127));               /* 0 or 1 */
    int16x4_t e_adjusted = vadd_s16(exp_i16(xi), de);
    uint16x4_t scaled_mant_bits = vadd_u16(
        vand_u16(mant_shifted, vdup_n_u16(DAIE_BF16_MANT_MASK)),
        vdup_n_u16(0x3F40u));
    float32x4_t m = vcvt_f32_bf16(bf16_from_bits_u16(scaled_mant_bits));
    float32x4_t m1 = vsubq_f32(m, vdupq_n_f32(1.125f));
    float32x4_t m2 = vsubq_f32(m, vdupq_n_f32(1.0f));
    float32x4_t y = f32_horner_degree2(m1,
                                       1.3584114154453202f,
                                       -0.6438678101774133f,
                                       0.40267437392727523f);
    float32x4_t poly_part = vmulq_f32(m2, y);

    int32x4_t e32 = vmovl_s16(e_adjusted);
    float32x4_t e_f32 = vcvtq_f32_s32(e32);
    return vcvt_bf16_f32(vaddq_f32(e_f32, poly_part));
}

static inline bfloat16x4_t exp2_neon_bf16_unsafe_f32(float32x4_t xf) {
    int32x4_t n_i = vcvtq_s32_f32(vrndmq_f32(vaddq_f32(xf, vdupq_n_f32(0.5f))));
    float32x4_t n_f = vcvtq_f32_s32(n_i);
    float32x4_t f = vsubq_f32(xf, n_f);
    float32x4_t y = f32_horner_degree2(f,
                                       1.000836353724743f,
                                       0.7035694388244741f,
                                       0.23693439403334715f);
    return vcvt_bf16_f32(vmulq_f32(two_to_i32_f32(n_i), y));
}

bfloat16x4_t exp2_neon_bf16_unsafe(bfloat16x4_t x) {
    return exp2_neon_bf16_unsafe_f32(vcvt_f32_bf16(x));
}

static bfloat16x4_t exp2_neon_bf16_checked_f32(float32x4_t xf,
                                               uint16x4_t special_bits,
                                               uint16x4_t flush_input_mask) {
    uint16x4_t nan_mask = is_nan_u16(special_bits);

    uint16x4_t uf_mask = mask_from_f32(vcleq_f32(xf, vdupq_n_f32(-134.0f)));
    uint16x4_t of_mask = mask_from_f32(vcgeq_f32(xf, vdupq_n_f32(128.0f)));
    uint16x4_t subnormal_output_mask = mask_and_u16(
        mask_from_f32(vcltq_f32(xf, vdupq_n_f32(-126.0f))),
        mask_not_u16(uf_mask));

    // pos_inf is subsumed by of_mask (+Inf >= 128) and neg_inf by uf_mask
    // (-Inf <= -134). They were re-checked separately for no reason.
    uint16x4_t special_mask = mask_or_u16(mask_or_u16(uf_mask, of_mask), nan_mask);

    // Early-out: high_boundary_candidate (xf in [127.5, 128)) plus all other
    // special masks. If empty, run the fast path on the raw input.
    uint16x4_t high_boundary_candidate = mask_and_u16(
        mask_from_f32(vcgeq_f32(xf, vdupq_n_f32(127.5f))),
        mask_not_u16(of_mask));
    uint16x4_t slow_mask = mask_or_u16(
        mask_or_u16(special_mask, flush_input_mask),
        mask_or_u16(subnormal_output_mask, high_boundary_candidate));
    if (vmaxv_u16(slow_mask) == 0u) {
        return exp2_neon_bf16_unsafe_f32(xf);
    }

    uint16x4_t zero_input_mask = mask_or_u16(special_mask, flush_input_mask);
    float32x4_t x_safe = f32_select(xf, vdupq_n_f32(0.0f), zero_input_mask);
    int32x4_t n_safe = vcvtq_s32_f32(vrndmq_f32(vaddq_f32(x_safe, vdupq_n_f32(0.5f))));
    uint16x4_t high_boundary_mask = vmovn_u32(vceqq_s32(n_safe, vdupq_n_s32(128)));

    // Group the two disjoint-mask input shifts into one add.
    float32x4_t input_shift = f32_select(vdupq_n_f32(0.0f),
                                         vdupq_n_f32(8.0f), subnormal_output_mask);
    input_shift = f32_select(input_shift, vdupq_n_f32(-1.0f), high_boundary_mask);
    x_safe = vaddq_f32(x_safe, input_shift);

    bfloat16x4_t result = exp2_neon_bf16_unsafe_f32(x_safe);

    // Group the two disjoint-mask output 2^k scales into one mul.
    bfloat16x4_t output_scale = bf16_select(bf16_set1(1.0f),
                                            bf16_set1(0.00390625f),
                                            subnormal_output_mask);
    output_scale = bf16_select(output_scale, bf16_set1(2.0f), high_boundary_mask);
    result = bf16_mul(result, output_scale);

    // uf already covers neg_inf; of already covers pos_inf. The trailing
    // pos_inf/neg_inf selects were re-writing the same constants — dropped.
    result = bf16_select(result, bf16_from_bits(0x0000u), uf_mask);
    result = bf16_select(result, bf16_from_bits(DAIE_BF16_INF), of_mask);
    result = bf16_select(result, bf16_from_bits_u16(special_bits), nan_mask);
    return result;
}

static bfloat16x4_t inv_neon_bf16(bfloat16x4_t x) {
    uint16x4_t xi = bf16_to_bits_u16(x);
    uint16x4_t nan_mask = is_nan_u16(xi);
    uint16x4_t zero_mask = is_zero_u16(xi);
    uint16x4_t inf_mask = is_inf_u16(xi);
    uint16x4_t subnormal_input_mask = is_subnormal_u16(xi);
    uint16x4_t subnormal_output_mask = vcge_u16(abs_bits_u16(xi), vdup_n_u16(0x7E80u));
    uint16x4_t reciprocal_overflow_mask = mask_and_u16(
        vcgt_u16(abs_bits_u16(xi), vdup_n_u16(0u)),
        vcle_u16(abs_bits_u16(xi), vdup_n_u16(0x0020u)));

    // Early-out: subnormal_output covers inf/nan, subnormal_input covers
    // reciprocal_overflow, so the union reduces to three masks.
    uint16x4_t slow_mask = mask_or_u16(mask_or_u16(zero_mask, subnormal_input_mask),
                                       subnormal_output_mask);
    if (vmaxv_u16(slow_mask) == 0u) {
        return inv_neon_bf16_unsafe(x);
    }

    // Build one per-lane 2^k scale, reuse for input and output corrections
    // (subnormal_output and subnormal_input masks are disjoint).
    bfloat16x4_t scale = bf16_set1(1.0f);
    scale = bf16_select(scale, bf16_set1(0.00390625f), subnormal_output_mask);
    scale = bf16_select(scale, bf16_set1(256.0f), subnormal_input_mask);

    bfloat16x4_t x_adjusted = bf16_mul(x, scale);
    bfloat16x4_t result = inv_neon_bf16_unsafe(x_adjusted);
    result = bf16_mul(result, scale);

    uint16x4_t sign = sign_mask_u16(xi);
    bfloat16x4_t signed_inf = bf16_from_bits_u16(vorr_u16(vdup_n_u16(DAIE_BF16_INF), sign));
    bfloat16x4_t signed_zero = bf16_from_bits_u16(sign);

    result = bf16_select(result, bf16_from_bits(DAIE_BF16_NAN), nan_mask);
    result = bf16_select(result, signed_inf, zero_mask);
    result = bf16_select(result, signed_inf, reciprocal_overflow_mask);
    result = bf16_select(result, signed_zero, inf_mask);
    return result;
}

static bfloat16x4_t log2_neon_bf16(bfloat16x4_t x) {
    uint16x4_t xi = bf16_to_bits_u16(x);
    uint16x4_t nan_mask = is_nan_u16(xi);
    uint16x4_t zero_mask = is_zero_u16(xi);
    uint16x4_t pos_inf_mask = is_pos_inf_u16(xi);
    uint16x4_t subnormal_input_mask = is_subnormal_u16(xi);
    uint16x4_t neg_mask = is_negative_nonzero_u16(xi);

    // neg_inf is a subset of neg_mask (negative non-zero). Drop it from the OR
    // and skip building neg_inf_mask altogether.
    uint16x4_t invalid_mask = mask_or_u16(nan_mask, neg_mask);
    uint16x4_t exception_mask = mask_or_u16(mask_or_u16(invalid_mask, zero_mask), pos_inf_mask);

    // Early-out: slow_mask = exception | subnormal_input.
    uint16x4_t slow_mask = mask_or_u16(exception_mask, subnormal_input_mask);
    if (vmaxv_u16(slow_mask) == 0u) {
        return log2_neon_bf16_unsafe(x);
    }

    uint16x4_t valid_subnormal_mask = mask_and_u16(subnormal_input_mask,
                                                   mask_not_u16(exception_mask));

    bfloat16x4_t x_safe = bf16_select(x, bf16_set1(1.0f), exception_mask);
    x_safe = bf16_select(x_safe, bf16_mul(x, bf16_set1(256.0f)),
                         valid_subnormal_mask);

    bfloat16x4_t result = log2_neon_bf16_unsafe(x_safe);
    result = bf16_select(result, bf16_sub(result, bf16_set1(8.0f)),
                         valid_subnormal_mask);

    result = bf16_select(result, bf16_from_bits(DAIE_BF16_NAN), invalid_mask);
    result = bf16_select(result, bf16_from_bits(DAIE_BF16_NEG_INF), zero_mask);
    result = bf16_select(result, bf16_from_bits(DAIE_BF16_INF), pos_inf_mask);
    return result;
}

static bfloat16x4_t exp2_neon_bf16(bfloat16x4_t x) {
    uint16x4_t xi = bf16_to_bits_u16(x);
    uint16x4_t subnormal_input_mask = is_subnormal_u16(xi);
    return exp2_neon_bf16_checked_f32(vcvt_f32_bf16(x), xi, subnormal_input_mask);
}

__m512 inv_avx512_unsafe(__m512 x) {
    return inv_neon_bf16_unsafe(x);
}

__m512 inv_avx512(__m512 x) {
    return inv_neon_bf16(x);
}

__m512 log2_avx512_unsafe(__m512 x) {
    return log2_neon_bf16_unsafe(x);
}

__m512 log2_avx512(__m512 x) {
    return log2_neon_bf16(x);
}

__m512 exp2_avx512_unsafe(__m512 x) {
    return exp2_neon_bf16_unsafe(x);
}

__m512 exp2_avx512(__m512 x) {
    return exp2_neon_bf16(x);
}

/* Direct range reduction for e^x, mirroring NEON_fp32/DAIE.c. The old path
 * routed through exp2(x*log2e): forming x*log2e rounds once in float32, and
 * exp2's exponential sensitivity magnifies that error. Reducing in the original
 * domain -- e^x = 2^k * e^r, k = round(x*log2e), r = x - k*ln2 with a two-part
 * (hi/lo) ln2 so k*hi is exact in float32 -- keeps the internal float32 value
 * accurate before the final round to bfloat16. (bfloat16's 7-bit mantissa is
 * the ultimate precision floor here, so this matches fp32 for consistency more
 * than for measurable bf16 accuracy.) Coeffs from Polynomials/exp_fit.ipynb
 * (e^r direct fit, degree 6). */
static inline float32x4_t exp_core_e_f32(float32x4_t r) {
    float32x4_t y = vdupq_n_f32(0.0013794039464323738f);
    y = vfmaq_f32(vdupq_n_f32(0.00837151401165137f), y, r);
    y = vfmaq_f32(vdupq_n_f32(0.04166889555438921f), y, r);
    y = vfmaq_f32(vdupq_n_f32(0.1666646175061993f), y, r);
    y = vfmaq_f32(vdupq_n_f32(0.49999989139419376f), y, r);
    y = vfmaq_f32(vdupq_n_f32(1.000000026303844f), y, r);
    y = vfmaq_f32(vdupq_n_f32(1.0000000009203065f), y, r);
    return y;
}

// e^x in float32; k_bias is added into the exponent (exact) so the checked path
// can steer subnormal/overflow outputs without perturbing the reduced r.
static inline float32x4_t exp_e_reduce_f32(float32x4_t xf, int32x4_t k_bias) {
    int32x4_t k_i = vcvtq_s32_f32(vrndmq_f32(
        vaddq_f32(vmulq_f32(xf, vdupq_n_f32(1.4426950408889634f)), vdupq_n_f32(0.5f))));
    float32x4_t k_f = vcvtq_f32_s32(k_i);
    float32x4_t r = vsubq_f32(xf, vmulq_f32(k_f, vdupq_n_f32(0.693359375f)));
    r = vsubq_f32(r, vmulq_f32(k_f, vdupq_n_f32(-2.1219444005469057e-04f)));
    float32x4_t y = exp_core_e_f32(r);
    return vmulq_f32(two_to_i32_f32(vaddq_s32(k_i, k_bias)), y);
}

static inline bfloat16x4_t exp_neon_bf16_unsafe_f32(float32x4_t xf) {
    return vcvt_bf16_f32(exp_e_reduce_f32(xf, vdupq_n_s32(0)));
}

static bfloat16x4_t exp_neon_bf16_checked_f32(float32x4_t xf,
                                              uint16x4_t special_bits) {
    uint16x4_t nan_mask = is_nan_u16(special_bits);

    // e^x thresholds = base-2 thresholds * ln2. bf16 underflows to 0 below
    // 2^-134 (uf = -134*ln2); subnormal below 2^-126 (sub = -126*ln2); 2^k
    // itself overflows at k=128 (of = 128*ln2), boundary at 127.5*ln2.
    uint16x4_t uf_mask = mask_from_f32(vcleq_f32(xf, vdupq_n_f32(-92.881722f)));
    uint16x4_t of_mask = mask_from_f32(vcgeq_f32(xf, vdupq_n_f32(88.722839f)));
    uint16x4_t subnormal_output_mask = mask_and_u16(
        mask_from_f32(vcltq_f32(xf, vdupq_n_f32(-87.336545f))),
        mask_not_u16(uf_mask));
    uint16x4_t high_boundary_mask = mask_and_u16(
        mask_from_f32(vcgeq_f32(xf, vdupq_n_f32(88.376266f))),
        mask_not_u16(of_mask));

    uint16x4_t special_mask = mask_or_u16(mask_or_u16(uf_mask, of_mask), nan_mask);
    uint16x4_t slow_mask = mask_or_u16(
        special_mask, mask_or_u16(subnormal_output_mask, high_boundary_mask));
    if (vmaxv_u16(slow_mask) == 0u) {
        return exp_neon_bf16_unsafe_f32(xf);
    }

    float32x4_t x_safe = f32_select(xf, vdupq_n_f32(0.0f), special_mask);

    // Steer the exponent by an integer bias (exact) instead of shifting x.
    // Subnormal: k += 24, out *= 2^-24. High boundary: k -= 1, out *= 2.
    int32x4_t k_bias = vdupq_n_s32(0);
    k_bias = vbslq_s32(mask_to_f32_bits(subnormal_output_mask), vdupq_n_s32(24), k_bias);
    k_bias = vbslq_s32(mask_to_f32_bits(high_boundary_mask), vdupq_n_s32(-1), k_bias);

    float32x4_t core = exp_e_reduce_f32(x_safe, k_bias);
    float32x4_t output_scale = f32_select(vdupq_n_f32(1.0f),
                                          vdupq_n_f32(5.9604644775390625e-08f),
                                          subnormal_output_mask);
    output_scale = f32_select(output_scale, vdupq_n_f32(2.0f), high_boundary_mask);
    bfloat16x4_t result = vcvt_bf16_f32(vmulq_f32(core, output_scale));

    result = bf16_select(result, bf16_from_bits(0x0000u), uf_mask);
    result = bf16_select(result, bf16_from_bits(DAIE_BF16_INF), of_mask);
    result = bf16_select(result, bf16_from_bits_u16(special_bits), nan_mask);
    return result;
}

__m512 exp_avx512_unsafe(__m512 x) {
    return exp_neon_bf16_unsafe_f32(vcvt_f32_bf16(x));
}

__m512 exp_avx512(__m512 x) {
    return exp_neon_bf16_checked_f32(vcvt_f32_bf16(x), bf16_to_bits_u16(x));
}
