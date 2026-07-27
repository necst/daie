/* DAIE log2 — variant using Highway-style bit-trick range reduction.
 *
 * Replaces the "compare + masked multiply by 0.5" range reduction with a
 * single integer bit-add that pushes the binade boundary from 2.0 down to
 * the chosen threshold T. For T = 1.5 (this codebase's interval [0.75, 1.5])
 * the constants are exact and the trick collapses to ~4 ops:
 *
 *     xi' = xi + (bits(1.0) - bits(T/2))       // T = 1.5: + 0x00400000
 *     e   = (xi' >> 23) - 127                  // 0 if y_raw<T, else +1
 *     m   = bit_cast((xi' & 0x7FFFFF) + bits(T/2))  // T = 1.5: + 0x3F400000
 *
 * Why it generalises beyond sqrt(2): for ANY T in [1, 2) the offset
 * `bits(1) - bits(T/2)` is the value that, when added to the mantissa,
 * makes the integer carry land in the exponent field exactly at y_raw = T.
 * Sleef/Highway picked sqrt(2) because they want the symmetric interval;
 * we use 1.5 because the asymmetric interval gives a better max-ULP bound
 * (see Polynomials/compare_intervals.py). With T = 1.5 the constants are
 * single-bit / power-of-two-fraction values, so the reduction is exact
 * and produces a bit-identical reduced mantissa to the multiply path.
 *
 * Polynomial coefficients are copied verbatim from DAIE.c — only the
 * range-reduction prologue changes.
 */

#include "DAIE.h"

#ifndef DAIE_LOG2_BITREDUCE_POLY_GRADE
#define DAIE_LOG2_BITREDUCE_POLY_GRADE 8
#endif

#define DAIE_ARRAY_LEN(a) ((int)(sizeof(a) / sizeof((a)[0])))
#if DAIE_VECTOR_SIZE == 4u
#define DAIE_ZMM_CONST(x) { x, x, x, x }
#else
#define DAIE_ZMM_CONST(x) { \
    x, x, x, x, x, x, x, x, \
    x, x, x, x, x, x, x, x \
}
#endif

#if defined(__GNUC__) || defined(__clang__)
#define DAIE_ALWAYS_INLINE static inline __attribute__((always_inline))
#else
#define DAIE_ALWAYS_INLINE static inline
#endif

typedef uint32x4_t daie_br_mask32;

DAIE_ALWAYS_INLINE daie_br_mask32 daie_br_and(daie_br_mask32 a, daie_br_mask32 b) {
    return vandq_u32(a, b);
}

DAIE_ALWAYS_INLINE daie_br_mask32 daie_br_or(daie_br_mask32 a, daie_br_mask32 b) {
    return vorrq_u32(a, b);
}

DAIE_ALWAYS_INLINE daie_br_mask32 daie_br_not(daie_br_mask32 a) {
    return vmvnq_u32(a);
}

DAIE_ALWAYS_INLINE float32x4_t daie_br_select_f32(daie_br_mask32 mask,
                                                  float32x4_t yes,
                                                  float32x4_t no) {
    return vbslq_f32(mask, yes, no);
}

DAIE_ALWAYS_INLINE daie_br_mask32 daie_br_u32_eq(uint32x4_t a, uint32x4_t b) {
    return vceqq_u32(a, b);
}

DAIE_ALWAYS_INLINE daie_br_mask32 daie_br_u32_ne(uint32x4_t a, uint32x4_t b) {
    return daie_br_not(vceqq_u32(a, b));
}

DAIE_ALWAYS_INLINE daie_br_mask32 daie_br_f32_lt(float32x4_t a, float32x4_t b) {
    return vcltq_f32(a, b);
}

DAIE_ALWAYS_INLINE daie_vec_u32 daie_br_srli_u32(daie_vec_u32 a, int imm) {
    return vshlq_u32(a, vdupq_n_s32(-imm));
}

DAIE_ALWAYS_INLINE daie_vec_f32 daie_br_i32_to_f32(daie_vec_u32 a) {
    return vcvtq_f32_s32(vreinterpretq_s32_u32(a));
}

DAIE_ALWAYS_INLINE daie_vec_f32 daie_horner_bitreduce(daie_vec_f32 z, const daie_vec_f32 *c, int n) {
    daie_vec_f32 y = c[n - 1];
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 16
#endif
    for (int i = n - 2; i >= 0; --i) {
        y = vfmaq_f32(c[i], z, y);
    }
    return y;
}

DAIE_ALWAYS_INLINE daie_vec_f32 daie_log2_bitreduce_unsafe_impl(daie_vec_f32 x) {
#if DAIE_LOG2_BITREDUCE_POLY_GRADE == 8
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(1.359400015419376f),
        DAIE_ZMM_CONST(-0.6160347301014202f),
        DAIE_ZMM_CONST(0.3686525833546135f),
        DAIE_ZMM_CONST(-0.24729493667704086f),
        DAIE_ZMM_CONST(0.17659994703263662f),
        DAIE_ZMM_CONST(-0.12937329046230928f),
        DAIE_ZMM_CONST(0.09822031471220295f),
        DAIE_ZMM_CONST(-0.09495825436555692f),
        DAIE_ZMM_CONST(0.07728248455800077f),
    };
#elif DAIE_LOG2_BITREDUCE_POLY_GRADE == 10
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(1.3594000115488503f),
        DAIE_ZMM_CONST(-0.6160353753415031f),
        DAIE_ZMM_CONST(0.36865409656571996f),
        DAIE_ZMM_CONST(-0.24722764996197658f),
        DAIE_ZMM_CONST(0.17650671840518653f),
        DAIE_ZMM_CONST(-0.13123911841646874f),
        DAIE_ZMM_CONST(0.1002086449734943f),
        DAIE_ZMM_CONST(-0.07600639833851829f),
        DAIE_ZMM_CONST(0.060117596108324414f),
        DAIE_ZMM_CONST(-0.0636321642199026f),
        DAIE_ZMM_CONST(0.051525622030943484f),
    };
#else
#error "Unsupported DAIE_LOG2_BITREDUCE_POLY_GRADE (add the coeff block from DAIE.c)"
#endif

    /* ---- bit-trick range reduction ---- */
    daie_vec_u32 xi = vreinterpretq_u32_f32(x);

    /* Step 1: add (bits(1.0) - bits(0.75)) = 0x00400000 to push the binade
     * boundary from 2.0 down to 1.5. For x = m * 2^e with m in [1, 2):
     *   m in [1.0, 1.5): mantissa bit 22 was 0, now 1, exp unchanged
     *   m in [1.5, 2.0): mantissa bit 22 was 1, carries into exp, exp += 1 */
    daie_vec_u32 xi_shifted = vaddq_u32(xi, vdupq_n_u32(0x00400000));

    /* Step 2: exponent comes directly from the shifted bits (no compare,
     * no mask). For positive inputs the sign bit is 0, so (xi' >> 23) is
     * exactly the biased exponent after correction. */
    daie_vec_u32 exp_i = vsubq_u32(daie_br_srli_u32(xi_shifted, 23),
                                     vdupq_n_u32(127));

    /* Step 3: reattach the (possibly corrected) mantissa with exponent
     * biased to log2(0.75) = -1, i.e. add 0x3F400000. Using add (not OR)
     * because in the m in [1.0, 1.5) case the masked mantissa's bit 22 is
     * set and must carry into the exponent field to recover y = y_raw. */
    daie_vec_u32 mant_mask = vdupq_n_u32(0x007FFFFF);
    daie_vec_f32 m = vreinterpretq_f32_u32(vaddq_u32(
        vandq_u32(xi_shifted, mant_mask),
        vdupq_n_u32(0x3F400000)));
    /* m now lies in [0.75, 1.5) — bit-identical to the multiply path. */

    /* ---- polynomial evaluation: log2(m) = (m-1) * P(m - 1.125) ---- */
    daie_vec_f32 m1 = vsubq_f32(m, vdupq_n_f32(1.125f));
    daie_vec_f32 m2 = vsubq_f32(m, vdupq_n_f32(1.0f));
    daie_vec_f32 y = daie_horner_bitreduce(m1, coeffs, DAIE_ARRAY_LEN(coeffs));

    y = vmulq_f32(y, m2);
    daie_vec_f32 exp_f = daie_br_i32_to_f32(exp_i);
    return vaddq_f32(exp_f, y);
}

daie_vec_f32 daie_log2_bitreduce_unsafe(daie_vec_f32 x) {
    return daie_log2_bitreduce_unsafe_impl(x);
}

daie_vec_f32 daie_log2_bitreduce(daie_vec_f32 x) {
    const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const uint32x4_t mant_mask = vdupq_n_u32(0x007FFFFFu);
    const uint32x4_t inf_bits = vdupq_n_u32(0x7F800000u);

    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t abs_bits = vandq_u32(xi, abs_mask);
    uint32x4_t exp_bits = vandq_u32(xi, exp_mask);
    uint32x4_t mant_bits = vandq_u32(xi, mant_mask);

    daie_br_mask32 nan_mask =
        daie_br_and(daie_br_u32_eq(exp_bits, inf_bits),
                    daie_br_u32_ne(mant_bits, vdupq_n_u32(0)));
    daie_br_mask32 zero_mask = daie_br_u32_eq(abs_bits, vdupq_n_u32(0));
    daie_br_mask32 pos_inf_mask = daie_br_u32_eq(xi, inf_bits);
    daie_br_mask32 neg_mask = daie_br_and(daie_br_f32_lt(x, vdupq_n_f32(0.0f)),
                                          daie_br_not(zero_mask));
    daie_br_mask32 subnormal_input_mask =
        daie_br_and(daie_br_u32_eq(exp_bits, vdupq_n_u32(0)),
                    daie_br_u32_ne(mant_bits, vdupq_n_u32(0)));

    daie_br_mask32 invalid_mask = daie_br_or(nan_mask, neg_mask);
    daie_br_mask32 exception_mask = daie_br_or(daie_br_or(invalid_mask, zero_mask),
                                               pos_inf_mask);
    daie_br_mask32 valid_subnormal_input_mask =
        daie_br_and(subnormal_input_mask, daie_br_not(exception_mask));

    daie_vec_f32 result = daie_log2_bitreduce_unsafe_impl(x);
    daie_vec_f32 subnormal_result =
        vsubq_f32(daie_log2_bitreduce_unsafe_impl(vmulq_f32(x, vdupq_n_f32(8388608.0f))),
                  vdupq_n_f32(23.0f));
    result = daie_br_select_f32(valid_subnormal_input_mask, subnormal_result, result);
    result = daie_br_select_f32(invalid_mask, vreinterpretq_f32_u32(vdupq_n_u32(0x7FC00000u)), result);
    result = daie_br_select_f32(zero_mask, vreinterpretq_f32_u32(vdupq_n_u32(0xFF800000u)), result);
    result = daie_br_select_f32(pos_inf_mask, vreinterpretq_f32_u32(inf_bits), result);
    return result;
}
