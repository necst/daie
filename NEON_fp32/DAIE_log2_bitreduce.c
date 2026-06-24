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

DAIE_ALWAYS_INLINE __m512 daie_horner_bitreduce(__m512 z, const __m512 *c, int n) {
    __m512 y = c[n - 1];
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 16
#endif
    for (int i = n - 2; i >= 0; --i) {
        y = _mm512_fmadd_ps(z, y, c[i]);
    }
    return y;
}

DAIE_ALWAYS_INLINE __m512 daie_log2_bitreduce_unsafe_impl(__m512 x) {
#if DAIE_LOG2_BITREDUCE_POLY_GRADE == 8
    static const __m512 coeffs[] = {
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
    static const __m512 coeffs[] = {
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
    __m512i xi = _mm512_castps_si512(x);

    /* Step 1: add (bits(1.0) - bits(0.75)) = 0x00400000 to push the binade
     * boundary from 2.0 down to 1.5. For x = m * 2^e with m in [1, 2):
     *   m in [1.0, 1.5): mantissa bit 22 was 0, now 1, exp unchanged
     *   m in [1.5, 2.0): mantissa bit 22 was 1, carries into exp, exp += 1 */
    __m512i xi_shifted = _mm512_add_epi32(xi, _mm512_set1_epi32(0x00400000));

    /* Step 2: exponent comes directly from the shifted bits (no compare,
     * no mask). For positive inputs the sign bit is 0, so (xi' >> 23) is
     * exactly the biased exponent after correction. */
    __m512i exp_i = _mm512_sub_epi32(_mm512_srli_epi32(xi_shifted, 23),
                                     _mm512_set1_epi32(127));

    /* Step 3: reattach the (possibly corrected) mantissa with exponent
     * biased to log2(0.75) = -1, i.e. add 0x3F400000. Using add (not OR)
     * because in the m in [1.0, 1.5) case the masked mantissa's bit 22 is
     * set and must carry into the exponent field to recover y = y_raw. */
    __m512i mant_mask = _mm512_set1_epi32(0x007FFFFF);
    __m512 m = _mm512_castsi512_ps(_mm512_add_epi32(
        _mm512_and_si512(xi_shifted, mant_mask),
        _mm512_set1_epi32(0x3F400000)));
    /* m now lies in [0.75, 1.5) — bit-identical to the multiply path. */

    /* ---- polynomial evaluation: log2(m) = (m-1) * P(m - 1.125) ---- */
    __m512 m1 = _mm512_sub_ps(m, _mm512_set1_ps(1.125f));
    __m512 m2 = _mm512_sub_ps(m, _mm512_set1_ps(1.0f));
    __m512 y = daie_horner_bitreduce(m1, coeffs, DAIE_ARRAY_LEN(coeffs));

    y = _mm512_mul_ps(y, m2);
    __m512 exp_f = _mm512_cvtepi32_ps(exp_i);
    return _mm512_add_ps(exp_f, y);
}

__m512 daie_log2_bitreduce_unsafe(__m512 x) {
    return daie_log2_bitreduce_unsafe_impl(x);
}

/* Safe wrapper mirroring DAIE.c's exception handling. */
__m512 daie_log2_bitreduce(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFFu);
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000u);
    const __m512i mant_mask = _mm512_set1_epi32(0x007FFFFFu);
    const __m512i inf_bits = _mm512_set1_epi32(0x7F800000u);
    const __m512i neg_inf_bits = _mm512_set1_epi32(0xFF800000u);
    const __m512i nan_bits = _mm512_set1_epi32(0x7FC00000u);

    __m512i xi = _mm512_castps_si512(x);
    __m512i abs_bits = _mm512_and_si512(xi, abs_mask);
    __m512i exp_bits = _mm512_and_si512(xi, exp_mask);
    __m512i mant_bits = _mm512_and_si512(xi, mant_mask);

    __mmask16 nan_mask = _mm512_cmpeq_epi32_mask(exp_bits, inf_bits) &
                         _mm512_cmpneq_epi32_mask(mant_bits, _mm512_setzero_si512());
    __mmask16 zero_mask = _mm512_cmpeq_epi32_mask(abs_bits, _mm512_setzero_si512());
    __mmask16 pos_inf_mask = _mm512_cmpeq_epi32_mask(xi, inf_bits);
    __mmask16 neg_mask = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ) & ~zero_mask;
    __mmask16 subnormal_input_mask = _mm512_cmpeq_epi32_mask(exp_bits, _mm512_setzero_si512()) &
                                      _mm512_cmpneq_epi32_mask(mant_bits, _mm512_setzero_si512());

    __mmask16 invalid_mask = nan_mask | neg_mask;
    __mmask16 exception_mask = invalid_mask | zero_mask | pos_inf_mask;
    __mmask16 slow_mask = exception_mask | subnormal_input_mask;
    if (slow_mask == 0) {
        return daie_log2_bitreduce_unsafe_impl(x);
    }

    __m512 x_safe = _mm512_mask_mov_ps(x, exception_mask, one);
    __mmask16 valid_subnormal_input_mask = subnormal_input_mask & ~exception_mask;
    x_safe = _mm512_mask_mul_ps(x_safe, valid_subnormal_input_mask, x, _mm512_set1_ps(8388608.0f));
    __m512 result = daie_log2_bitreduce_unsafe_impl(x_safe);
    result = _mm512_mask_sub_ps(result, valid_subnormal_input_mask, result, _mm512_set1_ps(23.0f));

    result = _mm512_mask_mov_ps(result, invalid_mask, _mm512_castsi512_ps(nan_bits));
    result = _mm512_mask_mov_ps(result, zero_mask, _mm512_castsi512_ps(neg_inf_bits));
    result = _mm512_mask_mov_ps(result, pos_inf_mask, _mm512_castsi512_ps(inf_bits));
    return result;
}
