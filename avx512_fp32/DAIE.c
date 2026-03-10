#include "DAIE.h"

// INVERSE AND DIVISION APPROXIMATION USING POLYNOMIALS

__m512 vector_inv_avx512(__m512 x) {
    const __m512 c0 = _mm512_set1_ps(0.6666666660510323f);
    const __m512 c1 = _mm512_set1_ps(-0.4444444415975372f);
    const __m512 c2 = _mm512_set1_ps(0.29629648649158374f);
    const __m512 c3 = _mm512_set1_ps(-0.19753120220631673f);
    const __m512 c4 = _mm512_set1_ps(0.13167786271017856f);
    const __m512 c5 = _mm512_set1_ps(-0.08778017153381379f);
    const __m512 c6 = _mm512_set1_ps(0.05869430665632221f);
    const __m512 c7 = _mm512_set1_ps(-0.039178803302227234f);
    const __m512 c8 = _mm512_set1_ps(0.02470066621040798f);
    const __m512 c9 = _mm512_set1_ps(-0.016259052660005616f);
    const __m512 c10 = _mm512_set1_ps(0.016135657605282863f);
    const __m512 c11 = _mm512_set1_ps(-0.011074939861120285f);

    __m512i xi = _mm512_castps_si512(x);

    // 1. Extract exponent and build reciprocal power-of-two scale.
    __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __m512i exp_i    = _mm512_srli_epi32(_mm512_and_si512(xi, exp_mask), 23);
    __m512i recip_exp_i = _mm512_sub_epi32(_mm512_set1_epi32(254), exp_i);
    __m512 recip_scale = _mm512_castsi512_ps(_mm512_slli_epi32(recip_exp_i, 23));

    // 2. Extract Mantissa [1.0, 2.0)
    __m512i mant_mask= _mm512_set1_epi32(0x007FFFFF);
    __m512  m = _mm512_castsi512_ps(_mm512_or_si512(
                _mm512_and_si512(xi, mant_mask),
                _mm512_set1_epi32(0x3F800000)));

    // 3. Get sign
    __m512i sign_mask = _mm512_set1_epi32(0x80000000);
    __m512i sign_i    = _mm512_and_si512(xi, sign_mask);
    
    // 4. Polynomial evaluation on shifted variable z = m - 1.5.
    __m512 z = _mm512_sub_ps(m, _mm512_set1_ps(1.5f));
    __m512 y = c11;
    y = _mm512_fmadd_ps(z, y, c10);
    y = _mm512_fmadd_ps(z, y, c9);
    y = _mm512_fmadd_ps(z, y, c8);
    y = _mm512_fmadd_ps(z, y, c7);
    y = _mm512_fmadd_ps(z, y, c6);
    y = _mm512_fmadd_ps(z, y, c5);
    y = _mm512_fmadd_ps(z, y, c4);
    y = _mm512_fmadd_ps(z, y, c3);
    y = _mm512_fmadd_ps(z, y, c2);
    y = _mm512_fmadd_ps(z, y, c1);
    y = _mm512_fmadd_ps(z, y, c0);

    // 5. Combine polynomial reciprocal mantissa with reciprocal exponent scale.
    __m512 result = _mm512_mul_ps(y, recip_scale);
    __m512i result_i = _mm512_xor_si512(_mm512_castps_si512(result), sign_i);
    result = _mm512_castsi512_ps(result_i);

    return result;
}

__m512 vector_div_avx512(__m512 a, __m512 b) {
    return _mm512_mul_ps(a, vector_inv_avx512(b));
}

// LOGARITHM APPROXIMATION USING POLYNOMIALS

__m512 vector_log2_avx512(__m512 x) {
    const __m512 c0 = _mm512_set1_ps(1.3594000154191375f);
    const __m512 c1 = _mm512_set1_ps(-0.6160347301047957f);
    const __m512 c2 = _mm512_set1_ps(0.36865258341573437f);
    const __m512 c3 = _mm512_set1_ps(-0.24729493646558984f);
    const __m512 c4 = _mm512_set1_ps(0.1765999446581687f);
    const __m512 c5 = _mm512_set1_ps(-0.1293732937214226f);
    const __m512 c6 = _mm512_set1_ps(0.09822034383247866f);
    const __m512 c7 = _mm512_set1_ps(-0.0949582401640494f);
    const __m512 c8 = _mm512_set1_ps(0.07728237402407921f);

    __m512i xi = _mm512_castps_si512(x);

    // 1. Extract Exponent (Standard)
    __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __m512i exp_i    = _mm512_srli_epi32(_mm512_and_si512(xi, exp_mask), 23);
    __m512i bias     = _mm512_set1_epi32(127);
    exp_i            = _mm512_sub_epi32(exp_i, bias);

    // 2. Extract Mantissa [1.0, 2.0)
    __m512i mant_mask= _mm512_set1_epi32(0x007FFFFF);
    __m512  m = _mm512_castsi512_ps(_mm512_or_si512(
                _mm512_and_si512(xi, mant_mask),
                _mm512_set1_epi32(0x3F800000)));
    
    // 3. Range Reduction (Threshold 1.5)
    // Check if m >= 1.5
    __mmask16 k = _mm512_cmp_ps_mask(m, _mm512_set1_ps(1.5f), _CMP_GE_OQ);

    // Update Exponent: Add 1 if m >= 1.5
    __m512i exp_bias = _mm512_mask_set1_epi32(_mm512_setzero_si512(), k, 1);
    exp_i = _mm512_add_epi32(exp_i, exp_bias);

    // Update Mantissa: Multiply by 0.5 if m >= 1.5
    m = _mm512_mask_mul_ps(m, k, m, _mm512_set1_ps(0.5f));

    // 4. Polynomial Evaluation

    // m1 for polynomial evaluation corresponds to (m - 1.125)
    __m512 m1 = _mm512_sub_ps(m, _mm512_set1_ps(1.125f)); 
    
    // m2 corresponds to the denominator term (m - 1.0)
    __m512 m2 = _mm512_sub_ps(m, _mm512_set1_ps(1.0f)); 

    __m512 y = _mm512_fmadd_ps(c8, m1, c7);
    y = _mm512_fmadd_ps(m1, y, c6);
    y = _mm512_fmadd_ps(m1, y, c5);
    y = _mm512_fmadd_ps(m1, y, c4);
    y = _mm512_fmadd_ps(m1, y, c3);
    y = _mm512_fmadd_ps(m1, y, c2);
    y = _mm512_fmadd_ps(m1, y, c1);
    y = _mm512_fmadd_ps(m1, y, c0);

    // 5. Reconstruction
    // result = exp + (m-1.0) * P(m-1.5)
    y = _mm512_mul_ps(y, m2);
    __m512 exp_f = _mm512_cvtepi32_ps(exp_i);
    __m512 result = _mm512_add_ps(exp_f, y);

    return result;
}

__m512 vector_ln_avx512(__m512 x) {
    const __m512 log2e = _mm512_set1_ps(LOG2_E); // log2(e)
    return _mm512_mul_ps(vector_log2_avx512(x), log2e);
}

__m512 vector_log10_avx512(__m512 x) {
    const __m512 log2_10 = _mm512_set1_ps(LOG2_10); // log2(10)
    return _mm512_div_ps(vector_log2_avx512(x), log2_10);
}

// EXPONENTIAL APPROXIMATION USING POLYNOMIALS
__m512 vector_exp2_avx512(__m512 x) {
    // Degree-6 fit from Polynomials/exp_fit.ipynb (ULP-weighted).
    const __m512 c0 = _mm512_set1_ps(1.0000000009205865f);
    const __m512 c1 = _mm512_set1_ps(0.6931471987867075f);
    const __m512 c2 = _mm512_set1_ps(0.24022645473517548f);
    const __m512 c3 = _mm512_set1_ps(0.055503426375678275f);
    const __m512 c4 = _mm512_set1_ps(0.009618644332619244f);
    const __m512 c5 = _mm512_set1_ps(0.0013394642556782783f);
    const __m512 c6 = _mm512_set1_ps(0.00015298072866746782f);

    // Range reduction aligned with notebook:
    // k = round(x), f = x - k, then exp2(x) = 2^k * exp2(f).
    __m512i k_i = _mm512_cvtps_epi32(x);
    __m512 k_f = _mm512_cvtepi32_ps(k_i);
    __m512 f = _mm512_sub_ps(x, k_f);

    __m512 y = c6;
    y = _mm512_fmadd_ps(y, f, c5);
    y = _mm512_fmadd_ps(y, f, c4);
    y = _mm512_fmadd_ps(y, f, c3);
    y = _mm512_fmadd_ps(y, f, c2);
    y = _mm512_fmadd_ps(y, f, c1);
    y = _mm512_fmadd_ps(y, f, c0);

    __m512i exp_bits = _mm512_slli_epi32(_mm512_add_epi32(k_i, _mm512_set1_epi32(127)), 23);
    __m512 two_to_k = _mm512_castsi512_ps(exp_bits);
    return _mm512_mul_ps(two_to_k, y);
}

__m512 vector_exp_avx512(__m512 x) {
    const __m512 log2e = _mm512_set1_ps(LOG2_E); // log2(e)
    return vector_exp2_avx512(_mm512_mul_ps(x, log2e));
}

__m512 vector_exp10_avx512(__m512 x) {
    const __m512 log2_10 = _mm512_set1_ps(LOG2_10); // log2(10)
    return vector_exp2_avx512(_mm512_mul_ps(x, log2_10));
}

__m512 vector_pow_avx512(__m512 base, __m512 exp) {
    return vector_exp2_avx512(_mm512_mul_ps(exp, vector_log2_avx512(base)));
}
