#include "DAIE.h"

__m512 round_avx512(__m512 x) {
    return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

__m512 floor_avx512(__m512 x) {
    return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
}

__m512 ceil_avx512(__m512 x) {
    return _mm512_roundscale_ps(x, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
}

__m512 inv_avx512_unsafe(__m512 x) {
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

    const __m512 abs_overflow_cutoff = _mm512_set1_ps(2.9387358770557188e-39f); /* 1 / FLT_MAX */

    __m512i xi = _mm512_castps_si512(x);
    __m512 abs_x = _mm512_castsi512_ps(_mm512_and_si512(xi, _mm512_set1_epi32(0x7fffffff)));
    __mmask16 subnormal_mask = _mm512_cmpeq_epi32_mask(
        _mm512_and_si512(xi, _mm512_set1_epi32(0x7F800000)),
        _mm512_setzero_si512()) &
        _mm512_cmpneq_epi32_mask(_mm512_and_si512(xi, _mm512_set1_epi32(0x007FFFFF)),
                                 _mm512_setzero_si512());
    __mmask16 tiny_normal_mask = _mm512_cmp_ps_mask(abs_x, abs_overflow_cutoff, _CMP_LT_OQ);

    __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __m512i exp_i = _mm512_srli_epi32(_mm512_and_si512(xi, exp_mask), 23);
    __m512i recip_exp_i = _mm512_sub_epi32(_mm512_set1_epi32(254), exp_i);
    __m512 recip_scale = _mm512_castsi512_ps(_mm512_slli_epi32(recip_exp_i, 23));

    __m512i mant_mask = _mm512_set1_epi32(0x007FFFFF);
    __m512 m = _mm512_castsi512_ps(_mm512_or_si512(
        _mm512_and_si512(xi, mant_mask),
        _mm512_set1_epi32(0x3F800000)));

    __m512i sign_mask = _mm512_set1_epi32(0x80000000);
    __m512i sign_i = _mm512_and_si512(xi, sign_mask);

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

    __m512 result = _mm512_mul_ps(y, recip_scale);
    __m512i result_i = _mm512_xor_si512(_mm512_castps_si512(result), sign_i);
    result = _mm512_castsi512_ps(result_i);

    __mmask16 precise_mask = subnormal_mask | tiny_normal_mask;
    __m512 precise = _mm512_div_ps(_mm512_set1_ps(1.0f), x);
    return _mm512_mask_mov_ps(result, precise_mask, precise);
}

__m512 inv_avx512(__m512 x) {
    const __m512i sign_mask = _mm512_set1_epi32(0x80000000u);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFFu);
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000u);
    const __m512i mant_mask = _mm512_set1_epi32(0x007FFFFFu);
    const __m512i inf_bits = _mm512_set1_epi32(0x7F800000u);
    const __m512i nan_bits = _mm512_set1_epi32(0x7FC00000u);

    __m512i xi = _mm512_castps_si512(x);
    __m512i abs_bits = _mm512_and_si512(xi, abs_mask);
    __m512i exp_bits = _mm512_and_si512(xi, exp_mask);
    __m512i mant_bits = _mm512_and_si512(xi, mant_mask);
    __m512i sign_bits = _mm512_and_si512(xi, sign_mask);

    __mmask16 nan_mask = _mm512_cmpeq_epi32_mask(exp_bits, inf_bits) &
                         _mm512_cmpneq_epi32_mask(mant_bits, _mm512_setzero_si512());
    __mmask16 zero_mask = _mm512_cmpeq_epi32_mask(abs_bits, _mm512_setzero_si512());
    __mmask16 inf_mask = _mm512_cmpeq_epi32_mask(abs_bits, inf_bits);

    __m512 result = inv_avx512_unsafe(x);
    __m512 inf = _mm512_castsi512_ps(_mm512_or_si512(inf_bits, sign_bits));
    __m512 zero = _mm512_castsi512_ps(sign_bits);
    __m512 nan = _mm512_castsi512_ps(nan_bits);

    result = _mm512_mask_mov_ps(result, nan_mask, nan);
    result = _mm512_mask_mov_ps(result, zero_mask, inf);
    result = _mm512_mask_mov_ps(result, inf_mask, zero);
    return result;
}

__m512 div_avx512_unsafe(__m512 a, __m512 b) {
    return _mm512_mul_ps(a, inv_avx512_unsafe(b));
}

__m512 div_avx512(__m512 a, __m512 b) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFFu);
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000u);
    const __m512i mant_mask = _mm512_set1_epi32(0x007FFFFFu);
    const __m512i inf_bits = _mm512_set1_epi32(0x7F800000u);
    const __m512i nan_bits = _mm512_set1_epi32(0x7FC00000u);

    __m512i ai = _mm512_castps_si512(a);
    __m512i bi = _mm512_castps_si512(b);
    __m512i a_abs = _mm512_and_si512(ai, abs_mask);
    __m512i b_abs = _mm512_and_si512(bi, abs_mask);
    __m512i a_exp = _mm512_and_si512(ai, exp_mask);
    __m512i b_exp = _mm512_and_si512(bi, exp_mask);
    __m512i a_mant = _mm512_and_si512(ai, mant_mask);
    __m512i b_mant = _mm512_and_si512(bi, mant_mask);

    __mmask16 a_nan = _mm512_cmpeq_epi32_mask(a_exp, inf_bits) &
                      _mm512_cmpneq_epi32_mask(a_mant, _mm512_setzero_si512());
    __mmask16 b_nan = _mm512_cmpeq_epi32_mask(b_exp, inf_bits) &
                      _mm512_cmpneq_epi32_mask(b_mant, _mm512_setzero_si512());
    __mmask16 a_inf = _mm512_cmpeq_epi32_mask(a_abs, inf_bits);
    __mmask16 b_inf = _mm512_cmpeq_epi32_mask(b_abs, inf_bits);
    __mmask16 a_zero = _mm512_cmpeq_epi32_mask(a_abs, _mm512_setzero_si512());
    __mmask16 b_zero = _mm512_cmpeq_epi32_mask(b_abs, _mm512_setzero_si512());

    __m512 result = _mm512_mul_ps(a, inv_avx512(b));
    __mmask16 invalid = a_nan | b_nan | (a_zero & b_zero) | (a_inf & b_inf);
    __m512 nan = _mm512_castsi512_ps(nan_bits);

    return _mm512_mask_mov_ps(result, invalid, nan);
}

__m512 log2_avx512_unsafe(__m512 x) {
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

    __m512i exp_mask = _mm512_set1_epi32(0x7F800000);
    __m512i exp_i = _mm512_srli_epi32(_mm512_and_si512(xi, exp_mask), 23);
    __m512i bias = _mm512_set1_epi32(127);
    exp_i = _mm512_sub_epi32(exp_i, bias);

    __m512i mant_mask = _mm512_set1_epi32(0x007FFFFF);
    __m512 m = _mm512_castsi512_ps(_mm512_or_si512(
        _mm512_and_si512(xi, mant_mask),
        _mm512_set1_epi32(0x3F800000)));

    __mmask16 k = _mm512_cmp_ps_mask(m, _mm512_set1_ps(1.5f), _CMP_GE_OQ);
    __m512i exp_bias = _mm512_mask_set1_epi32(_mm512_setzero_si512(), k, 1);
    exp_i = _mm512_add_epi32(exp_i, exp_bias);
    m = _mm512_mask_mul_ps(m, k, m, _mm512_set1_ps(0.5f));

    __m512 m1 = _mm512_sub_ps(m, _mm512_set1_ps(1.125f));
    __m512 m2 = _mm512_sub_ps(m, _mm512_set1_ps(1.0f));
    __m512 y = c8;
    y = _mm512_fmadd_ps(m1, y, c7);
    y = _mm512_fmadd_ps(m1, y, c6);
    y = _mm512_fmadd_ps(m1, y, c5);
    y = _mm512_fmadd_ps(m1, y, c4);
    y = _mm512_fmadd_ps(m1, y, c3);
    y = _mm512_fmadd_ps(m1, y, c2);
    y = _mm512_fmadd_ps(m1, y, c1);
    y = _mm512_fmadd_ps(m1, y, c0);

    y = _mm512_mul_ps(y, m2);
    __m512 exp_f = _mm512_cvtepi32_ps(exp_i);
    return _mm512_add_ps(exp_f, y);
}

__m512 log2_avx512(__m512 x) {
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
    __mmask16 neg_inf_mask = _mm512_cmpeq_epi32_mask(xi, neg_inf_bits);
    __mmask16 pos_inf_mask = _mm512_cmpeq_epi32_mask(xi, inf_bits);
    __mmask16 neg_mask = _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ) & ~zero_mask;

    __mmask16 invalid_mask = nan_mask | neg_mask | neg_inf_mask;
    __mmask16 exception_mask = invalid_mask | zero_mask | pos_inf_mask;
    __m512 x_safe = _mm512_mask_mov_ps(x, exception_mask, one);
    __m512 result = log2_avx512_unsafe(x_safe);

    result = _mm512_mask_mov_ps(result, invalid_mask, _mm512_castsi512_ps(nan_bits));
    result = _mm512_mask_mov_ps(result, zero_mask, _mm512_castsi512_ps(neg_inf_bits));
    result = _mm512_mask_mov_ps(result, pos_inf_mask, _mm512_castsi512_ps(inf_bits));
    return result;
}

__m512 ln_avx512(__m512 x) {
    return _mm512_mul_ps(log2_avx512(x), _mm512_set1_ps(0.6931471805599453f));
}

__m512 log10_avx512(__m512 x) {
    return _mm512_mul_ps(log2_avx512(x), _mm512_set1_ps(0.3010299956639812f));
}

__m512 exp2_finite_core_avx512(__m512 x) {
    const __m512 c0 = _mm512_set1_ps(1.0000000009205865f);
    const __m512 c1 = _mm512_set1_ps(0.6931471987867075f);
    const __m512 c2 = _mm512_set1_ps(0.24022645473517548f);
    const __m512 c3 = _mm512_set1_ps(0.055503426375678275f);
    const __m512 c4 = _mm512_set1_ps(0.009618644332619244f);
    const __m512 c5 = _mm512_set1_ps(0.0013394642556782783f);
    const __m512 c6 = _mm512_set1_ps(0.00015298072866746782f);

    const __m512 zero = _mm512_setzero_ps();
    const __m512 two = _mm512_set1_ps(2.0f);
    const __m512 min_norm = _mm512_castsi512_ps(_mm512_set1_epi32(0x00800000u));
    const __m512 two_to_127 = _mm512_castsi512_ps(_mm512_set1_epi32(0x7F000000u));

    __m512i n_i = _mm512_cvt_roundps_epi32(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 n_f = _mm512_cvtepi32_ps(n_i);
    __m512 f = _mm512_sub_ps(x, n_f);

    __mmask16 zero_mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-150.0f), _CMP_LE_OQ);
    __mmask16 inf_mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(128.0f), _CMP_GE_OQ);
    __mmask16 subnorm_mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-126.0f), _CMP_LT_OQ) & ~zero_mask;
    __mmask16 high_boundary_mask = _mm512_cmpeq_epi32_mask(n_i, _mm512_set1_epi32(128)) & ~inf_mask;

    __m512 y = c6;
    y = _mm512_fmadd_ps(y, f, c5);
    y = _mm512_fmadd_ps(y, f, c4);
    y = _mm512_fmadd_ps(y, f, c3);
    y = _mm512_fmadd_ps(y, f, c2);
    y = _mm512_fmadd_ps(y, f, c1);
    y = _mm512_fmadd_ps(y, f, c0);

    __m512i n_clamped = _mm512_mask_mov_epi32(n_i, subnorm_mask, _mm512_set1_epi32(-126));
    n_clamped = _mm512_mask_mov_epi32(n_clamped, high_boundary_mask | inf_mask, _mm512_set1_epi32(127));
    __m512 two_to_n = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(n_clamped,
                                                                              _mm512_set1_epi32(127)),
                                                            23));
    __m512 result = _mm512_mul_ps(two_to_n, y);

    __m512i subnorm_extra = _mm512_add_epi32(n_i, _mm512_set1_epi32(126));
    __m512 subnorm_scale = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(subnorm_extra,
                                                                                   _mm512_set1_epi32(127)),
                                                                 23));
    __m512 subnorm_result = _mm512_mul_ps(min_norm, _mm512_mul_ps(subnorm_scale, y));
    __m512 high_boundary_result = _mm512_mul_ps(two_to_127, _mm512_mul_ps(y, two));

    result = _mm512_mask_mov_ps(result, subnorm_mask, subnorm_result);
    result = _mm512_mask_mov_ps(result, high_boundary_mask, high_boundary_result);
    result = _mm512_mask_mov_ps(result, zero_mask, zero);
    result = _mm512_mask_mov_ps(result, inf_mask, _mm512_castsi512_ps(_mm512_set1_epi32(0x7F800000u)));
    return result;
}

__m512 exp2_avx512_unsafe(__m512 x) {
    return exp2_finite_core_avx512(x);
}

__m512 exp_avx512_unsafe(__m512 x) {
    return exp2_avx512_unsafe(x);
}

__m512 exp2_avx512(__m512 x) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000u);
    const __m512i mant_mask = _mm512_set1_epi32(0x007FFFFFu);
    const __m512i inf_bits = _mm512_set1_epi32(0x7F800000u);
    const __m512i neg_inf_bits = _mm512_set1_epi32(0xFF800000u);

    __m512i xi = _mm512_castps_si512(x);
    __m512i exp_bits = _mm512_and_si512(xi, exp_mask);
    __m512i mant_bits = _mm512_and_si512(xi, mant_mask);
    __mmask16 nan_mask = _mm512_cmpeq_epi32_mask(exp_bits, inf_bits) &
                         _mm512_cmpneq_epi32_mask(mant_bits, _mm512_setzero_si512());
    __mmask16 pos_inf_mask = _mm512_cmpeq_epi32_mask(xi, inf_bits);
    __mmask16 neg_inf_mask = _mm512_cmpeq_epi32_mask(xi, neg_inf_bits);
    __mmask16 uf_mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-150.0f), _CMP_LE_OQ);
    __mmask16 of_mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(128.0f), _CMP_GE_OQ);

    __mmask16 special_mask = uf_mask | of_mask | nan_mask | pos_inf_mask | neg_inf_mask;
    __m512 x_safe = _mm512_mask_mov_ps(x, special_mask, zero);
    __m512 result = exp2_avx512_unsafe(x_safe);

    result = _mm512_mask_mov_ps(result, uf_mask, zero);
    result = _mm512_mask_mov_ps(result, of_mask, _mm512_castsi512_ps(inf_bits));
    result = _mm512_mask_mov_ps(result, nan_mask, x);
    result = _mm512_mask_mov_ps(result, pos_inf_mask, _mm512_castsi512_ps(inf_bits));
    result = _mm512_mask_mov_ps(result, neg_inf_mask, zero);
    return result;
}

__m512 exp_avx512(__m512 x) {
    return exp2_avx512(x);
}

__m512 exp10_avx512(__m512 x) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFFu);
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000u);
    const __m512i mant_mask = _mm512_set1_epi32(0x007FFFFFu);
    const __m512i inf_bits = _mm512_set1_epi32(0x7F800000u);
    const __m512i neg_inf_bits = _mm512_set1_epi32(0xFF800000u);

    __m512i xi = _mm512_castps_si512(x);
    __m512i abs_bits = _mm512_and_si512(xi, abs_mask);
    __m512i exp_bits = _mm512_and_si512(xi, exp_mask);
    __m512i mant_bits = _mm512_and_si512(xi, mant_mask);

    __mmask16 zero_mask = _mm512_cmpeq_epi32_mask(abs_bits, _mm512_setzero_si512());
    __mmask16 nan_mask = _mm512_cmpeq_epi32_mask(exp_bits, inf_bits) &
                         _mm512_cmpneq_epi32_mask(mant_bits, _mm512_setzero_si512());
    __mmask16 pos_inf_mask = _mm512_cmpeq_epi32_mask(xi, inf_bits);
    __mmask16 neg_inf_mask = _mm512_cmpeq_epi32_mask(xi, neg_inf_bits);
    __mmask16 uf_mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-45.0f), _CMP_LT_OQ);
    __mmask16 of_mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(38.53125f), _CMP_GT_OQ);

    __mmask16 special_mask = uf_mask | of_mask | zero_mask | nan_mask | pos_inf_mask | neg_inf_mask;
    __m512 x_safe = _mm512_mask_mov_ps(x, special_mask, zero);
    __m512 result = exp2_avx512(_mm512_mul_ps(x_safe, _mm512_set1_ps(LOG2_10)));

    result = _mm512_mask_mov_ps(result, nan_mask, x);
    result = _mm512_mask_mov_ps(result, uf_mask, zero);
    result = _mm512_mask_mov_ps(result, of_mask, _mm512_castsi512_ps(inf_bits));
    result = _mm512_mask_mov_ps(result, zero_mask, one);
    result = _mm512_mask_mov_ps(result, pos_inf_mask, _mm512_castsi512_ps(inf_bits));
    result = _mm512_mask_mov_ps(result, neg_inf_mask, zero);
    return result;
}

__m512 pow_avx512(__m512 base, __m512 exp) {
    const __m512 zero = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFFu);
    const __m512i exp_bits_mask = _mm512_set1_epi32(0x7F800000u);
    const __m512i mant_mask = _mm512_set1_epi32(0x007FFFFFu);
    const __m512i inf_bits = _mm512_set1_epi32(0x7F800000u);
    const __m512i neg_inf_bits = _mm512_set1_epi32(0xFF800000u);
    const __m512i nan_bits = _mm512_set1_epi32(0x7FC00000u);

    __m512i base_i = _mm512_castps_si512(base);
    __m512i exp_i = _mm512_castps_si512(exp);
    __m512i base_abs = _mm512_and_si512(base_i, abs_mask);
    __m512i exp_abs = _mm512_and_si512(exp_i, abs_mask);
    __m512i base_exp = _mm512_and_si512(base_i, exp_bits_mask);
    __m512i exp_exp = _mm512_and_si512(exp_i, exp_bits_mask);
    __m512i base_mant = _mm512_and_si512(base_i, mant_mask);
    __m512i exp_mant = _mm512_and_si512(exp_i, mant_mask);

    __mmask16 base_pos_inf = _mm512_cmpeq_epi32_mask(base_i, inf_bits);
    __mmask16 exp_pos_inf = _mm512_cmpeq_epi32_mask(exp_i, inf_bits);
    __mmask16 exp_neg_inf = _mm512_cmpeq_epi32_mask(exp_i, neg_inf_bits);
    __mmask16 nan_mask = (_mm512_cmpeq_epi32_mask(base_exp, inf_bits) &
                          _mm512_cmpneq_epi32_mask(base_mant, _mm512_setzero_si512())) |
                         (_mm512_cmpeq_epi32_mask(exp_exp, inf_bits) &
                          _mm512_cmpneq_epi32_mask(exp_mant, _mm512_setzero_si512()));
    __mmask16 zero_base = _mm512_cmpeq_epi32_mask(base_abs, _mm512_setzero_si512());
    __mmask16 zero_exp = _mm512_cmpeq_epi32_mask(exp_abs, _mm512_setzero_si512());
    __mmask16 neg_base = _mm512_cmp_ps_mask(base, zero, _CMP_LT_OQ) & ~zero_base;
    __mmask16 pos_exp = _mm512_cmp_ps_mask(exp, zero, _CMP_GT_OQ);
    __mmask16 neg_exp = _mm512_cmp_ps_mask(exp, zero, _CMP_LT_OQ);
    __mmask16 one_base = _mm512_cmp_ps_mask(base, one, _CMP_EQ_OQ);
    __mmask16 gt_one_base = _mm512_cmp_ps_mask(base, one, _CMP_GT_OQ);
    __mmask16 between_zero_one = _mm512_cmp_ps_mask(base, zero, _CMP_GT_OQ) &
                                 _mm512_cmp_ps_mask(base, one, _CMP_LT_OQ);

    __mmask16 invalid_mask = nan_mask | neg_base;
    __mmask16 zero_result_mask = (zero_base & pos_exp) |
                                 (base_pos_inf & neg_exp) |
                                 (exp_pos_inf & between_zero_one) |
                                 (exp_neg_inf & gt_one_base);
    __mmask16 inf_result_mask = (zero_base & neg_exp) |
                                (base_pos_inf & pos_exp) |
                                (exp_pos_inf & gt_one_base) |
                                (exp_neg_inf & between_zero_one);
    __mmask16 exp_inf_mask = exp_pos_inf | exp_neg_inf;
    __mmask16 one_result_mask = zero_exp | one_base | (exp_inf_mask & one_base);
    __mmask16 special_mask = invalid_mask | zero_result_mask | inf_result_mask | one_result_mask;

    __m512 base_safe = _mm512_mask_mov_ps(base, special_mask, one);
    __m512 exp_safe = _mm512_mask_mov_ps(exp, special_mask, zero);
    __m512 result = exp2_avx512_unsafe(_mm512_mul_ps(exp_safe, log2_avx512_unsafe(base_safe)));

    result = _mm512_mask_mov_ps(result, invalid_mask, _mm512_castsi512_ps(nan_bits));
    result = _mm512_mask_mov_ps(result, zero_result_mask, zero);
    result = _mm512_mask_mov_ps(result, inf_result_mask, _mm512_castsi512_ps(inf_bits));
    result = _mm512_mask_mov_ps(result, one_result_mask, one);
    return result;
}

__m512 sigmoid_avx512_unsafe(__m512 x) {
    __m512 zero = _mm512_setzero_ps();
    __m512 one = _mm512_set1_ps(1.0f);
    __mmask16 pos_mask = _mm512_cmp_ps_mask(x, zero, _CMP_GE_OQ);
    __m512 neg_x = _mm512_sub_ps(zero, x);
    __m512 abs_x = _mm512_mask_blend_ps(pos_mask, neg_x, x);
    __m512 exp_neg_abs = exp2_avx512_unsafe(_mm512_mul_ps(_mm512_sub_ps(zero, abs_x),
                                                          _mm512_set1_ps(LOG2_E)));
    __m512 denom = _mm512_add_ps(one, exp_neg_abs);
    __m512 pos_branch = inv_avx512_unsafe(denom);
    __m512 neg_branch = _mm512_mul_ps(exp_neg_abs, pos_branch);
    return _mm512_mask_blend_ps(pos_mask, neg_branch, pos_branch);
}

__m512 softplus_avx512_unsafe(__m512 x) {
    __m512 zero = _mm512_setzero_ps();
    __m512 one = _mm512_set1_ps(1.0f);
    __mmask16 pos_mask = _mm512_cmp_ps_mask(x, zero, _CMP_GE_OQ);
    __m512 neg_x = _mm512_sub_ps(zero, x);
    __m512 abs_x = _mm512_mask_blend_ps(pos_mask, neg_x, x);
    __m512 max_x_zero = _mm512_mask_blend_ps(pos_mask, zero, x);
    __m512 exp_neg_abs = exp2_avx512_unsafe(_mm512_mul_ps(_mm512_sub_ps(zero, abs_x),
                                                          _mm512_set1_ps(LOG2_E)));
    __m512 log_arg = _mm512_add_ps(one, exp_neg_abs);
    return _mm512_add_ps(max_x_zero,
                         _mm512_mul_ps(log2_avx512_unsafe(log_arg),
                                       _mm512_set1_ps(0.6931471805599453f)));
}

__m512 elu_avx512_unsafe(__m512 x) {
    __m512 zero = _mm512_setzero_ps();
    __mmask16 pos_mask = _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ);
    __m512 exp_x = exp2_avx512_unsafe(_mm512_mul_ps(x, _mm512_set1_ps(LOG2_E)));
    __m512 neg_branch = _mm512_sub_ps(exp_x, _mm512_set1_ps(1.0f));
    return _mm512_mask_blend_ps(pos_mask, neg_branch, x);
}

__m512 selu_avx512_unsafe(__m512 x) {
    const __m512 alpha = _mm512_set1_ps(1.6732632423543772f);
    const __m512 lambda = _mm512_set1_ps(1.0507009873554805f);
    __m512 zero = _mm512_setzero_ps();
    __mmask16 pos_mask = _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ);
    __m512 exp_x = exp2_avx512_unsafe(_mm512_mul_ps(x, _mm512_set1_ps(LOG2_E)));
    __m512 elu_neg = _mm512_mul_ps(_mm512_sub_ps(exp_x, _mm512_set1_ps(1.0f)), alpha);
    __m512 elu_out = _mm512_mask_blend_ps(pos_mask, elu_neg, x);
    return _mm512_mul_ps(elu_out, lambda);
}

__m512 vector_inv_avx512(__m512 x) { return inv_avx512(x); }
__m512 vector_div_avx512(__m512 a, __m512 b) { return div_avx512(a, b); }
__m512 vector_log2_avx512(__m512 x) { return log2_avx512(x); }
__m512 vector_ln_avx512(__m512 x) { return ln_avx512(x); }
__m512 vector_log10_avx512(__m512 x) { return log10_avx512(x); }
__m512 vector_exp2_avx512(__m512 x) { return exp2_avx512(x); }
__m512 vector_exp_avx512(__m512 x) { return exp_avx512(x); }
__m512 vector_exp10_avx512(__m512 x) { return exp10_avx512(x); }
__m512 vector_pow_avx512(__m512 base, __m512 exp) { return pow_avx512(base, exp); }
