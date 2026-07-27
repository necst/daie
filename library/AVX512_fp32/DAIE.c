#include "DAIE.h"

#ifndef DAIE_INV_POLY_GRADE
#define DAIE_INV_POLY_GRADE 10
#endif

#ifndef DAIE_LOG2_POLY_GRADE
#define DAIE_LOG2_POLY_GRADE 8
#endif

#ifndef DAIE_EXP2_POLY_GRADE
#define DAIE_EXP2_POLY_GRADE 6
#endif

#define DAIE_ARRAY_LEN(a) ((int)(sizeof(a) / sizeof((a)[0])))
#define DAIE_ZMM_CONST(x) { \
    x, x, x, x, x, x, x, x, \
    x, x, x, x, x, x, x, x \
}

#if defined(__GNUC__) || defined(__clang__)
#define DAIE_ALWAYS_INLINE static inline __attribute__((always_inline))
#else
#define DAIE_ALWAYS_INLINE static inline
#endif

DAIE_ALWAYS_INLINE __m512 daie_horner(__m512 z, const __m512 *c, int n) {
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

__m512 daie_round(__m512 x) {
    return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

__m512 daie_floor(__m512 x) {
    return _mm512_roundscale_ps(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
}

__m512 daie_ceil(__m512 x) {
    return _mm512_roundscale_ps(x, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
}

DAIE_ALWAYS_INLINE __m512 daie_inv_unsafe_impl(__m512 x) {
    // Per-grade winners from Polynomials/inv.ipynb candidate fits.
    // Selection: minimum max ULP, tie-break minimum mean ULP, evaluated
    // on float32 inputs across the polynomial domain x in [-0.5, 0.5).
#if DAIE_INV_POLY_GRADE == 2
    // MinMax ULP loss (max ULP 1.24e+05, mean ULP 7.71e+04)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.6642146345163362f),
        DAIE_ZMM_CONST(-0.4852723651554719f),
        DAIE_ZMM_CONST(0.34313509114629925f),
    };
#elif DAIE_INV_POLY_GRADE == 3
    // MinMax ULP loss (max ULP 4.23e+04, mean ULP 1.34e+04)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.6654767382082123f),
        DAIE_ZMM_CONST(-0.44112703452036406f),
        DAIE_ZMM_CONST(0.333036293135452f),
        DAIE_ZMM_CONST(-0.23548896110588907f),
    };
#elif DAIE_INV_POLY_GRADE == 4
    // MinMax ULP loss (max ULP 3.64e+03, mean ULP 2.30e+03)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.6667388541483855f),
        DAIE_ZMM_CONST(-0.4424263198400183f),
        DAIE_ZMM_CONST(0.29264008129383295f),
        DAIE_ZMM_CONST(-0.22855824990562112f),
        DAIE_ZMM_CONST(0.1616167683347064f),
    };
#elif DAIE_INV_POLY_GRADE == 5
    // MinMax ULP loss (max ULP 1.16e+03, mean ULP 395)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.6667017344515322f),
        DAIE_ZMM_CONST(-0.4445915401050485f),
        DAIE_ZMM_CONST(0.29382894784518937f),
        DAIE_ZMM_CONST(-0.1939056598385931f),
        DAIE_ZMM_CONST(0.1568601991404537f),
        DAIE_ZMM_CONST(-0.11091220897654382f),
    };
#elif DAIE_INV_POLY_GRADE == 6
    // MinMax ULP loss (max ULP 109, mean ULP 67.9)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.6666645721775405f),
        DAIE_ZMM_CONST(-0.44452816538676493f),
        DAIE_ZMM_CONST(0.2965047631480534f),
        DAIE_ZMM_CONST(-0.19492182557368729f),
        DAIE_ZMM_CONST(0.1283142528378881f),
        DAIE_ZMM_CONST(-0.10765783776294478f),
        DAIE_ZMM_CONST(0.07613395766442098f),
    };
#elif DAIE_INV_POLY_GRADE == 7
    // MinMax ULP loss (max ULP 21, mean ULP 11.7)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.6666656350756186f),
        DAIE_ZMM_CONST(-0.44443845358366596f),
        DAIE_ZMM_CONST(0.29642584725803284f),
        DAIE_ZMM_CONST(-0.19778956163949454f),
        DAIE_ZMM_CONST(0.12915716458039636f),
        DAIE_ZMM_CONST(-0.08473303648901227f),
        DAIE_ZMM_CONST(0.07388771857247986f),
        DAIE_ZMM_CONST(-0.05237376238160081f),
    };
#elif DAIE_INV_POLY_GRADE == 8
    // MinMax ULP loss (max ULP 5, mean ULP 2.02)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.6666667364911265f),
        DAIE_ZMM_CONST(-0.4444411212163647f),
        DAIE_ZMM_CONST(0.29628728904363993f),
        DAIE_ZMM_CONST(-0.19770040907490463f),
        DAIE_ZMM_CONST(0.13193140835339282f),
        DAIE_ZMM_CONST(-0.0854456586569397f),
        DAIE_ZMM_CONST(0.05612964065536771f),
        DAIE_ZMM_CONST(-0.050757124266086286f),
        DAIE_ZMM_CONST(0.03550781890908427f),
    };
#elif DAIE_INV_POLY_GRADE == 9
    // MinMax ULP loss (max ULP 2, mean ULP 0.444)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.6666666992132317f),
        DAIE_ZMM_CONST(-0.4444448490485615f),
        DAIE_ZMM_CONST(0.2962898864239449f),
        DAIE_ZMM_CONST(-0.19751095195948487f),
        DAIE_ZMM_CONST(0.13188352507670678f),
        DAIE_ZMM_CONST(-0.08811431425172152f),
        DAIE_ZMM_CONST(0.05643274313034199f),
        DAIE_ZMM_CONST(-0.03670849155377876f),
        DAIE_ZMM_CONST(0.03489556054663559f),
        DAIE_ZMM_CONST(-0.02474858660937301f),
    };
#elif DAIE_INV_POLY_GRADE == 10
    // Relative Error loss (max ULP 2, mean ULP 0.256)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.6666666672283744f),
        DAIE_ZMM_CONST(-0.44444452074842367f),
        DAIE_ZMM_CONST(0.29629622243492876f),
        DAIE_ZMM_CONST(-0.1975241835870248f),
        DAIE_ZMM_CONST(0.13168714056964162f),
        DAIE_ZMM_CONST(-0.0879514879714682f),
        DAIE_ZMM_CONST(0.05858187017602723f),
        DAIE_ZMM_CONST(-0.03749288684394817f),
        DAIE_ZMM_CONST(0.02525089207878952f),
        DAIE_ZMM_CONST(-0.023450629435667777f),
        DAIE_ZMM_CONST(0.015200926829968665f),
    };
#else
#error "Unsupported DAIE_INV_POLY_GRADE"
#endif

    __m512i xi = _mm512_castps_si512(x);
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
    __m512 y = daie_horner(z, coeffs, DAIE_ARRAY_LEN(coeffs));

    __m512 result = _mm512_mul_ps(y, recip_scale);
    __m512i result_i = _mm512_xor_si512(_mm512_castps_si512(result), sign_i);
    result = _mm512_castsi512_ps(result_i);

    return result;
}

__m512 daie_inv_unsafe(__m512 x) {
    return daie_inv_unsafe_impl(x);
}

__m512 daie_inv(__m512 x) {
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
    __mmask16 subnormal_input_mask = _mm512_cmpeq_epi32_mask(exp_bits, _mm512_setzero_si512()) &
                                      _mm512_cmpneq_epi32_mask(mant_bits, _mm512_setzero_si512());
    __mmask16 subnormal_output_mask =
        _mm512_cmpge_epu32_mask(abs_bits, _mm512_set1_epi32(0x7E800000u));

    // subnormal_output_mask (abs >= 0x7E800000) already covers inf and nan.
    __mmask16 slow_mask = zero_mask | subnormal_input_mask | subnormal_output_mask;
    if (slow_mask == 0) {
        return daie_inv_unsafe_impl(x);
    }

    // Build one per-lane 2^k scale, reuse for the input *and* output corrections.
    __m512 scale = _mm512_set1_ps(1.0f);
    scale = _mm512_mask_mov_ps(scale, subnormal_output_mask,
                               _mm512_set1_ps(5.9604644775390625e-08f));
    scale = _mm512_mask_mov_ps(scale, subnormal_input_mask,
                               _mm512_set1_ps(8388608.0f));

    __m512 x_adjusted = _mm512_mul_ps(x, scale);
    __m512 result = daie_inv_unsafe_impl(x_adjusted);
    result = _mm512_mul_ps(result, scale);
    __m512 inf = _mm512_castsi512_ps(_mm512_or_si512(inf_bits, sign_bits));
    __m512 zero = _mm512_castsi512_ps(sign_bits);
    __m512 nan = _mm512_castsi512_ps(nan_bits);

    result = _mm512_mask_mov_ps(result, nan_mask, nan);
    result = _mm512_mask_mov_ps(result, zero_mask, inf);
    result = _mm512_mask_mov_ps(result, inf_mask, zero);
    return result;
}

__m512 daie_div_unsafe(__m512 a, __m512 b) {
    return _mm512_mul_ps(a, daie_inv_unsafe_impl(b));
}

__m512 daie_div(__m512 a, __m512 b) {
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

    __m512 result = _mm512_mul_ps(a, daie_inv(b));
    __mmask16 invalid = a_nan | b_nan | (a_zero & b_zero) | (a_inf & b_inf);
    __m512 nan = _mm512_castsi512_ps(nan_bits);

    return _mm512_mask_mov_ps(result, invalid, nan);
}

DAIE_ALWAYS_INLINE __m512 daie_log2_unsafe_impl(__m512 x) {
    // Per-grade winners from Polynomials/log_fit.ipynb candidate fits.
    // Selection: minimum max ULP, tie-break minimum mean ULP, evaluated
    // through the full reconstruction (m-1) * P(m-1.125) + e on float32
    // inputs across x in [1e-9, 64).
#if DAIE_LOG2_POLY_GRADE == 2
    // MinMax ULP loss (max ULP 5.82e+04, mean ULP 1.45e+03)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.3584114154453202f),
        DAIE_ZMM_CONST(-0.6438678101774133f),
        DAIE_ZMM_CONST(0.40267437392727523f),
    };
#elif DAIE_LOG2_POLY_GRADE == 3
    // MinMax ULP loss (max ULP 7.69e+03, mean ULP 204)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.358915547000179f),
        DAIE_ZMM_CONST(-0.6145405693664844f),
        DAIE_ZMM_CONST(0.39550021444423517f),
        DAIE_ZMM_CONST(-0.27799294718279943f),
    };
#elif DAIE_LOG2_POLY_GRADE == 4
    // MinMax ULP loss (max ULP 1.04e+03, mean ULP 28.9)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.3594208669943908f),
        DAIE_ZMM_CONST(-0.6151193473540502f),
        DAIE_ZMM_CONST(0.3667650653908759f),
        DAIE_ZMM_CONST(-0.2725046486184034f),
        DAIE_ZMM_CONST(0.20430923680332408f),
    };
#elif DAIE_LOG2_POLY_GRADE == 5
    // MinMax ULP loss (max ULP 161, mean ULP 4.35)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.359410186889399f),
        DAIE_ZMM_CONST(-0.6160854897927822f),
        DAIE_ZMM_CONST(0.3673728336113059f),
        DAIE_ZMM_CONST(-0.24502720083282367f),
        DAIE_ZMM_CONST(0.19998870110492614f),
        DAIE_ZMM_CONST(-0.1562997015839417f),
    };
#elif DAIE_LOG2_POLY_GRADE == 6
    // MinMax ULP loss (max ULP 25, mean ULP 0.646)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.359399607177969f),
        DAIE_ZMM_CONST(-0.6160640238215058f),
        DAIE_ZMM_CONST(0.36873262751890673f),
        DAIE_ZMM_CONST(-0.24563870191775505f),
        DAIE_ZMM_CONST(0.17416843415713001f),
        DAIE_ZMM_CONST(-0.15282508486297341f),
        DAIE_ZMM_CONST(0.1224840100600436f),
    };
#elif DAIE_LOG2_POLY_GRADE == 7
    // MinMax ULP loss (max ULP 5, mean ULP 0.107)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.3593997889816174f),
        DAIE_ZMM_CONST(-0.6160337771559554f),
        DAIE_ZMM_CONST(0.3687056933868461f),
        DAIE_ZMM_CONST(-0.2473634072784432f),
        DAIE_ZMM_CONST(0.17468683050182676f),
        DAIE_ZMM_CONST(-0.128353014741034f),
        DAIE_ZMM_CONST(0.1200141901402579f),
        DAIE_ZMM_CONST(-0.09919049161686477f),
    };
#elif DAIE_LOG2_POLY_GRADE == 8
    // Standard L2 loss (max ULP 1, mean ULP 0.0137)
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
#elif DAIE_LOG2_POLY_GRADE == 9
    // Relative Error loss (max ULP 1, mean ULP 0.0019)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.35940001531222f),
        DAIE_ZMM_CONST(-0.6160353586029559f),
        DAIE_ZMM_CONST(0.36865261105705116f),
        DAIE_ZMM_CONST(-0.247229408569276f),
        DAIE_ZMM_CONST(0.1765988566543205f),
        DAIE_ZMM_CONST(-0.13119009746591212f),
        DAIE_ZMM_CONST(0.09823381361043564f),
        DAIE_ZMM_CONST(-0.07650624384981448f),
        DAIE_ZMM_CONST(0.07723089601300454f),
        DAIE_ZMM_CONST(-0.06194892773833945f),
    };
#elif DAIE_LOG2_POLY_GRADE == 10
    // Relative Error loss (max ULP 1, mean ULP 0.00048)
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
#error "Unsupported DAIE_LOG2_POLY_GRADE"
#endif

    /* Highway-style bit-trick range reduction onto [0.75, 1.5).
     * xi += 0x00400000 makes the top mantissa bit carry into the
     * exponent field exactly when the unreduced mantissa is in
     * [1.5, 2.0); reattaching with bits(0.75) = 0x3F400000 (additive)
     * yields the reduced m. Eliminates one cmp + one masked fmul on
     * the polynomial's critical path. */
    __m512i xi = _mm512_castps_si512(x);
    __m512i xi_shifted = _mm512_add_epi32(xi, _mm512_set1_epi32(0x00400000));
    __m512i exp_i = _mm512_sub_epi32(_mm512_srli_epi32(xi_shifted, 23),
                                     _mm512_set1_epi32(127));
    __m512 m = _mm512_castsi512_ps(_mm512_add_epi32(
        _mm512_and_si512(xi_shifted, _mm512_set1_epi32(0x007FFFFF)),
        _mm512_set1_epi32(0x3F400000)));

    __m512 m1 = _mm512_sub_ps(m, _mm512_set1_ps(1.125f));
    __m512 m2 = _mm512_sub_ps(m, _mm512_set1_ps(1.0f));
    __m512 y = daie_horner(m1, coeffs, DAIE_ARRAY_LEN(coeffs));

    y = _mm512_mul_ps(y, m2);
    __m512 exp_f = _mm512_cvtepi32_ps(exp_i);
    return _mm512_add_ps(exp_f, y);
}

__m512 daie_log2_unsafe(__m512 x) {
    return daie_log2_unsafe_impl(x);
}

__m512 daie_log2(__m512 x) {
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

    // neg_inf is a subset of neg_mask (cmp_lt(-Inf, 0) = true), drop it.
    __mmask16 invalid_mask = nan_mask | neg_mask;
    __mmask16 exception_mask = invalid_mask | zero_mask | pos_inf_mask;
    __mmask16 slow_mask = exception_mask | subnormal_input_mask;
    if (slow_mask == 0) {
        return daie_log2_unsafe_impl(x);
    }

    __m512 x_safe = _mm512_mask_mov_ps(x, exception_mask, one);
    __mmask16 valid_subnormal_input_mask = subnormal_input_mask & ~exception_mask;
    x_safe = _mm512_mask_mul_ps(x_safe, valid_subnormal_input_mask, x, _mm512_set1_ps(8388608.0f));
    __m512 result = daie_log2_unsafe_impl(x_safe);
    result = _mm512_mask_sub_ps(result, valid_subnormal_input_mask, result, _mm512_set1_ps(23.0f));

    result = _mm512_mask_mov_ps(result, invalid_mask, _mm512_castsi512_ps(nan_bits));
    result = _mm512_mask_mov_ps(result, zero_mask, _mm512_castsi512_ps(neg_inf_bits));
    result = _mm512_mask_mov_ps(result, pos_inf_mask, _mm512_castsi512_ps(inf_bits));
    return result;
}

__m512 daie_ln(__m512 x) {
    return _mm512_mul_ps(daie_log2(x), _mm512_set1_ps(0.6931471805599453f));
}

__m512 daie_log10(__m512 x) {
    return _mm512_mul_ps(daie_log2(x), _mm512_set1_ps(0.3010299956639812f));
}

DAIE_ALWAYS_INLINE __m512 daie_exp2_finite_core_impl(__m512 x) {
    // Per-grade winners from Polynomials/exp_fit.ipynb candidate fits.
    // Selection: minimum max ULP, tie-break minimum mean ULP, evaluated
    // through the full reconstruction ldexp(P(f), k) on float32 inputs
    // across x in [-10, 10].
#if DAIE_EXP2_POLY_GRADE == 2
    // MinMax ULP loss (max ULP 1.98e+04, mean ULP 1.26e+04)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.000836353724743f),
        DAIE_ZMM_CONST(0.7035694388244741f),
        DAIE_ZMM_CONST(0.23693439403334715f),
    };
#elif DAIE_EXP2_POLY_GRADE == 3
    // MinMax ULP loss (max ULP 940, mean ULP 556)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.9999470637628334f),
        DAIE_ZMM_CONST(0.6933140673942688f),
        DAIE_ZMM_CONST(0.24251632423254268f),
        DAIE_ZMM_CONST(0.05494635431319906f),
    };
#elif DAIE_EXP2_POLY_GRADE == 4
    // MinMax ULP loss (max ULP 30, mean ULP 19.3)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.9999983692773343f),
        DAIE_ZMM_CONST(0.6931215842233303f),
        DAIE_ZMM_CONST(0.24025921836718736f),
        DAIE_ZMM_CONST(0.055919355639746454f),
        DAIE_ZMM_CONST(0.009537633374043095f),
    };
#elif DAIE_EXP2_POLY_GRADE == 5
    // Relative Error loss (max ULP 2, mean ULP 0.479)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.0000000491573167f),
        DAIE_ZMM_CONST(0.6931470024910387f),
        DAIE_ZMM_CONST(0.24022224318570823f),
        DAIE_ZMM_CONST(0.05550712689856725f),
        DAIE_ZMM_CONST(0.009670173673823789f),
        DAIE_ZMM_CONST(0.0013260692372914485f),
    };
#elif DAIE_EXP2_POLY_GRADE == 6
    // ULP Norm loss (max ULP 1, mean ULP 0.0125)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.0000000009205865f),
        DAIE_ZMM_CONST(0.6931471987867075f),
        DAIE_ZMM_CONST(0.24022645473518137f),
        DAIE_ZMM_CONST(0.055503426375677956f),
        DAIE_ZMM_CONST(0.009618644332551298f),
        DAIE_ZMM_CONST(0.0013394642556774307f),
        DAIE_ZMM_CONST(0.00015298072886107543f),
    };
#elif DAIE_EXP2_POLY_GRADE == 7
    // Standard L2 loss (max ULP 1, mean ULP 0.00638)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.999999999971843f),
        DAIE_ZMM_CONST(0.6931471805498189f),
        DAIE_ZMM_CONST(0.2402265110130021f),
        DAIE_ZMM_CONST(0.05550410926178996f),
        DAIE_ZMM_CONST(0.009618039947860242f),
        DAIE_ZMM_CONST(0.00133334645795215f),
        DAIE_ZMM_CONST(0.00015465311588511637f),
        DAIE_ZMM_CONST(1.53064376311172e-05f),
    };
#elif DAIE_EXP2_POLY_GRADE == 8
    // MinMax ULP loss (max ULP 1, mean ULP 0.00634)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.0000000000000067f),
        DAIE_ZMM_CONST(0.6931471805636874f),
        DAIE_ZMM_CONST(0.24022650706906284f),
        DAIE_ZMM_CONST(0.055504104719190726f),
        DAIE_ZMM_CONST(0.0096180855129204f),
        DAIE_ZMM_CONST(0.001333411348213362f),
        DAIE_ZMM_CONST(0.0001545377186837648f),
        DAIE_ZMM_CONST(1.5116897834166167e-05f),
        DAIE_ZMM_CONST(0.0f),
    };
#elif DAIE_EXP2_POLY_GRADE == 9
    // Standard L2 loss (max ULP 1, mean ULP 0.00644)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.0000000000000093f),
        DAIE_ZMM_CONST(0.6931471805599485f),
        DAIE_ZMM_CONST(0.24022650695703002f),
        DAIE_ZMM_CONST(0.055504108664540946f),
        DAIE_ZMM_CONST(0.00961812917942696f),
        DAIE_ZMM_CONST(0.0013333558214734655f),
        DAIE_ZMM_CONST(0.0001540344423978904f),
        DAIE_ZMM_CONST(1.525266651338968e-05f),
        DAIE_ZMM_CONST(1.3257317008303734e-06f),
        DAIE_ZMM_CONST(1.0206869841088854e-07f),
    };
#elif DAIE_EXP2_POLY_GRADE == 10
    // Standard L2 loss (max ULP 1, mean ULP 0.00644)
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(0.9999999999999994f),
        DAIE_ZMM_CONST(0.6931471805599496f),
        DAIE_ZMM_CONST(0.2402265069592007f),
        DAIE_ZMM_CONST(0.055504108664398f),
        DAIE_ZMM_CONST(0.00961812910371507f),
        DAIE_ZMM_CONST(0.0013333558232886814f),
        DAIE_ZMM_CONST(0.00015403535462731372f),
        DAIE_ZMM_CONST(1.5252658473872881e-05f),
        DAIE_ZMM_CONST(1.3212866433211071e-06f),
        DAIE_ZMM_CONST(1.0208106800692172e-07f),
        DAIE_ZMM_CONST(7.528943674936597e-09f),
    };
#else
#error "Unsupported DAIE_EXP2_POLY_GRADE"
#endif

    __m512i n_i = _mm512_cvt_roundps_epi32(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 n_f = _mm512_cvtepi32_ps(n_i);
    __m512 f = _mm512_sub_ps(x, n_f);

    __m512 y = daie_horner(f, coeffs, DAIE_ARRAY_LEN(coeffs));

    __m512 two_to_n = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(n_i,
                                                                              _mm512_set1_epi32(127)),
                                                            23));
    __m512 result = _mm512_mul_ps(two_to_n, y);
    return result;
}

__m512 daie_exp2_finite_core(__m512 x) {
    return daie_exp2_finite_core_impl(x);
}

__m512 daie_exp2_unsafe(__m512 x) {
    return daie_exp2_finite_core_impl(x);
}

__m512 daie_exp_unsafe(__m512 x) {
    return daie_exp2_finite_core_impl(_mm512_mul_ps(x, _mm512_set1_ps(LOG2_E)));
}

__m512 daie_exp2(__m512 x) {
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
    __mmask16 subnormal_input_mask = _mm512_cmpeq_epi32_mask(exp_bits, _mm512_setzero_si512()) &
                                      _mm512_cmpneq_epi32_mask(mant_bits, _mm512_setzero_si512());
    __mmask16 uf_mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-150.0f), _CMP_LE_OQ);
    __mmask16 of_mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(128.0f), _CMP_GE_OQ);
    __mmask16 subnormal_output_mask =
        _mm512_cmp_ps_mask(x, _mm512_set1_ps(-126.0f), _CMP_LT_OQ) & ~uf_mask;
    __mmask16 high_boundary_candidate_mask =
        _mm512_cmp_ps_mask(x, _mm512_set1_ps(127.5f), _CMP_GE_OQ) & ~of_mask;

    __mmask16 special_mask = uf_mask | of_mask | nan_mask | pos_inf_mask | neg_inf_mask;
    __mmask16 slow_mask = special_mask | subnormal_input_mask |
                          subnormal_output_mask | high_boundary_candidate_mask;
    if (slow_mask == 0) {
        return daie_exp2_finite_core_impl(x);
    }

    __m512 x_safe = _mm512_mask_mov_ps(x, special_mask | subnormal_input_mask, zero);
    __m512i n_safe = _mm512_cvt_roundps_epi32(x_safe, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __mmask16 high_boundary_mask = _mm512_cmpeq_epi32_mask(n_safe, _mm512_set1_epi32(128));

    // Group the two disjoint-mask input shifts into a single add.
    __m512 input_shift = _mm512_setzero_ps();
    input_shift = _mm512_mask_mov_ps(input_shift, subnormal_output_mask, _mm512_set1_ps(24.0f));
    input_shift = _mm512_mask_mov_ps(input_shift, high_boundary_mask, _mm512_set1_ps(-1.0f));
    x_safe = _mm512_add_ps(x_safe, input_shift);

    __m512 result = daie_exp2_finite_core_impl(x_safe);

    // Group the two disjoint-mask 2^k output corrections into a single mul.
    __m512 output_scale = _mm512_set1_ps(1.0f);
    output_scale = _mm512_mask_mov_ps(output_scale, subnormal_output_mask,
                                      _mm512_set1_ps(5.9604644775390625e-08f));
    output_scale = _mm512_mask_mov_ps(output_scale, high_boundary_mask,
                                      _mm512_set1_ps(2.0f));
    result = _mm512_mul_ps(result, output_scale);

    // uf_mask (x <= -150) already covers neg_inf; of_mask (x >= 128) already
    // covers pos_inf. The separate pos_inf/neg_inf selects were dead writes.
    result = _mm512_mask_mov_ps(result, uf_mask, zero);
    result = _mm512_mask_mov_ps(result, of_mask, _mm512_castsi512_ps(inf_bits));
    result = _mm512_mask_mov_ps(result, nan_mask, x);
    return result;
}

/* Direct range reduction for e^x and 10^x. See NEON_fp32/DAIE.c for the full
 * rationale: routing through daie_exp2(x*log2(base)) rounds x*log2(base) once in
 * float32 (~0.5 ULP), and exp2's exponential sensitivity to its argument blows
 * that up to as much as 64-76 ULP at the output. Reducing directly in the
 * original domain with a two-part (hi/lo) constant keeps k*hi exact in float32
 * (hi has enough trailing zero mantissa bits for |k| < 256), so the reduction
 * stays accurate well past float32 precision and both functions drop to max 1
 * ULP.
 *
 *   e^x  = 2^k * e^r,   k = round(x*log2e),   r = x - k*ln2
 *   10^x = 2^k * 10^r,  k = round(x*log2_10), r = x - k*log10(2)
 *
 * Coeffs from Polynomials/exp_fit.ipynb (base-e / base-10 direct fit, ULP-norm
 * loss, degree 6). */
#define DAIE_LN2_HI       0.693359375f              /* 9 trailing zero mantissa bits */
#define DAIE_LN2_LO       (-2.1219444005469057e-04f)
#define DAIE_LOG10_2_HI   0.301025390625f           /* 13 trailing zero mantissa bits */
#define DAIE_LOG10_2_LO   4.6050389811952976e-06f

/* Finite core: e^x = 2^k * poly(r). k_bias is added into the exponent field so
 * the wrapper can steer outputs into subnormal range (bias +24, then scale by
 * 2^-24) or off the overflow boundary (bias -1, scale by 2) WITHOUT perturbing
 * x or r -- the range-reduced r stays bit-exact, which keeps those paths at ~1
 * ULP. (Adding a non-integer float shift to a large-magnitude x injects ~30 ULP
 * because x's ULP at |x|~87 is ~8e-6.) */
DAIE_ALWAYS_INLINE __m512 daie_exp_finite_core_impl(__m512 x, __m512i k_bias) {
    // poly(r) ~= e^r on r in [-ln2/2, ln2/2] (max ULP 1, mean ULP 0.11).
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.0000000009203065f),
        DAIE_ZMM_CONST(1.000000026303844f),
        DAIE_ZMM_CONST(0.49999989139419376f),
        DAIE_ZMM_CONST(0.1666646175061993f),
        DAIE_ZMM_CONST(0.04166889555438921f),
        DAIE_ZMM_CONST(0.00837151401165137f),
        DAIE_ZMM_CONST(0.0013794039464323738f),
    };
    __m512i k_i = _mm512_cvt_roundps_epi32(_mm512_mul_ps(x, _mm512_set1_ps(LOG2_E)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 k_f = _mm512_cvtepi32_ps(k_i);
    __m512 r = _mm512_sub_ps(x, _mm512_mul_ps(k_f, _mm512_set1_ps(DAIE_LN2_HI)));
    r = _mm512_sub_ps(r, _mm512_mul_ps(k_f, _mm512_set1_ps(DAIE_LN2_LO)));
    __m512 y = daie_horner(r, coeffs, DAIE_ARRAY_LEN(coeffs));
    __m512 two_to_k = _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_add_epi32(_mm512_add_epi32(k_i, k_bias), _mm512_set1_epi32(127)), 23));
    return _mm512_mul_ps(two_to_k, y);
}

DAIE_ALWAYS_INLINE __m512 daie_exp10_finite_core_impl(__m512 x, __m512i k_bias) {
    // poly(r) ~= 10^r on r in [-log10(2)/2, log10(2)/2] (max ULP 1, mean 0.11).
    static const __m512 coeffs[] = {
        DAIE_ZMM_CONST(1.000000000920275f),
        DAIE_ZMM_CONST(2.3025851535617226f),
        DAIE_ZMM_CONST(2.6509484794618423f),
        DAIE_ZMM_CONST(2.034653575843588f),
        DAIE_ZMM_CONST(1.1713177976927929f),
        DAIE_ZMM_CONST(0.5418542156088305f),
        DAIE_ZMM_CONST(0.20558242430158302f),
    };
    __m512i k_i = _mm512_cvt_roundps_epi32(_mm512_mul_ps(x, _mm512_set1_ps(LOG2_10)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 k_f = _mm512_cvtepi32_ps(k_i);
    __m512 r = _mm512_sub_ps(x, _mm512_mul_ps(k_f, _mm512_set1_ps(DAIE_LOG10_2_HI)));
    r = _mm512_sub_ps(r, _mm512_mul_ps(k_f, _mm512_set1_ps(DAIE_LOG10_2_LO)));
    __m512 y = daie_horner(r, coeffs, DAIE_ARRAY_LEN(coeffs));
    __m512 two_to_k = _mm512_castsi512_ps(_mm512_slli_epi32(
        _mm512_add_epi32(_mm512_add_epi32(k_i, k_bias), _mm512_set1_epi32(127)), 23));
    return _mm512_mul_ps(two_to_k, y);
}

/* Wrap a finite core with the same special-case machinery daie_exp2 uses: NaN
 * propagation, underflow to +0, overflow to +inf, and correction paths for
 * subnormal outputs and the top boundary where 2^k would itself overflow. The
 * correction steers the *exponent* (integer k_bias) and rescales the output; the
 * core is evaluated once. Thresholds are the base-2 ones (-150, 128, -126,
 * 127.5) mapped into the base's own x-domain by multiplying by log(base)/log(2). */
DAIE_ALWAYS_INLINE __m512 daie_exp_wrap(
        __m512 x, float uf_thr, float of_thr, float sub_thr, float high_thr,
        __m512 (*core_fn)(__m512, __m512i)) {
    const __m512i inf_bits = _mm512_set1_epi32(0x7F800000u);
    __m512i xi = _mm512_castps_si512(x);
    __m512i exp_bits = _mm512_and_si512(xi, _mm512_set1_epi32(0x7F800000u));
    __m512i mant_bits = _mm512_and_si512(xi, _mm512_set1_epi32(0x007FFFFFu));

    __mmask16 nan_mask = _mm512_cmpeq_epi32_mask(exp_bits, inf_bits) &
                         _mm512_cmpneq_epi32_mask(mant_bits, _mm512_setzero_si512());
    __mmask16 uf_mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(uf_thr), _CMP_LE_OQ);
    __mmask16 of_mask = _mm512_cmp_ps_mask(x, _mm512_set1_ps(of_thr), _CMP_GE_OQ);
    __mmask16 subnormal_output_mask =
        _mm512_cmp_ps_mask(x, _mm512_set1_ps(sub_thr), _CMP_LT_OQ) & ~uf_mask;
    __mmask16 high_boundary_mask =
        _mm512_cmp_ps_mask(x, _mm512_set1_ps(high_thr), _CMP_GE_OQ) & ~of_mask;

    // Steer the exponent by an integer bias (exact) instead of shifting x.
    // Subnormal path: k += 24, then output *= 2^-24. High path: k -= 1, out *= 2.
    __m512i k_bias = _mm512_setzero_si512();
    k_bias = _mm512_mask_mov_epi32(k_bias, subnormal_output_mask, _mm512_set1_epi32(24));
    k_bias = _mm512_mask_mov_epi32(k_bias, high_boundary_mask, _mm512_set1_epi32(-1));
    __m512 output_scale = _mm512_set1_ps(1.0f);
    output_scale = _mm512_mask_mov_ps(output_scale, subnormal_output_mask,
                                      _mm512_set1_ps(5.9604644775390625e-08f));
    output_scale = _mm512_mask_mov_ps(output_scale, high_boundary_mask,
                                      _mm512_set1_ps(2.0f));

    __m512 result = _mm512_mul_ps(core_fn(x, k_bias), output_scale);
    result = _mm512_mask_mov_ps(result, uf_mask, _mm512_setzero_ps());
    result = _mm512_mask_mov_ps(result, of_mask, _mm512_castsi512_ps(inf_bits));
    result = _mm512_mask_mov_ps(result, nan_mask, x);
    return result;
}

__m512 daie_exp(__m512 x) {
    // Base-2 thresholds * ln2: uf -150, of 128, sub -126, high 127.5.
    return daie_exp_wrap(x, -103.972077f, 88.722839f, -87.336545f, 88.376266f,
                         daie_exp_finite_core_impl);
}

__m512 daie_exp10(__m512 x) {
    // Base-2 thresholds * log10(2): uf -150, of 128, sub -126, high 127.5.
    return daie_exp_wrap(x, -45.154499f, 38.531839f, -37.929779f, 38.381324f,
                         daie_exp10_finite_core_impl);
}

__m512 daie_pow(__m512 base, __m512 exp) {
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
    // Dropped (exp_inf_mask & one_base): it is a subset of one_base.
    __mmask16 one_result_mask = zero_exp | one_base;
    __mmask16 special_mask = invalid_mask | zero_result_mask | inf_result_mask | one_result_mask;

    __m512 base_safe = _mm512_mask_mov_ps(base, special_mask, one);
    __m512 exp_safe = _mm512_mask_mov_ps(exp, special_mask, zero);
    __m512 result = daie_exp2(_mm512_mul_ps(exp_safe, daie_log2(base_safe)));

    result = _mm512_mask_mov_ps(result, invalid_mask, _mm512_castsi512_ps(nan_bits));
    result = _mm512_mask_mov_ps(result, zero_result_mask, zero);
    result = _mm512_mask_mov_ps(result, inf_result_mask, _mm512_castsi512_ps(inf_bits));
    result = _mm512_mask_mov_ps(result, one_result_mask, one);
    return result;
}

__m512 daie_sigmoid_unsafe(__m512 x) {
    __m512 zero = _mm512_setzero_ps();
    __m512 one = _mm512_set1_ps(1.0f);
    __mmask16 pos_mask = _mm512_cmp_ps_mask(x, zero, _CMP_GE_OQ);
    __m512 neg_x = _mm512_sub_ps(zero, x);
    __m512 abs_x = _mm512_mask_blend_ps(pos_mask, neg_x, x);
    __m512 exp_neg_abs = daie_exp2_finite_core_impl(_mm512_mul_ps(_mm512_sub_ps(zero, abs_x),
                                                                    _mm512_set1_ps(LOG2_E)));
    __m512 denom = _mm512_add_ps(one, exp_neg_abs);
    __m512 pos_branch = daie_inv_unsafe_impl(denom);
    __m512 neg_branch = _mm512_mul_ps(exp_neg_abs, pos_branch);
    return _mm512_mask_blend_ps(pos_mask, neg_branch, pos_branch);
}

__m512 daie_softplus_unsafe(__m512 x) {
    __m512 zero = _mm512_setzero_ps();
    __m512 one = _mm512_set1_ps(1.0f);
    __mmask16 pos_mask = _mm512_cmp_ps_mask(x, zero, _CMP_GE_OQ);
    __m512 neg_x = _mm512_sub_ps(zero, x);
    __m512 abs_x = _mm512_mask_blend_ps(pos_mask, neg_x, x);
    __m512 max_x_zero = _mm512_mask_blend_ps(pos_mask, zero, x);
    __m512 exp_neg_abs = daie_exp2_finite_core_impl(_mm512_mul_ps(_mm512_sub_ps(zero, abs_x),
                                                                    _mm512_set1_ps(LOG2_E)));
    __m512 log_arg = _mm512_add_ps(one, exp_neg_abs);
    return _mm512_add_ps(max_x_zero,
                         _mm512_mul_ps(daie_log2_unsafe_impl(log_arg),
                                       _mm512_set1_ps(0.6931471805599453f)));
}

__m512 daie_elu_unsafe(__m512 x) {
    __m512 zero = _mm512_setzero_ps();
    __mmask16 pos_mask = _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ);
    __m512 exp_x = daie_exp2_finite_core_impl(_mm512_mul_ps(x, _mm512_set1_ps(LOG2_E)));
    __m512 neg_branch = _mm512_sub_ps(exp_x, _mm512_set1_ps(1.0f));
    return _mm512_mask_blend_ps(pos_mask, neg_branch, x);
}

__m512 sdaie_elu_unsafe(__m512 x) {
    const __m512 alpha = _mm512_set1_ps(1.6732632423543772f);
    const __m512 lambda = _mm512_set1_ps(1.0507009873554805f);
    __m512 zero = _mm512_setzero_ps();
    __mmask16 pos_mask = _mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ);
    __m512 exp_x = daie_exp2_finite_core_impl(_mm512_mul_ps(x, _mm512_set1_ps(LOG2_E)));
    __m512 elu_neg = _mm512_mul_ps(_mm512_sub_ps(exp_x, _mm512_set1_ps(1.0f)), alpha);
    __m512 elu_out = _mm512_mask_blend_ps(pos_mask, elu_neg, x);
    return _mm512_mul_ps(elu_out, lambda);
}

__m512 vector_daie_inv(__m512 x) { return daie_inv(x); }
__m512 vector_daie_div(__m512 a, __m512 b) { return daie_div(a, b); }
__m512 vector_daie_log2(__m512 x) { return daie_log2(x); }
__m512 vector_daie_ln(__m512 x) { return daie_ln(x); }
__m512 vector_daie_log10(__m512 x) { return daie_log10(x); }
__m512 vector_daie_exp2(__m512 x) { return daie_exp2(x); }
__m512 vector_daie_exp(__m512 x) { return daie_exp(x); }
__m512 vector_daie_exp10(__m512 x) { return daie_exp10(x); }
__m512 vector_daie_pow(__m512 base, __m512 exp) { return daie_pow(base, exp); }
