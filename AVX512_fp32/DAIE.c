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

static inline __m512 horner_avx512(__m512 z, const __m512 *c, int n) {
    __m512 y = c[n - 1];
    for (int i = n - 2; i >= 0; --i) {
        y = _mm512_fmadd_ps(z, y, c[i]);
    }
    return y;
}

static inline __m512 scale_down_2p24_to_fp32_bits(__m512 x) {
    const __m512i exp_mask = _mm512_set1_epi32(0x7F800000u);
    const __m512i mant_mask = _mm512_set1_epi32(0x007FFFFFu);
    const __m512i hidden_bit = _mm512_set1_epi32(0x00800000u);
    const __m512i sign_mask = _mm512_set1_epi32(0x80000000u);

    __m512i xi = _mm512_castps_si512(x);
    __m512i exp = _mm512_srli_epi32(_mm512_and_si512(xi, exp_mask), 23);
    __m512i mant = _mm512_or_si512(_mm512_and_si512(xi, mant_mask), hidden_bit);
    __m512i shift = _mm512_sub_epi32(_mm512_set1_epi32(25), exp);
    __m512i raw_abs = _mm512_srlv_epi32(mant, shift);
    raw_abs = _mm512_mask_mov_epi32(raw_abs,
                                    _mm512_cmpeq_epi32_mask(exp, _mm512_set1_epi32(25)),
                                    mant);

    __m512i raw = _mm512_or_si512(raw_abs, _mm512_and_si512(xi, sign_mask));
    return _mm512_castsi512_ps(raw);
}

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
    // Per-grade winners from Polynomials/inv.ipynb candidate fits.
    // Selection: minimum max ULP, tie-break minimum mean ULP, evaluated
    // on float32 inputs across the polynomial domain x in [-0.5, 0.5).
#if DAIE_INV_POLY_GRADE == 2
    // MinMax ULP loss (max ULP 1.24e+05, mean ULP 7.71e+04)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.6642146345163362f),
        _mm512_set1_ps(-0.4852723651554719f),
        _mm512_set1_ps(0.34313509114629925f),
    };
#elif DAIE_INV_POLY_GRADE == 3
    // MinMax ULP loss (max ULP 4.23e+04, mean ULP 1.34e+04)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.6654767382082123f),
        _mm512_set1_ps(-0.44112703452036406f),
        _mm512_set1_ps(0.333036293135452f),
        _mm512_set1_ps(-0.23548896110588907f),
    };
#elif DAIE_INV_POLY_GRADE == 4
    // MinMax ULP loss (max ULP 3.64e+03, mean ULP 2.30e+03)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.6667388541483855f),
        _mm512_set1_ps(-0.4424263198400183f),
        _mm512_set1_ps(0.29264008129383295f),
        _mm512_set1_ps(-0.22855824990562112f),
        _mm512_set1_ps(0.1616167683347064f),
    };
#elif DAIE_INV_POLY_GRADE == 5
    // MinMax ULP loss (max ULP 1.16e+03, mean ULP 395)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.6667017344515322f),
        _mm512_set1_ps(-0.4445915401050485f),
        _mm512_set1_ps(0.29382894784518937f),
        _mm512_set1_ps(-0.1939056598385931f),
        _mm512_set1_ps(0.1568601991404537f),
        _mm512_set1_ps(-0.11091220897654382f),
    };
#elif DAIE_INV_POLY_GRADE == 6
    // MinMax ULP loss (max ULP 109, mean ULP 67.9)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.6666645721775405f),
        _mm512_set1_ps(-0.44452816538676493f),
        _mm512_set1_ps(0.2965047631480534f),
        _mm512_set1_ps(-0.19492182557368729f),
        _mm512_set1_ps(0.1283142528378881f),
        _mm512_set1_ps(-0.10765783776294478f),
        _mm512_set1_ps(0.07613395766442098f),
    };
#elif DAIE_INV_POLY_GRADE == 7
    // MinMax ULP loss (max ULP 21, mean ULP 11.7)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.6666656350756186f),
        _mm512_set1_ps(-0.44443845358366596f),
        _mm512_set1_ps(0.29642584725803284f),
        _mm512_set1_ps(-0.19778956163949454f),
        _mm512_set1_ps(0.12915716458039636f),
        _mm512_set1_ps(-0.08473303648901227f),
        _mm512_set1_ps(0.07388771857247986f),
        _mm512_set1_ps(-0.05237376238160081f),
    };
#elif DAIE_INV_POLY_GRADE == 8
    // MinMax ULP loss (max ULP 5, mean ULP 2.02)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.6666667364911265f),
        _mm512_set1_ps(-0.4444411212163647f),
        _mm512_set1_ps(0.29628728904363993f),
        _mm512_set1_ps(-0.19770040907490463f),
        _mm512_set1_ps(0.13193140835339282f),
        _mm512_set1_ps(-0.0854456586569397f),
        _mm512_set1_ps(0.05612964065536771f),
        _mm512_set1_ps(-0.050757124266086286f),
        _mm512_set1_ps(0.03550781890908427f),
    };
#elif DAIE_INV_POLY_GRADE == 9
    // MinMax ULP loss (max ULP 2, mean ULP 0.444)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.6666666992132317f),
        _mm512_set1_ps(-0.4444448490485615f),
        _mm512_set1_ps(0.2962898864239449f),
        _mm512_set1_ps(-0.19751095195948487f),
        _mm512_set1_ps(0.13188352507670678f),
        _mm512_set1_ps(-0.08811431425172152f),
        _mm512_set1_ps(0.05643274313034199f),
        _mm512_set1_ps(-0.03670849155377876f),
        _mm512_set1_ps(0.03489556054663559f),
        _mm512_set1_ps(-0.02474858660937301f),
    };
#elif DAIE_INV_POLY_GRADE == 10
    // Relative Error loss (max ULP 2, mean ULP 0.256)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.6666666672283744f),
        _mm512_set1_ps(-0.44444452074842367f),
        _mm512_set1_ps(0.29629622243492876f),
        _mm512_set1_ps(-0.1975241835870248f),
        _mm512_set1_ps(0.13168714056964162f),
        _mm512_set1_ps(-0.0879514879714682f),
        _mm512_set1_ps(0.05858187017602723f),
        _mm512_set1_ps(-0.03749288684394817f),
        _mm512_set1_ps(0.02525089207878952f),
        _mm512_set1_ps(-0.023450629435667777f),
        _mm512_set1_ps(0.015200926829968665f),
    };
#else
#error "Unsupported DAIE_INV_POLY_GRADE"
#endif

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
    __m512 y = horner_avx512(z, coeffs, DAIE_ARRAY_LEN(coeffs));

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
    __mmask16 subnormal_output_mask =
        _mm512_cmpge_epu32_mask(abs_bits, _mm512_set1_epi32(0x7E800000u));

    __m512 x_adjusted = _mm512_mask_mul_ps(
        x,
        subnormal_output_mask,
        x,
        _mm512_set1_ps(5.9604644775390625e-08f));

    __m512 result = inv_avx512_unsafe(x_adjusted);
    result = _mm512_mask_mov_ps(
        result,
        subnormal_output_mask,
        scale_down_2p24_to_fp32_bits(result));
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
    // Per-grade winners from Polynomials/log_fit.ipynb candidate fits.
    // Selection: minimum max ULP, tie-break minimum mean ULP, evaluated
    // through the full reconstruction (m-1) * P(m-1.125) + e on float32
    // inputs across x in [1e-9, 64).
#if DAIE_LOG2_POLY_GRADE == 2
    // MinMax ULP loss (max ULP 5.82e+04, mean ULP 1.45e+03)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.3584114154453202f),
        _mm512_set1_ps(-0.6438678101774133f),
        _mm512_set1_ps(0.40267437392727523f),
    };
#elif DAIE_LOG2_POLY_GRADE == 3
    // MinMax ULP loss (max ULP 7.69e+03, mean ULP 204)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.358915547000179f),
        _mm512_set1_ps(-0.6145405693664844f),
        _mm512_set1_ps(0.39550021444423517f),
        _mm512_set1_ps(-0.27799294718279943f),
    };
#elif DAIE_LOG2_POLY_GRADE == 4
    // MinMax ULP loss (max ULP 1.04e+03, mean ULP 28.9)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.3594208669943908f),
        _mm512_set1_ps(-0.6151193473540502f),
        _mm512_set1_ps(0.3667650653908759f),
        _mm512_set1_ps(-0.2725046486184034f),
        _mm512_set1_ps(0.20430923680332408f),
    };
#elif DAIE_LOG2_POLY_GRADE == 5
    // MinMax ULP loss (max ULP 161, mean ULP 4.35)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.359410186889399f),
        _mm512_set1_ps(-0.6160854897927822f),
        _mm512_set1_ps(0.3673728336113059f),
        _mm512_set1_ps(-0.24502720083282367f),
        _mm512_set1_ps(0.19998870110492614f),
        _mm512_set1_ps(-0.1562997015839417f),
    };
#elif DAIE_LOG2_POLY_GRADE == 6
    // MinMax ULP loss (max ULP 25, mean ULP 0.646)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.359399607177969f),
        _mm512_set1_ps(-0.6160640238215058f),
        _mm512_set1_ps(0.36873262751890673f),
        _mm512_set1_ps(-0.24563870191775505f),
        _mm512_set1_ps(0.17416843415713001f),
        _mm512_set1_ps(-0.15282508486297341f),
        _mm512_set1_ps(0.1224840100600436f),
    };
#elif DAIE_LOG2_POLY_GRADE == 7
    // MinMax ULP loss (max ULP 5, mean ULP 0.107)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.3593997889816174f),
        _mm512_set1_ps(-0.6160337771559554f),
        _mm512_set1_ps(0.3687056933868461f),
        _mm512_set1_ps(-0.2473634072784432f),
        _mm512_set1_ps(0.17468683050182676f),
        _mm512_set1_ps(-0.128353014741034f),
        _mm512_set1_ps(0.1200141901402579f),
        _mm512_set1_ps(-0.09919049161686477f),
    };
#elif DAIE_LOG2_POLY_GRADE == 8
    // Standard L2 loss (max ULP 1, mean ULP 0.0137)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.359400015419376f),
        _mm512_set1_ps(-0.6160347301014202f),
        _mm512_set1_ps(0.3686525833546135f),
        _mm512_set1_ps(-0.24729493667704086f),
        _mm512_set1_ps(0.17659994703263662f),
        _mm512_set1_ps(-0.12937329046230928f),
        _mm512_set1_ps(0.09822031471220295f),
        _mm512_set1_ps(-0.09495825436555692f),
        _mm512_set1_ps(0.07728248455800077f),
    };
#elif DAIE_LOG2_POLY_GRADE == 9
    // Relative Error loss (max ULP 1, mean ULP 0.0019)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.35940001531222f),
        _mm512_set1_ps(-0.6160353586029559f),
        _mm512_set1_ps(0.36865261105705116f),
        _mm512_set1_ps(-0.247229408569276f),
        _mm512_set1_ps(0.1765988566543205f),
        _mm512_set1_ps(-0.13119009746591212f),
        _mm512_set1_ps(0.09823381361043564f),
        _mm512_set1_ps(-0.07650624384981448f),
        _mm512_set1_ps(0.07723089601300454f),
        _mm512_set1_ps(-0.06194892773833945f),
    };
#elif DAIE_LOG2_POLY_GRADE == 10
    // Relative Error loss (max ULP 1, mean ULP 0.00048)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.3594000115488503f),
        _mm512_set1_ps(-0.6160353753415031f),
        _mm512_set1_ps(0.36865409656571996f),
        _mm512_set1_ps(-0.24722764996197658f),
        _mm512_set1_ps(0.17650671840518653f),
        _mm512_set1_ps(-0.13123911841646874f),
        _mm512_set1_ps(0.1002086449734943f),
        _mm512_set1_ps(-0.07600639833851829f),
        _mm512_set1_ps(0.060117596108324414f),
        _mm512_set1_ps(-0.0636321642199026f),
        _mm512_set1_ps(0.051525622030943484f),
    };
#else
#error "Unsupported DAIE_LOG2_POLY_GRADE"
#endif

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
    __m512 y = horner_avx512(m1, coeffs, DAIE_ARRAY_LEN(coeffs));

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
    // Per-grade winners from Polynomials/exp_fit.ipynb candidate fits.
    // Selection: minimum max ULP, tie-break minimum mean ULP, evaluated
    // through the full reconstruction ldexp(P(f), k) on float32 inputs
    // across x in [-10, 10].
#if DAIE_EXP2_POLY_GRADE == 2
    // MinMax ULP loss (max ULP 1.98e+04, mean ULP 1.26e+04)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.000836353724743f),
        _mm512_set1_ps(0.7035694388244741f),
        _mm512_set1_ps(0.23693439403334715f),
    };
#elif DAIE_EXP2_POLY_GRADE == 3
    // MinMax ULP loss (max ULP 940, mean ULP 556)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.9999470637628334f),
        _mm512_set1_ps(0.6933140673942688f),
        _mm512_set1_ps(0.24251632423254268f),
        _mm512_set1_ps(0.05494635431319906f),
    };
#elif DAIE_EXP2_POLY_GRADE == 4
    // MinMax ULP loss (max ULP 30, mean ULP 19.3)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.9999983692773343f),
        _mm512_set1_ps(0.6931215842233303f),
        _mm512_set1_ps(0.24025921836718736f),
        _mm512_set1_ps(0.055919355639746454f),
        _mm512_set1_ps(0.009537633374043095f),
    };
#elif DAIE_EXP2_POLY_GRADE == 5
    // Relative Error loss (max ULP 2, mean ULP 0.479)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.0000000491573167f),
        _mm512_set1_ps(0.6931470024910387f),
        _mm512_set1_ps(0.24022224318570823f),
        _mm512_set1_ps(0.05550712689856725f),
        _mm512_set1_ps(0.009670173673823789f),
        _mm512_set1_ps(0.0013260692372914485f),
    };
#elif DAIE_EXP2_POLY_GRADE == 6
    // ULP Norm loss (max ULP 1, mean ULP 0.0125)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.0000000009205865f),
        _mm512_set1_ps(0.6931471987867075f),
        _mm512_set1_ps(0.24022645473518137f),
        _mm512_set1_ps(0.055503426375677956f),
        _mm512_set1_ps(0.009618644332551298f),
        _mm512_set1_ps(0.0013394642556774307f),
        _mm512_set1_ps(0.00015298072886107543f),
    };
#elif DAIE_EXP2_POLY_GRADE == 7
    // Standard L2 loss (max ULP 1, mean ULP 0.00638)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.999999999971843f),
        _mm512_set1_ps(0.6931471805498189f),
        _mm512_set1_ps(0.2402265110130021f),
        _mm512_set1_ps(0.05550410926178996f),
        _mm512_set1_ps(0.009618039947860242f),
        _mm512_set1_ps(0.00133334645795215f),
        _mm512_set1_ps(0.00015465311588511637f),
        _mm512_set1_ps(1.53064376311172e-05f),
    };
#elif DAIE_EXP2_POLY_GRADE == 8
    // MinMax ULP loss (max ULP 1, mean ULP 0.00634)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.0000000000000067f),
        _mm512_set1_ps(0.6931471805636874f),
        _mm512_set1_ps(0.24022650706906284f),
        _mm512_set1_ps(0.055504104719190726f),
        _mm512_set1_ps(0.0096180855129204f),
        _mm512_set1_ps(0.001333411348213362f),
        _mm512_set1_ps(0.0001545377186837648f),
        _mm512_set1_ps(1.5116897834166167e-05f),
        _mm512_set1_ps(0.0f),
    };
#elif DAIE_EXP2_POLY_GRADE == 9
    // Standard L2 loss (max ULP 1, mean ULP 0.00644)
    const __m512 coeffs[] = {
        _mm512_set1_ps(1.0000000000000093f),
        _mm512_set1_ps(0.6931471805599485f),
        _mm512_set1_ps(0.24022650695703002f),
        _mm512_set1_ps(0.055504108664540946f),
        _mm512_set1_ps(0.00961812917942696f),
        _mm512_set1_ps(0.0013333558214734655f),
        _mm512_set1_ps(0.0001540344423978904f),
        _mm512_set1_ps(1.525266651338968e-05f),
        _mm512_set1_ps(1.3257317008303734e-06f),
        _mm512_set1_ps(1.0206869841088854e-07f),
    };
#elif DAIE_EXP2_POLY_GRADE == 10
    // Standard L2 loss (max ULP 1, mean ULP 0.00644)
    const __m512 coeffs[] = {
        _mm512_set1_ps(0.9999999999999994f),
        _mm512_set1_ps(0.6931471805599496f),
        _mm512_set1_ps(0.2402265069592007f),
        _mm512_set1_ps(0.055504108664398f),
        _mm512_set1_ps(0.00961812910371507f),
        _mm512_set1_ps(0.0013333558232886814f),
        _mm512_set1_ps(0.00015403535462731372f),
        _mm512_set1_ps(1.5252658473872881e-05f),
        _mm512_set1_ps(1.3212866433211071e-06f),
        _mm512_set1_ps(1.0208106800692172e-07f),
        _mm512_set1_ps(7.528943674936597e-09f),
    };
#else
#error "Unsupported DAIE_EXP2_POLY_GRADE"
#endif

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

    __m512 y = horner_avx512(f, coeffs, DAIE_ARRAY_LEN(coeffs));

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
    return exp2_avx512_unsafe(_mm512_mul_ps(x, _mm512_set1_ps(LOG2_E)));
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
    __mmask16 subnormal_output_mask =
        _mm512_cmp_ps_mask(x, _mm512_set1_ps(-126.0f), _CMP_LT_OQ) & ~uf_mask;

    __mmask16 special_mask = uf_mask | of_mask | nan_mask | pos_inf_mask | neg_inf_mask;
    __m512 x_safe = _mm512_mask_mov_ps(x, special_mask, zero);
    x_safe = _mm512_mask_add_ps(
        x_safe,
        subnormal_output_mask,
        x_safe,
        _mm512_set1_ps(24.0f));

    __m512 result = exp2_avx512_unsafe(x_safe);
    result = _mm512_mask_mov_ps(
        result,
        subnormal_output_mask,
        scale_down_2p24_to_fp32_bits(result));

    result = _mm512_mask_mov_ps(result, uf_mask, zero);
    result = _mm512_mask_mov_ps(result, of_mask, _mm512_castsi512_ps(inf_bits));
    result = _mm512_mask_mov_ps(result, nan_mask, x);
    result = _mm512_mask_mov_ps(result, pos_inf_mask, _mm512_castsi512_ps(inf_bits));
    result = _mm512_mask_mov_ps(result, neg_inf_mask, zero);
    return result;
}

__m512 exp_avx512(__m512 x) {
    return exp2_avx512(_mm512_mul_ps(x, _mm512_set1_ps(LOG2_E)));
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
