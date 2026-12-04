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

typedef uint32x4_t daie_mask32;

DAIE_ALWAYS_INLINE daie_mask32 daie_m_and(daie_mask32 a, daie_mask32 b) {
    return vandq_u32(a, b);
}

DAIE_ALWAYS_INLINE daie_mask32 daie_m_or(daie_mask32 a, daie_mask32 b) {
    return vorrq_u32(a, b);
}

DAIE_ALWAYS_INLINE daie_mask32 daie_m_not(daie_mask32 a) {
    return vmvnq_u32(a);
}

DAIE_ALWAYS_INLINE float32x4_t daie_select_f32(daie_mask32 mask, float32x4_t yes, float32x4_t no) {
    return vbslq_f32(mask, yes, no);
}

DAIE_ALWAYS_INLINE uint32x4_t daie_select_u32(daie_mask32 mask, uint32x4_t yes, uint32x4_t no) {
    return vbslq_u32(mask, yes, no);
}

DAIE_ALWAYS_INLINE daie_mask32 daie_u32_eq(uint32x4_t a, uint32x4_t b) {
    return vceqq_u32(a, b);
}

DAIE_ALWAYS_INLINE daie_mask32 daie_u32_ne(uint32x4_t a, uint32x4_t b) {
    return daie_m_not(vceqq_u32(a, b));
}

DAIE_ALWAYS_INLINE daie_mask32 daie_u32_ge(uint32x4_t a, uint32x4_t b) {
    return vcgeq_u32(a, b);
}

DAIE_ALWAYS_INLINE daie_mask32 daie_f32_eq(float32x4_t a, float32x4_t b) {
    return vceqq_f32(a, b);
}

DAIE_ALWAYS_INLINE daie_mask32 daie_f32_lt(float32x4_t a, float32x4_t b) {
    return vcltq_f32(a, b);
}

DAIE_ALWAYS_INLINE daie_mask32 daie_f32_le(float32x4_t a, float32x4_t b) {
    return vcleq_f32(a, b);
}

DAIE_ALWAYS_INLINE daie_mask32 daie_f32_gt(float32x4_t a, float32x4_t b) {
    return vcgtq_f32(a, b);
}

DAIE_ALWAYS_INLINE daie_mask32 daie_f32_ge(float32x4_t a, float32x4_t b) {
    return vcgeq_f32(a, b);
}

DAIE_ALWAYS_INLINE daie_vec_u32 daie_srli_u32(daie_vec_u32 a, int imm) {
    return vshlq_u32(a, vdupq_n_s32(-imm));
}

DAIE_ALWAYS_INLINE daie_vec_u32 daie_slli_u32(daie_vec_u32 a, int imm) {
    return vshlq_u32(a, vdupq_n_s32(imm));
}

DAIE_ALWAYS_INLINE daie_vec_f32 daie_i32_to_f32(daie_vec_u32 a) {
    return vcvtq_f32_s32(vreinterpretq_s32_u32(a));
}

DAIE_ALWAYS_INLINE daie_vec_u32 daie_round_nearest_i32(daie_vec_f32 a) {
    return vreinterpretq_u32_s32(vcvtnq_s32_f32(a));
}

DAIE_ALWAYS_INLINE daie_vec_f32 daie_round_f32(daie_vec_f32 a, int rounding) {
    switch (rounding & 3) {
    case _MM_FROUND_TO_NEG_INF: return vrndmq_f32(a);
    case _MM_FROUND_TO_POS_INF: return vrndpq_f32(a);
    default: return vrndnq_f32(a);
    }
}

DAIE_ALWAYS_INLINE daie_vec_f32 daie_horner(daie_vec_f32 z, const daie_vec_f32 *c, int n) {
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

daie_vec_f32 daie_round(daie_vec_f32 x) {
    return daie_round_f32(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
}

daie_vec_f32 daie_floor(daie_vec_f32 x) {
    return daie_round_f32(x, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
}

daie_vec_f32 daie_ceil(daie_vec_f32 x) {
    return daie_round_f32(x, _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
}

DAIE_ALWAYS_INLINE daie_vec_f32 daie_inv_unsafe_impl(daie_vec_f32 x) {
    // Per-grade winners from Polynomials/inv.ipynb candidate fits.
    // Selection: minimum max ULP, tie-break minimum mean ULP, evaluated
    // on float32 inputs across the polynomial domain x in [-0.5, 0.5).
#if DAIE_INV_POLY_GRADE == 2
    // MinMax ULP loss (max ULP 1.24e+05, mean ULP 7.71e+04)
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(0.6642146345163362f),
        DAIE_ZMM_CONST(-0.4852723651554719f),
        DAIE_ZMM_CONST(0.34313509114629925f),
    };
#elif DAIE_INV_POLY_GRADE == 3
    // MinMax ULP loss (max ULP 4.23e+04, mean ULP 1.34e+04)
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(0.6654767382082123f),
        DAIE_ZMM_CONST(-0.44112703452036406f),
        DAIE_ZMM_CONST(0.333036293135452f),
        DAIE_ZMM_CONST(-0.23548896110588907f),
    };
#elif DAIE_INV_POLY_GRADE == 4
    // MinMax ULP loss (max ULP 3.64e+03, mean ULP 2.30e+03)
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(0.6667388541483855f),
        DAIE_ZMM_CONST(-0.4424263198400183f),
        DAIE_ZMM_CONST(0.29264008129383295f),
        DAIE_ZMM_CONST(-0.22855824990562112f),
        DAIE_ZMM_CONST(0.1616167683347064f),
    };
#elif DAIE_INV_POLY_GRADE == 5
    // MinMax ULP loss (max ULP 1.16e+03, mean ULP 395)
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(0.6667017344515322f),
        DAIE_ZMM_CONST(-0.4445915401050485f),
        DAIE_ZMM_CONST(0.29382894784518937f),
        DAIE_ZMM_CONST(-0.1939056598385931f),
        DAIE_ZMM_CONST(0.1568601991404537f),
        DAIE_ZMM_CONST(-0.11091220897654382f),
    };
#elif DAIE_INV_POLY_GRADE == 6
    // MinMax ULP loss (max ULP 109, mean ULP 67.9)
    static const daie_vec_f32 coeffs[] = {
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
    static const daie_vec_f32 coeffs[] = {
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
    static const daie_vec_f32 coeffs[] = {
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
    static const daie_vec_f32 coeffs[] = {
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
    static const daie_vec_f32 coeffs[] = {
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

    daie_vec_u32 xi = vreinterpretq_u32_f32(x);
    daie_vec_u32 exp_mask = vdupq_n_u32(0x7F800000);
    daie_vec_u32 exp_i = daie_srli_u32(vandq_u32(xi, exp_mask), 23);
    daie_vec_u32 recip_exp_i = vsubq_u32(vdupq_n_u32(254), exp_i);
    daie_vec_f32 recip_scale = vreinterpretq_f32_u32(daie_slli_u32(recip_exp_i, 23));

    daie_vec_u32 mant_mask = vdupq_n_u32(0x007FFFFF);
    daie_vec_f32 m = vreinterpretq_f32_u32(vorrq_u32(
        vandq_u32(xi, mant_mask),
        vdupq_n_u32(0x3F800000)));

    daie_vec_u32 sign_mask = vdupq_n_u32(0x80000000);
    daie_vec_u32 sign_i = vandq_u32(xi, sign_mask);

    daie_vec_f32 z = vsubq_f32(m, vdupq_n_f32(1.5f));
    daie_vec_f32 y = daie_horner(z, coeffs, DAIE_ARRAY_LEN(coeffs));

    daie_vec_f32 result = vmulq_f32(y, recip_scale);
    daie_vec_u32 result_i = veorq_u32(vreinterpretq_u32_f32(result), sign_i);
    result = vreinterpretq_f32_u32(result_i);

    return result;
}

daie_vec_f32 daie_inv_unsafe(daie_vec_f32 x) {
    return daie_inv_unsafe_impl(x);
}

daie_vec_f32 daie_inv(daie_vec_f32 x) {
    const uint32x4_t sign_mask = vdupq_n_u32(0x80000000u);
    const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const uint32x4_t mant_mask = vdupq_n_u32(0x007FFFFFu);
    const uint32x4_t inf_bits = vdupq_n_u32(0x7F800000u);

    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t abs_bits = vandq_u32(xi, abs_mask);
    uint32x4_t exp_bits = vandq_u32(xi, exp_mask);
    uint32x4_t mant_bits = vandq_u32(xi, mant_mask);
    uint32x4_t sign_bits = vandq_u32(xi, sign_mask);

    daie_mask32 nan_mask = daie_m_and(daie_u32_eq(exp_bits, inf_bits),
                                      daie_u32_ne(mant_bits, vdupq_n_u32(0)));
    daie_mask32 zero_mask = daie_u32_eq(abs_bits, vdupq_n_u32(0));
    daie_mask32 inf_mask = daie_u32_eq(abs_bits, inf_bits);
    daie_mask32 subnormal_input_mask =
        daie_m_and(daie_u32_eq(exp_bits, vdupq_n_u32(0)),
                   daie_u32_ne(mant_bits, vdupq_n_u32(0)));
    daie_mask32 subnormal_output_mask = daie_u32_ge(abs_bits, vdupq_n_u32(0x7E800000u));

    daie_vec_f32 result = daie_inv_unsafe_impl(x);

    daie_vec_f32 scale = vdupq_n_f32(1.0f);
    scale = daie_select_f32(subnormal_output_mask, vdupq_n_f32(5.9604644775390625e-08f), scale);
    scale = daie_select_f32(subnormal_input_mask, vdupq_n_f32(8388608.0f), scale);
    daie_vec_f32 adjusted_result = vmulq_f32(daie_inv_unsafe_impl(vmulq_f32(x, scale)), scale);
    daie_mask32 adjust_mask = daie_m_or(subnormal_input_mask, subnormal_output_mask);
    result = daie_select_f32(adjust_mask, adjusted_result, result);

    daie_vec_f32 inf = vreinterpretq_f32_u32(vorrq_u32(inf_bits, sign_bits));
    daie_vec_f32 zero = vreinterpretq_f32_u32(sign_bits);
    daie_vec_f32 nan = vreinterpretq_f32_u32(vdupq_n_u32(0x7FC00000u));
    result = daie_select_f32(nan_mask, nan, result);
    result = daie_select_f32(zero_mask, inf, result);
    result = daie_select_f32(inf_mask, zero, result);
    return result;
}

daie_vec_f32 daie_div_unsafe(daie_vec_f32 a, daie_vec_f32 b) {
    return vmulq_f32(a, daie_inv_unsafe_impl(b));
}

daie_vec_f32 daie_div(daie_vec_f32 a, daie_vec_f32 b) {
    const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const uint32x4_t mant_mask = vdupq_n_u32(0x007FFFFFu);
    const uint32x4_t inf_bits = vdupq_n_u32(0x7F800000u);

    uint32x4_t ai = vreinterpretq_u32_f32(a);
    uint32x4_t bi = vreinterpretq_u32_f32(b);
    uint32x4_t a_abs = vandq_u32(ai, abs_mask);
    uint32x4_t b_abs = vandq_u32(bi, abs_mask);
    uint32x4_t a_exp = vandq_u32(ai, exp_mask);
    uint32x4_t b_exp = vandq_u32(bi, exp_mask);
    uint32x4_t a_mant = vandq_u32(ai, mant_mask);
    uint32x4_t b_mant = vandq_u32(bi, mant_mask);

    daie_mask32 a_nan = daie_m_and(daie_u32_eq(a_exp, inf_bits),
                                   daie_u32_ne(a_mant, vdupq_n_u32(0)));
    daie_mask32 b_nan = daie_m_and(daie_u32_eq(b_exp, inf_bits),
                                   daie_u32_ne(b_mant, vdupq_n_u32(0)));
    daie_mask32 a_inf = daie_u32_eq(a_abs, inf_bits);
    daie_mask32 b_inf = daie_u32_eq(b_abs, inf_bits);
    daie_mask32 a_zero = daie_u32_eq(a_abs, vdupq_n_u32(0));
    daie_mask32 b_zero = daie_u32_eq(b_abs, vdupq_n_u32(0));

    daie_vec_f32 result = vmulq_f32(a, daie_inv(b));
    daie_mask32 invalid = daie_m_or(daie_m_or(a_nan, b_nan),
                                    daie_m_or(daie_m_and(a_zero, b_zero),
                                              daie_m_and(a_inf, b_inf)));
    daie_vec_f32 nan = vreinterpretq_f32_u32(vdupq_n_u32(0x7FC00000u));

    return daie_select_f32(invalid, nan, result);
}

DAIE_ALWAYS_INLINE daie_vec_f32 daie_log2_unsafe_impl(daie_vec_f32 x) {
    // Per-grade winners from Polynomials/log_fit.ipynb candidate fits.
    // Selection: minimum max ULP, tie-break minimum mean ULP, evaluated
    // through the full reconstruction (m-1) * P(m-1.125) + e on float32
    // inputs across x in [1e-9, 64).
#if DAIE_LOG2_POLY_GRADE == 2
    // MinMax ULP loss (max ULP 5.82e+04, mean ULP 1.45e+03)
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(1.3584114154453202f),
        DAIE_ZMM_CONST(-0.6438678101774133f),
        DAIE_ZMM_CONST(0.40267437392727523f),
    };
#elif DAIE_LOG2_POLY_GRADE == 3
    // MinMax ULP loss (max ULP 7.69e+03, mean ULP 204)
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(1.358915547000179f),
        DAIE_ZMM_CONST(-0.6145405693664844f),
        DAIE_ZMM_CONST(0.39550021444423517f),
        DAIE_ZMM_CONST(-0.27799294718279943f),
    };
#elif DAIE_LOG2_POLY_GRADE == 4
    // MinMax ULP loss (max ULP 1.04e+03, mean ULP 28.9)
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(1.3594208669943908f),
        DAIE_ZMM_CONST(-0.6151193473540502f),
        DAIE_ZMM_CONST(0.3667650653908759f),
        DAIE_ZMM_CONST(-0.2725046486184034f),
        DAIE_ZMM_CONST(0.20430923680332408f),
    };
#elif DAIE_LOG2_POLY_GRADE == 5
    // MinMax ULP loss (max ULP 161, mean ULP 4.35)
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(1.359410186889399f),
        DAIE_ZMM_CONST(-0.6160854897927822f),
        DAIE_ZMM_CONST(0.3673728336113059f),
        DAIE_ZMM_CONST(-0.24502720083282367f),
        DAIE_ZMM_CONST(0.19998870110492614f),
        DAIE_ZMM_CONST(-0.1562997015839417f),
    };
#elif DAIE_LOG2_POLY_GRADE == 6
    // MinMax ULP loss (max ULP 25, mean ULP 0.646)
    static const daie_vec_f32 coeffs[] = {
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
    static const daie_vec_f32 coeffs[] = {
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
#elif DAIE_LOG2_POLY_GRADE == 9
    // Relative Error loss (max ULP 1, mean ULP 0.0019)
    static const daie_vec_f32 coeffs[] = {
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
#error "Unsupported DAIE_LOG2_POLY_GRADE"
#endif

    /* Highway-style bit-trick range reduction onto [0.75, 1.5).
     * xi += (bits(1.0) - bits(0.75)) = 0x00400000 pushes the binade
     * boundary from 2.0 down to 1.5: the top mantissa bit then carries
     * into the exponent field exactly when the unreduced mantissa is in
     * [1.5, 2.0). Reattaching with bits(0.75) = 0x3F400000 (additive,
     * since the masked bit may need to carry) yields the reduced m. */
    daie_vec_u32 xi = vreinterpretq_u32_f32(x);
    daie_vec_u32 xi_shifted = vaddq_u32(xi, vdupq_n_u32(0x00400000));
    daie_vec_u32 exp_i = vsubq_u32(daie_srli_u32(xi_shifted, 23),
                                     vdupq_n_u32(127));
    daie_vec_f32 m = vreinterpretq_f32_u32(vaddq_u32(
        vandq_u32(xi_shifted, vdupq_n_u32(0x007FFFFF)),
        vdupq_n_u32(0x3F400000)));

    daie_vec_f32 m1 = vsubq_f32(m, vdupq_n_f32(1.125f));
    daie_vec_f32 m2 = vsubq_f32(m, vdupq_n_f32(1.0f));
    daie_vec_f32 y = daie_horner(m1, coeffs, DAIE_ARRAY_LEN(coeffs));

    y = vmulq_f32(y, m2);
    daie_vec_f32 exp_f = daie_i32_to_f32(exp_i);
    return vaddq_f32(exp_f, y);
}

daie_vec_f32 daie_log2_unsafe(daie_vec_f32 x) {
    return daie_log2_unsafe_impl(x);
}

daie_vec_f32 daie_log2(daie_vec_f32 x) {
    const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const uint32x4_t mant_mask = vdupq_n_u32(0x007FFFFFu);
    const uint32x4_t inf_bits = vdupq_n_u32(0x7F800000u);

    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t abs_bits = vandq_u32(xi, abs_mask);
    uint32x4_t exp_bits = vandq_u32(xi, exp_mask);
    uint32x4_t mant_bits = vandq_u32(xi, mant_mask);

    daie_mask32 nan_mask = daie_m_and(daie_u32_eq(exp_bits, inf_bits),
                                      daie_u32_ne(mant_bits, vdupq_n_u32(0)));
    daie_mask32 zero_mask = daie_u32_eq(abs_bits, vdupq_n_u32(0));
    daie_mask32 pos_inf_mask = daie_u32_eq(xi, inf_bits);
    daie_mask32 neg_mask = daie_m_and(daie_f32_lt(x, vdupq_n_f32(0.0f)),
                                      daie_m_not(zero_mask));
    daie_mask32 subnormal_input_mask =
        daie_m_and(daie_u32_eq(exp_bits, vdupq_n_u32(0)),
                   daie_u32_ne(mant_bits, vdupq_n_u32(0)));

    daie_mask32 invalid_mask = daie_m_or(nan_mask, neg_mask);
    daie_mask32 exception_mask = daie_m_or(daie_m_or(invalid_mask, zero_mask), pos_inf_mask);
    daie_mask32 valid_subnormal_input_mask =
        daie_m_and(subnormal_input_mask, daie_m_not(exception_mask));

    daie_vec_f32 result = daie_log2_unsafe_impl(x);
    daie_vec_f32 subnormal_result =
        vsubq_f32(daie_log2_unsafe_impl(vmulq_f32(x, vdupq_n_f32(8388608.0f))),
                  vdupq_n_f32(23.0f));
    result = daie_select_f32(valid_subnormal_input_mask, subnormal_result, result);
    result = daie_select_f32(invalid_mask, vreinterpretq_f32_u32(vdupq_n_u32(0x7FC00000u)), result);
    result = daie_select_f32(zero_mask, vreinterpretq_f32_u32(vdupq_n_u32(0xFF800000u)), result);
    result = daie_select_f32(pos_inf_mask, vreinterpretq_f32_u32(inf_bits), result);
    return result;
}

DAIE_ALWAYS_INLINE daie_vec_f32 daie_log2_sleef_root_deg4_unsafe_impl(daie_vec_f32 x) {
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(2.885390081786254f),
        DAIE_ZMM_CONST(0.9617966782601481f),
        DAIE_ZMM_CONST(0.5770826224315355f),
        DAIE_ZMM_CONST(0.4117316738655992f),
        DAIE_ZMM_CONST(0.3396204313370838f),
    };

    daie_vec_u32 xi = vreinterpretq_u32_f32(x);
    daie_vec_u32 xi_shifted = vaddq_u32(xi, vdupq_n_u32(0x004AFB0Du));
    daie_vec_u32 exp_i = vsubq_u32(daie_srli_u32(xi_shifted, 23),
                                     vdupq_n_u32(127));
    daie_vec_f32 m = vreinterpretq_f32_u32(vaddq_u32(
        vandq_u32(xi_shifted, vdupq_n_u32(0x007FFFFF)),
        vdupq_n_u32(0x3F3504F3u)));

    daie_vec_f32 u = vsubq_f32(m, vdupq_n_f32(1.0f));
    daie_vec_f32 z = vdivq_f32(u, vaddq_f32(u, vdupq_n_f32(2.0f)));
    daie_vec_f32 z2 = vmulq_f32(z, z);
    daie_vec_f32 y = vmulq_f32(z, daie_horner(z2, coeffs, DAIE_ARRAY_LEN(coeffs)));
    daie_vec_f32 exp_f = daie_i32_to_f32(exp_i);
    return vaddq_f32(exp_f, y);
}

daie_vec_f32 daie_log2_sleef_root_deg4(daie_vec_f32 x) {
    const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
    const uint32x4_t mant_mask = vdupq_n_u32(0x007FFFFFu);
    const uint32x4_t inf_bits = vdupq_n_u32(0x7F800000u);

    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t abs_bits = vandq_u32(xi, abs_mask);
    uint32x4_t exp_bits = vandq_u32(xi, exp_mask);
    uint32x4_t mant_bits = vandq_u32(xi, mant_mask);

    daie_mask32 nan_mask = daie_m_and(daie_u32_eq(exp_bits, inf_bits),
                                      daie_u32_ne(mant_bits, vdupq_n_u32(0)));
    daie_mask32 zero_mask = daie_u32_eq(abs_bits, vdupq_n_u32(0));
    daie_mask32 pos_inf_mask = daie_u32_eq(xi, inf_bits);
    daie_mask32 neg_mask = daie_m_and(daie_f32_lt(x, vdupq_n_f32(0.0f)),
                                      daie_m_not(zero_mask));
    daie_mask32 subnormal_input_mask =
        daie_m_and(daie_u32_eq(exp_bits, vdupq_n_u32(0)),
                   daie_u32_ne(mant_bits, vdupq_n_u32(0)));

    daie_mask32 invalid_mask = daie_m_or(nan_mask, neg_mask);
    daie_mask32 exception_mask = daie_m_or(daie_m_or(invalid_mask, zero_mask), pos_inf_mask);
    daie_mask32 valid_subnormal_input_mask =
        daie_m_and(subnormal_input_mask, daie_m_not(exception_mask));

    daie_vec_f32 result = daie_log2_sleef_root_deg4_unsafe_impl(x);
    daie_vec_f32 subnormal_result =
        vsubq_f32(daie_log2_sleef_root_deg4_unsafe_impl(vmulq_f32(x, vdupq_n_f32(8388608.0f))),
                  vdupq_n_f32(23.0f));
    result = daie_select_f32(valid_subnormal_input_mask, subnormal_result, result);
    result = daie_select_f32(invalid_mask, vreinterpretq_f32_u32(vdupq_n_u32(0x7FC00000u)), result);
    result = daie_select_f32(zero_mask, vreinterpretq_f32_u32(vdupq_n_u32(0xFF800000u)), result);
    result = daie_select_f32(pos_inf_mask, vreinterpretq_f32_u32(inf_bits), result);
    return result;
}

daie_vec_f32 daie_ln(daie_vec_f32 x) {
    return vmulq_f32(daie_log2(x), vdupq_n_f32(0.6931471805599453f));
}

daie_vec_f32 daie_log10(daie_vec_f32 x) {
    return vmulq_f32(daie_log2(x), vdupq_n_f32(0.3010299956639812f));
}

DAIE_ALWAYS_INLINE daie_vec_f32 daie_exp2_finite_core_impl(daie_vec_f32 x) {
    // Per-grade winners from Polynomials/exp_fit.ipynb candidate fits.
    // Selection: minimum max ULP, tie-break minimum mean ULP, evaluated
    // through the full reconstruction ldexp(P(f), k) on float32 inputs
    // across x in [-10, 10].
#if DAIE_EXP2_POLY_GRADE == 2
    // MinMax ULP loss (max ULP 1.98e+04, mean ULP 1.26e+04)
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(1.000836353724743f),
        DAIE_ZMM_CONST(0.7035694388244741f),
        DAIE_ZMM_CONST(0.23693439403334715f),
    };
#elif DAIE_EXP2_POLY_GRADE == 3
    // MinMax ULP loss (max ULP 940, mean ULP 556)
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(0.9999470637628334f),
        DAIE_ZMM_CONST(0.6933140673942688f),
        DAIE_ZMM_CONST(0.24251632423254268f),
        DAIE_ZMM_CONST(0.05494635431319906f),
    };
#elif DAIE_EXP2_POLY_GRADE == 4
    // MinMax ULP loss (max ULP 30, mean ULP 19.3)
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(0.9999983692773343f),
        DAIE_ZMM_CONST(0.6931215842233303f),
        DAIE_ZMM_CONST(0.24025921836718736f),
        DAIE_ZMM_CONST(0.055919355639746454f),
        DAIE_ZMM_CONST(0.009537633374043095f),
    };
#elif DAIE_EXP2_POLY_GRADE == 5
    // Relative Error loss (max ULP 2, mean ULP 0.479)
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(1.0000000491573167f),
        DAIE_ZMM_CONST(0.6931470024910387f),
        DAIE_ZMM_CONST(0.24022224318570823f),
        DAIE_ZMM_CONST(0.05550712689856725f),
        DAIE_ZMM_CONST(0.009670173673823789f),
        DAIE_ZMM_CONST(0.0013260692372914485f),
    };
#elif DAIE_EXP2_POLY_GRADE == 6
    // ULP Norm loss (max ULP 1, mean ULP 0.0125)
    static const daie_vec_f32 coeffs[] = {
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
    static const daie_vec_f32 coeffs[] = {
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
    static const daie_vec_f32 coeffs[] = {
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
    static const daie_vec_f32 coeffs[] = {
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
    static const daie_vec_f32 coeffs[] = {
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

    daie_vec_u32 n_i = daie_round_nearest_i32(x);
    daie_vec_f32 n_f = daie_i32_to_f32(n_i);
    daie_vec_f32 f = vsubq_f32(x, n_f);

    daie_vec_f32 y = daie_horner(f, coeffs, DAIE_ARRAY_LEN(coeffs));

    daie_vec_f32 two_to_n = vreinterpretq_f32_u32(daie_slli_u32(vaddq_u32(n_i,
                                                                              vdupq_n_u32(127)),
                                                            23));
    daie_vec_f32 result = vmulq_f32(two_to_n, y);
    return result;
}

daie_vec_f32 daie_exp2_finite_core(daie_vec_f32 x) {
    return daie_exp2_finite_core_impl(x);
}

daie_vec_f32 daie_exp2_unsafe(daie_vec_f32 x) {
    return daie_exp2_finite_core_impl(x);
}

daie_vec_f32 daie_exp_unsafe(daie_vec_f32 x) {
    return daie_exp2_finite_core_impl(vmulq_f32(x, vdupq_n_f32(LOG2_E)));
}

daie_vec_f32 daie_exp2(daie_vec_f32 x) {
    daie_vec_f32 result = daie_exp2_finite_core_impl(x);

    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t exp_bits = vandq_u32(xi, vdupq_n_u32(0x7F800000u));
    uint32x4_t mant_bits = vandq_u32(xi, vdupq_n_u32(0x007FFFFFu));

    daie_mask32 nan_mask = daie_m_and(daie_u32_eq(exp_bits, vdupq_n_u32(0x7F800000u)),
                                      daie_u32_ne(mant_bits, vdupq_n_u32(0)));
    daie_mask32 uf_mask = daie_f32_le(x, vdupq_n_f32(-150.0f));
    daie_mask32 of_mask = daie_f32_ge(x, vdupq_n_f32(128.0f));
    daie_mask32 subnormal_output_mask =
        daie_m_and(daie_f32_lt(x, vdupq_n_f32(-126.0f)), daie_m_not(uf_mask));
    daie_mask32 high_boundary_mask =
        daie_m_and(daie_f32_ge(x, vdupq_n_f32(127.5f)), daie_m_not(of_mask));

    daie_mask32 correction_mask = daie_m_or(subnormal_output_mask, high_boundary_mask);
    daie_vec_f32 input_shift = vdupq_n_f32(0.0f);
    input_shift = daie_select_f32(subnormal_output_mask, vdupq_n_f32(24.0f), input_shift);
    input_shift = daie_select_f32(high_boundary_mask, vdupq_n_f32(-1.0f), input_shift);
    daie_vec_f32 output_scale = vdupq_n_f32(1.0f);
    output_scale = daie_select_f32(subnormal_output_mask,
                                   vdupq_n_f32(5.9604644775390625e-08f),
                                   output_scale);
    output_scale = daie_select_f32(high_boundary_mask, vdupq_n_f32(2.0f), output_scale);
    daie_vec_f32 correction_x = daie_select_f32(correction_mask,
                                          vaddq_f32(x, input_shift),
                                          vdupq_n_f32(0.0f));
    daie_vec_f32 correction_result =
        vmulq_f32(daie_exp2_finite_core_impl(correction_x), output_scale);

    result = daie_select_f32(correction_mask, correction_result, result);
    result = daie_select_f32(uf_mask, vdupq_n_f32(0.0f), result);
    result = daie_select_f32(of_mask, vreinterpretq_f32_u32(vdupq_n_u32(0x7F800000u)), result);
    result = daie_select_f32(nan_mask, x, result);
    return result;
}

/* Direct range reduction for e^x and 10^x.
 *
 * The old daie_exp/daie_exp10 routed through daie_exp2(x * log2(base)). That
 * single float32 product rounds x*log2(base) to ~0.5 ULP, and since exp2's
 * output is exponentially sensitive to its argument that error blows up to as
 * much as 64-76 ULP at the output. Instead we reduce in the original domain:
 *
 *   e^x   = 2^k * e^r,   k = round(x*log2e),  r = x - k*ln2
 *   10^x  = 2^k * 10^r,  k = round(x*log2_10), r = x - k*log10(2)
 *
 * r is computed with a two-part (hi/lo) constant so that k*hi is exact in
 * float32 (hi has enough trailing zero mantissa bits for |k| < 256), keeping
 * the reduction accurate well past float32 precision. poly(r) then approxi-
 * mates e^r / 10^r directly on |r| <= ln2/2 (resp. log10(2)/2). This drops
 * both functions to max 1 ULP. Coeffs from Polynomials/exp_fit.ipynb
 * (base-e / base-10 direct fit, ULP-norm loss, degree 6). */
#define DAIE_LN2_HI       0.693359375f              /* 9 trailing zero mantissa bits */
#define DAIE_LN2_LO       (-2.1219444005469057e-04f)
#define DAIE_LOG10_2_HI   0.301025390625f           /* 13 trailing zero mantissa bits */
#define DAIE_LOG10_2_LO   4.6050389811952976e-06f

/* Finite core: e^x = 2^k * poly(r), k = round(x*log2e), r = x - k*ln2 (Cody-
 * Waite two-part). k_bias is added into the exponent field so callers can steer
 * the output into subnormal range (bias +24, then scale output by 2^-24) or off
 * the overflow boundary (bias -1, scale by 2) WITHOUT perturbing x or r -- the
 * range-reduced r stays bit-for-bit exact, which is what keeps those paths at
 * ~1 ULP. (Adding a non-integer float shift to a large-magnitude x, as an
 * earlier version did, injected ~30 ULP because x's ULP at |x|~87 is ~8e-6.) */
DAIE_ALWAYS_INLINE daie_vec_f32 daie_exp_finite_core_impl(daie_vec_f32 x,
                                                          daie_vec_u32 k_bias) {
    // poly(r) ~= e^r on r in [-ln2/2, ln2/2] (max ULP 1, mean ULP 0.11).
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(1.0000000009203065f),
        DAIE_ZMM_CONST(1.000000026303844f),
        DAIE_ZMM_CONST(0.49999989139419376f),
        DAIE_ZMM_CONST(0.1666646175061993f),
        DAIE_ZMM_CONST(0.04166889555438921f),
        DAIE_ZMM_CONST(0.00837151401165137f),
        DAIE_ZMM_CONST(0.0013794039464323738f),
    };
    daie_vec_u32 k_i = daie_round_nearest_i32(vmulq_f32(x, vdupq_n_f32(LOG2_E)));
    daie_vec_f32 k_f = daie_i32_to_f32(k_i);
    daie_vec_f32 r = vsubq_f32(x, vmulq_f32(k_f, vdupq_n_f32(DAIE_LN2_HI)));
    r = vsubq_f32(r, vmulq_f32(k_f, vdupq_n_f32(DAIE_LN2_LO)));
    daie_vec_f32 y = daie_horner(r, coeffs, DAIE_ARRAY_LEN(coeffs));
    daie_vec_f32 two_to_k = vreinterpretq_f32_u32(daie_slli_u32(
        vaddq_u32(vaddq_u32(k_i, k_bias), vdupq_n_u32(127)), 23));
    return vmulq_f32(two_to_k, y);
}

DAIE_ALWAYS_INLINE daie_vec_f32 daie_exp10_finite_core_impl(daie_vec_f32 x,
                                                            daie_vec_u32 k_bias) {
    // poly(r) ~= 10^r on r in [-log10(2)/2, log10(2)/2] (max ULP 1, mean 0.11).
    static const daie_vec_f32 coeffs[] = {
        DAIE_ZMM_CONST(1.000000000920275f),
        DAIE_ZMM_CONST(2.3025851535617226f),
        DAIE_ZMM_CONST(2.6509484794618423f),
        DAIE_ZMM_CONST(2.034653575843588f),
        DAIE_ZMM_CONST(1.1713177976927929f),
        DAIE_ZMM_CONST(0.5418542156088305f),
        DAIE_ZMM_CONST(0.20558242430158302f),
    };
    daie_vec_u32 k_i = daie_round_nearest_i32(vmulq_f32(x, vdupq_n_f32(LOG2_10)));
    daie_vec_f32 k_f = daie_i32_to_f32(k_i);
    daie_vec_f32 r = vsubq_f32(x, vmulq_f32(k_f, vdupq_n_f32(DAIE_LOG10_2_HI)));
    r = vsubq_f32(r, vmulq_f32(k_f, vdupq_n_f32(DAIE_LOG10_2_LO)));
    daie_vec_f32 y = daie_horner(r, coeffs, DAIE_ARRAY_LEN(coeffs));
    daie_vec_f32 two_to_k = vreinterpretq_f32_u32(daie_slli_u32(
        vaddq_u32(vaddq_u32(k_i, k_bias), vdupq_n_u32(127)), 23));
    return vmulq_f32(two_to_k, y);
}

/* Wrap a finite core with the same special-case machinery daie_exp2 uses:
 * NaN propagation, underflow to +0, overflow to +inf, and correction paths for
 * subnormal outputs and the top boundary where 2^k would itself overflow. The
 * correction steers the *exponent* (integer k_bias) and rescales the output;
 * the core is evaluated once. Thresholds are the base-2 ones (-150, 128, -126,
 * 127.5) mapped into the base's own x-domain by multiplying by log(base)/log(2). */
DAIE_ALWAYS_INLINE daie_vec_f32 daie_exp_wrap(
        daie_vec_f32 x,
        float uf_thr, float of_thr, float sub_thr, float high_thr,
        daie_vec_f32 (*core_fn)(daie_vec_f32, daie_vec_u32)) {
    uint32x4_t xi = vreinterpretq_u32_f32(x);
    uint32x4_t exp_bits = vandq_u32(xi, vdupq_n_u32(0x7F800000u));
    uint32x4_t mant_bits = vandq_u32(xi, vdupq_n_u32(0x007FFFFFu));

    daie_mask32 nan_mask = daie_m_and(daie_u32_eq(exp_bits, vdupq_n_u32(0x7F800000u)),
                                      daie_u32_ne(mant_bits, vdupq_n_u32(0)));
    daie_mask32 uf_mask = daie_f32_le(x, vdupq_n_f32(uf_thr));
    daie_mask32 of_mask = daie_f32_ge(x, vdupq_n_f32(of_thr));
    daie_mask32 subnormal_output_mask =
        daie_m_and(daie_f32_lt(x, vdupq_n_f32(sub_thr)), daie_m_not(uf_mask));
    daie_mask32 high_boundary_mask =
        daie_m_and(daie_f32_ge(x, vdupq_n_f32(high_thr)), daie_m_not(of_mask));

    // Steer the exponent by an integer bias (exact) instead of shifting x.
    // Subnormal path: k += 24, then output *= 2^-24. High path: k -= 1, out *= 2.
    daie_vec_u32 k_bias = vdupq_n_u32(0);
    k_bias = daie_select_u32(subnormal_output_mask, vdupq_n_u32(24u), k_bias);
    k_bias = daie_select_u32(high_boundary_mask, vdupq_n_u32((uint32_t)-1), k_bias);
    daie_vec_f32 output_scale = vdupq_n_f32(1.0f);
    output_scale = daie_select_f32(subnormal_output_mask,
                                   vdupq_n_f32(5.9604644775390625e-08f), output_scale);
    output_scale = daie_select_f32(high_boundary_mask, vdupq_n_f32(2.0f), output_scale);

    daie_vec_f32 result = vmulq_f32(core_fn(x, k_bias), output_scale);
    result = daie_select_f32(uf_mask, vdupq_n_f32(0.0f), result);
    result = daie_select_f32(of_mask, vreinterpretq_f32_u32(vdupq_n_u32(0x7F800000u)), result);
    result = daie_select_f32(nan_mask, x, result);
    return result;
}

daie_vec_f32 daie_exp(daie_vec_f32 x) {
    // Base-2 thresholds * ln2: uf -150, of 128, sub -126, high 127.5.
    return daie_exp_wrap(x, -103.972077f, 88.722839f, -87.336545f, 88.376266f,
                         daie_exp_finite_core_impl);
}

daie_vec_f32 daie_exp10(daie_vec_f32 x) {
    // Base-2 thresholds * log10(2): uf -150, of 128, sub -126, high 127.5.
    return daie_exp_wrap(x, -45.154499f, 38.531839f, -37.929779f, 38.381324f,
                         daie_exp10_finite_core_impl);
}

daie_vec_f32 daie_pow(daie_vec_f32 base, daie_vec_f32 exp) {
    const daie_vec_f32 zero = vdupq_n_f32(0.0f);
    const daie_vec_f32 one = vdupq_n_f32(1.0f);
    const uint32x4_t abs_mask = vdupq_n_u32(0x7FFFFFFFu);
    const uint32x4_t exp_bits_mask = vdupq_n_u32(0x7F800000u);
    const uint32x4_t mant_mask = vdupq_n_u32(0x007FFFFFu);
    const uint32x4_t inf_bits = vdupq_n_u32(0x7F800000u);
    const uint32x4_t neg_inf_bits = vdupq_n_u32(0xFF800000u);

    uint32x4_t base_i = vreinterpretq_u32_f32(base);
    uint32x4_t exp_i = vreinterpretq_u32_f32(exp);
    uint32x4_t base_abs = vandq_u32(base_i, abs_mask);
    uint32x4_t exp_abs = vandq_u32(exp_i, abs_mask);
    uint32x4_t base_exp = vandq_u32(base_i, exp_bits_mask);
    uint32x4_t exp_exp = vandq_u32(exp_i, exp_bits_mask);
    uint32x4_t base_mant = vandq_u32(base_i, mant_mask);
    uint32x4_t exp_mant = vandq_u32(exp_i, mant_mask);

    daie_mask32 base_pos_inf = daie_u32_eq(base_i, inf_bits);
    daie_mask32 exp_pos_inf = daie_u32_eq(exp_i, inf_bits);
    daie_mask32 exp_neg_inf = daie_u32_eq(exp_i, neg_inf_bits);
    daie_mask32 nan_mask =
        daie_m_or(daie_m_and(daie_u32_eq(base_exp, inf_bits),
                             daie_u32_ne(base_mant, vdupq_n_u32(0))),
                  daie_m_and(daie_u32_eq(exp_exp, inf_bits),
                             daie_u32_ne(exp_mant, vdupq_n_u32(0))));
    daie_mask32 zero_base = daie_u32_eq(base_abs, vdupq_n_u32(0));
    daie_mask32 zero_exp = daie_u32_eq(exp_abs, vdupq_n_u32(0));
    daie_mask32 neg_base = daie_m_and(daie_f32_lt(base, zero), daie_m_not(zero_base));
    daie_mask32 pos_exp = daie_f32_gt(exp, zero);
    daie_mask32 neg_exp = daie_f32_lt(exp, zero);
    daie_mask32 one_base = daie_f32_eq(base, one);
    daie_mask32 gt_one_base = daie_f32_gt(base, one);
    daie_mask32 between_zero_one = daie_m_and(daie_f32_gt(base, zero),
                                              daie_f32_lt(base, one));

    daie_mask32 invalid_mask = daie_m_or(nan_mask, neg_base);
    daie_mask32 zero_result_mask =
        daie_m_or(daie_m_or(daie_m_and(zero_base, pos_exp),
                            daie_m_and(base_pos_inf, neg_exp)),
                  daie_m_or(daie_m_and(exp_pos_inf, between_zero_one),
                            daie_m_and(exp_neg_inf, gt_one_base)));
    daie_mask32 inf_result_mask =
        daie_m_or(daie_m_or(daie_m_and(zero_base, neg_exp),
                            daie_m_and(base_pos_inf, pos_exp)),
                  daie_m_or(daie_m_and(exp_pos_inf, gt_one_base),
                            daie_m_and(exp_neg_inf, between_zero_one)));
    daie_mask32 one_result_mask = daie_m_or(zero_exp, one_base);
    daie_mask32 special_mask = daie_m_or(daie_m_or(invalid_mask, zero_result_mask),
                                         daie_m_or(inf_result_mask, one_result_mask));

    daie_vec_f32 base_safe = daie_select_f32(special_mask, one, base);
    daie_vec_f32 exp_safe = daie_select_f32(special_mask, zero, exp);
    daie_vec_f32 result = daie_exp2(vmulq_f32(exp_safe, daie_log2(base_safe)));

    result = daie_select_f32(invalid_mask, vreinterpretq_f32_u32(vdupq_n_u32(0x7FC00000u)), result);
    result = daie_select_f32(zero_result_mask, zero, result);
    result = daie_select_f32(inf_result_mask, vreinterpretq_f32_u32(inf_bits), result);
    result = daie_select_f32(one_result_mask, one, result);
    return result;
}

daie_vec_f32 daie_sigmoid_unsafe(daie_vec_f32 x) {
    daie_vec_f32 zero = vdupq_n_f32(0.0f);
    daie_vec_f32 one = vdupq_n_f32(1.0f);
    daie_mask32 pos_mask = daie_f32_ge(x, zero);
    daie_vec_f32 neg_x = vsubq_f32(zero, x);
    daie_vec_f32 abs_x = daie_select_f32(pos_mask, x, neg_x);
    daie_vec_f32 exp_neg_abs = daie_exp2_finite_core_impl(vmulq_f32(vsubq_f32(zero, abs_x),
                                                                    vdupq_n_f32(LOG2_E)));
    daie_vec_f32 denom = vaddq_f32(one, exp_neg_abs);
    daie_vec_f32 pos_branch = daie_inv_unsafe_impl(denom);
    daie_vec_f32 neg_branch = vmulq_f32(exp_neg_abs, pos_branch);
    return daie_select_f32(pos_mask, pos_branch, neg_branch);
}

daie_vec_f32 daie_softplus_unsafe(daie_vec_f32 x) {
    daie_vec_f32 zero = vdupq_n_f32(0.0f);
    daie_vec_f32 one = vdupq_n_f32(1.0f);
    daie_mask32 pos_mask = daie_f32_ge(x, zero);
    daie_vec_f32 neg_x = vsubq_f32(zero, x);
    daie_vec_f32 abs_x = daie_select_f32(pos_mask, x, neg_x);
    daie_vec_f32 max_x_zero = daie_select_f32(pos_mask, x, zero);
    daie_vec_f32 exp_neg_abs = daie_exp2_finite_core_impl(vmulq_f32(vsubq_f32(zero, abs_x),
                                                                    vdupq_n_f32(LOG2_E)));
    daie_vec_f32 log_arg = vaddq_f32(one, exp_neg_abs);
    return vaddq_f32(max_x_zero,
                         vmulq_f32(daie_log2_unsafe_impl(log_arg),
                                       vdupq_n_f32(0.6931471805599453f)));
}

daie_vec_f32 daie_elu_unsafe(daie_vec_f32 x) {
    daie_vec_f32 zero = vdupq_n_f32(0.0f);
    daie_mask32 pos_mask = daie_f32_gt(x, zero);
    daie_vec_f32 exp_x = daie_exp2_finite_core_impl(vmulq_f32(x, vdupq_n_f32(LOG2_E)));
    daie_vec_f32 neg_branch = vsubq_f32(exp_x, vdupq_n_f32(1.0f));
    return daie_select_f32(pos_mask, x, neg_branch);
}

daie_vec_f32 sdaie_elu_unsafe(daie_vec_f32 x) {
    const daie_vec_f32 alpha = vdupq_n_f32(1.6732632423543772f);
    const daie_vec_f32 lambda = vdupq_n_f32(1.0507009873554805f);
    daie_vec_f32 zero = vdupq_n_f32(0.0f);
    daie_mask32 pos_mask = daie_f32_gt(x, zero);
    daie_vec_f32 exp_x = daie_exp2_finite_core_impl(vmulq_f32(x, vdupq_n_f32(LOG2_E)));
    daie_vec_f32 elu_neg = vmulq_f32(vsubq_f32(exp_x, vdupq_n_f32(1.0f)), alpha);
    daie_vec_f32 elu_out = daie_select_f32(pos_mask, x, elu_neg);
    return vmulq_f32(elu_out, lambda);
}

daie_vec_f32 vector_daie_inv(daie_vec_f32 x) { return daie_inv(x); }
daie_vec_f32 vector_daie_div(daie_vec_f32 a, daie_vec_f32 b) { return daie_div(a, b); }
daie_vec_f32 vector_daie_log2(daie_vec_f32 x) { return daie_log2(x); }
daie_vec_f32 vector_daie_ln(daie_vec_f32 x) { return daie_ln(x); }
daie_vec_f32 vector_daie_log10(daie_vec_f32 x) { return daie_log10(x); }
daie_vec_f32 vector_daie_exp2(daie_vec_f32 x) { return daie_exp2(x); }
daie_vec_f32 vector_daie_exp(daie_vec_f32 x) { return daie_exp(x); }
daie_vec_f32 vector_daie_exp10(daie_vec_f32 x) { return daie_exp10(x); }
daie_vec_f32 vector_daie_pow(daie_vec_f32 base, daie_vec_f32 exp) { return daie_pow(base, exp); }
