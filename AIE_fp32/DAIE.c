#include "DAIE.h"

// ============================================================
// HELPERS
// ============================================================

template<typename T>
inline int32_t scalar_as_int32(T v) {
    static_assert(sizeof(T) == sizeof(int32_t));
    return __builtin_bit_cast(int32_t, v);
}

template<typename T>
inline aie::vector<int32_t, 8> as_int32(aie::vector<T, 8> v) {
    if constexpr (std::is_same_v<T, int32_t>) {
        return v;
    } else {
        return aie::vector_cast<int32_t>(v);
    }
}

inline aie::vector<float, 8> float_vec_from_bits(int32_t bits) {
    return aie::vector_cast<float>(aie::broadcast<int32_t, 8>(bits));
}

template<typename T>
inline aie::vector<float, 8> int_to_float(aie::vector<T, 8> x) {
    auto vec_f32 = aie::to_float(x, 0);
    aie::accum<accfloat, 8> acc(vec_f32);
    return acc.to_vector<float>();
}

template <int N>
inline aie::vector<float, 8>
horner_fp32(aie::vector<float, 8> x,
            const aie::vector<float, 8> (&coeffs)[N]) {
    static_assert(N > 0);
    aie::vector<float, 8> y = coeffs[N - 1];
    aie::accum<accfloat, 8> acc_add;
    for (int i = N - 2; i >= 0; --i) {
        acc_add.from_vector(coeffs[i]);
        acc_add = aie::mac(acc_add, y, x);
        y = acc_add.to_vector<float>();
    }
    return y;
}

#ifndef DAIE_INV_POLY_GRADE
#define DAIE_INV_POLY_GRADE 10
#endif

#ifndef DAIE_LOG2_POLY_GRADE
#define DAIE_LOG2_POLY_GRADE 8
#endif

#ifndef DAIE_EXP2_POLY_GRADE
#define DAIE_EXP2_POLY_GRADE 6
#endif

// ============================================================
// FAST BIT OPS (INT DOMAIN ONLY)
// ============================================================

inline aie::vector<int32_t, 8> get_exp_bits_i(aie::vector<int32_t, 8> xi) {
    return aie::downshift(aie::bit_and(xi, EXP_MASK_VEC), 23);
}

inline aie::vector<int32_t, 8> get_exp_i(aie::vector<int32_t, 8> xi) {
    return aie::sub(get_exp_bits_i(xi), (int32_t)127);
}

inline aie::vector<int32_t, 8> get_mant_i(aie::vector<int32_t, 8> xi) {
    return aie::bit_and(xi, MANT_MASK_VEC);
}

inline aie::vector<float, 8> get_mant(aie::vector<int32_t, 8> xi) {
    aie::vector<int32_t, 8> x_0exp = aie::bit_and(xi, MANT_MASK_VEC);
    aie::vector<int32_t, 8> x_1exp =
        aie::bit_or(x_0exp, aie::broadcast<int32_t, 8>(0x3F800000));
    return aie::vector_cast<float>(x_1exp);
}

inline aie::vector<int32_t, 8> get_sign_i(aie::vector<int32_t, 8> xi) {
    return aie::bit_and(xi, SIGN_MASK_VEC);
}

inline aie::vector<int32_t, 8> get_abs_i(aie::vector<int32_t, 8> xi) {
    return aie::bit_and(xi, ABS_MASK_VEC);
}

inline aie::vector<float, 8>
scale_down_2p24_to_fp32_bits(aie::vector<float, 8> x) {
    auto xi = as_int32(x);
    auto exp = get_exp_bits_i(xi);
    auto mant = aie::bit_or(get_mant_i(xi),
                            aie::broadcast<int32_t, 8>((int32_t)0x00800000));

    auto raw_abs = aie::downshift(mant, 24);
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 23), aie::eq(exp, (int32_t)2));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 22), aie::eq(exp, (int32_t)3));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 21), aie::eq(exp, (int32_t)4));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 20), aie::eq(exp, (int32_t)5));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 19), aie::eq(exp, (int32_t)6));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 18), aie::eq(exp, (int32_t)7));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 17), aie::eq(exp, (int32_t)8));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 16), aie::eq(exp, (int32_t)9));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 15), aie::eq(exp, (int32_t)10));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 14), aie::eq(exp, (int32_t)11));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 13), aie::eq(exp, (int32_t)12));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 12), aie::eq(exp, (int32_t)13));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 11), aie::eq(exp, (int32_t)14));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 10), aie::eq(exp, (int32_t)15));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 9), aie::eq(exp, (int32_t)16));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 8), aie::eq(exp, (int32_t)17));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 7), aie::eq(exp, (int32_t)18));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 6), aie::eq(exp, (int32_t)19));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 5), aie::eq(exp, (int32_t)20));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 4), aie::eq(exp, (int32_t)21));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 3), aie::eq(exp, (int32_t)22));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 2), aie::eq(exp, (int32_t)23));
    raw_abs = aie::select(raw_abs, aie::downshift(mant, 1), aie::eq(exp, (int32_t)24));
    raw_abs = aie::select(raw_abs, mant, aie::eq(exp, (int32_t)25));

    auto raw = aie::bit_or(raw_abs, get_sign_i(xi));
    return aie::vector_cast<float>(raw);
}

// ============================================================
// MASKS
// ============================================================

inline aie::mask<8> is_zero_i(aie::vector<int32_t, 8> xi) {
    return aie::eq(get_abs_i(xi), ZERO_VEC);
}

inline aie::mask<8> is_nan_i(aie::vector<int32_t, 8> xi) {
    auto exp_mask = aie::eq(aie::bit_and(xi, EXP_MASK_VEC), INF_VEC);
    auto mant_mask = aie::gt(get_mant_i(xi), ZERO_VEC);
    return exp_mask & mant_mask;
}

inline aie::mask<8> is_inf_i(aie::vector<int32_t, 8> xi) {
    return aie::eq(get_abs_i(xi), INF_VEC);
}

inline aie::mask<8> is_inf_neg_i(aie::vector<int32_t, 8> xi) {
    return aie::eq(xi, NEG_INF_VEC);
}

inline aie::mask<8> is_subnormal_i(aie::vector<int32_t, 8> xi) {
    return aie::eq(aie::bit_and(xi, EXP_MASK_VEC), ZERO_VEC) &
           aie::gt(get_mant_i(xi), ZERO_VEC);
}

inline aie::vector<float, 8> flush_subnormal_to_zero(aie::vector<float, 8> x) {
    auto xi = as_int32(x);
    return aie::select(x, 0.0f, is_subnormal_i(xi));
}

// ============================================================
// FAST COMPARISONS
// ============================================================

inline aie::mask<8> aie_eq_fast_const(auto vec, auto c) {
    return aie::eq(as_int32(vec), scalar_as_int32(c));
}

inline aie::mask<8> aie_gt_fast_const(auto vec, auto c) {
    auto xi = as_int32(vec);
    int32_t c_bits = scalar_as_int32(c);
    auto naive = aie::gt(xi, c_bits);
    auto v_pos = aie::ge(xi, (int32_t)0);
    return (c_bits & SIGN_MASK_FP32) ? (naive | v_pos) : (naive & v_pos);
}

inline aie::mask<8> aie_lt_fast_const(auto vec, auto c) {
    auto xi = as_int32(vec);
    int32_t c_bits = scalar_as_int32(c);
    auto naive = aie::lt(xi, c_bits);
    auto v_pos = aie::ge(xi, (int32_t)0);
    auto v_neg = ~v_pos;
    return (c_bits & SIGN_MASK_FP32) ? (naive & v_neg) : (naive | v_neg);
}

inline aie::mask<8> aie_gt_fast(auto v1, auto v2) {
    auto x1 = as_int32(v1);
    auto x2 = as_int32(v2);
    auto naive = aie::gt(x1, x2);
    auto p1 = aie::ge(x1, (int32_t)0);
    auto p2 = aie::ge(x2, (int32_t)0);
    auto same = ~(p1 ^ p2);
    return (naive & same) | (p1 & ~p2);
}

inline aie::mask<8> aie_lt_fast(auto v1, auto v2) {
    auto x1 = as_int32(v1);
    auto x2 = as_int32(v2);
    auto naive = aie::lt(x1, x2);
    auto p1 = aie::ge(x1, (int32_t)0);
    auto p2 = aie::ge(x2, (int32_t)0);
    auto same = ~(p1 ^ p2);
    return (naive & same) | (~p1 & p2);
}

// ============================================================
// ROUNDING
// ============================================================

inline aie::vector<float, 8> round_aie2_bf16(aie::vector<float, 8> x) {
    auto vec_f32 = aie::to_float(aie::to_fixed<int32_t>(x), 0);
    aie::accum<accfloat, 8> acc(vec_f32);
    return acc.to_vector<float>();
}

inline aie::vector<float, 8> floor_aie2_bf16(aie::vector<float, 8> x) {
    return round_aie2_bf16(aie::sub(x, 0.5f));
}

inline aie::vector<float, 8> ceil_aie2_bf16(aie::vector<float, 8> x) {
    return round_aie2_bf16(aie::add(x, 0.5f));
}

// ============================================================
// INVERSE
// ============================================================

inline aie::vector<float, 8> inv_aie2_bf16_unsafe(aie::vector<float, 8> x) {
    // Per-grade winners from Polynomials/inv.ipynb candidate fits.
    // Selection: minimum max ULP, tie-break minimum mean ULP, evaluated
    // on float32 inputs across the polynomial domain x in [-0.5, 0.5).
#if DAIE_INV_POLY_GRADE == 2
    // MinMax ULP loss (max ULP 1.24e+05, mean ULP 7.71e+04)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.6642146345163362f),
        aie::broadcast<float, 8>(-0.4852723651554719f),
        aie::broadcast<float, 8>(0.34313509114629925f),
    };
#elif DAIE_INV_POLY_GRADE == 3
    // MinMax ULP loss (max ULP 4.23e+04, mean ULP 1.34e+04)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.6654767382082123f),
        aie::broadcast<float, 8>(-0.44112703452036406f),
        aie::broadcast<float, 8>(0.333036293135452f),
        aie::broadcast<float, 8>(-0.23548896110588907f),
    };
#elif DAIE_INV_POLY_GRADE == 4
    // MinMax ULP loss (max ULP 3.64e+03, mean ULP 2.30e+03)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.6667388541483855f),
        aie::broadcast<float, 8>(-0.4424263198400183f),
        aie::broadcast<float, 8>(0.29264008129383295f),
        aie::broadcast<float, 8>(-0.22855824990562112f),
        aie::broadcast<float, 8>(0.1616167683347064f),
    };
#elif DAIE_INV_POLY_GRADE == 5
    // MinMax ULP loss (max ULP 1.16e+03, mean ULP 395)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.6667017344515322f),
        aie::broadcast<float, 8>(-0.4445915401050485f),
        aie::broadcast<float, 8>(0.29382894784518937f),
        aie::broadcast<float, 8>(-0.1939056598385931f),
        aie::broadcast<float, 8>(0.1568601991404537f),
        aie::broadcast<float, 8>(-0.11091220897654382f),
    };
#elif DAIE_INV_POLY_GRADE == 6
    // MinMax ULP loss (max ULP 109, mean ULP 67.9)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.6666645721775405f),
        aie::broadcast<float, 8>(-0.44452816538676493f),
        aie::broadcast<float, 8>(0.2965047631480534f),
        aie::broadcast<float, 8>(-0.19492182557368729f),
        aie::broadcast<float, 8>(0.1283142528378881f),
        aie::broadcast<float, 8>(-0.10765783776294478f),
        aie::broadcast<float, 8>(0.07613395766442098f),
    };
#elif DAIE_INV_POLY_GRADE == 7
    // MinMax ULP loss (max ULP 21, mean ULP 11.7)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.6666656350756186f),
        aie::broadcast<float, 8>(-0.44443845358366596f),
        aie::broadcast<float, 8>(0.29642584725803284f),
        aie::broadcast<float, 8>(-0.19778956163949454f),
        aie::broadcast<float, 8>(0.12915716458039636f),
        aie::broadcast<float, 8>(-0.08473303648901227f),
        aie::broadcast<float, 8>(0.07388771857247986f),
        aie::broadcast<float, 8>(-0.05237376238160081f),
    };
#elif DAIE_INV_POLY_GRADE == 8
    // MinMax ULP loss (max ULP 5, mean ULP 2.02)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.6666667364911265f),
        aie::broadcast<float, 8>(-0.4444411212163647f),
        aie::broadcast<float, 8>(0.29628728904363993f),
        aie::broadcast<float, 8>(-0.19770040907490463f),
        aie::broadcast<float, 8>(0.13193140835339282f),
        aie::broadcast<float, 8>(-0.0854456586569397f),
        aie::broadcast<float, 8>(0.05612964065536771f),
        aie::broadcast<float, 8>(-0.050757124266086286f),
        aie::broadcast<float, 8>(0.03550781890908427f),
    };
#elif DAIE_INV_POLY_GRADE == 9
    // MinMax ULP loss (max ULP 2, mean ULP 0.444)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.6666666992132317f),
        aie::broadcast<float, 8>(-0.4444448490485615f),
        aie::broadcast<float, 8>(0.2962898864239449f),
        aie::broadcast<float, 8>(-0.19751095195948487f),
        aie::broadcast<float, 8>(0.13188352507670678f),
        aie::broadcast<float, 8>(-0.08811431425172152f),
        aie::broadcast<float, 8>(0.05643274313034199f),
        aie::broadcast<float, 8>(-0.03670849155377876f),
        aie::broadcast<float, 8>(0.03489556054663559f),
        aie::broadcast<float, 8>(-0.02474858660937301f),
    };
#elif DAIE_INV_POLY_GRADE == 10
    // Relative Error loss (max ULP 2, mean ULP 0.256)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.6666666672283744f),
        aie::broadcast<float, 8>(-0.44444452074842367f),
        aie::broadcast<float, 8>(0.29629622243492876f),
        aie::broadcast<float, 8>(-0.1975241835870248f),
        aie::broadcast<float, 8>(0.13168714056964162f),
        aie::broadcast<float, 8>(-0.0879514879714682f),
        aie::broadcast<float, 8>(0.05858187017602723f),
        aie::broadcast<float, 8>(-0.03749288684394817f),
        aie::broadcast<float, 8>(0.02525089207878952f),
        aie::broadcast<float, 8>(-0.023450629435667777f),
        aie::broadcast<float, 8>(0.015200926829968665f),
    };
#else
#error "Unsupported DAIE_INV_POLY_GRADE"
#endif

    auto xi = as_int32(x);
    const auto subnormal_mask = is_subnormal_i(xi);
    const aie::vector<float, 8> x_subnormal_scaled =
        aie::mul(x, 8388608.0f).to_vector<float>();
    const aie::vector<float, 8> x_scaled =
        aie::select(x, x_subnormal_scaled, subnormal_mask);
    aie::vector<int32_t, 8> exp_adjust = aie::select(
        aie::broadcast<int32_t, 8>(0),
        aie::broadcast<int32_t, 8>(23),
        subnormal_mask);

    xi = as_int32(x_scaled);
    auto sign = get_sign_i(xi);
    auto exp = get_exp_bits_i(xi);
    auto mant = get_mant(xi);

    aie::vector<int32_t, 8> recip_exp =
        aie::sub(aie::broadcast<int32_t, 8>(254), exp);
    recip_exp = aie::sub(recip_exp, exp_adjust);
    aie::vector<int32_t, 8> recip_scale_i = aie::upshift(recip_exp, 23);
    recip_scale_i = aie::bit_xor(recip_scale_i, sign);
    auto recip_scale = aie::vector_cast<float>(recip_scale_i);

    auto z = aie::sub(mant, 1.5f);
    auto y = horner_fp32(z, coeffs);
    return aie::mul(y, recip_scale).to_vector<float>();
}

inline aie::vector<float, 8> inv_aie2_bf16(aie::vector<float, 8> x) {
    auto xi = as_int32(x);
    auto nan_mask = is_nan_i(xi);
    auto zero_mask = is_zero_i(xi);
    auto inf_mask = is_inf_i(xi);
    auto subnormal_output_mask =
        aie::ge(get_abs_i(xi), (int32_t)0x7E800000u);
    auto sign_mask = aie::lt(xi, (int32_t)0);

    auto x_adjusted = aie::select(
        x,
        aie::mul(x, 5.9604644775390625e-08f).to_vector<float>(),
        subnormal_output_mask);

    auto result = inv_aie2_bf16_unsafe(x_adjusted);
    result = aie::select(
        result,
        scale_down_2p24_to_fp32_bits(result),
        subnormal_output_mask);
    auto inf_i = aie::select(INF_VEC, NEG_INF_VEC, sign_mask);
    auto zero_i = aie::select(ZERO_VEC,
                              aie::broadcast<int32_t, 8>((int32_t)0x80000000u),
                              sign_mask);

    result = aie::select(result, float_vec_from_bits(NAN_FP32), nan_mask);
    result = aie::select(result, aie::vector_cast<float>(inf_i), zero_mask);
    result = aie::select(result, aie::vector_cast<float>(zero_i), inf_mask);
    return result;
}

inline aie::vector<float, 8> div_aie2_bf16(aie::vector<float, 8> a,
                                           aie::vector<float, 8> b) {
    auto a_bits = as_int32(a);
    auto b_bits = as_int32(b);

    auto a_nan_mask = is_nan_i(a_bits);
    auto b_nan_mask = is_nan_i(b_bits);
    auto a_inf_mask = is_inf_i(a_bits);
    auto b_inf_mask = is_inf_i(b_bits);
    auto a_zero_mask = is_zero_i(a_bits);
    auto b_zero_mask = is_zero_i(b_bits);

    auto nan_mask = a_nan_mask | b_nan_mask;
    auto both_zero_mask = a_zero_mask & b_zero_mask;
    auto both_inf_mask = a_inf_mask & b_inf_mask;
    auto invalid_mask = nan_mask | both_zero_mask | both_inf_mask;

    auto result = aie::mul(a, inv_aie2_bf16(b)).to_vector<float>();
    return aie::select(result, float_vec_from_bits(NAN_FP32), invalid_mask);
}

// ============================================================
// LOG2
// ============================================================

inline aie::vector<float, 8> log2_aie2_bf16_unsafe(aie::vector<float, 8> x) {
    // Per-grade winners from Polynomials/log_fit.ipynb candidate fits.
    // Selection: minimum max ULP, tie-break minimum mean ULP, evaluated
    // through the full reconstruction (m-1) * P(m-1.125) + e on float32
    // inputs across x in [1e-9, 64).
#if DAIE_LOG2_POLY_GRADE == 2
    // MinMax ULP loss (max ULP 5.82e+04, mean ULP 1.45e+03)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.3584114154453202f),
        aie::broadcast<float, 8>(-0.6438678101774133f),
        aie::broadcast<float, 8>(0.40267437392727523f),
    };
#elif DAIE_LOG2_POLY_GRADE == 3
    // MinMax ULP loss (max ULP 7.69e+03, mean ULP 204)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.358915547000179f),
        aie::broadcast<float, 8>(-0.6145405693664844f),
        aie::broadcast<float, 8>(0.39550021444423517f),
        aie::broadcast<float, 8>(-0.27799294718279943f),
    };
#elif DAIE_LOG2_POLY_GRADE == 4
    // MinMax ULP loss (max ULP 1.04e+03, mean ULP 28.9)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.3594208669943908f),
        aie::broadcast<float, 8>(-0.6151193473540502f),
        aie::broadcast<float, 8>(0.3667650653908759f),
        aie::broadcast<float, 8>(-0.2725046486184034f),
        aie::broadcast<float, 8>(0.20430923680332408f),
    };
#elif DAIE_LOG2_POLY_GRADE == 5
    // MinMax ULP loss (max ULP 161, mean ULP 4.35)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.359410186889399f),
        aie::broadcast<float, 8>(-0.6160854897927822f),
        aie::broadcast<float, 8>(0.3673728336113059f),
        aie::broadcast<float, 8>(-0.24502720083282367f),
        aie::broadcast<float, 8>(0.19998870110492614f),
        aie::broadcast<float, 8>(-0.1562997015839417f),
    };
#elif DAIE_LOG2_POLY_GRADE == 6
    // MinMax ULP loss (max ULP 25, mean ULP 0.646)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.359399607177969f),
        aie::broadcast<float, 8>(-0.6160640238215058f),
        aie::broadcast<float, 8>(0.36873262751890673f),
        aie::broadcast<float, 8>(-0.24563870191775505f),
        aie::broadcast<float, 8>(0.17416843415713001f),
        aie::broadcast<float, 8>(-0.15282508486297341f),
        aie::broadcast<float, 8>(0.1224840100600436f),
    };
#elif DAIE_LOG2_POLY_GRADE == 7
    // MinMax ULP loss (max ULP 5, mean ULP 0.107)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.3593997889816174f),
        aie::broadcast<float, 8>(-0.6160337771559554f),
        aie::broadcast<float, 8>(0.3687056933868461f),
        aie::broadcast<float, 8>(-0.2473634072784432f),
        aie::broadcast<float, 8>(0.17468683050182676f),
        aie::broadcast<float, 8>(-0.128353014741034f),
        aie::broadcast<float, 8>(0.1200141901402579f),
        aie::broadcast<float, 8>(-0.09919049161686477f),
    };
#elif DAIE_LOG2_POLY_GRADE == 8
    // Standard L2 loss (max ULP 1, mean ULP 0.0137)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.359400015419376f),
        aie::broadcast<float, 8>(-0.6160347301014202f),
        aie::broadcast<float, 8>(0.3686525833546135f),
        aie::broadcast<float, 8>(-0.24729493667704086f),
        aie::broadcast<float, 8>(0.17659994703263662f),
        aie::broadcast<float, 8>(-0.12937329046230928f),
        aie::broadcast<float, 8>(0.09822031471220295f),
        aie::broadcast<float, 8>(-0.09495825436555692f),
        aie::broadcast<float, 8>(0.07728248455800077f),
    };
#elif DAIE_LOG2_POLY_GRADE == 9
    // Relative Error loss (max ULP 1, mean ULP 0.0019)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.35940001531222f),
        aie::broadcast<float, 8>(-0.6160353586029559f),
        aie::broadcast<float, 8>(0.36865261105705116f),
        aie::broadcast<float, 8>(-0.247229408569276f),
        aie::broadcast<float, 8>(0.1765988566543205f),
        aie::broadcast<float, 8>(-0.13119009746591212f),
        aie::broadcast<float, 8>(0.09823381361043564f),
        aie::broadcast<float, 8>(-0.07650624384981448f),
        aie::broadcast<float, 8>(0.07723089601300454f),
        aie::broadcast<float, 8>(-0.06194892773833945f),
    };
#elif DAIE_LOG2_POLY_GRADE == 10
    // Relative Error loss (max ULP 1, mean ULP 0.00048)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.3594000115488503f),
        aie::broadcast<float, 8>(-0.6160353753415031f),
        aie::broadcast<float, 8>(0.36865409656571996f),
        aie::broadcast<float, 8>(-0.24722764996197658f),
        aie::broadcast<float, 8>(0.17650671840518653f),
        aie::broadcast<float, 8>(-0.13123911841646874f),
        aie::broadcast<float, 8>(0.1002086449734943f),
        aie::broadcast<float, 8>(-0.07600639833851829f),
        aie::broadcast<float, 8>(0.060117596108324414f),
        aie::broadcast<float, 8>(-0.0636321642199026f),
        aie::broadcast<float, 8>(0.051525622030943484f),
    };
#else
#error "Unsupported DAIE_LOG2_POLY_GRADE"
#endif

    auto xi = as_int32(x);
    const auto subnormal_mask = is_subnormal_i(xi);
    const aie::vector<float, 8> x_subnormal_scaled =
        aie::mul(x, 8388608.0f).to_vector<float>();
    const aie::vector<float, 8> x_scaled =
        aie::select(x, x_subnormal_scaled, subnormal_mask);
    aie::vector<int32_t, 8> exp_adjust = aie::select(
        aie::broadcast<int32_t, 8>(0),
        aie::broadcast<int32_t, 8>(-23),
        subnormal_mask);

    xi = as_int32(x_scaled);
    aie::vector<int32_t, 8> exp_int = aie::add(get_exp_i(xi), exp_adjust);
    auto m = get_mant(xi);

    auto range_mask = aie::ge(m, 1.5f);
    auto m_half = aie::mul(m, 0.5f).to_vector<float>();
    m = aie::select(m, m_half, range_mask);
    exp_int = aie::select(exp_int, aie::add(exp_int, (int32_t)1), range_mask);

    auto m1 = aie::sub(m, 1.125f);
    auto m2 = aie::sub(m, 1.0f);
    auto y = horner_fp32(m1, coeffs);
    auto poly_part = aie::mul(m2, y).to_vector<float>();
    auto exp_f = int_to_float(exp_int);
    return aie::add(exp_f, poly_part);
}

inline aie::vector<float, 8> log2_aie2_bf16(aie::vector<float, 8> x) {
    auto xi = as_int32(x);
    auto nan_mask = is_nan_i(xi);
    auto zero_mask = is_zero_i(xi);
    auto neg_inf_mask = is_inf_neg_i(xi);
    auto pos_inf_mask = aie::eq(xi, INF_VEC);
    auto neg_mask = aie::lt(xi, (int32_t)0) & ~zero_mask;

    auto invalid_mask = nan_mask | neg_mask | neg_inf_mask;
    auto exception_mask = invalid_mask | zero_mask | pos_inf_mask;
    auto x_safe = aie::select(x, aie::broadcast<float, 8>(1.0f), exception_mask);

    auto result = log2_aie2_bf16_unsafe(x_safe);
    result = aie::select(result, float_vec_from_bits(NAN_FP32), invalid_mask);
    result = aie::select(result, float_vec_from_bits(NEG_INF_FP32), zero_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), pos_inf_mask);
    return result;
}

inline aie::vector<float, 8> ln_aie2_bf16(aie::vector<float, 8> x) {
    return aie::mul(log2_aie2_bf16(x), 0.6931471805599453f).to_vector<float>();
}

inline aie::vector<float, 8> log10_aie2_bf16(aie::vector<float, 8> x) {
    return aie::mul(log2_aie2_bf16(x), 0.3010299956639812f).to_vector<float>();
}

// ============================================================
// EXP2 / EXP / EXP10 / POW
// ============================================================

inline aie::mask<8> underflow(aie::vector<float, 8> x) {
    return aie::le(x, -150.0f);
}

inline aie::mask<8> overflow(aie::vector<float, 8> x) {
    return aie::ge(x, 128.0f);
}

inline aie::vector<float, 8> exp2_finite_core_bf16(aie::vector<float, 8> x) {
    // Per-grade winners from Polynomials/exp_fit.ipynb candidate fits.
    // Selection: minimum max ULP, tie-break minimum mean ULP, evaluated
    // through the full reconstruction ldexp(P(f), k) on float32 inputs
    // across x in [-10, 10].
#if DAIE_EXP2_POLY_GRADE == 2
    // MinMax ULP loss (max ULP 1.98e+04, mean ULP 1.26e+04)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.000836353724743f),
        aie::broadcast<float, 8>(0.7035694388244741f),
        aie::broadcast<float, 8>(0.23693439403334715f),
    };
#elif DAIE_EXP2_POLY_GRADE == 3
    // MinMax ULP loss (max ULP 940, mean ULP 556)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.9999470637628334f),
        aie::broadcast<float, 8>(0.6933140673942688f),
        aie::broadcast<float, 8>(0.24251632423254268f),
        aie::broadcast<float, 8>(0.05494635431319906f),
    };
#elif DAIE_EXP2_POLY_GRADE == 4
    // MinMax ULP loss (max ULP 30, mean ULP 19.3)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.9999983692773343f),
        aie::broadcast<float, 8>(0.6931215842233303f),
        aie::broadcast<float, 8>(0.24025921836718736f),
        aie::broadcast<float, 8>(0.055919355639746454f),
        aie::broadcast<float, 8>(0.009537633374043095f),
    };
#elif DAIE_EXP2_POLY_GRADE == 5
    // Relative Error loss (max ULP 2, mean ULP 0.479)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.0000000491573167f),
        aie::broadcast<float, 8>(0.6931470024910387f),
        aie::broadcast<float, 8>(0.24022224318570823f),
        aie::broadcast<float, 8>(0.05550712689856725f),
        aie::broadcast<float, 8>(0.009670173673823789f),
        aie::broadcast<float, 8>(0.0013260692372914485f),
    };
#elif DAIE_EXP2_POLY_GRADE == 6
    // ULP Norm loss (max ULP 1, mean ULP 0.0125)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.0000000009205865f),
        aie::broadcast<float, 8>(0.6931471987867075f),
        aie::broadcast<float, 8>(0.24022645473518137f),
        aie::broadcast<float, 8>(0.055503426375677956f),
        aie::broadcast<float, 8>(0.009618644332551298f),
        aie::broadcast<float, 8>(0.0013394642556774307f),
        aie::broadcast<float, 8>(0.00015298072886107543f),
    };
#elif DAIE_EXP2_POLY_GRADE == 7
    // Standard L2 loss (max ULP 1, mean ULP 0.00638)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.999999999971843f),
        aie::broadcast<float, 8>(0.6931471805498189f),
        aie::broadcast<float, 8>(0.2402265110130021f),
        aie::broadcast<float, 8>(0.05550410926178996f),
        aie::broadcast<float, 8>(0.009618039947860242f),
        aie::broadcast<float, 8>(0.00133334645795215f),
        aie::broadcast<float, 8>(0.00015465311588511637f),
        aie::broadcast<float, 8>(1.53064376311172e-05f),
    };
#elif DAIE_EXP2_POLY_GRADE == 8
    // MinMax ULP loss (max ULP 1, mean ULP 0.00634)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.0000000000000067f),
        aie::broadcast<float, 8>(0.6931471805636874f),
        aie::broadcast<float, 8>(0.24022650706906284f),
        aie::broadcast<float, 8>(0.055504104719190726f),
        aie::broadcast<float, 8>(0.0096180855129204f),
        aie::broadcast<float, 8>(0.001333411348213362f),
        aie::broadcast<float, 8>(0.0001545377186837648f),
        aie::broadcast<float, 8>(1.5116897834166167e-05f),
        aie::broadcast<float, 8>(0.0f),
    };
#elif DAIE_EXP2_POLY_GRADE == 9
    // Standard L2 loss (max ULP 1, mean ULP 0.00644)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(1.0000000000000093f),
        aie::broadcast<float, 8>(0.6931471805599485f),
        aie::broadcast<float, 8>(0.24022650695703002f),
        aie::broadcast<float, 8>(0.055504108664540946f),
        aie::broadcast<float, 8>(0.00961812917942696f),
        aie::broadcast<float, 8>(0.0013333558214734655f),
        aie::broadcast<float, 8>(0.0001540344423978904f),
        aie::broadcast<float, 8>(1.525266651338968e-05f),
        aie::broadcast<float, 8>(1.3257317008303734e-06f),
        aie::broadcast<float, 8>(1.0206869841088854e-07f),
    };
#elif DAIE_EXP2_POLY_GRADE == 10
    // Standard L2 loss (max ULP 1, mean ULP 0.00644)
    const aie::vector<float, 8> coeffs[] = {
        aie::broadcast<float, 8>(0.9999999999999994f),
        aie::broadcast<float, 8>(0.6931471805599496f),
        aie::broadcast<float, 8>(0.2402265069592007f),
        aie::broadcast<float, 8>(0.055504108664398f),
        aie::broadcast<float, 8>(0.00961812910371507f),
        aie::broadcast<float, 8>(0.0013333558232886814f),
        aie::broadcast<float, 8>(0.00015403535462731372f),
        aie::broadcast<float, 8>(1.5252658473872881e-05f),
        aie::broadcast<float, 8>(1.3212866433211071e-06f),
        aie::broadcast<float, 8>(1.0208106800692172e-07f),
        aie::broadcast<float, 8>(7.528943674936597e-09f),
    };
#else
#error "Unsupported DAIE_EXP2_POLY_GRADE"
#endif

    x = flush_subnormal_to_zero(x);

    auto x_shifted = aie::add(x, 0.5f);
    aie::vector<int32_t, 8> n_i = aie::to_fixed<int32_t>(x_shifted);
    auto n_f = int_to_float(n_i);
    auto f = aie::sub(x, n_f);

    auto zero_mask = aie::le(x, -150.0f);
    auto inf_mask = aie::ge(x, 128.0f);
    auto subnorm_mask = aie::lt(x, -126.0f) & ~zero_mask;
    auto high_boundary_mask = aie::eq(n_i, (int32_t)128) & ~inf_mask;

    auto y = horner_fp32(f, coeffs);

    aie::vector<int32_t, 8> n_clamped = aie::select(
        n_i,
        aie::broadcast<int32_t, 8>(-126),
        subnorm_mask);
    n_clamped = aie::select(
        n_clamped,
        aie::broadcast<int32_t, 8>(127),
        high_boundary_mask | inf_mask);

    aie::vector<int32_t, 8> exp_bits =
        aie::upshift(aie::add(n_clamped, (int32_t)127), 23);
    auto two_to_n = aie::vector_cast<float>(exp_bits);
    auto result = aie::mul(two_to_n, y).to_vector<float>();

    auto min_norm = float_vec_from_bits(MIN_NORM_FP32);
    aie::vector<int32_t, 8> subnorm_extra = aie::add(n_i, (int32_t)126);
    aie::vector<int32_t, 8> subnorm_exp_bits =
        aie::upshift(aie::add(subnorm_extra, (int32_t)127), 23);
    auto subnorm_scale = aie::vector_cast<float>(subnorm_exp_bits);
    auto subnorm_result =
        aie::mul(min_norm, aie::mul(subnorm_scale, y).to_vector<float>()).to_vector<float>();

    auto two_to_127 = float_vec_from_bits(0x7F000000u);
    auto high_boundary_result =
        aie::mul(two_to_127, aie::mul(y, 2.0f).to_vector<float>()).to_vector<float>();

    result = aie::select(result, subnorm_result, subnorm_mask);
    result = aie::select(result, high_boundary_result, high_boundary_mask);
    result = aie::select(result, 0.0f, zero_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), inf_mask);
    return result;
}

inline aie::vector<float, 8> exp2_aie2_bf16_unsafe(aie::vector<float, 8> x) {
    return exp2_finite_core_bf16(x);
}

inline aie::vector<float, 8> exp_aie2_bf16_unsafe(aie::vector<float, 8> x) {
    return exp2_aie2_bf16_unsafe(aie::mul(x, LOG2_E).to_vector<float>());
}

inline aie::vector<float, 8> exp2_aie2_bf16(aie::vector<float, 8> x) {
    auto xi = as_int32(x);
    auto nan_mask = is_nan_i(xi);
    auto pos_inf_mask = aie::eq(xi, INF_VEC);
    auto neg_inf_mask = is_inf_neg_i(xi);
    auto uf_mask = underflow(x);
    auto of_mask = overflow(x);
    auto subnormal_output_mask = aie::lt(x, -126.0f) & ~uf_mask;

    auto special_mask = uf_mask | of_mask | nan_mask | pos_inf_mask | neg_inf_mask;
    auto x_safe = aie::select(x, aie::broadcast<float, 8>(0.0f), special_mask);
    x_safe = aie::select(
        x_safe,
        aie::add(x_safe, 24.0f),
        subnormal_output_mask);

    auto result = exp2_aie2_bf16_unsafe(x_safe);
    result = aie::select(
        result,
        scale_down_2p24_to_fp32_bits(result),
        subnormal_output_mask);

    result = aie::select(result, 0.0f, uf_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), of_mask);
    result = aie::select(result, x, nan_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), pos_inf_mask);
    result = aie::select(result, 0.0f, neg_inf_mask);
    return result;
}

inline aie::vector<float, 8> exp_aie2_bf16(aie::vector<float, 8> x) {
    return exp2_aie2_bf16(aie::mul(x, LOG2_E).to_vector<float>());
}

inline aie::vector<float, 8> exp10_aie2_bf16(aie::vector<float, 8> x) {
    auto xi = as_int32(x);
    auto zero_mask = is_zero_i(xi);
    auto nan_mask = is_nan_i(xi);
    auto pos_inf_mask = aie::eq(xi, INF_VEC);
    auto neg_inf_mask = is_inf_neg_i(xi);
    auto uf_mask = aie_lt_fast_const(x, -45.15449934959718f);
    auto of_mask = aie_gt_fast_const(x, 38.531839419103626f);

    auto special_mask =
        uf_mask | of_mask | zero_mask | nan_mask | pos_inf_mask | neg_inf_mask;
    auto x_safe = aie::select(x, aie::broadcast<float, 8>(0.0f), special_mask);
    auto result = exp2_aie2_bf16(aie::mul(x_safe, LOG2_10).to_vector<float>());

    result = aie::select(result, x, nan_mask);
    result = aie::select(result, 0.0f, uf_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), of_mask);
    result = aie::select(result, 1.0f, zero_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), pos_inf_mask);
    result = aie::select(result, 0.0f, neg_inf_mask);
    return result;
}

inline aie::vector<float, 8> pow_aie2_bf16(aie::vector<float, 8> base,
                                           aie::vector<float, 8> exp) {
    auto base_i = as_int32(base);
    auto exp_i = as_int32(exp);

    auto base_pos_inf_mask = aie::eq(base_i, INF_VEC);
    auto exp_pos_inf_mask = aie::eq(exp_i, INF_VEC);
    auto exp_neg_inf_mask = is_inf_neg_i(exp_i);

    auto nan_mask = is_nan_i(base_i) | is_nan_i(exp_i);
    auto zero_base_mask = is_zero_i(base_i);
    auto zero_exp_mask = is_zero_i(exp_i);
    auto neg_base_mask = aie::lt(base_i, (int32_t)0) & ~zero_base_mask;

    auto pos_exp_mask = aie_gt_fast_const(exp, 0.0f);
    auto neg_exp_mask = aie_lt_fast_const(exp, 0.0f);
    auto one_base_mask = aie_eq_fast_const(base, 1.0f);
    auto gt_one_base_mask = aie_gt_fast_const(base, 1.0f);
    auto between_zero_one_mask =
        aie_gt_fast_const(base, 0.0f) & aie_lt_fast_const(base, 1.0f);

    auto invalid_mask = nan_mask | neg_base_mask;
    auto zero_result_mask =
        (zero_base_mask & pos_exp_mask) |
        (base_pos_inf_mask & neg_exp_mask) |
        (exp_pos_inf_mask & between_zero_one_mask) |
        (exp_neg_inf_mask & gt_one_base_mask);
    auto inf_result_mask =
        (zero_base_mask & neg_exp_mask) |
        (base_pos_inf_mask & pos_exp_mask) |
        (exp_pos_inf_mask & gt_one_base_mask) |
        (exp_neg_inf_mask & between_zero_one_mask);
    auto exp_inf_mask = exp_pos_inf_mask | exp_neg_inf_mask;
    auto one_result_mask = zero_exp_mask | one_base_mask | (exp_inf_mask & one_base_mask);

    auto special_mask =
        invalid_mask | zero_result_mask | inf_result_mask | one_result_mask;
    auto base_safe = aie::select(base, aie::broadcast<float, 8>(1.0f), special_mask);
    auto exp_safe = aie::select(exp, aie::broadcast<float, 8>(0.0f), special_mask);

    auto scaled = aie::mul(exp_safe, log2_aie2_bf16_unsafe(base_safe)).to_vector<float>();
    auto result = exp2_aie2_bf16_unsafe(scaled);

    result = aie::select(result, float_vec_from_bits(NAN_FP32), invalid_mask);
    result = aie::select(result, 0.0f, zero_result_mask);
    result = aie::select(result, float_vec_from_bits(INF_FP32), inf_result_mask);
    result = aie::select(result, 1.0f, one_result_mask);
    return result;
}
