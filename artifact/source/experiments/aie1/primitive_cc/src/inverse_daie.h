#pragma once
// Snapshot of helpers and checked inverse from DAIE/AIE_fp32/DAIE.c.
#include "inverse_daie_types.h"
#ifndef DAIE_INV_POLY_GRADE
#define DAIE_INV_POLY_GRADE 10
#endif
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
    auto sign = get_sign_i(xi);
    auto exp = get_exp_bits_i(xi);
    auto mant = get_mant(xi);

    aie::vector<int32_t, 8> recip_exp =
        aie::sub(aie::broadcast<int32_t, 8>(254), exp);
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
    auto subnormal_input_mask = is_subnormal_i(xi);
    auto subnormal_output_mask =
        aie::ge(get_abs_i(xi), (int32_t)0x7E800000u);

    // Early-out: subnormal_output covers inf and nan, so the union is just three masks.
    auto slow_mask = zero_mask | subnormal_input_mask | subnormal_output_mask;
    if (slow_mask.empty()) {
        return inv_aie2_bf16_unsafe(x);
    }

    auto sign_mask = aie::lt(xi, (int32_t)0);

    // Build one per-lane 2^k scale, reuse for input and output corrections.
    auto scale = aie::broadcast<float, 8>(1.0f);
    scale = aie::select(scale,
        aie::broadcast<float, 8>(5.9604644775390625e-08f), subnormal_output_mask);
    scale = aie::select(scale,
        aie::broadcast<float, 8>(8388608.0f), subnormal_input_mask);

    auto x_adjusted = aie::mul(x, scale).to_vector<float>();
    auto result = inv_aie2_bf16_unsafe(x_adjusted);
    result = aie::mul(result, scale).to_vector<float>();
    auto inf_i = aie::select(INF_VEC, NEG_INF_VEC, sign_mask);
    auto zero_i = aie::select(ZERO_VEC,
                              aie::broadcast<int32_t, 8>((int32_t)0x80000000u),
                              sign_mask);

    result = aie::select(result, float_vec_from_bits(NAN_FP32), nan_mask);
    result = aie::select(result, aie::vector_cast<float>(inf_i), zero_mask);
    result = aie::select(result, aie::vector_cast<float>(zero_i), inf_mask);
    return result;
}
